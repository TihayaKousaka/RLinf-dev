# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Collect balanced successful LIBERO episodes with independent native replicas."""

from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

from toolkits.pear_distill.small_pilot import (
    GPU,
    ROOT,
    native_command,
    query_gpus,
    run_process,
    stop_private_ray,
    write_json,
)


def worker_tasks(index: int, count: int) -> list[int]:
    """Assign every object task to exactly one persistent model replica."""
    return list(range(index, 10, count))


def ray_ports(base: int, index: int) -> dict[str, int]:
    """Allocate nonoverlapping fixed service ports and worker ranges."""
    port = base + 2000 * index
    return {
        "port": port,
        "dashboard-port": port + 1,
        "ray-client-server-port": port + 2,
        "dashboard-agent-listen-port": port + 3,
        "metrics-export-port": port + 4,
        "node-manager-port": port + 5,
        "object-manager-port": port + 6,
        "runtime-env-agent-port": port + 7,
        "dashboard-agent-grpc-port": port + 8,
        "min-worker-port": port + 100,
        "max-worker-port": port + 399,
    }


def collection_command(args: argparse.Namespace, index: int) -> list[str]:
    """Keep native observations/actions and apply this replica's quotas."""
    gpu = args.gpus[index]
    tasks = json.dumps(worker_tasks(index, len(args.gpus)), separators=(",", ":"))
    return native_command("collect", gpu) + [
        f"data.task_id_filter={tasks}",
        "data.specific_reset_id=null",
        "runner.seq_length=65536",
        "actor.model.encoder_seq_length=65536",
        "rollout.sglang.response_budget=49152",
        "rollout.sglang.reasoning_effort=xhigh",
        "rollout.model.reasoning_effort=xhigh",
        "actor.model.reasoning_effort=xhigh",
        "algorithm.sampling_params.top_p=0.95",
        "algorithm.sampling_params.top_k=20",
        f"+session_server.port={args.port_base + 2000 * index + 20}",
        f"distill.successes_per_task={args.successes_per_task}",
        f"distill.max_attempts_per_task={args.max_attempts_per_task}",
        f"distill.student_model={args.student.resolve()}",
        f"distill.student_max_length={args.student_max_length}",
        f"distill.resume={str(args.resume).lower()}",
    ]


def collection_plan(args: argparse.Namespace) -> dict:
    """Describe the restart-stable dataset contract, excluding physical GPU IDs."""
    marker = args.teacher / "DOWNLOAD_COMPLETE_REVISION"
    return {
        "suite": "libero_object",
        "teacher": str(args.teacher.resolve()),
        "teacher_revision": marker.read_text().strip() if marker.exists() else None,
        "student": str(args.student.resolve()),
        "student_max_length": args.student_max_length,
        "successes_per_task": args.successes_per_task,
        "max_attempts_per_task": args.max_attempts_per_task,
        "workers": [worker_tasks(i, len(args.gpus)) for i in range(len(args.gpus))],
        "generation": {
            "reasoning_effort": "xhigh",
            "response_budget": 49152,
            "sequence_length": 65536,
            "max_turns": 32,
            "top_p": 0.95,
            "top_k": 20,
        },
    }


def snapshot(directory: Path) -> dict:
    """Read completed episode progress without Ray or simulator imports."""
    workers, accepted = {}, dict.fromkeys(range(10), 0)
    attempts = dict.fromkeys(range(10), 0)
    for path in sorted(directory.glob("workers/*/episodes/summary.json")):
        row = json.loads(path.read_text())
        workers[path.parents[1].name] = row
        for key, value in row.get("accepted_per_task", {}).items():
            accepted[int(key)] += value
        for key, value in row.get("attempts_per_task", {}).items():
            attempts[int(key)] += value
    return {
        "accepted": sum(accepted.values()),
        "accepted_per_task": accepted,
        "attempts": sum(attempts.values()),
        "attempts_per_task": attempts,
        "workers": workers,
    }


def check_assets(model: Path) -> None:
    """Require complete local model shards without downloading anything."""
    for name in (
        "config.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ):
        if not (model / name).is_file():
            raise FileNotFoundError(f"Expected local model asset: {model / name}")
    index = json.loads((model / "model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if not (model / name).is_file() or not (model / name).stat().st_size:
            raise FileNotFoundError(f"Expected complete weight shard: {model / name}")


def check_ports(port_base: int, count: int) -> None:
    """Require free Ray services, worker ranges, and simulator ports."""
    for index in range(count):
        ports = ray_ports(port_base, index)
        required = [p for key, p in ports.items() if "worker-port" not in key]
        required.append(port_base + index * 2000 + 20)
        required.extend(range(ports["min-worker-port"], ports["max-worker-port"] + 1))
        for port in required:
            with socket.socket() as connection:
                try:
                    connection.bind(("0.0.0.0", port))
                except OSError as exc:
                    raise OSError(
                        exc.errno,
                        f"Worker {index} requires available TCP port {port}: {exc.strerror}",
                    ) from exc


def select_port_base(count: int) -> int:
    """Choose an available local port block without stopping existing services."""
    for base in range(10000, 59000, 400):
        try:
            check_ports(base, count)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
        else:
            return base
    raise RuntimeError(f"No free TCP port block found for {count} Ray replicas")


def worker_environment(
    args: argparse.Namespace, index: int, gpu: GPU
) -> dict[str, str]:
    """Bind the native driver and its Ray head to a numeric physical GPU ID."""
    directory = args.run_dir / "workers" / f"worker-{index}"
    ray_tmp = args.ray_root / f"w{index}"
    ports = ray_ports(args.port_base, index)
    env = os.environ.copy()
    env.pop("RAY_AUTH_TOKEN", None)
    env.pop("CLUSTER_NAMESPACE", None)
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu.index),
        RAY_ADDRESS=f"{args.node_ip}:{ports['port']}",
        RAY_TMPDIR=str(ray_tmp),
        TMPDIR=str(ray_tmp / "tmp"),
        RAY_AUTH_MODE="token",
        RAY_AUTH_TOKEN_PATH=str(directory / "ray-token"),
        RLINF_NODE_RANK="0",
        MODEL=str(args.teacher.resolve()),
        MODEL_REVISION=(args.teacher / "DOWNLOAD_COMPLETE_REVISION").read_text().strip()
        if (args.teacher / "DOWNLOAD_COMPLETE_REVISION").exists()
        else "null",
        OUTPUT=str(directory / "episodes"),
        NUM_EPISODES="1",
        PYTHONPATH=str(ROOT) + os.pathsep + env.get("PYTHONPATH", ""),
    )
    return env


def run_worker(args: argparse.Namespace) -> None:
    """Own one replica's CUDA context, native driver, and private Ray tree."""
    from rlinf.utils.logging import get_logger

    index = args.worker_index
    gpu_id = args.gpus[index]
    gpu = next(item for item in query_gpus() if item.index == gpu_id)
    if not gpu.idle:
        raise RuntimeError(f"GPU {gpu_id} is occupied; leaving it untouched: {gpu}")
    directory = args.run_dir / "workers" / f"worker-{index}"
    directory.mkdir(parents=True, exist_ok=True)
    ray_tmp = args.ray_root / f"w{index}"
    (ray_tmp / "tmp").mkdir(parents=True, exist_ok=True)
    token = directory / "ray-token"
    token.touch(mode=0o600, exist_ok=True)
    os.chmod(token, 0o600)
    token.write_text(secrets.token_hex(32))
    ports = ray_ports(args.port_base, index)
    env = worker_environment(args, index, gpu)
    logger = get_logger()
    started_ray = False
    try:
        code = """
import sys, torch
assert torch.cuda.device_count() == 1
actual = str(torch.cuda.get_device_properties(0).uuid)
assert actual.lower().removeprefix('gpu-') == sys.argv[1].lower().removeprefix('gpu-'), (actual, sys.argv[1])
x = torch.ones(1, device='cuda'); x.add_(1); torch.cuda.synchronize()
assert x.item() == 2
"""
        code_result = run_process(
            [sys.executable, "-c", code, gpu.uuid], env, directory / "cuda.log", 120
        )
        if code_result:
            raise RuntimeError(
                f"GPU {gpu_id} CUDA preflight failed; see {directory / 'cuda.log'}"
            )
        time.sleep(2)
        current = next(item for item in query_gpus() if item.index == gpu_id)
        if not current.idle:
            raise RuntimeError(
                f"GPU {gpu_id} became occupied before Ray startup: {current}"
            )
        started_ray = True
        command = [
            "ray",
            "start",
            "--head",
            f"--node-ip-address={args.node_ip}",
            "--num-gpus=1",
            "--num-cpus=8",
            "--object-store-memory=2147483648",
            f"--temp-dir={ray_tmp}",
            "--disable-usage-stats",
            "--include-dashboard=false",
        ]
        command += [f"--{name}={value}" for name, value in ports.items()]
        if run_process(command, env, directory / "ray.log", 180):
            raise RuntimeError(
                f"Private Ray startup failed; see {directory / 'ray.log'}"
            )
        write_json(directory / "ray-ready.json", {"pid": os.getpid(), "gpu": gpu_id})
        deadline = time.monotonic() + 360
        while not all(
            (args.run_dir / "workers" / f"worker-{i}" / "ray-ready.json").exists()
            for i in range(len(args.gpus))
        ):
            if time.monotonic() > deadline:
                raise TimeoutError("Other private Ray heads did not become ready")
            time.sleep(1)
        logger.info(
            "Worker %s collecting tasks %s on physical GPU %s",
            index,
            worker_tasks(index, len(args.gpus)),
            gpu_id,
        )
        result = run_process(
            collection_command(args, index),
            env,
            directory / "teacher.log",
            args.timeout_hours * 3600,
        )
        if result:
            raise RuntimeError(
                f"Native collector exited {result}; see {directory / 'teacher.log'}"
            )
    finally:
        if started_ray:
            stop_private_ray(ray_tmp)


def stop_workers(processes: list[subprocess.Popen], ray_root: Path) -> None:
    """Signal only owned supervisors, then clean their private Ray roots."""
    for process in processes:
        if process.poll() is None:
            process.terminate()
    for index, process in enumerate(processes):
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        stop_private_ray(ray_root / f"w{index}")


def run_parent(args: argparse.Namespace) -> None:
    """Launch allocated GPUs once and publish progress until all quotas finish."""
    from rlinf.utils.logging import get_logger

    args.run_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger()
    logger.info(
        "Local Ray node address: %s; port base: %s", args.node_ip, args.port_base
    )
    with (args.run_dir / "run.lock").open("a") as lock, ExitStack() as files:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.ray_root.mkdir(parents=True, exist_ok=True)
        ray_lock = files.enter_context((args.ray_root / "collector.lock").open("a"))
        fcntl.flock(ray_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = args.ray_root / "collector-owner.json"
        if owner.exists():
            if json.loads(owner.read_text())["run_dir"] != str(args.run_dir):
                raise ValueError(
                    "Ray temp root belongs to another run; choose a new exclusive root"
                )
        elif any(path.name != "collector.lock" for path in args.ray_root.iterdir()):
            raise ValueError(
                "Refusing to reuse a nonempty Ray root without collector ownership"
            )
        else:
            write_json(owner, {"run_dir": str(args.run_dir)})
        plan = collection_plan(args)
        plan_path = args.run_dir / "plan.json"
        if plan_path.exists():
            if not args.resume or json.loads(plan_path.read_text()) != plan:
                raise ValueError(
                    "Existing run requires --resume and the same collection plan"
                )
        elif args.resume:
            raise ValueError("--resume requires an existing plan.json")
        for model in (args.teacher, args.student):
            check_assets(model)
        # Do not reserve a busy device merely because its utilization is zero.
        for _ in range(3):
            devices = {item.index: item for item in query_gpus()}
            missing = sorted(set(args.gpus) - devices.keys())
            if missing:
                raise ValueError(f"Physical GPU IDs not found: {missing}")
            busy = [devices[gpu] for gpu in args.gpus if not devices[gpu].idle]
            if busy:
                raise RuntimeError(
                    f"Expected allocated idle GPUs, found occupied devices: {busy}"
                )
            time.sleep(1)
        check_ports(args.port_base, len(args.gpus))
        if not plan_path.exists():
            write_json(plan_path, plan)
        for index in range(len(args.gpus)):
            directory = args.run_dir / "workers" / f"worker-{index}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "ray-ready.json").unlink(missing_ok=True)
        processes = []
        try:
            for index in range(len(args.gpus)):
                log = files.enter_context(
                    (
                        args.run_dir / "workers" / f"worker-{index}" / "supervisor.log"
                    ).open("a")
                )
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--worker-index",
                    str(index),
                    "--node-ip",
                    args.node_ip,
                    "--port-base",
                    str(args.port_base),
                ]
                processes.append(
                    subprocess.Popen(
                        command,
                        cwd=ROOT,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                )
            while True:
                progress = snapshot(args.run_dir)
                progress.update(
                    phase="native_collection",
                    pid=os.getpid(),
                    updated_at=datetime.now(timezone.utc).isoformat(),
                )
                write_json(args.run_dir / "status.json", progress)
                failed = [
                    (i, p.returncode)
                    for i, p in enumerate(processes)
                    if p.poll() not in (None, 0)
                ]
                if failed:
                    raise RuntimeError(
                        f"Collectors failed: {failed}; inspect workers/*/supervisor.log and teacher.log"
                    )
                if all(p.poll() == 0 for p in processes):
                    break
                logger.info(
                    "Accepted %s/%s; attempts %s; per-task %s",
                    progress["accepted"],
                    10 * args.successes_per_task,
                    progress["attempts"],
                    progress["accepted_per_task"],
                )
                time.sleep(15)
            progress = snapshot(args.run_dir)
            if any(
                value != args.successes_per_task
                for value in progress["accepted_per_task"].values()
            ):
                raise RuntimeError(
                    f"Collectors exited without meeting all quotas: {progress}"
                )
            command = [
                sys.executable,
                str(ROOT / "toolkits/pear_distill/prepare_dataset.py"),
                "--episodes",
                str(args.run_dir / "workers"),
                "--output",
                str(args.run_dir / "dataset"),
                "--accepted-only",
                "--validation-fraction",
                "0.1",
                "--seed",
                "42",
            ]
            if run_process(
                command, os.environ.copy(), args.run_dir / "prepare.log", 600
            ):
                raise RuntimeError("Dataset preparation failed; inspect prepare.log")
            progress.update(
                phase="complete",
                pid=os.getpid(),
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
            write_json(args.run_dir / "status.json", progress)
            logger.info(
                "Collection complete: %s accepted episodes", progress["accepted"]
            )
        except BaseException as exc:
            progress = snapshot(args.run_dir)
            progress.update(
                phase="interrupted"
                if isinstance(exc, (SystemExit, KeyboardInterrupt))
                else "failed",
                error=str(exc),
                pid=os.getpid(),
                updated_at=datetime.now(timezone.utc).isoformat(),
            )
            write_json(args.run_dir / "status.json", progress)
            raise
        finally:
            stop_workers(processes, args.ray_root)


def main() -> int:
    """Print a plan/status or start collectors only on explicitly assigned GPUs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--node-ip", help="Local Ray address; detected automatically")
    parser.add_argument("--ray-root", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--successes-per-task", type=int, default=50)
    parser.add_argument("--max-attempts-per-task", type=int, default=200)
    parser.add_argument("--student-max-length", type=int, default=32768)
    parser.add_argument(
        "--port-base", type=int, help="Ray port block; selected automatically"
    )
    parser.add_argument("--timeout-hours", type=int, default=168)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.status:
        result = snapshot(args.run_dir)
        status = args.run_dir / "status.json"
        if status.exists():
            result["supervisor"] = json.loads(status.read_text())
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        return 0
    for name in ("gpus", "ray_root", "teacher", "student"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    if len(args.gpus) != 4 or len(set(args.gpus)) != 4 or min(args.gpus) < 0:
        parser.error("Expected four distinct nonnegative physical GPU IDs")
    args.ray_root = args.ray_root.resolve()
    if len(str(args.ray_root / "w0")) > 40:
        parser.error("Expected a Ray temp path of at most 40 characters per worker")
    if (
        args.successes_per_task < 1
        or args.max_attempts_per_task < args.successes_per_task
        or args.student_max_length < 1
    ):
        parser.error("Expected positive quotas and lengths, with attempts >= successes")
    if (
        args.port_base is not None
        and (args.port_base < 1024 or args.port_base + 6399 > 65535)
    ) or args.timeout_hours < 1:
        parser.error(
            "Expected unprivileged port ranges below 65536 and positive timeouts"
        )
    if args.worker_index is not None and not 0 <= args.worker_index < len(args.gpus):
        parser.error("Invalid worker index")
    if args.port_base is None:
        args.port_base = select_port_base(len(args.gpus))
    if args.dry_run:
        result = collection_plan(args)
        result["node_ip"] = args.node_ip or "auto"
        result["port_base"] = args.port_base
        result["commands"] = [
            collection_command(args, i) for i in range(len(args.gpus))
        ]
        result["ports"] = [ray_ports(args.port_base, i) for i in range(len(args.gpus))]
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        return 0
    if args.node_ip is None:
        from ray.util import get_node_ip_address

        args.node_ip = get_node_ip_address()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.worker_index is None:
        run_parent(args)
    else:
        run_worker(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
