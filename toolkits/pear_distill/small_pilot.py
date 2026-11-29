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

"""Coordinate one bounded native PEAR distillation pilot across shared hosts."""

import argparse
import csv
import fcntl
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LIMITS = {"teacher_episodes": 2, "sft_steps": 3, "student_eval_episodes": 2}


def write_json(path: Path, value: dict) -> None:
    """Publish a complete status record on the shared filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(value, file, indent=2)
        file.write("\n")
    os.replace(file.name, path)


@dataclass(frozen=True)
class GPU:
    """One physical GPU as reported by NVML through nvidia-smi."""

    index: int
    uuid: str
    memory_mib: int
    utilization: int

    @property
    def idle(self) -> bool:
        """Accept an unused card, allowing a small persistent driver context."""
        return self.memory_mib <= 1000 and self.utilization == 0


def query_gpus() -> list[GPU]:
    """Read physical devices without creating a CUDA context."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return [
        GPU(int(index), uuid.strip(), int(memory), int(utilization))
        for index, uuid, memory, utilization in csv.reader(result.stdout.splitlines())
    ]


def claim_run(directory: Path, owner: dict) -> bool:
    """Assign this experiment once using atomic mkdir, including after failure."""
    try:
        (directory / "winner").mkdir()
    except FileExistsError:
        return False
    write_json(directory / "winner/owner.json", owner)
    return True


def native_command(stage: str, gpu: int) -> list[str]:
    """Bind the native model and service workers to one physical device."""
    if stage not in ("collect", "eval") or gpu < 0:
        raise ValueError(
            f"Expected collect/eval and a nonnegative GPU, got {stage}, {gpu}"
        )
    return [
        "bash",
        str(ROOT / "toolkits/pear_distill/run.sh"),
        stage,
        f"cluster.component_placement.actor={gpu}",
        f"cluster.component_placement.rollout={gpu}",
        f"cluster.component_placement.reward={gpu}",
        f"distill.gpu_id={gpu}",
        "data.task_suite_name=libero_object",
        "data.task_id_filter=[0]",
        "agentloop.max_turns=32",
    ]


def run_process(command: list[str], env: dict, log: Path, timeout: int) -> int:
    """Own a subprocess group and terminate it on timeout or interruption."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        with subprocess.Popen(
            command,
            env=env,
            cwd=ROOT,
            stdout=stream,
            stderr=stream,
            start_new_session=True,
        ) as process:
            try:
                return process.wait(timeout=timeout)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()


def stop_private_ray(directory: Path) -> None:
    """Stop this UID's Ray components and descendants under a private temp root."""
    import psutil

    prefix = str(directory.resolve()) + "/"
    owned = {}
    for process in psutil.process_iter(["pid", "uids", "cmdline", "name"]):
        try:
            if process.info["uids"].real != os.getuid():
                continue
            command = process.info["cmdline"] or []
            is_ray = process.info["name"] in ("gcs_server", "raylet") or any(
                "/ray/" in arg for arg in command
            )
            if not is_ray or not any(prefix in arg for arg in command):
                continue
            owned[process.pid] = process
            for child in process.children(recursive=True):
                if child.uids().real == os.getuid():
                    owned[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    for process in owned.values():
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(owned.values()), timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)


class Pilot:
    """Own the selected host, stage subprocesses, and private Ray lifecycle."""

    def __init__(self, args: argparse.Namespace) -> None:
        from rlinf.utils.logging import get_logger

        self.args = args
        self.directory = args.run_dir.resolve()
        self.host_dir = self.directory / "hosts" / args.host
        self.host_dir.mkdir(parents=True, exist_ok=True)
        self.env = os.environ.copy()
        self.env.update(
            RAY_ADDRESS=f"{args.node_ip}:28683",
            RAY_TMPDIR=str(args.ray_tmp.resolve()),
            RAY_AUTH_MODE="token",
            RAY_AUTH_TOKEN_PATH=str(self.host_dir / "ray-token"),
            TMPDIR=str(args.ray_tmp.resolve() / "tmp"),
        )
        self.env.pop("RAY_AUTH_TOKEN", None)
        Path(self.env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        token = Path(self.env["RAY_AUTH_TOKEN_PATH"])
        with token.open("x") as file:
            os.chmod(token, 0o600)
            file.write(secrets.token_hex(32))
        self.logger = get_logger()
        self.ray_started = False
        self.claimed = False
        self.gpu = None
        self.last_gpus = []
        self.stage = "preflight"
        self.deadline = time.monotonic() + args.wait_seconds

    def status(self, stage: str, **extra) -> None:
        """Refresh both phase and heartbeat; only the owner writes global status."""
        self.stage = stage
        status = {
            "host": self.args.host,
            "pid": os.getpid(),
            "stage": stage,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "gpu": asdict(self.gpu) if self.gpu else None,
            "gpus": [asdict(gpu) for gpu in self.last_gpus],
            "limits": LIMITS,
            **extra,
        }
        write_json(self.host_dir / "status.json", status)
        if self.claimed:
            write_json(self.directory / "status.json", status)

    def preflight(self) -> None:
        """Check local assets and native Hydra composition before waiting for a card."""
        self.status("preflight")
        for model in (self.args.teacher, self.args.student):
            for name in ("config.json", "tokenizer_config.json", "chat_template.jinja"):
                if not (model / name).is_file():
                    raise FileNotFoundError(
                        f"Expected local model asset: {model / name}"
                    )
            index = model / "model.safetensors.index.json"
            shards = set(json.loads(index.read_text())["weight_map"].values())
            for shard in shards:
                if not (model / shard).is_file() or not (model / shard).stat().st_size:
                    raise FileNotFoundError(
                        f"Expected complete weight shard: {model / shard}"
                    )
        # compose() is CPU-only; validate_cfg() creates Cluster and must follow Ray startup.
        code = """
from hydra import compose, initialize_config_dir
from transformers import AutoProcessor
import libero.libero
from rlinf.scheduler.cluster import ClusterConfig
with initialize_config_dir(version_base='1.1', config_dir=__import__('sys').argv[1]):
    cfg = compose(config_name='libero_pear_distill_collect', overrides=[
        'cluster.component_placement.actor=5', 'cluster.component_placement.rollout=5',
        'cluster.component_placement.reward=5', 'distill.gpu_id=5'])
    ClusterConfig.from_dict_cfg(cfg.cluster)
for model in __import__('sys').argv[2:]:
    AutoProcessor.from_pretrained(model, local_files_only=True)
"""
        self.command(
            [
                sys.executable,
                "-c",
                code,
                str(ROOT / "examples/embodiment/config"),
                str(self.args.teacher),
                str(self.args.student),
            ],
            "preflight",
            180,
            {"CUDA_VISIBLE_DEVICES": ""},
        )

    def command(
        self,
        command: list[str],
        name: str,
        timeout: int,
        env: dict | None = None,
        allow_failure: bool = False,
    ) -> int:
        """Run a bounded stage and retain its exit code even when it fails."""
        self.status(name)
        stage_directory = self.directory if self.claimed else self.host_dir
        code = run_process(
            command,
            {**self.env, **(env or {})},
            stage_directory / "logs" / f"{name}.log",
            timeout,
        )
        write_json(stage_directory / "stages" / f"{name}.json", {"exit_code": code})
        if code and not allow_failure:
            raise RuntimeError(f"Stage {name} exited {code}; see logs/{name}.log")
        return code

    def wait_for_gpu(self, stage: str) -> bool:
        """Require three idle snapshots, then claim the shared experiment once."""
        self.gpu = None
        while True:
            if not self.claimed and (self.directory / "winner").exists():
                self.status("claimed_by_other_host")
                return False
            self.last_gpus = query_gpus()
            self.status(f"waiting_gpu:{stage}")
            for gpu in self.last_gpus:
                if not gpu.idle:
                    continue
                for _ in range(2):
                    time.sleep(2)
                    current = next(g for g in query_gpus() if g.index == gpu.index)
                    if not current.idle:
                        break
                else:
                    self.gpu = gpu
                    self.env["CUDA_VISIBLE_DEVICES"] = str(gpu.index)
                    if not self.claimed:
                        self.claimed = claim_run(
                            self.directory,
                            {
                                "host": self.args.host,
                                "gpu": asdict(gpu),
                                "claimed_at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        if not self.claimed:
                            self.status("claimed_by_other_host")
                            return False
                    self.status(f"gpu_selected:{stage}")
                    return True
            if time.monotonic() >= self.deadline:
                raise TimeoutError(
                    f"No idle GPU within {self.args.wait_seconds} seconds"
                )
            time.sleep(self.args.poll_seconds)

    def start_ray(self) -> None:
        """Start a private head only after a real kernel confirms the selected GPU."""
        code = """
import sys, torch
assert torch.cuda.device_count() == 1
actual = str(torch.cuda.get_device_properties(0).uuid)
assert actual.lower().removeprefix("gpu-") == sys.argv[1].lower().removeprefix("gpu-"), (actual, sys.argv[1])
x = torch.ones(1, device='cuda'); x.add_(1); torch.cuda.synchronize()
assert x.item() == 2
"""
        self.command([sys.executable, "-c", code, self.gpu.uuid], "cuda_preflight", 90)
        # NVML utilization still includes the preflight kernel for one sample window.
        time.sleep(2)
        current = next(g for g in query_gpus() if g.index == self.gpu.index)
        if not current.idle:
            raise RuntimeError(
                f"Selected GPU became occupied before Ray startup: {current}"
            )
        with socket.socket() as connection:
            connection.settimeout(2)
            if connection.connect_ex((self.args.node_ip, 28683)) == 0:
                raise RuntimeError(
                    "Private Ray port 28683 is occupied; leaving it untouched"
                )
        self.ray_started = True
        self.command(
            [
                "ray",
                "start",
                "--head",
                "--port=28683",
                "--dashboard-port=29683",
                "--ray-client-server-port=30683",
                "--dashboard-agent-listen-port=31683",
                "--min-worker-port=34600",
                "--max-worker-port=34699",
                f"--node-ip-address={self.args.node_ip}",
                "--num-cpus=16",
                "--num-gpus=1",
                "--object-store-memory=2147483648",
                f"--temp-dir={self.args.ray_tmp}",
                "--disable-usage-stats",
            ],
            "ray_start",
            90,
        )

    def stop_ray(self) -> None:
        """Release this stage's Ray tree without touching any other cluster."""
        if self.ray_started:
            stop_private_ray(self.args.ray_tmp)
            self.ray_started = False
            time.sleep(3)

    def evaluate(
        self, model: Path, name: str, reset: int, allow_failure: bool = False
    ) -> None:
        """Evaluate one reset; parser failures remain results and do not cancel SFT."""
        self.wait_for_gpu(name)
        self.start_ray()
        try:
            self.command(
                native_command("eval", self.gpu.index)
                + [f"data.specific_reset_id={reset}", "+session_server.port=28841"],
                name,
                900,
                {
                    "MODEL": str(model),
                    "OUTPUT": str(self.directory / "runs" / name),
                    "NUM_EPISODES": "1",
                },
                allow_failure=allow_failure,
            )
        finally:
            self.stop_ray()

    def run(self) -> None:
        """Collect at most two episodes, train three steps, and evaluate twice."""
        self.preflight()
        if not self.wait_for_gpu("teacher"):
            return
        self.start_ray()
        teacher = self.directory / "runs/teacher"
        try:
            marker = self.args.teacher / "DOWNLOAD_COMPLETE_REVISION"
            self.command(
                native_command("collect", self.gpu.index)
                + [
                    "+session_server.port=28840",
                    "runner.seq_length=65536",
                    "actor.model.encoder_seq_length=65536",
                    "rollout.sglang.response_budget=49152",
                    "rollout.sglang.reasoning_effort=xhigh",
                    "rollout.model.reasoning_effort=xhigh",
                    "actor.model.reasoning_effort=xhigh",
                    "algorithm.sampling_params.top_p=0.95",
                    "algorithm.sampling_params.top_k=20",
                ],
                "teacher",
                2700,
                {
                    "MODEL": str(self.args.teacher),
                    "OUTPUT": str(teacher),
                    "NUM_EPISODES": "2",
                    "MODEL_REVISION": marker.read_text().strip()
                    if marker.exists()
                    else "null",
                },
            )
        finally:
            self.stop_ray()
        dataset = self.directory / "dataset"
        self.command(
            [
                "bash",
                str(ROOT / "toolkits/pear_distill/run.sh"),
                "prepare",
                "--validation-fraction",
                "0",
            ],
            "prepare",
            120,
            {"EPISODES": str(teacher), "OUTPUT": str(dataset)},
        )
        self.command(
            [
                sys.executable,
                str(ROOT / "toolkits/pear_distill/validate_dataset.py"),
                "--model",
                str(self.args.student),
                "--dataset",
                str(dataset / "train.jsonl"),
                "--output",
                str(dataset / "encoding_audit.json"),
                "--max-length",
                "32768",
            ],
            "encoding_audit",
            180,
            {"CUDA_VISIBLE_DEVICES": ""},
        )
        sample = json.loads((dataset / "train.jsonl").read_text().splitlines()[0])
        reset = sample["metadata"]["spec"]["reset_state_id"]
        self.evaluate(self.args.student, "base_4b", reset, allow_failure=True)
        self.wait_for_gpu("sft")
        checkpoint = self.directory / "runs/sft_4b"
        self.command(
            [
                "bash",
                str(ROOT / "toolkits/pear_distill/run.sh"),
                "sft",
            ],
            "sft",
            1200,
            {
                "MODEL": str(self.args.student),
                "DATASET": str(dataset / "train.jsonl"),
                "OUTPUT": str(checkpoint),
                "MAX_STEPS": "3",
                "SAVE_STEPS": "3",
                "MAX_LENGTH": "32768",
            },
        )
        self.evaluate(checkpoint / "checkpoint-3", "sft_4b_eval", reset)
        self.status(
            "complete",
            evaluation_scope="training-reset overfit test, not held-out generalization",
        )


def main() -> int:
    """Run from an activated native environment, or display shared status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--host")
    parser.add_argument("--node-ip")
    parser.add_argument("--ray-tmp", type=Path)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--wait-seconds", type=int, default=21600)
    args = parser.parse_args()
    if args.status:
        paths = sorted(args.run_dir.glob("hosts/*/status.json"))
        records = {
            str(p.relative_to(args.run_dir)): json.loads(p.read_text()) for p in paths
        }
        for path in sorted(args.run_dir.glob("runs/*/summary.json")):
            records[str(path.relative_to(args.run_dir))] = json.loads(path.read_text())
        winner = args.run_dir / "winner/owner.json"
        if winner.exists():
            records["winner"] = json.loads(winner.read_text())
        sys.stdout.write(json.dumps(records, indent=2) + "\n")
        return 0
    for name in ("host", "node_ip", "ray_tmp", "teacher", "student"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required without --status")
    if args.poll_seconds < 1 or args.wait_seconds < 1 or len(str(args.ray_tmp)) > 40:
        parser.error(
            "Expected positive poll/wait seconds and a Ray temp path of at most 40 characters"
        )
    host_dir = args.run_dir / "hosts" / args.host
    host_dir.mkdir(parents=True, exist_ok=True)
    with (host_dir / "watcher.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A watcher already owns host {args.host}")
        if (args.run_dir / "winner").exists():
            return 0
        pilot = Pilot(args)
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
            pilot.run()
            return 0
        except Exception as error:
            pilot.logger.exception("Small pilot failed")
            pilot.status("failed", failed_stage=pilot.stage, error=str(error))
            return 1
        finally:
            pilot.stop_ray()


if __name__ == "__main__":
    raise SystemExit(main())
