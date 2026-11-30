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

"""Evaluate fixed PEAR checkpoints with concurrent native LIBERO episodes."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import signal
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from toolkits.pear_distill.collect_parallel import (  # noqa: E402
    check_assets,
    ray_ports,
    select_port_base,
)
from toolkits.pear_distill.small_pilot import (  # noqa: E402
    query_gpus,
    run_process,
    stop_private_ray,
    write_json,
)


def evaluation_command(args: argparse.Namespace, port_base: int) -> list[str]:
    """Build a fixed-attempt evaluation on independent TP1 inference engines."""
    placement = f"{args.gpus[0]}-{args.gpus[-1]}"
    overrides = {
        "cluster.component_placement.actor": placement,
        "cluster.component_placement.rollout": placement,
        "cluster.component_placement.reward": placement,
        "distill.gpu_id": args.gpus[0] if len(args.gpus) == 1 else "null",
        "distill.output_dir": args.run_dir / "episodes",
        "distill.num_episodes": args.episodes,
        "distill.max_concurrent_episodes": len(args.gpus) * args.envs_per_gpu,
        "distill.successes_per_task": "null",
        "rollout.model.model_path": args.model,
        "actor.model.model_path": args.model,
        "actor.tokenizer.tokenizer_model": args.model,
        "rollout.model.model_revision": "null",
        "actor.model.model_revision": "null",
        "data.task_suite_name": "libero_object",
        "data.rollout_batch_size": len(args.gpus),
        "data.task_id_filter": json.dumps(args.task_ids, separators=(",", ":")),
        "data.specific_reset_id": args.reset_id
        if args.reset_id is not None
        else "null",
        "data.shuffle": "false",
        "agentloop.max_turns": args.max_turns,
        "agentloop.action_token_reserve": args.action_token_reserve,
        "tools.embodied_env.num_workers": len(args.gpus),
        "tools.embodied_env.max_concurrent_envs": args.envs_per_gpu,
        "runner.seq_length": args.max_length,
        "actor.model.encoder_seq_length": args.max_length,
        "rollout.sglang.response_budget": args.max_length,
        "rollout.sglang.reasoning_effort": "xhigh",
        "rollout.model.reasoning_effort": "xhigh",
        "actor.model.reasoning_effort": "xhigh",
        "algorithm.sampling_params.max_new_tokens": args.max_length,
        "rollout.model.max_new_tokens": args.max_length,
        "algorithm.sampling_params.top_p": 0.95,
        "algorithm.sampling_params.top_k": 20,
        "algorithm.sampling_params.presence_penalty": args.presence_penalty,
        "rollout.tensor_parallel_size": 1,
        "rollout.enforce_eager": str(not args.cuda_graph).lower(),
        "rollout.max_running_requests": args.envs_per_gpu,
        "rollout.cuda_graph_max_bs": args.envs_per_gpu,
        "rollout.sglang.max_mamba_cache_size": max(8, args.envs_per_gpu * 8),
        "rollout.gpu_memory_utilization": args.memory_fraction,
        "distill.episode_timeout_s": args.episode_timeout_s,
        "session_server.generate_timeout_s": args.generate_timeout_s,
        "rollout.router.request_timeout_secs": args.generate_timeout_s,
        "+session_server.port": port_base + 20,
        "runner.logger.log_path": args.run_dir / "logs",
        "runner.experiment_name": "pear_sft4b_eval",
        "hydra.run.dir": args.run_dir / "hydra",
    }
    if args.max_thinking_tokens is not None:
        overrides.update(
            {
                "agentloop.max_thinking_tokens": args.max_thinking_tokens,
                "rollout.sglang.enable_strict_thinking": "true",
                "rollout.sglang.reasoning_parser": "qwen3",
                "rollout.sglang.grammar_backend": "xgrammar",
            }
        )
    return [
        sys.executable,
        "-u",
        str(ROOT / "examples/embodiment/train_vlm_agent.py"),
        "--config-path",
        str(ROOT / "examples/embodiment/config"),
        "--config-name",
        "libero_pear_distill_collect",
        *[f"{key}={value}" for key, value in overrides.items()],
    ]


def evaluation_report(directory: Path) -> dict:
    """Count every attempted reset, including failures and discarded groups."""
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else {}
    path = directory / "episodes/manifest.jsonl"
    records = (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )
    training = set(plan.get("training_reset_keys", []))

    def metrics(rows: list[dict]) -> dict:
        successes = sum(row.get("reward") == 1 for row in rows)
        return {
            "episodes": len(rows),
            "successes": successes,
            "success_rate": successes / len(rows) if rows else None,
            "discarded": sum("discard_reason" in row for row in rows),
            "parse_errors": sum(row.get("parse_errors", 0) for row in rows),
            "truncated_episodes": sum(bool(row.get("truncated")) for row in rows),
        }

    report = metrics(records)
    summary = directory / "episodes/summary.json"
    report["complete"] = (
        summary.exists() and json.loads(summary.read_text())["complete"]
    )
    report["target_episodes"] = plan.get("episodes")
    report["per_task"] = {
        str(task): metrics([row for row in records if row["spec"]["task_id"] == task])
        for task in plan.get("task_ids", [])
    }
    if "training_reset_keys" in plan:
        from rlinf.data.embodied_distillation import reset_key

        for label, seen in (("training_resets", True), ("unseen_resets", False)):
            report[label] = metrics(
                [row for row in records if (reset_key(row["spec"]) in training) == seen]
            )
    return report


def run_evaluation(args: argparse.Namespace) -> None:
    """Own one foreground driver and its private local Ray cluster."""
    from ray.util import get_node_ip_address

    from rlinf.agents.embodied.task_dataset import build_libero_task_specs
    from rlinf.data.embodied_distillation import reset_key
    from rlinf.utils.logging import get_logger

    logger = get_logger()
    check_assets(args.model)
    specs = build_libero_task_specs(
        "libero_object", task_id_filter=args.task_ids, specific_reset_id=args.reset_id
    )
    devices = {gpu.index: gpu for gpu in query_gpus()}
    for gpu in args.gpus:
        if gpu not in devices or not devices[gpu].idle:
            raise RuntimeError(
                f"Expected allocated idle GPU {gpu}, found {devices.get(gpu)}"
            )
    training_keys = None
    if args.train_data is not None:
        rows = [json.loads(line) for line in args.train_data.read_text().splitlines()]
        training_keys = sorted({reset_key(row["metadata"]["spec"]) for row in rows})
    args.run_dir.mkdir(parents=True, exist_ok=False)
    plan = {
        "model": str(args.model),
        "episodes": args.episodes,
        "gpus": args.gpus,
        "task_ids": args.task_ids,
        "concurrent_episodes": len(args.gpus) * args.envs_per_gpu,
        "unique_available_resets": len(specs),
        "sequence_length": args.max_length,
        "max_turns": args.max_turns,
        "max_thinking_tokens": args.max_thinking_tokens,
        "action_token_reserve": args.action_token_reserve,
        "presence_penalty": args.presence_penalty,
        "cuda_graph": args.cuda_graph,
        "reasoning_effort": "xhigh",
        "memory_fraction": args.memory_fraction,
    }
    if training_keys is not None:
        plan["training_reset_keys"] = training_keys
    write_json(args.run_dir / "plan.json", plan)
    port_base = select_port_base(1)
    node_ip = get_node_ip_address()
    with tempfile.TemporaryDirectory(prefix="pev.", dir="/tmp") as temporary:
        ray_root = Path(temporary)
        (ray_root / "tmp").mkdir()
        token = ray_root / "ray-token"
        token.touch(mode=0o600)
        token.write_text(secrets.token_hex(32))
        env = os.environ.copy()
        for key in tuple(env):
            if key.startswith(("RAY_", "RLINF_", "CLUSTER_")) or key in (
                "MASTER_ADDR",
                "MASTER_PORT",
                "RANK",
                "LOCAL_RANK",
                "WORLD_SIZE",
            ):
                env.pop(key)
        env.update(
            CUDA_VISIBLE_DEVICES=",".join(map(str, args.gpus)),
            RAY_ADDRESS=f"{node_ip}:{port_base}",
            RAY_TMPDIR=temporary,
            TMPDIR=str(ray_root / "tmp"),
            RLINF_NODE_RANK="0",
            RLINF_SGLANG_CACHE_ROOT=str(ray_root / "kernel-cache"),
            RAY_AUTH_MODE="token",
            RAY_AUTH_TOKEN_PATH=str(token),
            RAY_USAGE_STATS_ENABLED="0",
            RAY_local_fs_capacity_threshold="0.9999",
            PYTHONPATH=str(ROOT),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        for variable, name in (
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
            ("TORCH_EXTENSIONS_DIR", "torch"),
            ("CUDA_CACHE_PATH", "cuda"),
            ("SGLANG_CACHE_DIR", "sglang"),
            ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
            ("NUMBA_CACHE_DIR", "numba"),
        ):
            env[variable] = str(ray_root / "kernel-cache" / "driver" / name)
        command = evaluation_command(args, port_base)
        write_json(
            args.run_dir / "launch.json",
            {
                "command": command,
                "node_ip": node_ip,
                "ray_root": temporary,
                "gpu_uuids": [devices[gpu].uuid for gpu in args.gpus],
            },
        )
        ray_command = [
            str(Path(sys.executable).parent / "ray"),
            "start",
            "--head",
            f"--node-ip-address={node_ip}",
            f"--num-gpus={len(args.gpus)}",
            f"--num-cpus={min(len(os.sched_getaffinity(0)), max(8, len(args.gpus) * (args.envs_per_gpu + 2)))}",
            "--object-store-memory=2147483648",
            f"--temp-dir={temporary}",
            "--disable-usage-stats",
            "--include-dashboard=false",
            *[f"--{key}={value}" for key, value in ray_ports(port_base, 0).items()],
        ]
        try:
            if run_process(ray_command, env, args.run_dir / "ray.log", 180):
                raise RuntimeError(
                    f"Private Ray startup failed: {args.run_dir / 'ray.log'}"
                )
            logger.info(
                "Evaluating %s episodes, %s GPUs, %s concurrent environments; log: %s",
                args.episodes,
                len(args.gpus),
                plan["concurrent_episodes"],
                args.run_dir / "eval.log",
            )
            result = run_process(
                command, env, args.run_dir / "eval.log", args.timeout_hours * 3600
            )
            if result:
                raise RuntimeError(
                    f"Native evaluation exited {result}: {args.run_dir / 'eval.log'}"
                )
        finally:
            stop_private_ray(ray_root)
            report = evaluation_report(args.run_dir)
            write_json(args.run_dir / "result.json", report)
            logger.info("Evaluation result: %s", json.dumps(report))


def main() -> int:
    """Print a validated launch plan/status, or evaluate explicitly allocated GPUs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument(
        "--max-length",
        type=int,
        default=32768,
        help="Shared episode token budget, including subsequent observations",
    )
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument(
        "--max-thinking-tokens",
        type=int,
        help="Per-turn thinking limit; close thinking and continue the same action (0: no thinking)",
    )
    parser.add_argument(
        "--action-token-reserve",
        type=int,
        default=1024,
        help="Tokens reserved after the thinking limit within each capped turn",
    )
    parser.add_argument(
        "--presence-penalty", type=float, default=0.0, help="SGLang penalty in [-2, 2]"
    )

    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Enable SGLang CUDA graph capture instead of eager execution",
    )
    parser.add_argument("--envs-per-gpu", type=int, default=4)
    parser.add_argument("--task-ids", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--reset-id", type=int)
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--memory-fraction", type=float, default=0.55)
    parser.add_argument("--generate-timeout-s", type=int, default=1800)
    parser.add_argument("--episode-timeout-s", type=int, default=7200)
    parser.add_argument("--timeout-hours", type=int, default=72)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    args.run_dir = args.run_dir.resolve()
    if args.status:
        sys.stdout.write(json.dumps(evaluation_report(args.run_dir), indent=2) + "\n")
        return 0
    if args.model is None or not args.gpus:
        parser.error("--model and --gpus are required")
    args.model = args.model.resolve()
    if args.gpus != list(range(args.gpus[0], args.gpus[-1] + 1)) or min(args.gpus) < 0:
        parser.error(
            "Native model placement requires ascending consecutive physical GPU IDs"
        )
    if (
        args.episodes < 1
        or args.max_length < 1
        or args.max_turns < 1
        or args.envs_per_gpu < 1
        or args.timeout_hours < 1
        or not 0 < args.memory_fraction < 1
        or not 0 < args.generate_timeout_s < args.episode_timeout_s
    ):
        parser.error(
            "Expected positive episode counts/timeouts and memory fraction in (0, 1)"
        )
    if (
        args.action_token_reserve < 1
        or not -2 <= args.presence_penalty <= 2
        or (args.max_thinking_tokens is not None and args.max_thinking_tokens < 0)
    ):
        parser.error(
            "Expected max-thinking-tokens >= 0, action-token-reserve > 0 "
            "and presence-penalty in [-2, 2]"
        )
    if (
        not args.task_ids
        or len(set(args.task_ids)) != len(args.task_ids)
        or any(task not in range(10) for task in args.task_ids)
    ):
        parser.error("Expected distinct LIBERO Object task IDs in [0, 9]")
    if args.dry_run:
        sys.stdout.write(
            json.dumps({"command": evaluation_command(args, 10000)}, indent=2) + "\n"
        )
        return 0
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda number, _: sys.exit(128 + number))
    run_evaluation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
