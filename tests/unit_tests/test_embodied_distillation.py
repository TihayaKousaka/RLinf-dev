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

"""Native payload export, target preservation, filtering, and reset splits."""

import asyncio
import base64
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import pytest

from rlinf.data.embodied_distillation import (
    episode_to_sample,
    save_episode,
    summarize_episode,
    validation_reset,
)
from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart

ACTION = '```json\n{"arm":{"x":0,"y":0,"z":0,"roll":0,"pitch":0,"yaw":0},"gripper":{"width":0}}\n```'
IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
SPEC = {
    "task_suite_name": "libero_spatial",
    "task_id": 0,
    "trial_id": 4,
    "instruction": "task",
}


def make_payload(reward=1, finish="stop"):
    parts = []
    for index in range(2):
        prompt = "<|im_start|>system\nrobot task<|im_end|>\n" if index == 0 else "\n"
        prompt += f"<|im_start|>user\nstate {index}[agentview]{IMAGE}[wrist]{IMAGE}<|im_end|>\n<|im_start|>assistant\n<think>\n"
        parts.append(
            PayloadPart(
                group_id=0,
                traj_index=0,
                turn_index=index,
                input_ids=[1],
                output_ids=[2, 3],
                logprobs=None,
                version_start=0,
                weight_version="0",
                finish_reason={"type": finish},
                delta_text=prompt,
                image_data=[base64.b64encode(b"png-bytes").decode()] * 2,
                output_text=f"reasoning {index}\n</think>\n\n{ACTION}",
            )
        )
    parts.append(
        PayloadPart(
            group_id=0,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=0,
            weight_version="0",
            finish_reason={},
            last=True,
            rewards=[reward],
            verdicts={0: {"is_end": {0: False, 1: True}}},
        )
    )
    return GroupPayload(group_id=0, parts=parts)


def test_export_preserves_native_images_and_all_assistant_targets(tmp_path):
    path = save_episode(tmp_path, make_payload(), SPEC, {"model_revision": "test"})
    sample = episode_to_sample(path)
    assert len(sample["messages"]) == 5
    from rlinf.models.embodiment.qwen_vlm.protocol import LIBERO_SCHEMA, system_prompt

    assert sample["messages"][0]["content"] == system_prompt("task", LIBERO_SCHEMA)
    answers = [m["content"] for m in sample["messages"] if m["role"] == "assistant"]
    assert len(answers) == 2
    assert answers[0] == "<think>\nreasoning 0\n</think>\n\n" + ACTION
    assert answers[1].count("<think>") == 1
    assert len(sample["images"]) == 4
    assert (path.parent / "turn-000-camera-0.png").read_bytes() == b"png-bytes"
    assert sample["messages"][1]["content"].count("<image>") == 2
    assert json.loads(path.read_text())["turns"][0]["output_ids"] == [2, 3]
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("reward,finish", [(0, "stop"), (1, "length")])
def test_rejects_unsuccessful_or_truncated_episodes(tmp_path, reward, finish):
    path = save_episode(tmp_path, make_payload(reward, finish), SPEC, {})
    with pytest.raises(ValueError):
        episode_to_sample(path)
    assert path.exists()


def test_rejects_bad_actions_and_misaligned_images(tmp_path):
    payload = make_payload()
    payload.parts[0].output_text = "</think> no action"
    path = save_episode(tmp_path / "bad-action", payload, SPEC, {})
    with pytest.raises(ValueError, match="fenced json"):
        episode_to_sample(path)
    payload = make_payload()
    payload.parts[0].image_data.pop()
    path = save_episode(tmp_path / "bad-image", payload, SPEC, {})
    with pytest.raises(ValueError, match="placeholders"):
        episode_to_sample(path)


def test_reset_split_keeps_repeated_trajectories_together():
    original = validation_reset(SPEC, 0.2, 42)
    for seed in range(20):
        assert validation_reset({**SPEC, "seed": seed}, 0.2, 42) == original
    assert validation_reset(SPEC, 0, 42) is False
    assert {
        validation_reset({**SPEC, "trial_id": trial}, 0.5, 42) for trial in range(100)
    } == {True, False}


def test_export_does_not_overwrite_an_existing_episode(tmp_path):
    save_episode(tmp_path, make_payload(), SPEC, {})
    with pytest.raises(FileExistsError):
        save_episode(tmp_path, make_payload(), SPEC, {})


def test_fixed_checkpoint_validation_does_not_require_a_training_actor():
    from omegaconf import OmegaConf

    from rlinf.config import validate_searchr1_cfg

    cfg = OmegaConf.create(
        {
            "runner": {"only_eval": True},
            "reward": {"reward_type": "embodied_vlm"},
            "agentloop": {"is_dynamic_rollout_batch": True},
            "algorithm": {"adv_type": "grpo_dynamic"},
        }
    )
    assert validate_searchr1_cfg(cfg) is cfg
    assert cfg.agentloop.truncate_response is True


@pytest.mark.parametrize("reward", [0, 1])
def test_prepare_cli_filters_and_reports_complete_sessions(tmp_path, reward):
    episodes = tmp_path / "episodes"
    raw = save_episode(episodes, make_payload(reward=reward), SPEC, {})
    output = tmp_path / "dataset"
    script = (
        Path(__file__).resolve().parents[2] / "toolkits/pear_distill/prepare_dataset.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--episodes",
            str(episodes),
            "--output",
            str(output),
            "--validation-fraction",
            "0",
        ],
        capture_output=True,
        text=True,
    )
    report = json.loads((output / "prepare_report.json").read_text())
    assert report["counts"]["raw"] == 1
    assert report["counts"].get("train", 0) == reward
    assert report["counts"].get("rejected", 0) == 1 - reward
    assert (output / "val.jsonl").read_text() == ""
    assert raw.exists()
    if reward:
        assert result.returncode == 0, result.stderr
        sample = json.loads((output / "train.jsonl").read_text())
        assert len(sample["messages"]) == 5
        assert sample["metadata"]["spec"] == SPEC
    else:
        assert result.returncode != 0
        assert "No successful training episodes" in result.stderr
        assert (output / "train.jsonl").read_text() == ""


def test_stop_tokens_do_not_hide_episode_budget_cutoffs(tmp_path):
    payload = make_payload()
    payload.parts[-1].verdicts[0]["is_end"][1] = False
    path = save_episode(tmp_path, payload, SPEC, {})
    summary = summarize_episode(path)
    assert summary["terminated"] is False
    assert summary["truncated"] is True
    assert summary["parse_errors"] == 0
    assert summary["generated_tokens"] == 4
    with pytest.raises(ValueError, match="terminal verdict"):
        episode_to_sample(path)


def test_summary_distinguishes_terminal_episodes_from_bad_actions(tmp_path):
    path = save_episode(tmp_path / "success", make_payload(), SPEC, {})
    summary = summarize_episode(path)
    assert summary["terminated"] is True
    assert summary["truncated"] is False
    assert summary["reward"] == 1
    payload = make_payload(reward=0)
    payload.parts[1].output_text = "no action"
    path = save_episode(tmp_path / "bad-action", payload, SPEC, {})
    summary = summarize_episode(path)
    assert summary["parse_errors"] == 1
    assert summary["truncated"] is False


@pytest.mark.parametrize(
    "memory,utilization,expected",
    [
        (428, 0, True),
        (1000, 0, True),
        (1001, 0, False),
        (428, 1, False),
        (20000, 0, False),
    ],
)
def test_pilot_requires_an_idle_card_not_just_zero_utilization(
    memory, utilization, expected
):
    from toolkits.pear_distill.small_pilot import GPU

    assert GPU(5, "GPU-test", memory, utilization).idle is expected


@pytest.mark.parametrize("stage", ["collect", "eval"])
@pytest.mark.parametrize("gpu", [0, 5])
def test_pilot_native_command_binds_hydra_to_the_physical_card(stage, gpu):
    from hydra import compose, initialize_config_dir

    from toolkits.pear_distill.small_pilot import ROOT, native_command

    command = native_command(stage, gpu)
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name="libero_pear_distill_collect", overrides=command[3:])
    assert cfg.distill.gpu_id == gpu
    assert cfg.rollout.sglang.sampling_backend == "pytorch"
    assert all(
        cfg.cluster.component_placement[name] == gpu
        for name in ("actor", "rollout", "reward")
    )
    assert cfg.data.task_suite_name == "libero_object"


def test_shared_pilot_claim_is_permanent_even_after_the_owner_exits(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from toolkits.pear_distill.small_pilot import claim_run

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda host: claim_run(tmp_path, {"host": host}), range(8))
        )
    assert sum(results) == 1
    owner = json.loads((tmp_path / "winner/owner.json").read_text())
    assert results[owner["host"]]
    assert claim_run(tmp_path, {"host": "retry"}) is False
    assert json.loads((tmp_path / "winner/owner.json").read_text()) == owner


def test_pilot_queries_physical_gpu_ids_through_the_driver_cli(tmp_path, monkeypatch):
    import os

    from toolkits.pear_distill.small_pilot import query_gpus

    driver = tmp_path / "nvidia-smi"
    driver.write_text(
        "#!/bin/sh\nprintf '0, GPU-busy, 20000, 0\\n5, GPU-idle, 428, 0\\n'\n"
    )
    driver.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    devices = query_gpus()
    assert [device.index for device in devices] == [0, 5]
    assert [device.idle for device in devices] == [False, True]


def test_pilot_timeout_terminates_its_subprocess(tmp_path):
    import os

    from toolkits.pear_distill.small_pilot import run_process

    pid_path = tmp_path / "pid"
    code = f"import os,time; open({str(pid_path)!r},'w').write(str(os.getpid())); time.sleep(60)"
    with pytest.raises(subprocess.TimeoutExpired):
        run_process(
            [sys.executable, "-c", code], os.environ.copy(), tmp_path / "log", 1
        )
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_path.read_text()), 0)


def _single_gpu_placement(gpu):
    from rlinf.scheduler import AcceleratorType
    from rlinf.scheduler.placement.placement import Placement

    return Placement(
        rank=0,
        cluster_node_rank=0,
        placement_node_rank=0,
        local_accelerator_rank=gpu,
        accelerator_type=AcceleratorType.NV_GPU,
        local_rank=0,
        local_world_size=1,
        visible_accelerators=[str(gpu)],
        isolate_accelerator=True,
        local_hardware_ranks=[gpu],
        node_group_label="cluster",
    )


def test_collection_rejects_wrong_gpu_before_model_worker_creation():
    from rlinf.runners.embodied_vlm_rollout_runner import collection_service_placement

    with pytest.raises(ValueError, match="physical GPU 5"):
        collection_service_placement(5, [_single_gpu_placement(0)])
    for value in (-1, 5.5, True):
        with pytest.raises(ValueError, match="nonnegative physical GPU"):
            collection_service_placement(value, [_single_gpu_placement(5)])
    assert collection_service_placement(None, [_single_gpu_placement(0)]) is not None


def _cpu_eight_gpu_cluster():
    from rlinf.scheduler import Cluster
    from rlinf.scheduler.cluster.node import NodeGroupInfo, NodeInfo
    from rlinf.scheduler.hardware import Accelerator, HardwareInfo, HardwareResource

    node = NodeInfo(
        node_labels=["cluster"],
        node_rank=0,
        ray_id="cpu-fixture",
        node_ip="127.0.0.1",
        num_cpus=8,
        python_interpreter_path=sys.executable,
        default_env_vars={},
        env_vars={},
        hardware_resources=[
            HardwareResource(
                type=Accelerator.HW_TYPE,
                infos=[
                    HardwareInfo(type=Accelerator.HW_TYPE, model="NV_GPU:A800")
                    for _ in range(8)
                ],
            )
        ],
    )
    cluster = object.__new__(Cluster)
    cluster._num_nodes = 1
    cluster._nodes = [node]
    cluster._node_groups = [
        NodeGroupInfo(label="cluster", nodes=[node], hardware_type=Accelerator.HW_TYPE)
    ]
    return cluster


@pytest.mark.parametrize("gpus", [[5], [4, 5, 6, 7]])
def test_collection_pins_model_and_simulator_services_to_the_same_gpu(gpus):
    from rlinf.runners.embodied_vlm_rollout_runner import collection_service_placement

    cluster = _cpu_eight_gpu_cluster()
    strategy = collection_service_placement(
        gpus[0] if len(gpus) == 1 else None,
        [_single_gpu_placement(gpu) for gpu in gpus],
    )
    for _ in range(4):
        placements = strategy.get_placement(cluster)
        assert len(placements) == 1
        assert placements[0].visible_accelerators == list(map(str, gpus))
        assert placements[0].local_hardware_ranks == gpus


def test_pilot_status_is_available_without_starting_ray(tmp_path):
    from toolkits.pear_distill.small_pilot import ROOT, write_json

    write_json(
        tmp_path / "hosts/qh02/status.json",
        {"stage": "waiting_gpu:teacher", "pid": 123},
    )
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "toolkits/pear_distill/small_pilot.py"),
            "--run-dir",
            str(tmp_path),
            "--status",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert (
        json.loads(result.stdout)["hosts/qh02/status.json"]["stage"]
        == "waiting_gpu:teacher"
    )


def object_specs(tasks=range(10), resets=3):
    return [
        {
            "task_suite_name": "libero_object",
            "task_id": task,
            "trial_id": trial,
            "reset_state_id": task * 50 + trial,
            "instruction": "task",
        }
        for task in tasks
        for trial in range(resets)
    ]


def test_collection_schedule_balances_successes_and_visits_resets_before_retries():
    from rlinf.data.embodied_distillation import CollectionSchedule

    schedule = CollectionSchedule(object_specs(), 2, 10, [])
    records, visited = [], {}
    while (spec := schedule.next_spec()) is not None:
        task = spec["task_id"]
        visited.setdefault(task, []).append(spec["trial_id"])
        # Every task fails its first attempt. Failures must not consume the quota.
        row = {"spec": spec, "accepted": schedule.attempts[task] > 0}
        schedule.record(row)
        records.append(row)
    assert schedule.accepted == dict.fromkeys(range(10), 2)
    assert schedule.attempts == dict.fromkeys(range(10), 3)
    assert all(trials == [0, 1, 2] for trials in visited.values())
    assert len(records) == 30


def test_collection_schedule_resume_restores_next_reset_and_quota():
    from rlinf.data.embodied_distillation import CollectionSchedule

    specs = object_specs(tasks=[0, 4, 8])
    schedule = CollectionSchedule(specs + specs, 3, 12, [])
    rows = []
    for accepted in [False, True, False, True, True, True, True]:
        row = {"spec": schedule.next_spec(), "accepted": accepted}
        rows.append(row)
        schedule.record(row)
    resumed = CollectionSchedule(specs, 3, 12, rows)
    assert resumed.accepted == schedule.accepted
    assert resumed.attempts == schedule.attempts
    assert resumed.next_spec() == schedule.next_spec()
    assert all(len(values) == 3 for values in schedule.specs.values())


def test_collection_schedule_attempt_limit_reports_deficit():
    from rlinf.data.embodied_distillation import CollectionSchedule

    schedule = CollectionSchedule(object_specs(tasks=[2]), 2, 3, [])
    for accepted in [False, True, False]:
        schedule.record({"spec": schedule.next_spec(), "accepted": accepted})
    with pytest.raises(RuntimeError, match="missing successes:.*2: 1"):
        schedule.next_spec()
    with pytest.raises(ValueError, match="positive success"):
        CollectionSchedule(object_specs(), 3, 2, [])


def parallel_args(tmp_path):
    import argparse

    return argparse.Namespace(
        run_dir=tmp_path / "run",
        gpus=[1, 3, 5, 7],
        node_ip="127.0.0.1",
        ray_root=tmp_path / "ray",
        teacher=tmp_path / "teacher",
        student=tmp_path / "student",
        port_base=38000,
        task_ids=list(range(10)),
        successes_per_task=50,
        max_attempts_per_task=200,
        student_max_length=32768,
        generate_timeout_s=3600,
        episode_timeout_s=7200,
        resume=False,
    )


@pytest.mark.parametrize("index", range(4))
def test_parallel_collectors_compose_native_gpu_task_and_budget_config(tmp_path, index):
    from hydra import compose, initialize_config_dir

    from toolkits.pear_distill.collect_parallel import collection_command
    from toolkits.pear_distill.small_pilot import ROOT

    args = parallel_args(tmp_path)
    command = collection_command(args, index)
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name="libero_pear_distill_collect", overrides=command[3:])
    assert list(cfg.data.task_id_filter) == list(range(10))
    assert cfg.data.specific_reset_id is None
    assert cfg.distill.gpu_id == args.gpus[index]
    assert cfg.distill.successes_per_task == 50
    assert cfg.distill.max_attempts_per_task == 200
    assert cfg.distill.student_max_length == 32768
    assert cfg.distill.shared_schedule_dir == str(args.run_dir)
    assert cfg.distill.worker_index == index
    assert cfg.session_server.port == 38020 + index * 2000
    assert cfg.rollout.sglang.sampling_backend == "pytorch"
    assert cfg.rollout.sglang.reasoning_effort == "xhigh"
    assert cfg.rollout.sglang.response_budget == cfg.distill.student_max_length
    assert cfg.runner.seq_length == cfg.distill.student_max_length
    assert cfg.session_server.generate_timeout_s == args.generate_timeout_s
    assert cfg.rollout.router.request_timeout_secs == args.generate_timeout_s
    assert cfg.distill.episode_timeout_s == args.episode_timeout_s
    assert cfg.distill.resume is False


def test_parallel_resume_changes_timeouts_without_changing_collection_plan(tmp_path):
    from hydra import compose, initialize_config_dir

    from toolkits.pear_distill.collect_parallel import (
        collection_command,
        collection_plan,
    )
    from toolkits.pear_distill.small_pilot import ROOT

    args = parallel_args(tmp_path)
    plan = collection_plan(args)
    args.resume = True
    args.generate_timeout_s = 5400
    args.episode_timeout_s = 9000
    assert collection_plan(args) == plan
    command = collection_command(args, 2)
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name="libero_pear_distill_collect", overrides=command[3:])
    assert cfg.distill.resume is True
    assert cfg.session_server.generate_timeout_s == 5400
    assert cfg.rollout.router.request_timeout_secs == 5400
    assert cfg.distill.episode_timeout_s == 9000
    assert cfg.distill.successes_per_task == 50
    assert list(cfg.data.task_id_filter) == list(range(10))


def test_parallel_port_shards_do_not_overlap():
    from toolkits.pear_distill.collect_parallel import ray_ports

    used = set()
    for index in range(4):
        ports = ray_ports(38000, index)
        own = {port for key, port in ports.items() if "worker-port" not in key}
        own.update(range(ports["min-worker-port"], ports["max-worker-port"] + 1))
        own.add(38020 + index * 2000)
        assert not used & own
        used.update(own)


def test_prepare_accepted_shards_excludes_rejections_and_uncommitted_exports(tmp_path):
    from toolkits.pear_distill.small_pilot import ROOT

    for worker in range(2):
        directory = tmp_path / "raw" / f"worker-{worker}"
        # Exported successes alone are insufficient: only audited, committed rows qualify.
        path = save_episode(directory, make_payload(), {**SPEC, "trial_id": worker}, {})
        row = {"episode": str(path), "accepted": worker == 0}
        (directory / "manifest.jsonl").write_text(json.dumps(row) + "\n")
    orphan = tmp_path / "raw" / "orphan"
    save_episode(orphan, make_payload(), SPEC, {})
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "toolkits/pear_distill/prepare_dataset.py"),
            "--episodes",
            str(tmp_path / "raw"),
            "--output",
            str(tmp_path / "dataset"),
            "--accepted-only",
            "--validation-fraction",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = (tmp_path / "dataset/train.jsonl").read_text().splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["metadata"]["spec"]["trial_id"] == 0


def test_parallel_snapshot_distinguishes_attempts_from_accepted_successes(tmp_path):
    from toolkits.pear_distill.collect_parallel import snapshot
    from toolkits.pear_distill.small_pilot import write_json

    write_json(
        tmp_path / "workers/worker-0/episodes/summary.json",
        {
            "accepted_per_task": {"0": 4, "4": 2},
            "attempts_per_task": {"0": 8, "4": 9},
        },
    )
    status = snapshot(tmp_path)
    assert status["accepted"] == 6
    assert status["attempts"] == 17
    assert status["accepted_per_task"][0] == 4
    assert status["accepted_per_task"][9] == 0


def test_collection_summary_persists_quota_progress_for_resume(tmp_path):
    from rlinf.data.embodied_distillation import CollectionSchedule
    from rlinf.runners.embodied_vlm_rollout_runner import EmbodiedVLMRolloutRunner

    schedule = CollectionSchedule(object_specs(tasks=[0]), 1, 2, [])
    row = {
        "group_id": 0,
        "spec": schedule.next_spec(),
        "accepted": False,
        "reward": 1,
        "parse_errors": 0,
        "truncated": False,
    }
    schedule.record(row)
    EmbodiedVLMRolloutRunner._save_summary(tmp_path, [row], schedule, complete=False)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["successes"] == 1
    assert report["accepted"] == 0
    assert report["accepted_per_task"] == {"0": 0}
    assert report["attempts_per_task"] == {"0": 1}
    assert report["complete"] is False


def test_four_replica_schedule_reaches_exactly_500_successes(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule
    from rlinf.runners.embodied_vlm_rollout_runner import EmbodiedVLMRolloutRunner
    from toolkits.pear_distill.collect_parallel import snapshot

    def collect(index):
        directory = tmp_path / "workers" / f"worker-{index}" / "episodes"
        rows = []
        with SharedCollectionSchedule(
            tmp_path, index, object_specs(resets=100), 50, 200
        ) as schedule:
            while (spec := schedule.next_spec()) is not None:
                row = {"spec": spec, "accepted": spec["trial_id"] % 2 == 1}
                schedule.record(row)
                rows.append(row)
            EmbodiedVLMRolloutRunner._save_summary(
                directory, rows, schedule, complete=True
            )
        return rows

    with ThreadPoolExecutor(max_workers=4) as executor:
        records = [row for rows in executor.map(collect, range(4)) for row in rows]
    result = snapshot(tmp_path)
    assert result["accepted"] == 500
    assert result["attempts"] == 1000
    assert result["accepted_per_task"] == dict.fromkeys(range(10), 50)
    assert len({row["collection_claim"] for row in records}) == 1000
    assert all(
        len(list((tmp_path / "workers").glob(f"worker-{i}/episodes/manifest.jsonl")))
        == 1
        for i in range(4)
    )


@pytest.mark.parametrize("node_ip", [None, "127.0.0.1"])
def test_parallel_launcher_dry_run_and_status_need_no_gpu_or_ray(tmp_path, node_ip):
    from toolkits.pear_distill.small_pilot import ROOT

    script = str(ROOT / "toolkits/pear_distill/collect_parallel.py")
    command = [
        sys.executable,
        script,
        "--run-dir",
        str(tmp_path),
        "--gpus",
        "1",
        "3",
        "5",
        "7",
        "--ray-root",
        "/tmp/pcoll",
        "--teacher",
        str(tmp_path / "teacher"),
        "--student",
        str(tmp_path / "student"),
        "--dry-run",
    ]
    if node_ip is not None:
        command += ["--node-ip", node_ip]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    plan = json.loads(result.stdout)
    assert plan["node_ip"] == (node_ip or "auto")
    assert plan["successes_per_task"] == 50
    assert len(plan["commands"]) == 4
    assert plan["scheduler"] == "shared-v1"
    assert plan["workers"] == [list(range(10))] * 4
    assert not (tmp_path / "plan.json").exists()
    result = subprocess.run(
        [sys.executable, script, "--run-dir", str(tmp_path), "--status"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["accepted"] == 0


@pytest.mark.parametrize("owned", [False, True])
def test_parallel_launcher_refuses_another_runs_ray_root(tmp_path, owned):
    from toolkits.pear_distill.collect_parallel import run_parent

    args = parallel_args(tmp_path)
    args.ray_root.mkdir(parents=True)
    if owned:
        (args.ray_root / "collector-owner.json").write_text(
            json.dumps({"run_dir": "another-run"})
        )
    else:
        (args.ray_root / "unrelated-session").write_text("untouched")
    with pytest.raises(ValueError, match="another run|nonempty Ray root"):
        run_parent(args)
    if not owned:
        assert (args.ray_root / "unrelated-session").read_text() == "untouched"


def test_parallel_launcher_detects_local_address_before_asset_check(tmp_path):
    from toolkits.pear_distill.small_pilot import ROOT

    with tempfile.TemporaryDirectory(prefix="pc-ip-", dir="/tmp") as ray_root:
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "toolkits/pear_distill/collect_parallel.py"),
                "--run-dir",
                str(tmp_path),
                "--gpus",
                "0",
                "1",
                "2",
                "3",
                "--ray-root",
                ray_root,
                "--teacher",
                str(tmp_path / "missing-teacher"),
                "--student",
                str(tmp_path / "missing-student"),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            timeout=90,
        )
    assert result.returncode == 1
    assert "Expected local model asset:" in result.stderr
    assert not (tmp_path / "workers").exists()


@pytest.mark.parametrize("index", range(4))
def test_parallel_worker_gpu_binding_matches_native_scheduler(
    tmp_path, monkeypatch, index
):
    from rlinf.scheduler.hardware.accelerators.nvidia_gpu import NvidiaGPUManager
    from toolkits.pear_distill.collect_parallel import worker_environment
    from toolkits.pear_distill.small_pilot import GPU

    args = parallel_args(tmp_path)
    gpu = GPU(args.gpus[index], "GPU-test-uuid", 0, 0)
    monkeypatch.setenv("RAY_AUTH_TOKEN", "stale-token")
    monkeypatch.setenv("CLUSTER_NAMESPACE", "another-cluster")
    env = worker_environment(args, index, gpu)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", env["CUDA_VISIBLE_DEVICES"])
    assert NvidiaGPUManager.get_visible_devices() == [gpu.index]
    assert "RAY_AUTH_TOKEN" not in env
    assert "CLUSTER_NAMESPACE" not in env
    assert env["RAY_ADDRESS"] == f"127.0.0.1:{args.port_base + 2000 * index}"
    assert env["RAY_TMPDIR"] == str(args.ray_root / f"w{index}")


def test_parallel_port_selection_skips_busy_service(tmp_path):
    from toolkits.pear_distill.collect_parallel import check_ports, select_port_base

    base = select_port_base(4)
    with socket.socket() as occupied:
        occupied.bind(("0.0.0.0", base))
        with pytest.raises(OSError, match=f"Worker 0.*port {base}"):
            check_ports(base, 4)
        assert select_port_base(4) != base


def test_parallel_port_check_includes_ray_worker_range():
    from toolkits.pear_distill.collect_parallel import check_ports, select_port_base

    base = select_port_base(4)
    port = base + 105
    with socket.socket() as occupied:
        occupied.bind(("0.0.0.0", port))
        with pytest.raises(OSError, match=f"Worker 0.*port {port}"):
            check_ports(base, 4)
        assert select_port_base(4) != base


def test_private_ray_cleanup_stops_orphan_helpers_only(tmp_path):
    from toolkits.pear_distill.small_pilot import stop_private_ray

    helper = tmp_path / "ray/dashboard/dashboard.py"
    helper.parent.mkdir(parents=True)
    helper.write_text(
        "import socket, time\n"
        "server = socket.socket()\n"
        "server.bind(('127.0.0.1', 0))\n"
        "server.listen(1)\n"
        "print(server.getsockname()[1], flush=True)\n"
        "time.sleep(60)\n"
    )
    unrelated = tmp_path / "not_ray.py"
    unrelated.write_text(helper.read_text())
    root = tmp_path / "owned-ray"
    processes = []
    try:
        for script, logs in (
            (helper, root / "session/logs"),
            (helper, tmp_path / "another-ray/session/logs"),
            (unrelated, root / "session/logs"),
        ):
            process = subprocess.Popen(
                [sys.executable, str(script), f"--logs-dir={logs}"],
                stdout=subprocess.PIPE,
                text=True,
            )
            processes.append(process)
            assert int(process.stdout.readline()) > 0
        stop_private_ray(root)
        processes[0].wait(timeout=5)
        assert processes[0].poll() is not None
        assert processes[1].poll() is None
        assert processes[2].poll() is None
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


@pytest.fixture
def student_processor():
    """A vendor processor with explicit image expansion and ChatML boundaries."""
    import torch

    class Tokenizer:
        eos_token = "<|im_end|>"

        def encode(self, text, add_special_tokens=False):
            return list(text.encode("utf-8"))

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=False, **kwargs
        ):
            chunks = []
            for i, message in enumerate(messages):
                chunks.append(
                    f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>"
                )
                if i < len(messages) - 1 or add_generation_prompt:
                    chunks.append("\n")
            if add_generation_prompt:
                chunks.append("<|im_start|>assistant\n<think>\n")
            return "".join(chunks)

        def __call__(self, text, images, return_tensors):
            assert all(image.mode == "RGB" for image in images)
            expanded = text[0].replace("<|image_pad|>", "p" * 32)
            return {
                "input_ids": torch.tensor([self.tokenizer.encode(expanded)]),
                "pixel_values": torch.zeros(len(images), 3),
                "image_grid_thw": torch.ones(len(images), 3, dtype=torch.long),
            }

    return Processor()


def test_native_sequence_budget_matches_full_sft_encoding(tmp_path, student_processor):
    from PIL import Image

    from rlinf.data.embodied_distillation import NativeSequenceBudget, encode_native

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (12, 34, 56)).save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    payload = make_payload()
    for part in payload.parts[:-1]:
        part.image_data = [image, image]
    sample = episode_to_sample(save_episode(tmp_path, payload, SPEC, {}))
    full = encode_native(sample, student_processor)
    maximum = len(full["input_ids"])
    budget = NativeSequenceBudget(student_processor, maximum)
    for index, part in enumerate(payload.parts[:-1]):
        user = sample["messages"][1 + 2 * index]["content"].replace("<image>", IMAGE)
        allowance = budget.add_observation(
            sample["messages"][0]["content"], user, part.image_data
        )
        assert allowance > 0
        assert budget.add_response(part.output_text)
        prefix = {
            **sample,
            "messages": sample["messages"][: 3 + 2 * index],
            "images": sample["images"][: 2 + 2 * index],
        }
        assert budget.tokens + budget.suffix_tokens == len(
            encode_native(prefix, student_processor)["input_ids"]
        )
    assert budget.tokens + budget.suffix_tokens == maximum
    assert budget.remaining == 0
    assert not budget.add_response("one extra response")


def test_native_sequence_budget_counts_initial_prompt_and_images(student_processor):
    from PIL import Image

    from rlinf.data.embodied_distillation import NativeSequenceBudget

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    budget = NativeSequenceBudget(student_processor, 10)
    assert budget.add_observation("robot task", IMAGE, [image]) == 0
    assert budget.tokens > 10


def test_shared_collection_all_workers_can_help_one_remaining_task(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    with ExitStack() as stack:
        workers = [
            stack.enter_context(
                SharedCollectionSchedule(
                    tmp_path, i, object_specs(tasks=[7], resets=50), 8, 20
                )
            )
            for i in range(4)
        ]
        first = [worker.next_spec() for worker in workers]
        assert [spec["trial_id"] for spec in first] == [0, 1, 2, 3]
        for worker, spec in zip(workers, first):
            worker.record({"spec": spec, "accepted": True})
        second = [worker.next_spec() for worker in workers]
        assert [spec["trial_id"] for spec in second] == [4, 5, 6, 7]
        for worker, spec in zip(workers, second):
            worker.record({"spec": spec, "accepted": True})
        assert all(worker.next_spec() is None for worker in workers)
        assert sum(worker.accepted[7] for worker in workers) == 8


def test_shared_collection_reserves_quota_and_waits_for_failed_attempt(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    with (
        SharedCollectionSchedule(tmp_path, 0, object_specs(tasks=[7]), 1, 4) as first,
        SharedCollectionSchedule(tmp_path, 1, object_specs(tasks=[7]), 1, 4) as second,
    ):
        spec = first.next_spec()
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(second.next_spec)
            assert not pending.done()
            first.record({"spec": spec, "accepted": False})
            retry = pending.result(timeout=10)
        assert retry["trial_id"] == 1
        second.record({"spec": retry, "accepted": True})
        assert first.next_spec() is None
        assert second.next_spec() is None


def test_shared_collection_resume_keeps_records_and_skips_uncommitted_claim(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    with SharedCollectionSchedule(tmp_path, 0, object_specs(tasks=[2]), 2, 8) as worker:
        spec = worker.next_spec()
        worker.record({"spec": spec, "accepted": True})
        assert worker.next_spec()["trial_id"] == 1
    with SharedCollectionSchedule(
        tmp_path, 0, object_specs(tasks=[2]), 2, 8
    ) as resumed:
        assert resumed.accepted[2] == 1
        assert resumed.attempts[2] == 1
        assert len(resumed.read_records()) == 1
        spec = resumed.next_spec()
        assert spec["trial_id"] == 2
        resumed.record({"spec": spec, "accepted": True})
        assert resumed.next_spec() is None


def test_shared_collection_recovers_manifest_committed_before_claim_release(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    state_path = tmp_path / "scheduler/state.json"
    with SharedCollectionSchedule(tmp_path, 0, object_specs(tasks=[2]), 2, 8) as worker:
        spec = worker.next_spec()
        before_commit = state_path.read_text()
        worker.record({"spec": spec, "accepted": True})
        state_path.write_text(before_commit)
        retry = worker.next_spec()
        assert retry["trial_id"] == 1
        worker.record({"spec": retry, "accepted": True})
        assert worker.next_spec() is None
        assert len(worker.read_records()) == 2


def test_shared_collection_refuses_two_owners_of_one_worker(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    with SharedCollectionSchedule(tmp_path, 0, object_specs(tasks=[0]), 1, 3) as worker:
        spec = worker.next_spec()
        with (
            pytest.raises(BlockingIOError),
            SharedCollectionSchedule(tmp_path, 0, object_specs(tasks=[0]), 1, 3),
        ):
            pass
        worker.record({"spec": spec, "accepted": True})
        assert worker.next_spec() is None


def test_shared_collection_attempt_limit_reports_global_deficit(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    with SharedCollectionSchedule(tmp_path, 0, object_specs(tasks=[2]), 2, 3) as worker:
        for _ in range(3):
            worker.record({"spec": worker.next_spec(), "accepted": False})
        with pytest.raises(RuntimeError, match="missing successes:.*2: 2"):
            worker.next_spec()


def test_shared_collection_reclaims_a_crashed_process(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    script = """
import json,sys,time
from rlinf.data.embodied_distillation import SharedCollectionSchedule
with SharedCollectionSchedule(sys.argv[1], 0, json.loads(sys.argv[2]), 1, 4) as worker:
    print(json.dumps(worker.next_spec()), flush=True)
    time.sleep(60)
"""
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            script,
            str(tmp_path),
            json.dumps(object_specs(tasks=[7])),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert json.loads(process.stdout.readline())["trial_id"] == 0
    finally:
        process.kill()
        process.wait(timeout=10)
    with SharedCollectionSchedule(tmp_path, 1, object_specs(tasks=[7]), 1, 4) as worker:
        spec = worker.next_spec()
        assert spec["trial_id"] == 1
        worker.record({"spec": spec, "accepted": True})
        assert worker.next_spec() is None


def test_parallel_single_gpu_smoke_uses_same_shared_scheduler(tmp_path):
    from toolkits.pear_distill.small_pilot import ROOT

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "toolkits/pear_distill/collect_parallel.py"),
            "--run-dir",
            str(tmp_path),
            "--gpus",
            "0",
            "--task-ids",
            "2",
            "--ray-root",
            "/tmp/pcoll",
            "--teacher",
            str(tmp_path / "teacher"),
            "--student",
            str(tmp_path / "student"),
            "--student-max-length",
            "4096",
            "--successes-per-task",
            "1",
            "--max-attempts-per-task",
            "1",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    plan = json.loads(result.stdout)
    assert plan["workers"] == [[2]]
    assert plan["scheduler"] == "shared-v1"
    assert plan["generation"]["sequence_length"] == 4096
    assert plan["generation"]["response_budget"] == 4096
    assert "distill.worker_index=0" in plan["commands"][0]


@pytest.mark.parametrize(
    "cutoff",
    [
        "initial_observation",
        "response",
        "next_observation",
        "engine_length",
        "complete",
        "teacher_observation",
        "episode_timeout",
    ],
)
def test_student_length_budget_limits_native_session_and_closes_environment(
    student_processor, cutoff
):
    from PIL import Image

    from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker
    from rlinf.agents.tool_call.schema import ToolChannelResponse
    from rlinf.data.embodied_distillation import NativeSequenceBudget
    from rlinf.models.embodiment.qwen_vlm.protocol import (
        LIBERO_SCHEMA,
        build_user_content,
        cameras_for_schema,
        chat_template_kwargs,
        system_prompt,
    )
    from rlinf.workers.agent.agent_loop import GroupDiscarded
    from rlinf.workers.agent.session_server_client import SessionBinding

    buffer = io.BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    state = {
        "arm": dict.fromkeys(["x", "y", "z", "roll", "pitch", "yaw"], 0.0),
        "gripper": {"width": 8.0},
    }
    cameras = cameras_for_schema(LIBERO_SCHEMA)
    probe = NativeSequenceBudget(student_processor, 100000)
    probe.add_observation(
        system_prompt("task", LIBERO_SCHEMA),
        build_user_content(state, [image, image], cameras),
        [image, image],
    )
    response = "</think>\n" + ACTION
    exact_length = (
        probe.tokens
        + probe.suffix_tokens
        + len(
            student_processor.tokenizer.encode(
                response + student_processor.tokenizer.eos_token
            )
        )
    )
    maximum = {
        "initial_observation": probe.tokens,
        "response": probe.tokens + probe.suffix_tokens + 5,
        "next_observation": exact_length + 1,
        "engine_length": 100000,
        "complete": exact_length,
        "teacher_observation": 100000,
        "episode_timeout": 100000,
    }[cutoff]
    events, allowances = [], []

    async def call_env(session_id, request_type, tool_args=None, *, env_rank=None):
        events.append(request_type)
        return ToolChannelResponse(
            success=True,
            result={
                "state": state,
                "image_data": [image, image],
                "instruction": "task",
                "done": cutoff == "complete" and request_type == "execute",
                "reward": 1.0 if cutoff == "complete" else 0.0,
            },
        )

    class SessionClient:
        async def generate_multimodal(self, *args, **kwargs):
            allowances.append(kwargs["sampling_params"]["max_new_tokens"])
            if cutoff == "episode_timeout":
                await asyncio.Event().wait()
            return {
                "output_ids": [1],
                "text": response,
                "finish_reason": {
                    "type": "length" if cutoff == "engine_length" else "stop"
                },
            }

    worker = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
    from omegaconf import OmegaConf

    worker.cfg = OmegaConf.create(
        {
            "runner": {
                "seq_length": probe.tokens
                if cutoff == "teacher_observation"
                else 131072
            },
            "distill": {
                "episode_timeout_s": 0.05 if cutoff == "episode_timeout" else None
            },
        }
    )
    worker._embodiment = "libero"
    worker._env_worker_count = 1
    worker.tokenizer = student_processor.tokenizer
    worker._processor = student_processor
    worker._student_processor = student_processor
    worker._student_model = "student"
    worker._student_max_length = maximum
    worker._schema, worker._cameras = LIBERO_SCHEMA, cameras
    worker._template_kwargs = chat_template_kwargs("xhigh")
    worker._response_budget, worker._max_turns = 100000, 8
    worker._max_thinking_tokens = None
    worker._action_token_reserve = 1024
    worker._call_env_tool = call_env
    worker.session_server_client = SessionClient()
    binding = SessionBinding(group_id=1, traj_index=0, session_id="student-cutoff")
    if cutoff == "complete":
        _, _, reward = asyncio.run(worker.run_session_trajectory(binding, [0], SPEC))
        assert reward == 1.0
    else:
        reason = {
            "teacher_observation": "teacher_sequence_length_exceeded",
            "episode_timeout": "embodied_episode_timeout",
        }.get(cutoff, "student_sequence_length_exceeded")
        with pytest.raises(GroupDiscarded, match=reason):
            asyncio.run(worker.run_session_trajectory(binding, [0], SPEC))
    assert events == (
        ["session_start", "execute", "session_end"]
        if cutoff in {"next_observation", "complete"}
        else ["session_start", "session_end"]
    )
    assert len(allowances) == (
        0 if cutoff in {"initial_observation", "teacher_observation"} else 1
    )
    assert all(0 < value < maximum for value in allowances)


def test_shared_collection_coordinates_four_real_processes(tmp_path):
    script = """
import json, sys
from rlinf.data.embodied_distillation import SharedCollectionSchedule
with SharedCollectionSchedule(sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3]), 4, 20) as worker:
    while (spec := worker.next_spec()) is not None:
        worker.record({"spec": spec, "accepted": spec["trial_id"] % 2 == 1})
"""
    processes = []
    try:
        for index in range(4):
            processes.append(
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        script,
                        str(tmp_path),
                        str(index),
                        json.dumps(object_specs(tasks=[2, 7], resets=20)),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        for process in processes:
            stdout, stderr = process.communicate(timeout=60)
            assert process.returncode == 0, stdout + stderr
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
    rows = [
        json.loads(line)
        for path in tmp_path.glob("workers/*/episodes/manifest.jsonl")
        for line in path.read_text().splitlines()
    ]
    for task in [2, 7]:
        records = [row for row in rows if row["spec"]["task_id"] == task]
        assert len(records) == 8
        assert sum(row["accepted"] for row in records) == 4
        assert sorted(row["spec"]["trial_id"] for row in records) == list(range(8))
    assert len({row["collection_claim"] for row in rows}) == 16


@pytest.mark.parametrize(
    "gpus,batch,steps,save_steps,keep", [(4, 1, 250, 50, 3), (8, 2, 1000, 250, 4)]
)
def test_sft_launcher_defaults_to_collection_student_length(
    tmp_path, gpus, batch, steps, save_steps, keep
):
    from toolkits.pear_distill.collect_parallel import collection_plan

    binaries = tmp_path / "bin"
    binaries.mkdir()
    for name in ["python", "torchrun"]:
        binary = binaries / name
        binary.write_text(
            '#!/bin/sh\nprintf "%s\\n" "$@" > "$OUTPUT/' + name + '.args"\n'
        )
        binary.chmod(0o755)
    env = {
        **os.environ,
        "PATH": str(binaries) + os.pathsep + os.environ["PATH"],
        "MODEL": "student",
        "DATASET": "train.jsonl",
        "OUTPUT": str(tmp_path / "sft"),
        "NPROC_PER_NODE": str(gpus),
        "PER_DEVICE_TRAIN_BATCH_SIZE": str(batch),
        "GRADIENT_ACCUMULATION_STEPS": str(2 if gpus == 4 else 1),
        "MAX_STEPS": str(steps),
        "SAVE_STRATEGY": "steps",
        "SAVE_STEPS": str(save_steps),
        "SAVE_TOTAL_LIMIT": str(keep),
    }
    env.pop("MAX_LENGTH", None)
    result = subprocess.run(
        [
            "bash",
            str(
                Path(__file__).resolve().parents[2] / "toolkits/pear_distill/run_sft.sh"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    expected = str(collection_plan(parallel_args(tmp_path))["student_max_length"])
    for binary, flag in [("python", "--max-length"), ("torchrun", "--max_length")]:
        args = (tmp_path / "sft" / (binary + ".args")).read_text().splitlines()
        assert args[args.index(flag) + 1] == expected
    assert "--standalone" in args
    assert args[args.index("--nnodes") + 1] == "1"
    assert args[args.index("--nproc_per_node") + 1] == str(gpus)
    assert any(arg.endswith("/pear_distill/sft_worker.py") for arg in args)
    for flag, value in {
        "--per_device_train_batch_size": batch,
        "--gradient_accumulation_steps": 2 if gpus == 4 else 1,
        "--max_steps": steps,
        "--save_strategy": "steps",
        "--save_steps": save_steps,
        "--save_total_limit": keep,
    }.items():
        assert args[args.index(flag) + 1] == str(value)


def test_sft_worker_isolates_concurrent_rank_caches(tmp_path):
    script = """
import json, os, tempfile
from pathlib import Path
from toolkits.pear_distill.sft_worker import configure_worker_cache
with tempfile.TemporaryDirectory(prefix="rank-", dir=os.environ["LOCAL_TMP"]) as directory:
    configure_worker_cache(Path(directory))
    names = ["TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
             "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH"]
    paths = {name: os.environ[name] for name in names}
    for name, path in paths.items():
        assert Path(path).is_dir()
        (Path(path) / "kernel.cubin").write_bytes(name.encode())
    assert os.environ["TMPDIR"] == os.environ["LOCAL_TMP"]
    assert tempfile.gettempdir() == os.environ["LOCAL_TMP"]
    print(json.dumps(paths))
"""
    env = {
        **os.environ,
        "LOCAL_TMP": str(tmp_path),
        "TMPDIR": "/shared/tmp",
        "TRITON_CACHE_DIR": "/shared/triton",
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
    }

    def run_rank(rank):
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={**env, "LOCAL_RANK": str(rank)},
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    with ThreadPoolExecutor(max_workers=8) as pool:
        caches = list(pool.map(run_rank, range(8)))
    paths = [path for cache in caches for path in cache.values()]
    assert len(set(paths)) == 8 * 4
    assert all(Path(path).is_relative_to(tmp_path) for path in paths)
    assert all(not Path(path).exists() for path in paths)


def test_sft_worker_keeps_multiprocessing_socket_until_process_exit():
    script = """
import json, os, tempfile
from multiprocessing.connection import Listener
from pathlib import Path
from toolkits.pear_distill.sft_worker import configure_worker_cache
with tempfile.TemporaryDirectory(prefix="rank-", dir=os.environ["LOCAL_TMP"]) as directory:
    configure_worker_cache(Path(directory))
    listener = Listener(family="AF_UNIX")
    socket = Path(listener.address)
assert not Path(directory).exists()
assert socket.exists(), f"IPC socket was deleted with the compiler caches: {socket}"
print(json.dumps(str(socket)))
"""
    with tempfile.TemporaryDirectory(prefix="pear-ipc-") as directory:
        result = subprocess.run(
            [sys.executable, "-c", script],
            env={
                **os.environ,
                "LOCAL_TMP": directory,
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            },
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert not result.stderr, result.stderr
        socket = Path(json.loads(result.stdout))
        assert not socket.exists()
        assert not socket.parent.exists()


@pytest.mark.parametrize(
    "gpus,envs", [([1], 2), ([0, 1, 2, 3], 8), (list(range(8)), 8)]
)
@pytest.mark.parametrize(
    "max_length,max_turns,cuda_graph",
    [(32768, 32, False), (65536, 64, True), (131072, 64, False)],
)
@pytest.mark.parametrize(
    "thinking_budget,presence_penalty", [(None, 0.0), (16384, 1.5)]
)
def test_evaluation_command_composes_native_fixed_count_concurrency(
    tmp_path,
    gpus,
    envs,
    max_length,
    max_turns,
    cuda_graph,
    thinking_budget,
    presence_penalty,
):
    from argparse import Namespace

    from hydra import compose, initialize_config_dir

    from toolkits.pear_distill.evaluate import ROOT, evaluation_command

    args = Namespace(
        gpus=gpus,
        envs_per_gpu=envs,
        model=tmp_path / "checkpoint-500",
        run_dir=tmp_path / "eval",
        episodes=500,
        task_ids=list(range(10)),
        reset_id=None,
        max_length=max_length,
        max_turns=max_turns,
        max_thinking_tokens=thinking_budget,
        action_token_reserve=1024,
        presence_penalty=presence_penalty,
        cuda_graph=cuda_graph,
        memory_fraction=0.85,
        generate_timeout_s=1800,
        episode_timeout_s=7200,
    )
    command = evaluation_command(args, 20000)
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name="libero_pear_distill_collect", overrides=command[7:])
    assert cfg.distill.num_episodes == 500
    assert cfg.distill.successes_per_task is None
    assert cfg.distill.student_model is None
    assert cfg.runner.only_eval
    assert cfg.distill.max_concurrent_episodes == len(gpus) * envs
    assert cfg.tools.embodied_env.num_workers == len(gpus)
    assert cfg.tools.embodied_env.max_concurrent_envs == envs
    assert cfg.rollout.tensor_parallel_size == 1
    assert cfg.rollout.max_running_requests == envs
    assert cfg.rollout.model.model_path == str(args.model)
    assert cfg.rollout.sglang.response_budget == cfg.runner.seq_length == max_length
    assert cfg.agentloop.max_turns == max_turns
    assert cfg.agentloop.max_thinking_tokens == thinking_budget
    assert cfg.agentloop.action_token_reserve == 1024
    assert cfg.algorithm.sampling_params.presence_penalty == presence_penalty
    assert cfg.rollout.sglang.enable_strict_thinking is (thinking_budget is not None)
    assert cfg.rollout.enforce_eager is not cuda_graph
    assert cfg.rollout.cuda_graph_max_bs == envs
    assert cfg.rollout.sglang.reasoning_effort == "xhigh"
    assert cfg.data.task_suite_name == "libero_object"
    assert cfg.data.specific_reset_id is None
    assert cfg.session_server.port == 20020

    from rlinf.config import validate_reasoning_cfg
    from rlinf.runners.embodied_vlm_rollout_runner import collection_service_placement
    from rlinf.utils.placement import (
        HybridComponentPlacement,
        ModelParallelComponentPlacement,
    )

    cfg = validate_reasoning_cfg(cfg)
    cluster = _cpu_eight_gpu_cluster()
    actor_world_size = HybridComponentPlacement(cfg, cluster).get_world_size("actor")
    assert actor_world_size == len(gpus)
    assert cfg.actor.global_batch_size == len(gpus)
    assert (
        cfg.actor.global_batch_size % (cfg.actor.micro_batch_size * actor_world_size)
        == 0
    )
    placement = ModelParallelComponentPlacement(cfg, cluster)
    engines = placement.get_strategy("rollout").get_placement(cluster)
    assert len(engines) == len(gpus)
    assert [p.visible_accelerators for p in engines] == [[str(gpu)] for gpu in gpus]
    services = collection_service_placement(cfg.distill.gpu_id, engines)
    assert services.get_placement(cluster)[0].visible_accelerators == list(
        map(str, gpus)
    )
    simulators = collection_service_placement(
        cfg.distill.gpu_id, engines, per_gpu=True
    ).get_placement(cluster)
    assert len(simulators) == cfg.tools.embodied_env.num_workers
    assert [p.visible_accelerators for p in simulators] == [[str(gpu)] for gpu in gpus]


def test_evaluation_report_counts_failures_discards_and_reset_overlap(tmp_path):
    from toolkits.pear_distill.evaluate import evaluation_report
    from toolkits.pear_distill.small_pilot import write_json

    write_json(
        tmp_path / "plan.json",
        {
            "episodes": 4,
            "task_ids": [0, 1],
            "training_reset_keys": ['["libero_object", 0, 0]'],
        },
    )
    rows = [
        {
            "group_id": 1,
            "spec": {"task_suite_name": "libero_object", "task_id": 0, "trial_id": 1},
            "reward": 0,
        },
        {
            "group_id": 0,
            "spec": {"task_suite_name": "libero_object", "task_id": 0, "trial_id": 0},
            "reward": 1,
        },
        {
            "group_id": 2,
            "spec": {"task_suite_name": "libero_object", "task_id": 1, "trial_id": 0},
            "discard_reason": "test",
        },
    ]
    (tmp_path / "episodes").mkdir()
    (tmp_path / "episodes/manifest.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    write_json(tmp_path / "episodes/summary.json", {"complete": False})
    report = evaluation_report(tmp_path)
    assert report["episodes"] == 3
    assert report["success_rate"] == pytest.approx(1 / 3)
    assert report["discarded"] == 1
    assert report["training_resets"]["episodes"] == 1
    assert report["training_resets"]["success_rate"] == 1
    assert report["unseen_resets"]["episodes"] == 2
    assert report["unseen_resets"]["success_rate"] == 0
    assert report["per_task"]["0"]["success_rate"] == 0.5
    assert report["per_task"]["1"]["success_rate"] == 0
    assert report["target_episodes"] == 4
    assert not report["complete"]


def test_evaluation_dry_run_and_status_do_not_start_ray(tmp_path):
    script = str(
        Path(__file__).resolve().parents[2] / "toolkits/pear_distill/evaluate.py"
    )
    result = subprocess.run(
        [
            sys.executable,
            script,
            "--model",
            str(tmp_path / "model"),
            "--run-dir",
            str(tmp_path / "eval"),
            "--gpus",
            "0",
            "1",
            "2",
            "3",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    command = json.loads(result.stdout)["command"]
    assert "distill.max_concurrent_episodes=16" in command
    assert "tools.embodied_env.num_workers=4" in command
    assert "tools.embodied_env.max_concurrent_envs=4" in command
    assert "rollout.gpu_memory_utilization=0.55" in command
    assert "rollout.enforce_eager=true" in command
    assert "agentloop.max_turns=32" in command
    assert "distill.successes_per_task=null" in command
    assert not (tmp_path / "eval").exists()
    result = subprocess.run(
        [sys.executable, script, "--run-dir", str(tmp_path / "eval"), "--status"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["episodes"] == 0


def test_evaluation_isolates_concurrent_server_jit_caches(tmp_path):
    script = """
import json, os
from pathlib import Path
from rlinf.workers.rollout.sglang.process import configure_server_cache
names = ["TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
         "CUDA_CACHE_PATH", "SGLANG_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE",
         "NUMBA_CACHE_DIR"]
configure_server_cache()
paths = {name: os.environ[name] for name in names}
for name, path in paths.items():
    assert Path(path).is_dir()
    (Path(path) / "kernel.llir").write_text(str(os.getpid()))
assert os.environ["TMPDIR"] == os.environ["EXPECTED_TMPDIR"]
print(json.dumps(paths))
"""
    env = {
        **os.environ,
        "RLINF_SGLANG_CACHE_ROOT": str(tmp_path / "local-cache"),
        "TRITON_CACHE_DIR": str(tmp_path / "shared-triton"),
        "TMPDIR": str(tmp_path),
        "EXPECTED_TMPDIR": str(tmp_path),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
        "OMP_NUM_THREADS": "1",
    }

    def run_server(index):
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        return json.loads(result.stdout)

    with ThreadPoolExecutor(max_workers=4) as pool:
        caches = list(pool.map(run_server, range(4)))
    paths = [Path(path) for cache in caches for path in cache.values()]
    assert len(set(paths)) == 4 * 7
    assert all(path.is_relative_to(tmp_path / "local-cache") for path in paths)
    assert len({(path / "kernel.llir").read_text() for path in paths}) == 4


def test_local_quota_reservations_bound_concurrent_admission():
    from rlinf.data.embodied_distillation import CollectionSchedule

    schedule = CollectionSchedule(object_specs(tasks=[0], resets=4), 2, 6, [])
    first, second = schedule.next_spec(10), schedule.next_spec(11)
    assert first["trial_id"] == 0 and second["trial_id"] == 1
    assert schedule.next_spec(12) is None and not schedule.complete
    schedule.record({"spec": second, "accepted": False}, reservation=11)
    retry = schedule.next_spec(12)
    assert retry != first
    schedule.record({"spec": first, "accepted": True}, reservation=10)
    schedule.record({"spec": retry, "accepted": True}, reservation=12)
    assert schedule.complete and schedule.next_spec(13) is None


def test_mixed_quota_keys_and_source_targets_do_not_collide():
    from rlinf.data.embodied_distillation import CollectionSchedule

    specs = object_specs(tasks=[0], resets=3)
    for spec in specs:
        spec.update(collection_task_key="libero/libero_object/0", success_target=1)
    specs += [
        dict(
            spec,
            task_suite_name="robodojo",
            collection_task_key="robodojo/robodojo/0",
            success_target=2,
        )
        for spec in specs
    ]
    schedule = CollectionSchedule(specs, 1, 5, [])
    admitted = [schedule.next_spec(i) for i in range(3)]
    assert all(admitted) and schedule.next_spec(3) is None
    for index, spec in enumerate(admitted):
        schedule.record({"spec": spec, "accepted": True}, reservation=index)
    assert schedule.accepted == {"libero/libero_object/0": 1, "robodojo/robodojo/0": 2}
    assert schedule.complete


def test_shared_worker_owns_multiple_independent_episode_claims(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    specs = object_specs(tasks=[3], resets=5)
    with SharedCollectionSchedule(tmp_path, 0, specs, 2, 6) as worker:
        first, second = (
            worker.next_spec(10, wait=False),
            worker.next_spec(11, wait=False),
        )
        assert first != second
        assert worker.next_spec(12, wait=False) is None and not worker.complete
        worker.record({"spec": second, "accepted": False}, reservation=11)
        retry = worker.next_spec(12, wait=False)
        assert retry["trial_id"] == 2
        worker.record({"spec": retry, "accepted": True}, reservation=12)
        worker.record({"spec": first, "accepted": True}, reservation=10)
        assert worker.complete
    assert not json.loads((tmp_path / "scheduler/state.json").read_text())["claims"]


def test_shared_resume_releases_all_uncommitted_episode_claims(tmp_path):
    from rlinf.data.embodied_distillation import SharedCollectionSchedule

    specs = object_specs(tasks=[3], resets=5)
    with SharedCollectionSchedule(tmp_path, 0, specs, 2, 6) as worker:
        worker.next_spec(10, wait=False)
        worker.next_spec(11, wait=False)
    with SharedCollectionSchedule(tmp_path, 0, specs, 2, 6) as worker:
        assert worker.next_spec(12, wait=False)["trial_id"] == 2
        assert worker.next_spec(13, wait=False)["trial_id"] == 3


def test_robodojo_saved_layout_exports_actual_instruction_and_dual_arm_actions(
    tmp_path,
):
    from rlinf.models.embodiment.qwen_vlm.protocol import ROBODOJO_SCHEMA, system_prompt

    values = {
        part: dict.fromkeys(names, 0.0) for part, names in ROBODOJO_SCHEMA.items()
    }
    values["left_gripper"]["width"] = -3.0
    action = "```json\n" + json.dumps(values) + "\n```"
    payload = make_payload()
    for part in payload.parts:
        if part.last:
            continue
        part.output_text = "</think>\n" + action
        part.delta_text = part.delta_text.replace(
            "robot task",
            "template reasoning\n\n"
            + system_prompt("align the blue blocks", ROBODOJO_SCHEMA),
        )
        part.delta_text = part.delta_text.replace(
            f"[wrist]{IMAGE}", f"[left_wrist]{IMAGE}[right_wrist]{IMAGE}"
        )
        part.image_data.append(part.image_data[0])
    spec = {
        **SPEC,
        "embodiment": "robodojo",
        "task_suite_name": "robodojo",
        "instruction": "",
    }
    path = save_episode(tmp_path, payload, spec, {})
    assert summarize_episode(path)["parse_errors"] == 0
    sample = episode_to_sample(path)
    assert sample["metadata"]["spec"]["instruction"] == "align the blue blocks"
    assert sample["messages"][0]["content"] == system_prompt(
        "align the blue blocks", ROBODOJO_SCHEMA
    )
    assert len(sample["images"]) == 6
    assert sample["messages"][1]["content"].count("<image>") == 3


def test_native_sequence_budget_counts_native_generation_ids(student_processor):
    from rlinf.data.embodied_distillation import NativeSequenceBudget

    budget = NativeSequenceBudget(student_processor, 12)
    assert budget.add_response(
        "text whose re-encoding has a different length", output_ids=[1, 2, 3]
    )
    assert budget.tokens == 3
    assert not budget.add_response("short", output_ids=list(range(12)))
    assert budget.tokens == 15


@pytest.mark.parametrize(
    ("options", "valid"),
    [
        ([], True),
        (["--max-thinking-tokens", "16384", "--presence-penalty", "1.5"], True),
        (["--max-thinking-tokens", "0"], True),
        (["--max-thinking-tokens", "-1"], False),
        (["--presence-penalty", "3"], False),
        (["--action-token-reserve", "0"], False),
    ],
)
def test_evaluation_reasoning_controls_dry_run(tmp_path, options, valid):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            str(root / "toolkits/pear_distill/evaluate.py"),
            "--run-dir",
            str(tmp_path / "evaluation"),
            "--model",
            str(tmp_path / "model"),
            "--gpus",
            "0",
            "1",
            "2",
            "3",
            "--dry-run",
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == (0 if valid else 2), result.stdout + result.stderr
    assert not (tmp_path / "evaluation").exists()
    if valid:
        command = json.loads(result.stdout)["command"]
        if "--max-thinking-tokens" in options:
            budget = options[options.index("--max-thinking-tokens") + 1]
            assert f"agentloop.max_thinking_tokens={budget}" in command
            assert "rollout.sglang.enable_strict_thinking=true" in command
        else:
            assert not any("enable_strict_thinking" in item for item in command)
        penalty = "1.5" if "--presence-penalty" in options else "0.0"
        assert f"algorithm.sampling_params.presence_penalty={penalty}" in command
