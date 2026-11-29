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

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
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
    assert collection_service_placement(None, [_single_gpu_placement(0)]) is None


def test_collection_pins_model_and_simulator_services_to_the_same_gpu():
    from rlinf.runners.embodied_vlm_rollout_runner import collection_service_placement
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
    strategy = collection_service_placement(5, [_single_gpu_placement(5)])
    for _ in range(4):
        placements = strategy.get_placement(cluster)
        assert len(placements) == 1
        assert placements[0].visible_accelerators == ["5"]
        assert placements[0].local_hardware_ranks == [5]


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
        successes_per_task=50,
        max_attempts_per_task=200,
        student_max_length=32768,
        resume=False,
    )


@pytest.mark.parametrize("index", range(4))
def test_parallel_collectors_compose_native_gpu_task_and_budget_config(tmp_path, index):
    from hydra import compose, initialize_config_dir

    from toolkits.pear_distill.collect_parallel import collection_command, worker_tasks
    from toolkits.pear_distill.small_pilot import ROOT

    args = parallel_args(tmp_path)
    command = collection_command(args, index)
    with initialize_config_dir(
        version_base="1.1", config_dir=str(ROOT / "examples/embodiment/config")
    ):
        cfg = compose(config_name="libero_pear_distill_collect", overrides=command[3:])
    assert list(cfg.data.task_id_filter) == worker_tasks(index, 4)
    assert cfg.data.specific_reset_id is None
    assert cfg.distill.gpu_id == args.gpus[index]
    assert cfg.distill.successes_per_task == 50
    assert cfg.distill.max_attempts_per_task == 200
    assert cfg.distill.student_max_length == 32768
    assert cfg.session_server.port == 38020 + index * 2000
    assert cfg.rollout.sglang.sampling_backend == "pytorch"
    assert cfg.rollout.sglang.reasoning_effort == "xhigh"
    assert cfg.rollout.sglang.response_budget == 49152
    assert cfg.runner.seq_length == 65536


def test_parallel_task_and_port_shards_do_not_overlap():
    from toolkits.pear_distill.collect_parallel import ray_ports, worker_tasks

    assert sorted(task for i in range(4) for task in worker_tasks(i, 4)) == list(
        range(10)
    )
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
    from rlinf.data.embodied_distillation import CollectionSchedule
    from rlinf.runners.embodied_vlm_rollout_runner import EmbodiedVLMRolloutRunner
    from toolkits.pear_distill.collect_parallel import snapshot, worker_tasks

    for index in range(4):
        schedule = CollectionSchedule(
            object_specs(worker_tasks(index, 4), resets=50), 50, 200, []
        )
        rows = []
        while (spec := schedule.next_spec()) is not None:
            row = {
                "spec": spec,
                "accepted": schedule.attempts[spec["task_id"]] % 2 == 1,
            }
            rows.append(row)
            schedule.record(row)
        directory = tmp_path / "workers" / f"worker-{index}" / "episodes"
        directory.mkdir(parents=True)
        EmbodiedVLMRolloutRunner._save_summary(directory, rows, schedule, complete=True)
    result = snapshot(tmp_path)
    assert result["accepted"] == 500
    assert result["attempts"] == 1000
    assert result["accepted_per_task"] == dict.fromkeys(range(10), 50)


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
    assert sorted(task for tasks in plan["workers"] for task in tasks) == list(
        range(10)
    )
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
