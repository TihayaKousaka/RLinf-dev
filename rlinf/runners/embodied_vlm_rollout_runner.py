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

"""Finite native SessionServer rollouts without an actor or RL filtering."""

from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Dataset

from rlinf.data.embodied_distillation import (
    CollectionSchedule,
    EncodingAuditor,
    SharedCollectionSchedule,
    episode_to_sample,
    save_episode,
    summarize_episode,
)
from rlinf.data.schema.reasoning_results import DiscardedGroup
from rlinf.scheduler import Channel, FlexiblePlacementStrategy
from rlinf.scheduler.placement.placement import Placement
from rlinf.scheduler.worker.worker_group import WorkerGroup
from rlinf.utils.logging import get_logger
from rlinf.workers.agent.tool_worker import ToolChannelInfo, ToolWorkerInfo
from rlinf.workers.rollout.session_server.payload import (
    create_payload_channels,
    payload_channel_for,
)

logger = get_logger()


def collection_service_placement(
    gpu_id: int | None, placements: list[Placement], *, per_gpu: bool = False
) -> FlexiblePlacementStrategy:
    """Place local services together or put one simulator worker on each GPU."""
    if gpu_id is None:
        if not placements or any(p.cluster_node_rank != 0 for p in placements):
            raise ValueError(
                f"Expected local rollout placements on node 0, found {placements}"
            )
        ranks = sorted({rank for p in placements for rank in p.local_hardware_ranks})
        return FlexiblePlacementStrategy(
            [[rank] for rank in ranks] if per_gpu else [ranks]
        )
    if type(gpu_id) is not int or gpu_id < 0:
        raise ValueError(f"Expected a nonnegative physical GPU ID, found {gpu_id!r}")
    if (
        len(placements) != 1
        or placements[0].cluster_node_rank != 0
        or placements[0].visible_accelerators != [str(gpu_id)]
        or placements[0].local_hardware_ranks != [gpu_id]
    ):
        raise ValueError(
            f"Expected one rollout worker on physical GPU {gpu_id} of node 0, "
            f"found {placements}"
        )
    return FlexiblePlacementStrategy([[gpu_id]])


class EmbodiedVLMRolloutRunner:
    """Collect/evaluate fixed weights through the existing embodied worker chain.

    Owns session serving and payload consumption. Evaluation and quota collection admit
    bounded concurrent episodes with group_size=1.
    Every completed payload is consumed, regardless of reward. No RolloutBuffer, DAPO selection, optimizer, or weight sync runs.
    """

    def __init__(
        self,
        cfg: DictConfig,
        rollout: WorkerGroup,
        agent_loop: WorkerGroup,
        tool_workers: dict[WorkerGroup, ToolWorkerInfo],
        session_servers: list[WorkerGroup],
        session_router: WorkerGroup | None,
        dataset: Dataset,
    ) -> None:
        self.cfg = cfg
        self.rollout = rollout
        self.agent_loop = agent_loop
        self.tool_workers = tool_workers
        self.servers = session_servers
        self.router = session_router
        self.dataset = dataset
        self.output = Channel.create("DistillOutput")
        self.tool_output = Channel.create("DistillToolOutput")
        self.tool_channels = {}
        self.tool_names = {}
        for worker, info in tool_workers.items():
            name = worker.worker_group_name
            self.tool_channels[name] = ToolChannelInfo(
                info.tool_names, info.has_session, Channel.create(f"DistillTool-{name}")
            )
            for tool_name in info.tool_names:
                self.tool_names[tool_name] = name
        self.payload_channels = [
            create_payload_channels(
                f"DistillPayload-{i}",
                num_shards=cfg.session_server.payload_shards,
                producer=server,
            )
            for i, server in enumerate(self.servers)
        ]
        self.resident_handles = []

    def run(self) -> None:
        """Start the native workers, save finite episodes, and stop owned services."""
        concurrency = int(self.cfg.distill.get("max_concurrent_episodes", 1))
        if concurrency < 1:
            raise ValueError(
                f"Expected positive episode concurrency, found {concurrency}"
            )
        directory = Path(self.cfg.distill.output_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "collector.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            existing = (
                list(directory.glob("episode-*"))
                or (directory / "manifest.jsonl").exists()
            )
            if existing and not self.cfg.distill.get("resume", False):
                raise ValueError(
                    f"Expected an unused collection directory, found {directory}"
                )
            if (
                self.cfg.distill.get("resume", False)
                and self.cfg.distill.get("successes_per_task") is None
            ):
                raise ValueError("Resume requires per-task success quotas")
            OmegaConf.save(self.cfg, directory / "config.yaml", resolve=True)
            with ExitStack() as cleanup:
                self._start(cleanup)
                shared_dir = self.cfg.distill.get("shared_schedule_dir")
                shared = None
                if shared_dir is not None:
                    shared = cleanup.enter_context(
                        SharedCollectionSchedule(
                            shared_dir,
                            int(self.cfg.distill.worker_index),
                            [
                                json.loads(self.dataset[i].answer)
                                for i in range(len(self.dataset))
                            ],
                            int(self.cfg.distill.successes_per_task),
                            int(self.cfg.distill.max_attempts_per_task),
                        )
                    )
                self._collect(directory, shared)

    def _start(self, cleanup: ExitStack) -> None:
        cleanup.callback(lambda: self.rollout.stop().wait())
        self.rollout.init_worker().wait()
        self.rollout.set_weight_version(0).wait()
        instance_urls = [url for url in self.rollout.get_server_url().wait() if url]
        router_url = None
        if self.router is not None:
            cleanup.callback(lambda: self.router.stop().wait())
            self.router.init_router().wait()
            for url in instance_urls:
                self.router.register_server(url).wait()
            router_url = self.router.get_router_url().wait()[0]
        urls = []
        for server, channels in zip(self.servers, self.payload_channels):
            cleanup.callback(lambda server=server: server.stop().wait())
            self.resident_handles.append(
                server.serve(
                    router_url, self.output, channels, engine_urls=instance_urls
                )
            )
            server.wait_until_serving().wait()
            server.set_loaded_versions(
                dict.fromkeys(range(len(instance_urls)), 0)
            ).wait()
            urls.append(f"http://{server.get_server_address().wait()[0]}")
        for worker in self.tool_workers:
            cleanup.callback(lambda worker=worker: worker.stop_server().wait())
            worker.init_worker(
                self.tool_channels[worker.worker_group_name].input_channel,
                self.tool_output,
            ).wait()
            worker.start_server().wait()
        session = self.cfg.session_server
        timeout = (
            max(
                [float(session.generate_timeout_s)]
                + [
                    float(settings.generate_timeout_s)
                    for settings in session.per_task.values()
                ]
            )
            + float(session.payload_put_timeout_s)
            + 30.0
        )
        self.agent_loop.init_worker(
            None,
            None,
            self.tool_channels,
            self.tool_names,
            self.tool_output,
            session_server_urls=urls,
            session_server_generate_timeout_s=timeout,
            session_server_keepalive_timeout_s=max(
                1.0, float(session.keep_alive_s) - 1.0
            ),
        ).wait()

    def _collect(
        self, directory: Path, shared: SharedCollectionSchedule | None = None
    ) -> None:
        provenance = OmegaConf.to_container(self.cfg.rollout.model, resolve=True)
        provenance["sampling_params"] = OmegaConf.to_container(
            self.cfg.algorithm.sampling_params, resolve=True
        )
        channels = [channel for group in self.payload_channels for channel in group]
        manifest = directory / "manifest.jsonl"
        records = (
            [json.loads(line) for line in manifest.read_text().splitlines()]
            if manifest.exists()
            else []
        )
        if shared is not None:
            records = shared.read_records()
        target = self.cfg.distill.get("successes_per_task")
        schedule, auditor = shared, None
        if target is not None:
            if shared is None:
                schedule = CollectionSchedule(
                    [
                        json.loads(self.dataset[i].answer)
                        for i in range(len(self.dataset))
                    ],
                    int(target),
                    int(self.cfg.distill.max_attempts_per_task),
                    records,
                )
            auditor = EncodingAuditor(
                str(self.cfg.distill.student_model),
                int(self.cfg.distill.student_max_length),
            )
        # Uncommitted exports survive interruption but are never counted or overwritten.
        next_group = (
            max(
                [
                    int(path.name.removeprefix("episode-"))
                    for path in directory.glob("episode-*")
                ]
                + [row["group_id"] for row in records]
                + [-1]
            )
            + 1
        )
        self._save_summary(directory, records, schedule, complete=False)
        concurrency = int(self.cfg.distill.get("max_concurrent_episodes", 1))
        pending = {}
        exhausted = False
        while True:
            while not exhausted and len(pending) < concurrency:
                if schedule is not None:
                    spec = (
                        shared.next_spec(next_group, wait=False)
                        if shared is not None
                        else schedule.next_spec(next_group)
                    )
                    if spec is None:
                        exhausted = schedule.complete
                        break
                else:
                    exhausted = len(records) + len(pending) >= int(
                        self.cfg.distill.num_episodes
                    )
                    if not exhausted:
                        spec = json.loads(
                            self.dataset[next_group % len(self.dataset)].answer
                        )
                if exhausted:
                    break
                group_id = next_group
                next_group += 1
                handle = self.agent_loop.execute_on(
                    group_id % self.agent_loop._world_size
                ).run_agentloop_rollout_group(
                    [0],
                    json.dumps(spec),
                    1,
                    self.output,
                    group_id=group_id,
                    task_name=self.cfg.agentloop.task_name,
                )
                pending[group_id] = (handle, spec, time.monotonic())
                logger.info(
                    "Admitted episode %s; active=%s/%s",
                    group_id,
                    len(pending),
                    concurrency,
                )
            if not pending:
                if exhausted:
                    break
                time.sleep(0.2)
                continue
            while self.output.empty():
                for resident in self.resident_handles:
                    if resident.done():
                        resident.wait()
                        raise RuntimeError(
                            "A resident rollout service exited before collection finished"
                        )
                for group_id, (handle, _, started) in pending.items():
                    if handle.done():
                        handle.wait()
                    if (
                        time.monotonic() - started
                        > float(self.cfg.distill.get("episode_timeout_s", 3600)) + 60
                    ):
                        raise TimeoutError(
                            f"Episode {group_id} exceeded the collection timeout"
                        )
                time.sleep(0.1)
            result = self.output.get()
            group_id = result.group_id
            handle, spec, started = pending.pop(group_id)
            handle.wait()
            row = {
                "group_id": group_id,
                "spec": spec,
                "seconds": time.monotonic() - started,
            }
            if isinstance(result, DiscardedGroup):
                row["discard_reason"] = result.reason
            else:
                channel = payload_channel_for(result.payload_ref.locator, channels)
                payload = channel.get(result.payload_ref.key)
                row["episode"] = str(save_episode(directory, payload, spec, provenance))
                row.update(summarize_episode(row["episode"]))
            if schedule is not None:
                row["accepted"] = False
                if (
                    row.get("reward") != 1
                    or row.get("truncated")
                    or row.get("parse_errors")
                ):
                    row["reject_reason"] = (
                        "student sequence exceeds the configured length"
                        if row.get("discard_reason")
                        == "student_sequence_length_exceeded"
                        else "unsuccessful, truncated, discarded, or invalid action"
                    )
                else:
                    try:
                        sample = episode_to_sample(row["episode"])
                    except ValueError as exc:
                        row["reject_reason"] = str(exc)
                    else:
                        audit = auditor.audit(sample)
                        row["encoding_audit"] = audit
                        if not all(
                            audit[key]
                            for key in (
                                "token_match",
                                "mask_match",
                                "grid_match",
                                "pixels_match",
                            )
                        ):
                            raise ValueError(
                                f"Student/native encoding mismatch: {audit}"
                            )
                        row["accepted"] = audit["passed"]
                        if not row["accepted"]:
                            row["reject_reason"] = (
                                "student sequence exceeds the configured length"
                            )
            if shared is not None:
                shared.record(row, reservation=group_id)
            else:
                with manifest.open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                if schedule is not None:
                    schedule.record(row, reservation=group_id)
            records.append(row)
            self._save_summary(directory, records, schedule, complete=False)
            logger.info("Episode %s: %s", group_id, row)
        self._save_summary(directory, records, schedule, complete=True)

    @staticmethod
    def _save_summary(
        directory: Path,
        records: list[dict],
        schedule: CollectionSchedule | SharedCollectionSchedule | None,
        complete: bool,
    ) -> None:
        """Commit progress after each episode, including successful quota counts."""
        counts = {
            "episodes": len(records),
            "successes": sum(row.get("reward") == 1 for row in records),
            "discarded": sum("discard_reason" in row for row in records),
            "parse_errors": sum(row.get("parse_errors", 0) for row in records),
            "truncated_episodes": sum(row.get("truncated", False) for row in records),
            "length_rejected": sum(
                row.get("reject_reason")
                == "student sequence exceeds the configured length"
                for row in records
            ),
            "complete": complete,
        }
        counts["success_rate"] = counts["successes"] / max(counts["episodes"], 1)
        if schedule is not None:
            counts.update(
                accepted=sum(schedule.accepted.values()),
                accepted_per_task=schedule.accepted,
                attempts_per_task=schedule.attempts,
                target_per_task=schedule.target,
                targets_per_task=schedule.targets,
            )
        temporary = directory / "summary.json.tmp"
        temporary.write_text(json.dumps(counts, indent=2) + "\n")
        temporary.replace(directory / "summary.json")
