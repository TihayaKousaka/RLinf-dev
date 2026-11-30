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

"""Lossless SessionServer episode export and successful-trajectory selection."""

from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from rlinf.workers.rollout.session_server.payload import GroupPayload

_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
_MESSAGE = re.compile(r"<\|im_start\|>(system|user)\n(.*?)<\|im_end\|>", re.DOTALL)


def reset_key(spec: dict[str, Any]) -> str:
    """Identify a reset independently of repetitions and generation seeds."""
    return json.dumps([spec["task_suite_name"], spec["task_id"], spec["trial_id"]])


def validation_reset(spec: dict[str, Any], fraction: float, seed: int) -> bool:
    """Assign every repetition of the same reset to the same split."""
    digest = hashlib.sha256(f"{seed}:{reset_key(spec)}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def save_episode(
    output_dir: str | Path,
    payload: GroupPayload,
    spec: dict[str, Any],
    provenance: dict[str, Any],
) -> Path:
    """Save one single-trajectory payload, committing episode.json last.

    The SessionServer channel's keyed get transfers ownership to the caller.
    Images are already transformed by the native environment; export does not
    decode, rotate, resize, or re-encode them.
    """
    directory = Path(output_dir) / f"episode-{payload.group_id:06d}"
    directory.mkdir(parents=True, exist_ok=False)
    turns = []
    finalize = [part for part in payload.parts if part.last]
    if len(finalize) != 1 or len(finalize[0].rewards) != 1:
        raise ValueError("Episode export requires one finalized trajectory per group")
    for part in sorted(
        (p for p in payload.parts if not p.last), key=lambda p: p.turn_index
    ):
        if part.traj_index != 0 or part.delta_text is None:
            raise ValueError(
                "Episode export requires single-trajectory multimodal parts"
            )
        turn = asdict(part)
        images = []
        for index, data in enumerate(turn.pop("image_data") or []):
            name = f"turn-{part.turn_index:03d}-camera-{index}.png"
            (directory / name).write_bytes(
                base64.b64decode(data.split(",", 1)[-1], validate=True)
            )
            images.append(name)
        turn["images"] = images
        turns.append(turn)
    if not spec.get("instruction") and turns:
        # Saved-layout instructions are supplied by the simulator at reset.
        first_system = next(
            match[2]
            for match in _MESSAGE.finditer(turns[0]["delta_text"])
            if match[1] == "system"
        )
        _, separator, instruction = first_system.partition("## TASK\n\n")
        if not separator or not instruction.strip():
            raise ValueError(
                "Expected the native system prompt to contain a task instruction"
            )
        spec = {**spec, "instruction": instruction.rstrip("\n")}
    record = {
        "format_version": 1,
        "spec": spec,
        "provenance": provenance,
        "reward": finalize[0].rewards[0],
        "verdicts": finalize[0].verdicts,
        "turns": turns,
    }
    temporary = directory / "episode.json.tmp"
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    target = directory / "episode.json"
    temporary.replace(target)
    return target


def _episode_terminated(record: dict[str, Any]) -> bool:
    last_turn = record["turns"][-1]["turn_index"]
    return bool(record["verdicts"]["0"]["is_end"][str(last_turn)])


def summarize_episode(path: str | Path) -> dict[str, Any]:
    """Report native termination, including budget and turn-limit cutoffs.

    A stop token closes a generation, not necessarily the robot episode. The
    final agent verdict distinguishes an episode end from a collection cutoff.
    """
    from rlinf.models.embodiment.qwen_vlm.protocol import (
        LIBERO_SCHEMA,
        ROBODOJO_SCHEMA,
        InvalidAction,
        parse_action,
    )

    record = json.loads(Path(path).read_text())
    schema = (
        ROBODOJO_SCHEMA
        if record["spec"].get("embodiment", "libero") == "robodojo"
        else LIBERO_SCHEMA
    )
    turns = record["turns"]
    terminated = _episode_terminated(record)
    parse_errors = 0
    for turn in turns:
        try:
            parse_action(turn["output_text"] or "", schema)
        except InvalidAction:
            parse_errors += 1
    return {
        "reward": float(record["reward"]),
        "generated_tokens": sum(len(turn["output_ids"]) for turn in turns),
        "turns": len(turns),
        "parse_errors": parse_errors,
        "terminated": terminated,
        "truncated": not terminated
        or any(turn["finish_reason"].get("type") == "length" for turn in turns),
    }


def episode_to_sample(path: str | Path) -> dict[str, Any]:
    """Convert native Qwen ChatML deltas to a full multimodal SFT session.

    Keep generated reasoning, including a prefilled thinking opener, without
    duplicating it. Truncated and unsuccessfully terminated episodes are not
    training targets. Raw records remain available for diagnostics.
    """
    path = Path(path)
    record = json.loads(path.read_text())
    if record["reward"] != 1 or not record["turns"]:
        raise ValueError("Expected a successful, nonempty episode")
    if not _episode_terminated(record):
        raise ValueError("Episode did not reach a native terminal verdict")
    from rlinf.models.embodiment.qwen_vlm.protocol import (
        LIBERO_SCHEMA,
        ROBODOJO_SCHEMA,
        parse_action,
        system_prompt,
    )

    schema = (
        ROBODOJO_SCHEMA
        if record["spec"].get("embodiment", "libero") == "robodojo"
        else LIBERO_SCHEMA
    )
    messages, images = [], []
    for index, turn in enumerate(record["turns"]):
        if turn["finish_reason"].get("type") == "length":
            raise ValueError("Episode contains a truncated generation")
        matches = list(_MESSAGE.finditer(turn["delta_text"]))
        roles = [match[1] for match in matches]
        expected = ["system", "user"] if index == 0 else ["user"]
        if roles != expected:
            raise ValueError(f"Expected native ChatML roles {expected}, found {roles}")
        for match in matches:
            content = match[2]
            if match[1] == "system":
                # The teacher template may inject model-specific reasoning instructions.
                content = system_prompt(record["spec"]["instruction"], schema)
            if match[1] == "user":
                if content.count(_IMAGE) != len(turn["images"]):
                    raise ValueError(
                        "User image placeholders do not match recorded images"
                    )
                content = content.replace(_IMAGE, "<image>")
            messages.append({"role": match[1], "content": content})
        prefix = turn["delta_text"][matches[-1].end() :]
        marker = "<|im_start|>assistant\n"
        if not prefix.startswith("\n" + marker) and not prefix.startswith(marker):
            raise ValueError("Missing native assistant generation prefix")
        prefix = prefix.lstrip("\n")[len(marker) :]
        text = prefix + (turn["output_text"] or "")
        text = text.removesuffix("<|im_end|>")
        messages.append({"role": "assistant", "content": text})
        images.extend(str((path.parent / name).resolve()) for name in turn["images"])
    # Validate targets through the same macro-action parser used by the agent.
    for message in messages:
        if message["role"] == "assistant":
            parse_action(message["content"], schema)
    return {
        "messages": messages,
        "images": images,
        "metadata": {
            "episode": str(path.resolve()),
            "spec": record["spec"],
            "provenance": record["provenance"],
            "reset_key": reset_key(record["spec"]),
        },
    }


def encode_native(sample: dict, processor: Any) -> dict:
    """Encode all assistant targets without re-rendering historical reasoning.

    Uses the student's processor and the same initial/incremental prompts as
    EmbodiedVLMAgentLoopWorker. SFT labels cover assistant content, including the fixed thinking opener.
    Role headers and all system/user/image observations are masked. The newline
    after assistant EOS is an SFT suffix, consumed from the next native delta.
    """
    from PIL import Image

    from rlinf.data.multimodal_episode import render_incremental_user_delta
    from rlinf.models.embodiment.qwen_vlm.protocol import chat_template_kwargs

    tokenizer = processor.tokenizer
    messages = sample["messages"]
    input_ids, labels, pixels, grids, token_types = [], [], [], [], []
    image_index = 0
    for index in range(1, len(messages), 2):
        user = dict(messages[index])
        count = user["content"].count("<image>")
        user["content"] = user["content"].replace("<image>", _IMAGE)
        if index == 1:
            prompt = processor.apply_chat_template(
                [messages[0], user],
                tokenize=False,
                add_generation_prompt=True,
                **chat_template_kwargs(),
            )
        else:
            _, prompt = render_incremental_user_delta(
                processor, user, chat_template_kwargs()
            )
        images = []
        for image_path in sample["images"][image_index : image_index + count]:
            with Image.open(image_path) as image:
                images.append(image.convert("RGB"))
        encoded = processor(text=[prompt], images=images, return_tensors="pt")
        ids = encoded["input_ids"][0].tolist()
        input_ids.extend(ids)
        prompt_labels = [-100] * len(ids)
        if index > 1:
            newline = tokenizer.encode("\n", add_special_tokens=False)
            if ids[: len(newline)] != newline:
                raise ValueError("Expected a newline between native ChatML turns")
            prompt_labels[: len(newline)] = newline
        labels.extend(prompt_labels)
        pixels.append(encoded["pixel_values"])
        grids.append(encoded["image_grid_thw"])
        if "mm_token_type_ids" in encoded:
            token_types.extend(encoded["mm_token_type_ids"][0].tolist())
        answer = messages[index + 1]["content"]
        marker = "<|im_start|>assistant\n"
        prefix = prompt.rsplit(marker, 1)[1]
        if not answer.startswith(prefix):
            raise ValueError(
                f"Assistant target does not start with student's native prefix {prefix!r}"
            )
        # Swift's full-assistant SFT also supervises the fixed thinking opener.
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        if prefix_ids:
            if input_ids[-len(prefix_ids) :] != prefix_ids:
                raise ValueError("Thinking opener is not a token-aligned prompt suffix")
            labels[-len(prefix_ids) :] = prefix_ids
        generated = answer[len(prefix) :] + tokenizer.eos_token
        output = tokenizer.encode(generated, add_special_tokens=False)
        input_ids.extend(output)
        labels.extend(output)
        if "mm_token_type_ids" in encoded:
            token_types.extend([0] * len(output))
        image_index += count
    suffix = tokenizer.encode("\n", add_special_tokens=False)
    input_ids.extend(suffix)
    labels.extend(suffix)
    if token_types:
        token_types.extend([0] * len(suffix))
    if image_index != len(sample["images"]):
        raise ValueError("Image count does not match user observations")
    import torch

    result = {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": torch.cat(pixels),
        "image_grid_thw": torch.cat(grids),
    }
    if token_types:
        result["mm_token_type_ids"] = token_types
    return result


class EncodingAuditor:
    """Compare one complete student sample with Swift without loading weights."""

    def __init__(self, model: str, max_length: int) -> None:
        from swift.model import get_model_processor
        from swift.template import get_template
        from transformers import AutoProcessor

        self.max_length = max_length
        self.processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        _, swift_processor = get_model_processor(
            model, model_type="qwen3_5", load_model=False
        )
        self.template = get_template(
            swift_processor,
            template_type="qwen3_5",
            max_length=None,
            preserve_thinking=True,
            enable_thinking=True,
            truncation_strategy="raise",
        )
        self.template.set_mode("train")

    def audit(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Return lengths and exact multimodal token/mask agreement."""
        processor = self.processor
        native = encode_native(sample, processor)
        swift = self.template.encode(sample)
        import torch

        length = len(native["input_ids"])
        row = {
            "episode": sample["metadata"]["episode"],
            "tokens": length,
            "assistant_tokens": sum(value != -100 for value in native["labels"]),
            "images": len(sample["images"]),
            "overlong": length > self.max_length,
            "token_match": native["input_ids"] == swift["input_ids"],
            "mask_match": native["labels"] == swift["labels"],
            "grid_match": torch.equal(
                native["image_grid_thw"], swift["image_grid_thw"]
            ),
            "pixels_match": torch.equal(native["pixel_values"], swift["pixel_values"]),
        }
        for field in ("input_ids", "labels"):
            if native[field] != swift[field]:
                limit = min(len(native[field]), len(swift[field]))
                first = next(
                    (i for i in range(limit) if native[field][i] != swift[field][i]),
                    limit,
                )
                row[f"{field}_first_difference"] = first
                for name, encoded in (("native", native), ("swift", swift)):
                    ids = encoded["input_ids"][max(0, first - 8) : first + 12]
                    row[f"{field}_{name}_context"] = processor.tokenizer.decode(ids)
        row["passed"] = not row["overlong"] and all(
            row[key]
            for key in ("token_match", "mask_match", "grid_match", "pixels_match")
        )
        return row


def collection_task_key(spec: dict[str, Any]) -> int | str:
    """Return a mixed-source quota key, preserving legacy single-suite keys."""
    return spec.get("collection_task_key", spec["task_id"])


class CollectionSchedule:
    """Round-robin tasks and resets until each task has enough accepted episodes."""

    def __init__(
        self,
        specs: list[dict[str, Any]],
        successes_per_task: int,
        max_attempts_per_task: int,
        records: list[dict[str, Any]],
    ) -> None:
        if successes_per_task < 1 or max_attempts_per_task < successes_per_task:
            raise ValueError(
                "Expected positive success targets within the attempt limit"
            )
        self.specs: dict[int | str, list[dict[str, Any]]] = {}
        self.targets: dict[int | str, int] = {}
        self._reservations: dict[int, dict[str, Any]] = {}
        seen = set()
        for spec in specs:
            key = reset_key(spec)
            if key not in seen:
                task = collection_task_key(spec)
                target = int(spec.get("success_target", successes_per_task))
                if target < 1 or target > max_attempts_per_task:
                    raise ValueError(
                        "Expected each task target within the attempt limit"
                    )
                if task in self.targets and self.targets[task] != target:
                    raise ValueError(f"Expected one success target for task {task}")
                self.targets[task] = target
                self.specs.setdefault(task, []).append(spec)
                seen.add(key)
        if not self.specs:
            raise ValueError("Expected at least one task/reset specification")
        self.target = successes_per_task
        self.limit = max_attempts_per_task
        self.attempts = dict.fromkeys(self.specs, 0)
        self.accepted = dict.fromkeys(self.specs, 0)
        self.position = 0
        for row in records:
            self.record(row)

    def record(self, row: dict[str, Any], reservation: int | None = None) -> None:
        """Count a committed attempt and release its optional reservation."""
        if reservation is not None:
            spec = self._reservations[reservation]
            if reset_key(spec) != reset_key(row["spec"]):
                raise ValueError(
                    "Expected the committed reset to match its reservation"
                )
            del self._reservations[reservation]
        task = collection_task_key(row["spec"])
        if task not in self.specs:
            raise ValueError(f"Unexpected task {task} in collection manifest")
        self.attempts[task] += 1
        self.accepted[task] += int(row["accepted"])
        if self.accepted[task] > self.targets[task]:
            raise ValueError(f"Task {task} exceeds its accepted episode target")
        self.position += 1

    @property
    def complete(self) -> bool:
        """Whether every task has reached its accepted-success target."""
        return all(count >= self.targets[task] for task, count in self.accepted.items())

    def next_spec(self, reservation: int | None = None) -> dict[str, Any] | None:
        """Reserve an available reset; return None while quotas are in flight."""
        if reservation is not None and reservation in self._reservations:
            raise ValueError(
                f"Expected an unused episode reservation, found {reservation}"
            )
        reserved = dict.fromkeys(self.specs, 0)
        busy = {reset_key(spec) for spec in self._reservations.values()}
        for spec in self._reservations.values():
            reserved[collection_task_key(spec)] += 1
        tasks = list(self.specs)
        for offset in range(len(tasks)):
            task = tasks[
                (self.position + len(self._reservations) + offset) % len(tasks)
            ]
            if (
                self.accepted[task] + reserved[task] >= self.targets[task]
                or self.attempts[task] + reserved[task] >= self.limit
            ):
                continue
            specs = self.specs[task]
            for reset_offset in range(len(specs)):
                spec = specs[
                    (self.attempts[task] + reserved[task] + reset_offset) % len(specs)
                ]
                if reset_key(spec) in busy:
                    continue
                if reservation is not None:
                    self._reservations[reservation] = spec
                return spec
        if self._reservations or self.complete:
            return None
        missing = {
            task: self.targets[task] - count
            for task, count in self.accepted.items()
            if count < self.targets[task]
        }
        raise RuntimeError(
            f"Collection attempt limits reached; missing successes: {missing}"
        )


class NativeSequenceBudget:
    """Count a complete multimodal sequence incrementally, including images."""

    def __init__(
        self,
        processor: Any,
        max_length: int,
        template_kwargs: dict[str, Any] | None = None,
    ) -> None:
        from rlinf.models.embodiment.qwen_vlm.protocol import chat_template_kwargs

        self.template_kwargs = (
            chat_template_kwargs() if template_kwargs is None else dict(template_kwargs)
        )
        self.processor = processor
        self.max_length = max_length
        self.tokens = 0
        self.turns = 0
        self.suffix_tokens = len(
            processor.tokenizer.encode("\n", add_special_tokens=False)
        )

    @property
    def remaining(self) -> int:
        """Return the generation allowance, reserving the final SFT newline."""
        return max(0, self.max_length - self.tokens - self.suffix_tokens)

    def add_observation(
        self, system: str, user: str | list[dict[str, Any]], image_data: list[str]
    ) -> int:
        """Encode the next prompt and return its remaining allowance."""
        import io

        from PIL import Image

        from rlinf.data.multimodal_episode import render_incremental_user_delta

        message = {"role": "user", "content": user}
        if self.turns == 0:
            prompt = self.processor.apply_chat_template(
                [{"role": "system", "content": system}, message],
                tokenize=False,
                add_generation_prompt=True,
                **self.template_kwargs,
            )
        else:
            _, prompt = render_incremental_user_delta(
                self.processor, message, self.template_kwargs
            )
        images = []
        for encoded in image_data:
            with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
                images.append(image.convert("RGB"))
        inputs = self.processor(text=[prompt], images=images, return_tensors="pt")
        self.tokens += len(inputs["input_ids"][0])
        self.turns += 1
        return self.remaining

    def add_response(self, text: str, *, output_ids: list[int] | None = None) -> bool:
        """Count native output IDs, or re-encode a target for another model."""
        if output_ids is None:
            tokenizer = self.processor.tokenizer
            target = text.removesuffix(tokenizer.eos_token) + tokenizer.eos_token
            self.tokens += len(tokenizer.encode(target, add_special_tokens=False))
        else:
            self.tokens += len(output_ids)
        return self.tokens + self.suffix_tokens <= self.max_length


class SharedCollectionSchedule:
    """Reserve global task quotas across independently placed native replicas.

    Worker manifests own committed attempts. Atomic shared state owns in-flight
    reservations and reset cursors. Each live collector holds a worker lease;
    a later claim reclaims reservations whose collector has exited.
    """

    def __init__(
        self,
        directory: str | Path,
        worker_index: int,
        specs: list[dict[str, Any]],
        successes_per_task: int,
        max_attempts_per_task: int,
    ) -> None:
        self.directory = Path(directory)
        self.worker = str(worker_index)
        self._specs = specs
        self._local = CollectionSchedule(
            specs, successes_per_task, max_attempts_per_task, []
        )
        self.target = successes_per_task
        self.targets = self._local.targets
        self.limit = max_attempts_per_task
        self.state_dir = self.directory / "scheduler"
        self.manifest = (
            self.directory
            / "workers"
            / f"worker-{self.worker}"
            / "episodes"
            / "manifest.jsonl"
        )
        self._lease = None

    @property
    def accepted(self) -> dict[int | str, int]:
        """Return this worker's committed successes for additive summaries."""
        return self._local.accepted

    @property
    def attempts(self) -> dict[int | str, int]:
        """Return this worker's committed attempts for additive summaries."""
        return self._local.attempts

    def __enter__(self) -> SharedCollectionSchedule:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.manifest.parent.mkdir(parents=True, exist_ok=True)
        self._lease = (self.state_dir / f"worker-{self.worker}.lock").open("a")
        try:
            fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self._locked():
                state, records = self._restore()
                for key, claim in list(state["claims"].items()):
                    if claim.get("worker", key) == self.worker:
                        del state["claims"][key]
                self._write_state(state)
                self._local = CollectionSchedule(
                    self._specs,
                    self.target,
                    self.limit,
                    records.get(self.worker, []),
                )
        except BaseException:
            self._lease.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            with self._locked():
                state, _ = self._restore()
                for key, claim in list(state["claims"].items()):
                    if claim.get("worker", key) == self.worker:
                        del state["claims"][key]
                self._write_state(state)
        finally:
            self._lease.close()

    @contextmanager
    def _locked(self):
        with (self.state_dir / "schedule.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    @staticmethod
    def _write_atomic(path: Path, text: str) -> None:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=".schedule-", delete=False
        ) as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)

    def _write_state(self, state: dict) -> None:
        self._write_atomic(self.state_dir / "state.json", json.dumps(state) + "\n")

    def _restore(self) -> tuple[dict, dict[str, list[dict]]]:
        path = self.state_dir / "state.json"
        state = (
            json.loads(path.read_text())
            if path.exists()
            else {"claims": {}, "next_trial": {}}
        )
        records = {}
        committed = set()
        for manifest in sorted(
            self.directory.glob("workers/*/episodes/manifest.jsonl")
        ):
            owner = manifest.parents[1].name.removeprefix("worker-")
            rows = [json.loads(line) for line in manifest.read_text().splitlines()]
            records[owner] = rows
            for row in rows:
                committed.add(row.get("collection_claim"))
                task = str(collection_task_key(row["spec"]))
                state["next_trial"][task] = max(
                    state["next_trial"].get(task, 0),
                    row.get("collection_attempt", -1) + 1,
                )
        for key, claim in list(state["claims"].items()):
            owner = claim.get("worker", key)
            dead = False
            if owner != self.worker:
                with (self.state_dir / f"worker-{owner}.lock").open("a") as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        dead = True
            if claim["id"] in committed or dead:
                del state["claims"][key]
        return state, records

    def read_records(self) -> list[dict]:
        """Read this worker's completed attempts under the shared commit lock."""
        with self._locked():
            _, records = self._restore()
            return records.get(self.worker, [])

    @property
    def complete(self) -> bool:
        """Whether all collectors have filled the global task quotas."""
        with self._locked():
            _, records = self._restore()
            return CollectionSchedule(
                self._specs,
                self.target,
                self.limit,
                [row for rows in records.values() for row in rows],
            ).complete

    def next_spec(
        self, reservation: int | None = None, *, wait: bool = True
    ) -> dict[str, Any] | None:
        """Claim one reset; optionally return immediately when slots are reserved."""
        key = self.worker if reservation is None else f"{self.worker}:{reservation}"
        while True:
            with self._locked():
                state, records = self._restore()
                if key in state["claims"]:
                    raise RuntimeError(
                        "Expected the previous collection claim to be committed"
                    )
                schedule = CollectionSchedule(
                    self._specs,
                    self.target,
                    self.limit,
                    [row for rows in records.values() for row in rows],
                )
                claims = list(state["claims"].values())
                reserved = dict.fromkeys(schedule.specs, 0)
                busy_resets = set()
                for claim in claims:
                    reserved[collection_task_key(claim["spec"])] += 1
                    busy_resets.add(reset_key(claim["spec"]))
                tasks = sorted(
                    schedule.specs,
                    key=lambda task: (
                        schedule.accepted[task] + reserved[task],
                        schedule.attempts[task] + reserved[task],
                        str(task),
                    ),
                )
                for task in tasks:
                    if (
                        schedule.accepted[task] + reserved[task]
                        >= schedule.targets[task]
                        or schedule.attempts[task] + reserved[task] >= self.limit
                    ):
                        continue
                    specs = schedule.specs[task]
                    cursor = state["next_trial"].get(str(task), 0)
                    for offset in range(len(specs)):
                        attempt = cursor + offset
                        spec = specs[attempt % len(specs)]
                        if reset_key(spec) in busy_resets:
                            continue
                        state["next_trial"][str(task)] = attempt + 1
                        state["claims"][key] = {
                            "worker": self.worker,
                            "id": uuid4().hex,
                            "spec": spec,
                            "attempt": attempt,
                        }
                        self._write_state(state)
                        return spec
                self._write_state(state)
                if schedule.complete:
                    return None
                if not claims:
                    missing = {
                        task: schedule.targets[task] - count
                        for task, count in schedule.accepted.items()
                        if count < schedule.targets[task]
                    }
                    raise RuntimeError(
                        f"Collection attempt limits reached; missing successes: {missing}"
                    )
            if not wait:
                return None
            time.sleep(0.2)

    def record(self, row: dict[str, Any], reservation: int | None = None) -> None:
        """Atomically commit one attempt, then release its quota reservation."""
        with self._locked():
            state, records = self._restore()
            key = self.worker if reservation is None else f"{self.worker}:{reservation}"
            claim = state["claims"][key]
            if reset_key(claim["spec"]) != reset_key(row["spec"]):
                raise ValueError(
                    "Expected the committed reset to match this worker's claim"
                )
            row.update(
                collection_claim=claim["id"], collection_attempt=claim["attempt"]
            )
            rows = [*records.get(self.worker, []), row]
            self._write_atomic(
                self.manifest, "".join(json.dumps(record) + "\n" for record in rows)
            )
            del state["claims"][key]
            self._write_state(state)
            self._local.record(row)
