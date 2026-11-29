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
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
        InvalidAction,
        parse_action,
    )

    record = json.loads(Path(path).read_text())
    turns = record["turns"]
    terminated = _episode_terminated(record)
    parse_errors = 0
    for turn in turns:
        try:
            parse_action(turn["output_text"] or "", LIBERO_SCHEMA)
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
        parse_action,
        system_prompt,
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
                content = system_prompt(record["spec"]["instruction"], LIBERO_SCHEMA)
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
            parse_action(message["content"], LIBERO_SCHEMA)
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
        self.specs: dict[int, list[dict[str, Any]]] = {}
        seen = set()
        for spec in specs:
            key = reset_key(spec)
            if key not in seen:
                self.specs.setdefault(spec["task_id"], []).append(spec)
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

    def record(self, row: dict[str, Any]) -> None:
        """Count a committed attempt, including failures and rejected successes."""
        task = row["spec"]["task_id"]
        if task not in self.specs:
            raise ValueError(f"Unexpected task {task} in collection manifest")
        self.attempts[task] += 1
        self.accepted[task] += int(row["accepted"])
        if self.accepted[task] > self.target:
            raise ValueError(f"Task {task} exceeds its accepted episode target")
        self.position += 1

    def next_spec(self) -> dict[str, Any] | None:
        """Return the next reset; stop at quotas or fail with explicit deficits."""
        tasks = list(self.specs)
        for offset in range(len(tasks)):
            task = tasks[(self.position + offset) % len(tasks)]
            if self.accepted[task] >= self.target or self.attempts[task] >= self.limit:
                continue
            return self.specs[task][self.attempts[task] % len(self.specs[task])]
        missing = {
            task: self.target - count
            for task, count in self.accepted.items()
            if count < self.target
        }
        if missing:
            raise RuntimeError(
                f"Collection attempt limits reached; missing successes: {missing}"
            )
        return None
