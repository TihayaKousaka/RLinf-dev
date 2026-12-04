# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure OpenPI state anchors on a saved, pre-update SFT rollout batch."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from rlinf.algorithms.diffusion.art import (
    art_scalar_covariance,
    sample_art_anchor_noise,
)
from rlinf.scheduler.worker.worker import Worker
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_utils import compute_loss_mask

if TYPE_CHECKING:
    from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL

logger = get_logger()


def select_probe_rows(batch: dict, *, group_size: int, num_states: int) -> dict:
    """Select complete reset groups spread across valid trajectory decisions.

    Args:
        batch: Unflattened ART rollout with rewards, dones, and forward inputs.
        group_size: Number of episodes sharing an initial state.
        num_states: Maximum number of states; rounded down to complete groups.

    Returns:
        Selected replay inputs, endpoint actions, returns, masks, and row/group IDs.
    """
    inputs = batch["forward_inputs"]
    endpoints = inputs["art_endpoint"]
    decisions, episodes = endpoints.shape[:2]
    action_mask, _ = compute_loss_mask(batch["dones"])
    episode_returns = torch.where(action_mask, batch["rewards"], 0.0).sum((0, 2))
    if batch.get("loss_mask") is not None:
        action_mask = action_mask & batch["loss_mask"]
    valid = action_mask.any(-1).reshape(-1, group_size).sum(-1) >= 2
    candidates = valid.nonzero().flatten()
    count = min(num_states // group_size, len(candidates))
    if count == 0:
        raise ValueError("Anchor probing requires at least one valid complete group.")
    positions = torch.linspace(0, len(candidates) - 1, count).round().long()
    groups = candidates[positions]
    rows = (groups[:, None] * group_size + torch.arange(group_size)).flatten()
    replay = {
        key: value.flatten(0, 1)[rows]
        for key, value in inputs.items()
        if torch.is_tensor(value)
        and tuple(value.shape[:2]) == (decisions, episodes)
        and not key.startswith("art_")
    }
    return {
        "forward_inputs": replay,
        "endpoints": endpoints.flatten(0, 1)[rows],
        "returns": episode_returns[rows % episodes],
        "mask": action_mask.flatten(0, 1)[rows],
        "rows": rows,
        "groups": torch.arange(count).repeat_interleave(group_size),
    }


def anchor_errors(
    estimate: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Return per-state MSE over valid executed coordinates.

    Args:
        estimate: Candidate anchors shaped ``[states, chunk, dimensions]``.
        reference: Independent reference anchors with the same shape.
        mask: Valid executed positions shaped ``[states, chunk]``.

    Returns:
        Mean squared error for each state, with zero for fully masked states.
    """
    weight = mask[..., None].expand_as(estimate)
    squared = torch.where(weight, (estimate.float() - reference.float()).square(), 0.0)
    return squared.sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)


@torch.no_grad()
def _anchors(
    model: Pi0RL,
    selected: dict,
    noises: dict[tuple[int, int], torch.Tensor],
    *,
    batch_size: int,
    pair_block_size: int,
) -> dict[tuple[int, int], torch.Tensor]:
    parts = {key: [] for key in noises}
    inputs = selected["forward_inputs"]
    for start in range(0, len(selected["rows"]), batch_size):
        observation = model._observation_from_forward_inputs(
            {key: value[start : start + batch_size] for key, value in inputs.items()}
        )
        _, prefix_mask, cache = model.build_prefix_cache(observation)
        for key, noise in noises.items():
            total = None
            for begin in range(0, len(noise), pair_block_size):
                block = noise[begin : begin + pair_block_size]
                anchor = model._art_anchor(
                    observation, block, cache, prefix_mask
                ).float()
                weighted = anchor * len(block)
                total = weighted if total is None else total + weighted
            parts[key].append((total / len(noise)).cpu())
    return {key: torch.cat(values) for key, values in parts.items()}


def _guidance(selected: dict, anchors: torch.Tensor, algorithm: dict) -> dict:
    defaults = {
        "art_covariance_reduction": "unbiased",
        "art_direction_mode": "normalized_aggregate",
        "art_scale_mode": "unit_normalized_covariance",
        "art_guidance_gain": 1.0,
        "art_zero_signal_mode": "exact",
        "art_zero_signal_atol": 0.0,
        "art_eps": 1e-5,
    }
    options = {
        (
            "reduction"
            if key == "art_covariance_reduction"
            else key.removeprefix("art_")
        ): algorithm.get(key, default)
        for key, default in defaults.items()
    }
    return art_scalar_covariance(
        selected["endpoints"] - anchors,
        selected["returns"],
        selected["groups"],
        int(selected["groups"].max()) + 1,
        coordinate_mask=selected["mask"][..., None],
        **options,
    )


@torch.no_grad()
def time_anchor_predictions(
    model: Pi0RL,
    selected: dict,
    *,
    pairs: list[int],
    batch_size: int,
    repeats: int,
    seed: int,
) -> list[dict]:
    """Time cached anchors and model predictions with synchronized accelerator work.

    Args:
        model: Frozen OpenPI ART policy.
        selected: Replay rows returned by ``select_probe_rows``.
        pairs: Antithetic pair counts to compare.
        batch_size: Maximum states per timed prediction.
        repeats: Measured repetitions after two warmup repetitions.
        seed: Reference-noise seed and timing-order seed.

    Returns:
        Per-repetition latency and peak-memory records for both stages.
    """
    platform = Worker.torch_platform
    observation = model._observation_from_forward_inputs(
        {key: value[:batch_size] for key, value in selected["forward_inputs"].items()}
    )
    _, prefix_mask, cache = model.build_prefix_cache(observation)
    shape = (model.action_horizon, model.model_action_dim)
    noises = {k: sample_art_anchor_noise(shape, num_pairs=k, seed=seed) for k in pairs}
    action_noise = (
        sample_art_anchor_noise(shape, num_pairs=1, seed=seed + 99)[0]
        .expand(observation.state.shape[0], -1, -1)
        .to(model.device)
    )
    records = []
    for repeat in range(-2, repeats):
        order = torch.randperm(
            len(pairs), generator=torch.Generator().manual_seed(seed + repeat)
        ).tolist()
        for index in order:
            k = pairs[index]
            for stage in ("cached_anchor", "model_predict"):
                if model.device.type != "cpu":
                    platform.synchronize()
                    platform.reset_peak_memory_stats()
                start = time.perf_counter()
                if stage == "cached_anchor":
                    result = model._art_anchor(
                        observation, noises[k], cache, prefix_mask
                    )
                else:
                    result = model._predict_train(
                        observation,
                        noise=action_noise,
                        rng=None,
                        compute_values=False,
                        art_anchor_noise=noises[k],
                    )
                if model.device.type != "cpu":
                    platform.synchronize()
                elapsed = 1000 * (time.perf_counter() - start)
                if repeat >= 0:
                    records.append(
                        {
                            "pairs": k,
                            "repeat": repeat,
                            "stage": stage,
                            "batch_size": observation.state.shape[0],
                            "milliseconds": elapsed,
                            "peak_allocated_bytes": platform.max_memory_allocated()
                            if model.device.type != "cpu"
                            else 0,
                        }
                    )
                del result
    return records


@torch.no_grad()
def run_probe(
    model: Pi0RL,
    batch: dict,
    algorithm: dict,
    *,
    num_states: int,
    banks: int,
    reference_pairs: int,
    batch_size: int,
    pair_block_size: int,
    timing_batch_size: int,
    timing_repeats: int,
    seed: int,
) -> tuple[dict, list[dict], list[dict]]:
    """Compare nested antithetic estimates against two independent reference banks.

    Args:
        model: Frozen OpenPI ART policy.
        batch: Pre-update SFT rollout batch.
        algorithm: ART grouping and covariance settings.
        num_states: Maximum selected states, rounded down to complete groups.
        banks: Number of independent candidate-noise banks.
        reference_pairs: Antithetic pairs in each independent reference bank.
        batch_size: States per error-estimation microbatch.
        pair_block_size: Maximum pairs per reference forward pass.
        timing_batch_size: Maximum states per timed prediction.
        timing_repeats: Measured repetitions after warmup.
        seed: Candidate-noise seed and timing-order seed.

    Returns:
        Aggregate summary, per-state errors, and latency records.
    """
    selected = select_probe_rows(
        batch, group_size=algorithm["group_size"], num_states=num_states
    )
    shape = (model.action_horizon, model.model_action_dim)
    noises = {
        (-bank, reference_pairs): sample_art_anchor_noise(
            shape, num_pairs=reference_pairs, seed=seed + offset
        )
        for bank, offset in ((1, 10_000_019), (2, 20_000_033))
    }
    noises.update(
        {
            (bank, k): sample_art_anchor_noise(
                shape, num_pairs=k, seed=seed + bank * 1_000_033
            )
            for bank in range(banks)
            for k in (1, 2, 4)
        }
    )
    estimates = _anchors(
        model, selected, noises, batch_size=batch_size, pair_block_size=pair_block_size
    )
    references = [estimates[(-bank, reference_pairs)] for bank in (1, 2)]
    floor = 0.5 * anchor_errors(references[0], references[1], selected["mask"])
    reference_guidance = _guidance(selected, references[0], algorithm)
    records, direction_records = [], []
    for bank in range(banks):
        for k in (1, 2, 4):
            estimate = estimates[(bank, k)]
            mse = anchor_errors(estimate, references[0], selected["mask"])
            guidance = _guidance(selected, estimate, algorithm)
            active = guidance["group_active"] & reference_guidance["group_active"]
            cosine = F.cosine_similarity(
                guidance["group_directions"][active].flatten(1),
                reference_guidance["group_directions"][active].flatten(1),
                dim=1,
            )
            direction_records.append(
                {
                    "pairs": k,
                    "bank": bank,
                    "active_groups": int(active.sum()),
                    "direction_cosine": float(cosine.mean())
                    if cosine.numel()
                    else None,
                }
            )
            for state, row in enumerate(selected["rows"].tolist()):
                if not selected["mask"][state].any():
                    continue
                record = {
                    "pairs": k,
                    "bank": bank,
                    "row": row,
                    "mse": mse[state].item(),
                    "reference_mse_floor": floor[state].item(),
                }
                for name, begin, end in (
                    ("translation", 0, 3),
                    ("rotation", 3, 6),
                    ("gripper", 6, 7),
                ):
                    record[name + "_mse"] = anchor_errors(
                        estimate[state : state + 1, :, begin:end],
                        references[0][state : state + 1, :, begin:end],
                        selected["mask"][state : state + 1],
                    ).item()
                records.append(record)
    timings = time_anchor_predictions(
        model,
        selected,
        pairs=[1, 2, 4],
        batch_size=timing_batch_size,
        repeats=timing_repeats,
        seed=seed,
    )
    summary = {
        "states": len(selected["rows"]),
        "banks": banks,
        "reference_pairs": reference_pairs,
        "reference_mse_floor": float(floor[selected["mask"].any(-1)].mean()),
        "direction_comparisons": direction_records,
        "pairs": {},
    }
    for k in (1, 2, 4):
        mse = (
            torch.tensor([row["mse"] for row in records if row["pairs"] == k])
            .mean()
            .item()
        )
        item = {
            "mse": mse,
            "mse_minus_reference_floor": mse - summary["reference_mse_floor"],
        }
        for stage in ("cached_anchor", "model_predict"):
            values = torch.tensor(
                [
                    row["milliseconds"]
                    for row in timings
                    if row["pairs"] == k and row["stage"] == stage
                ]
            )
            item[stage + "_median_ms"] = values.median().item()
            item[stage + "_p90_ms"] = values.quantile(0.9).item()
        summary["pairs"][k] = item
    baseline = summary["pairs"][1]
    for item in summary["pairs"].values():
        item["mse_ratio_to_k1"] = item["mse"] / max(baseline["mse"], 1e-12)
        item["model_predict_overhead"] = (
            item["model_predict_median_ms"] / baseline["model_predict_median_ms"] - 1
        )
    return summary, records, timings


def main() -> None:
    """Load a trusted pre-update batch, freeze its SFT model, and write probe data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-path")
    for name, default in (
        ("states", 64),
        ("banks", 8),
        ("reference-pairs", 32),
        ("batch-size", 8),
        ("pair-block-size", 4),
        ("timing-batch-size", 32),
        ("timing-repeats", 10),
        ("seed", 42),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, int) and key != "seed" and value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    payload = torch.load(args.batch, map_location="cpu", weights_only=True)
    if payload["policy_version"] != 0:
        parser.error(
            "Expected policy_version=0 so the saved observations match SFT weights"
        )
    from rlinf.models.embodiment.openpi import get_model

    cfg = OmegaConf.create(payload["model_cfg"])
    if args.model_path:
        cfg.model_path = args.model_path
    model = get_model(cfg).to(Worker.torch_platform.current_device()).eval()
    model.requires_grad_(False)
    start = time.perf_counter()
    summary, errors, timings = run_probe(
        model,
        payload["rollout_batch"],
        payload["algorithm_cfg"],
        num_states=args.states,
        banks=args.banks,
        reference_pairs=args.reference_pairs,
        batch_size=args.batch_size,
        pair_block_size=args.pair_block_size,
        timing_batch_size=args.timing_batch_size,
        timing_repeats=args.timing_repeats,
        seed=args.seed,
    )
    summary.update(
        seed=args.seed,
        batch_size=args.batch_size,
        pair_block_size=args.pair_block_size,
        timing_batch_size=args.timing_batch_size,
        timing_repeats=args.timing_repeats,
        suite=payload["suite"],
        task_ids=payload["task_ids"],
        model_path=str(cfg.model_path),
        num_steps=model.num_steps,
        model_action_horizon=model.action_horizon,
        elapsed_seconds=time.perf_counter() - start,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, records in (("errors", errors), ("timings", timings)):
        with (args.output / (name + ".csv")).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    logger.info("Anchor probe complete: %s", args.output / "summary.json")


if __name__ == "__main__":
    main()
