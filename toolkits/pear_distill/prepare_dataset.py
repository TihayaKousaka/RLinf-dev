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

"""Select successful full sessions and split by reset, never by turn."""

import argparse
import json
from collections import Counter
from pathlib import Path

from rlinf.data.embodied_distillation import episode_to_sample, validation_reset
from rlinf.utils.logging import get_logger

logger = get_logger()


def main() -> None:
    """Prepare Swift JSONL plus an explicit rejection report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--accepted-only",
        action="store_true",
        help="Read only explicitly accepted rows from recursive collector manifests",
    )
    args = parser.parse_args()
    if not 0 <= args.validation_fraction < 1:
        parser.error("--validation-fraction must be in [0, 1)")
    args.output.mkdir(parents=True, exist_ok=True)
    counts, rejected = Counter(), []
    if args.accepted_only:
        paths = []
        for manifest in sorted(args.episodes.rglob("manifest.jsonl")):
            for line in manifest.read_text().splitlines():
                row = json.loads(line)
                if row.get("accepted") is True:
                    paths.append(Path(row["episode"]))
        if len(paths) != len(set(paths)):
            raise ValueError(
                "Collector manifests contain duplicate accepted episode paths"
            )
    else:
        paths = sorted(args.episodes.glob("episode-*/episode.json"))
    with (
        (args.output / "train.jsonl").open("w") as train,
        (args.output / "val.jsonl").open("w") as val,
    ):
        for path in paths:
            counts["raw"] += 1
            try:
                sample = episode_to_sample(path)
            except ValueError as exc:
                rejected.append({"episode": str(path), "reason": str(exc)})
                counts["rejected"] += 1
                continue
            split = (
                "val"
                if validation_reset(
                    sample["metadata"]["spec"], args.validation_fraction, args.seed
                )
                else "train"
            )
            (val if split == "val" else train).write(
                json.dumps(sample, ensure_ascii=False) + "\n"
            )
            counts[split] += 1
    report = {
        "counts": dict(counts),
        "rejected": rejected,
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
    }
    (args.output / "prepare_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    logger.info("Dataset preparation: %s", report["counts"])
    if not counts["train"]:
        raise SystemExit(
            "No successful training episodes; inspect prepare_report.json before collecting more"
        )


if __name__ == "__main__":
    main()
