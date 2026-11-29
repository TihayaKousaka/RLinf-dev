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

"""Audit student Swift tokens and masks against the native incremental protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rlinf.data.embodied_distillation import EncodingAuditor
from rlinf.utils.logging import get_logger

logger = get_logger()


def main() -> None:
    """Fail before SFT if templates, multimodal lengths, or loss masks differ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=16384)
    args = parser.parse_args()
    auditor = EncodingAuditor(args.model, args.max_length)
    rows = []
    for line in args.dataset.read_text().splitlines():
        sample = json.loads(line)
        row = auditor.audit(sample)
        rows.append(row)
        logger.info("Encoding audit: %s", row)
    report = {
        "model": args.model,
        "max_length": args.max_length,
        "samples": rows,
        "passed": bool(rows) and all(row["passed"] for row in rows),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        raise SystemExit(
            "Student encoding audit failed; see report. SFT must not start."
        )


if __name__ == "__main__":
    main()
