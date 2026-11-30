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

"""Run native Swift SFT with process-local compiler caches."""

import os
import runpy
import tempfile
from pathlib import Path


def configure_worker_cache(directory: Path) -> None:
    """Isolate compiler caches while keeping IPC sockets outside their lifetime."""
    # Multiprocessing finalizers run after the compiler-cache directory is removed.
    os.environ["TMPDIR"] = str(directory.parent)
    tempfile.tempdir = None
    for variable, name in {
        "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "TORCH_EXTENSIONS_DIR": "torch-extensions",
        "CUDA_CACHE_PATH": "cuda",
    }.items():
        path = directory / name
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)


def main() -> None:
    """Enter Swift after isolating each rank from shared filesystem caches."""
    rank = os.environ.get("LOCAL_RANK", "0")
    with tempfile.TemporaryDirectory(
        prefix=f"pear-sft-rank-{rank}-",
        dir=os.environ.get("PEAR_DISTILL_LOCAL_TMPDIR", "/tmp"),
    ) as directory:
        configure_worker_cache(Path(directory))
        runpy.run_module("swift.cli.sft", run_name="__main__")


if __name__ == "__main__":
    main()
