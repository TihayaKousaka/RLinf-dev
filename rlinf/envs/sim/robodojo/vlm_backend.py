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

"""Isolated RoboDojo episodes with a main-thread Isaac application per process."""

from __future__ import annotations

import argparse
import base64
import io
import multiprocessing
import os
import signal
import subprocess
import sys
import traceback
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any
from uuid import uuid4


class RoboDojoEpisodeBackend:
    """Own one simulator subprocess, independent of the teacher's Torch stack."""

    def __init__(
        self,
        spec: dict[str, Any],
        *,
        python: str,
        assets_root: str,
        log_dir: str,
        render_gpu: int,
        library_path: str = "",
        timeout_s: float = 660,
        max_episode_steps: int = 700,
    ) -> None:
        self.spec = dict(spec)
        self.python = str(Path(python).expanduser().absolute())
        self.assets_root = str(Path(assets_root).resolve())
        self.log_path = Path(log_dir) / f"robodojo-{uuid4().hex}.log"
        self.render_gpu = render_gpu
        self.library_path = library_path
        self.timeout_s = timeout_s
        self.max_episode_steps = max_episode_steps
        self.process: subprocess.Popen | None = None
        self.connection: Connection | None = None

    def open(self) -> dict[str, Any]:
        """Start the isolated runtime and return the saved layout's initial observation."""
        if not Path(self.python).is_file():
            raise ValueError(f"Expected an installed simulator Python at {self.python}")
        if not (Path(self.assets_root) / "Assets").is_dir():
            raise ValueError(f"Expected RoboDojo Assets/ under {self.assets_root}")
        from rlinf.envs.sim.robodojo.assets import prepare_curobo_configs

        prepare_curobo_configs(self.assets_root)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        working_dir = self.log_path.with_suffix("")
        working_dir.mkdir()
        cache = self.log_path.parent / "cache"
        parent, child = multiprocessing.Pipe()
        self.connection = parent
        env = os.environ.copy()
        env.update(
            ROBODOJO_ASSETS_ROOT=self.assets_root,
            OMNI_KIT_ACCEPT_EULA="YES",
            PYTHONPATH=str(Path(__file__).resolve().parents[4]),
            PYTHONUNBUFFERED="1",
            LD_LIBRARY_PATH=self.library_path,
            XDG_CACHE_HOME=str(cache),
            XDG_DATA_HOME=str(cache / "data"),
            TORCH_EXTENSIONS_DIR=str(cache / "torch"),
            CUDA_CACHE_PATH=str(cache / "cuda"),
            TRITON_CACHE_DIR=str(cache / "triton"),
            NUMBA_CACHE_DIR=str(cache / "numba"),
        )
        try:
            with self.log_path.open("ab") as log:
                self.process = subprocess.Popen(
                    [
                        self.python,
                        "-m",
                        "rlinf.envs.sim.robodojo.vlm_backend",
                        "--connection-fd",
                        str(child.fileno()),
                    ],
                    pass_fds=(child.fileno(),),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    cwd=working_dir,
                    start_new_session=True,
                )
            child.close()
            return self._call(
                "open", (self.spec, self.max_episode_steps, self.render_gpu)
            )
        except BaseException:
            child.close()
            self.close()
            raise

    def reset(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Reuse the same task scene for another saved layout."""
        if spec["task_name"] != self.spec["task_name"]:
            raise ValueError("Expected a reused RoboDojo process to retain its task")
        self.spec = dict(spec)
        return self._call("reset", spec)

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute a validated relative dual-arm action."""
        from rlinf.envs.sim.robodojo.vlm_action import validate_action

        validate_action(action)
        return self._call("step", action)

    def _call(self, operation: str, args: Any) -> dict[str, Any]:
        self.connection.send((operation, args))
        if not self.connection.poll(self.timeout_s):
            raise TimeoutError(
                f"RoboDojo {operation} exceeded {self.timeout_s}s; see {self.log_path}"
            )
        try:
            success, result = self.connection.recv()
        except EOFError as exc:
            raise RuntimeError(
                f"RoboDojo process exited during {operation}; see {self.log_path}"
            ) from exc
        if not success:
            raise RuntimeError(
                f"RoboDojo {operation} failed: {result}; see {self.log_path}"
            )
        return result

    def close(self) -> None:
        """Close or terminate only this backend's process, idempotently."""
        process, self.process = self.process, None
        connection, self.connection = self.connection, None
        if connection is not None:
            try:
                if process is not None and process.poll() is None:
                    connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
            finally:
                connection.close()
        if process is None:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()


class _RoboDojoScene:
    """Own the native scene and controller on the subprocess's main thread."""

    def __init__(
        self, spec: dict[str, Any], max_episode_steps: int, render_gpu: int
    ) -> None:
        from robodojo_runtime.bridge import NativeEnv

        if int(spec["layout_set"]) != 0:
            raise ValueError("The installed native bridge supports saved layout set 0")
        sys.argv.extend(("--portable-root", str(Path.cwd())))
        self.native = NativeEnv(
            {
                "task_name": spec["task_name"],
                "env_cfg_type": spec["config_name"],
                "headless": True,
                "cuda_device": 0,
                "max_episode_steps": max_episode_steps,
                "random": False,
                "kit_args": (
                    f"--/renderer/activeGpu={render_gpu} "
                    "--/renderer/multiGpu/enabled=false "
                    "--/plugins/carb.tasking.plugin/threadCount=4 "
                    "--/plugins/omni.tbb.globalcontrol/maxThreadCount=4 "
                ),
            }
        )
        self.step_limit = min(self.native.env.step_lim, max_episode_steps)
        self.controller = None
        self.instruction = ""

    def reset(self, spec: dict[str, Any]) -> dict[str, Any]:
        from rlinf.envs.sim.robodojo.vlm_controller import RoboDojoVLMController

        self.native.reset(int(spec["layout_id"]))
        observation = self.native.get_native_obs()
        self.instruction = observation["instruction"]
        self.controller = RoboDojoVLMController(self.native, observation)
        return self._observation(observation)

    def step(self, action: dict[str, Any]) -> dict[str, Any]:
        from rlinf.envs.sim.robodojo.vlm_action import execute_action

        execute_action(action, self.controller)
        return self._observation(
            None if self.controller.done else self.native.get_native_obs()
        )

    def _observation(self, observation: dict[str, Any] | None) -> dict[str, Any]:
        from PIL import Image

        images = []
        if observation is not None:
            for camera in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
                buffer = io.BytesIO()
                Image.fromarray(observation["vision"][camera]["color"]).convert(
                    "RGB"
                ).save(buffer, format="PNG")
                images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
        return {
            "state": None if self.controller.done else self.controller.state(),
            "image_data": images,
            "instruction": self.instruction,
            "done": self.controller.done,
            "success": self.controller.success,
            "reward": float(self.controller.success),
            "native_budget": max(
                0, self.step_limit - self.native.env.take_action_cnt[0]
            ),
        }

    def close(self) -> None:
        self.native.close()


def serve(connection: Connection) -> None:
    """Serve one owned scene over a private inherited connection."""
    scene = None
    try:
        while True:
            operation, args = connection.recv()
            if operation == "close":
                break
            try:
                if operation == "open":
                    spec, max_steps, render_gpu = args
                    scene = _RoboDojoScene(spec, max_steps, render_gpu)
                    result = scene.reset(spec)
                elif operation == "reset":
                    result = scene.reset(args)
                elif operation == "step":
                    result = scene.step(args)
                else:
                    raise ValueError(
                        f"Expected open/reset/step/close, found {operation}"
                    )
                connection.send((True, result))
            except Exception:
                connection.send((False, traceback.format_exc()))
    except EOFError:
        pass
    finally:
        try:
            if scene is not None:
                scene.close()
        finally:
            connection.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection-fd", type=int, required=True)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    serve(Connection(args.connection_fd))
