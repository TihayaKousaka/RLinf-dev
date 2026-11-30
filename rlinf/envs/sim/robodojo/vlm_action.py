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

"""RoboDojo dual-arm JSON action schema for a VLM policy.

Task enumeration and validation do not import the optional simulator stack.
"""

from __future__ import annotations

from typing import Any

from rlinf.models.embodiment.qwen_vlm.protocol import (
    ROBODOJO_SCHEMA,
    check_action,
)

SCHEMA = ROBODOJO_SCHEMA


def build_task_specs(
    tasks: list[str],
    layout_ids: list[int],
    *,
    config_name: str = "arx_x5",
    layout_set: int = 0,
) -> list[dict[str, Any]]:
    """Describe saved RoboDojo layouts without importing the simulator."""
    if (
        not tasks
        or not layout_ids
        or layout_set != 0
        or any(int(i) < 0 for i in layout_ids)
    ):
        raise ValueError(
            "Expected task names, nonnegative layout IDs, and saved layout set 0"
        )
    return [
        {
            "embodiment": "robodojo",
            "task_suite_name": "robodojo",
            "task_id": task,
            "task_name": task,
            "config_name": config_name,
            "layout_set": layout_set,
            "layout_id": int(layout_id),
            "trial_id": f"{layout_set}:{layout_id}",
            "reset_state_id": f"{task}:{layout_set}:{layout_id}",
            "instruction": "",
        }
        for task in tasks
        for layout_id in layout_ids
    ]


def validate_action(action: dict[str, Any]) -> dict[str, Any]:
    """Validate one dual-arm relative action and return it unchanged."""
    check_action(action, SCHEMA)
    return action


def execute_action(action: dict[str, Any], controller: Any) -> str:
    """Execute relative dual-arm changes through the scene's native controller."""
    validate_action(action)
    return controller.move(action)
