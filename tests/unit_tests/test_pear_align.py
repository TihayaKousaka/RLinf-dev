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

"""Alignment and integration checks for unified PEAR VLM-as-Policy training."""

import asyncio
import base64
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.algorithms.pear_objective import (
    compact_episode_sequence_batch,
    count_valid_sequence_tokens,
    dapo_group_mask,
    fill_dapo_groups,
    keep_last_valid_step,
    pear_reinforce_loss,
)
from rlinf.envs.sim.libero.utils import _aggregated_libero_benchmark
from rlinf.models.embodiment.qwen_vlm.conversation import (
    IncrementalEpisodeTokens,
    assistant_positions,
)
from rlinf.models.embodiment.qwen_vlm.protocol import (
    LIBERO_SCHEMA,
    ROBODOJO_SCHEMA,
    build_user_content,
    cameras_for_schema,
    chat_template_kwargs,
    mirror_instruction,
    native_step_budget,
    reset_wait_steps,
)


def _chat_template_path() -> Path:
    configured = os.environ.get("QWEN38_CHAT_TEMPLATE")
    candidates = [
        Path(configured) if configured else None,
        Path("/mnt/public/guozhen/models/Qwen/Qwen3.8-27B/chat_template.jinja"),
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path
    pytest.skip("Qwen3.8 chat_template.jinja is not available")


def _render_template(path: Path, **kwargs) -> str:
    from jinja2 import Environment

    source = path.read_text()
    source = source.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")

    def raise_exception(message):
        raise RuntimeError(message)

    environment = Environment(autoescape=False)
    environment.globals["raise_exception"] = raise_exception
    template = environment.from_string(source)
    return template.render(
        messages=[{"role": "user", "content": "move the left mug"}],
        add_generation_prompt=True,
        **kwargs,
    )


def _tiny_png_b64() -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(12, 34, 56)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_qwen38_template_defaults_to_xhigh_and_requests_pass_it():
    path = _chat_template_path()
    omitted = _render_template(path)
    explicit = _render_template(path, **chat_template_kwargs())
    low = _render_template(path, enable_thinking=True, reasoning_effort="low")
    disabled = _render_template(path, enable_thinking=False)
    assert "Reasoning effort is set to xhigh" in omitted
    assert "Reasoning effort is set to xhigh" in explicit
    assert "Reasoning effort is set to low" in low
    assert "Reasoning effort is set to xhigh" not in low
    assert "Reasoning effort" not in disabled
    assert chat_template_kwargs() == {
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
    }
    with pytest.raises(ValueError):
        chat_template_kwargs("max")


def test_libero_instruction_budget_and_reset_match_pear():
    text = "pick up the left bowl and place it on the right plate"
    assert mirror_instruction(text) == (
        "pick up the right bowl and place it on the left plate"
    )
    assert mirror_instruction("leftover rice") == "leftover rice"
    assert native_step_budget("libero_spatial") == 220
    assert native_step_budget("libero_object") == 280
    assert native_step_budget("libero_goal") == 300
    assert native_step_budget("libero_10") == 520
    assert reset_wait_steps(True) == 10
    assert reset_wait_steps(False) == 15
    assert reset_wait_steps(True, 7) == 7


def test_gso_benchmark_keeps_each_suite_budget():
    class BaseBenchmark:
        def __init__(self, task_order_index=0):
            self.task_order_index = task_order_index

    fake_benchmark = SimpleNamespace(
        BENCHMARK_MAPPING={},
        task_maps={
            "libero_goal": {"g0": SimpleNamespace(language="goal task")},
            "libero_spatial": {"s0": SimpleNamespace(language="spatial task")},
            "libero_object": {"o0": SimpleNamespace(language="object task")},
        },
    )
    suite_cls = _aggregated_libero_benchmark(
        fake_benchmark,
        BaseBenchmark,
        "libero_gso",
        ("libero_goal", "libero_spatial", "libero_object"),
    )
    suite = suite_cls()
    assert suite.n_tasks == 3
    assert [native_step_budget(name) for name in suite.task_suite_names] == [
        300,
        220,
        280,
    ]


def test_one_episode_then_two_optimizer_steps():
    sequence = [1, 2, 10, 11, 3, 4, 20, 21]
    assert assistant_positions(sequence, [[10, 11], [20, 21]]) == [2, 3, 6, 7]
    loss_mask = torch.tensor([[[1.0], [1.0]], [[1.0], [0.0]], [[0.0], [0.0]]])
    kept = keep_last_valid_step(loss_mask)
    assert kept[:, 0, 0].tolist() == [0.0, 1.0, 0.0]
    assert kept[:, 1, 0].tolist() == [1.0, 0.0, 0.0]


def test_dapo_drops_constant_groups_and_fills_to_target():
    rewards = torch.tensor(
        [
            [[0.0], [0.0], [1.0], [1.0], [0.0], [1.0]],
        ]
    )
    keep, metrics = dapo_group_mask(rewards, group_size=2)
    assert keep.tolist() == [False, False, False, False, True, True]
    assert metrics["dapo/kept_groups"] == 1.0
    assert metrics["dapo/dropped_groups"] == 2.0

    batches = iter(
        [
            torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
            torch.tensor([[0.0, 1.0], [1.0, 1.0]]),
            torch.tensor([[1.0, 0.0]]),
        ]
    )
    filled = fill_dapo_groups(2, 2, lambda: next(batches), max_batches=3)
    assert filled.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_chunked_head_matches_the_full_logits_and_spans_chunks():
    from rlinf.models.embodiment.qwen_vlm.fp32_head import (
        Fp32HeadLogProbs,
        response_logprobs_from_hidden,
    )

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden = torch.randn(10, 8, device=device, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(13, 8, device=device, dtype=torch.float32, requires_grad=True)
    ids = torch.randint(0, 13, (10, 1), device=device)
    Fp32HeadLogProbs.CHUNK_ROWS = 3
    try:
        log_probs, entropy = Fp32HeadLogProbs.apply(hidden, weight, ids, 1.0)
        reference_hidden = hidden.detach().requires_grad_(True)
        reference_weight = weight.detach().requires_grad_(True)
        full = reference_hidden @ reference_weight.t()
        normalizer = torch.logsumexp(full, dim=-1)
        expected = full.gather(1, ids) - normalizer[:, None]
        log_p = full - normalizer[:, None]
        expected_entropy = -(log_p.exp() * log_p).sum(-1)
        torch.testing.assert_close(log_probs, expected)
        torch.testing.assert_close(entropy, expected_entropy)
        (log_probs.sum() + entropy.sum()).backward()
        (expected.sum() + expected_entropy.sum()).backward()
        torch.testing.assert_close(hidden.grad, reference_hidden.grad)
        torch.testing.assert_close(weight.grad, reference_weight.grad)
    finally:
        Fp32HeadLogProbs.CHUNK_ROWS = 4096

    sequence = torch.randn(
        1, 6, 8, device=device, dtype=torch.bfloat16, requires_grad=True
    )
    head = torch.randn(13, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    tokens = torch.randint(0, 13, (1, 6), device=device)
    response_index = torch.tensor([[3, 4, 0]], device=device)
    got, got_entropy = response_logprobs_from_hidden(
        sequence, head, tokens, response_index
    )
    assert got[0, 2].item() == 0.0
    assert got_entropy[0, 2].item() == 0.0
    (got[0, 0] + got[0, 1]).backward()
    assert torch.count_nonzero(sequence.grad[:, :2]) == 0
    assert torch.count_nonzero(sequence.grad[:, 2:4]) > 0


def test_user_content_includes_camera_labels_for_libero_and_robodojo():
    state = {"arm": {"x": 1.0}, "gripper": {"width": 8.0}}
    libero_blocks = build_user_content(
        state, ["img_a", "img_w"], cameras_for_schema(LIBERO_SCHEMA)
    )
    assert [b.get("text") for b in libero_blocks if b["type"] == "text"][1:] == [
        "[agentview]",
        "[wrist]",
    ]
    robodojo_blocks = build_user_content(
        state, ["img_h", "img_l", "img_r"], cameras_for_schema(ROBODOJO_SCHEMA)
    )
    assert [b.get("text") for b in robodojo_blocks if b["type"] == "text"][1:] == [
        "[head]",
        "[left_wrist]",
        "[right_wrist]",
    ]


def test_compact_episode_sequence_batch_and_global_token_mean():
    batch = {
        "loss_mask": torch.tensor([[[0.0], [1.0]], [[0.0], [0.0]], [[1.0], [0.0]]]),
        "loss_mask_sum": torch.ones(3, 2, 1),
        "rewards": torch.tensor([[[0.0], [1.0]], [[0.0], [0.0]], [[1.0], [0.0]]]),
        "dones": torch.tensor(
            [[[0.0], [0.0]], [[0.0], [1.0]], [[0.0], [1.0]], [[1.0], [1.0]]]
        ),
        "prev_logprobs": torch.arange(3 * 2 * 4, dtype=torch.float32).view(3, 2, 4),
        "forward_inputs": {
            "input_ids": torch.arange(3 * 2 * 5).view(3, 2, 5),
            "response_mask": torch.tensor(
                [
                    [[True, False, False, False], [True, True, False, False]],
                    [[True, True, False, False], [False, False, False, False]],
                    [[True, True, True, True], [False, False, False, False]],
                ]
            ),
        },
    }
    compacted = compact_episode_sequence_batch(batch)
    assert compacted["prev_logprobs"].shape == (1, 2, 4)
    assert compacted["dones"].shape == (2, 2, 1)
    assert compacted["rewards"][0, :, 0].tolist() == [1.0, 1.0]

    flat = {
        "loss_mask": compacted["loss_mask"].reshape(-1, 1),
        "forward_inputs": {
            "response_mask": compacted["forward_inputs"]["response_mask"].reshape(-1, 4)
        },
    }
    total_tokens = count_valid_sequence_tokens(flat)
    assert total_tokens == 6.0

    lp = torch.tensor(
        [[-0.5, -1.0, -1.5, -2.0], [-0.2, -0.4, 0.0, 0.0]], requires_grad=True
    )
    adv = torch.tensor([[1.0], [-1.0]]).expand_as(lp)
    mask = flat["forward_inputs"]["response_mask"]
    full_loss, _ = pear_reinforce_loss(lp, adv, mask)
    mb0, _ = pear_reinforce_loss(
        lp[:1], adv[:1], mask[:1], global_valid_tokens=total_tokens
    )
    mb1, _ = pear_reinforce_loss(
        lp[1:], adv[1:], mask[1:], global_valid_tokens=total_tokens
    )
    torch.testing.assert_close(mb0 + mb1, full_loss)


def test_score_centering_loss_adds_advantage_times_correction():
    torch.manual_seed(0)
    logprobs = torch.randn(2, 4, requires_grad=True)
    advantages = torch.tensor([[1.5], [-0.5]]).expand_as(logprobs)
    mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
    correction = torch.randn(2, 4, requires_grad=True)
    loss_sc, metrics = pear_reinforce_loss(
        logprobs, advantages, mask, sc_correction=correction
    )
    expected = ((-advantages * logprobs + advantages * correction)[mask]).mean()
    torch.testing.assert_close(loss_sc, expected)
    assert "actor/sc_correction" in metrics


def test_fp32_head_returns_target_and_topk_head_logprobs():
    from rlinf.models.embodiment.qwen_vlm.fp32_head import (
        Fp32HeadLogProbs,
        response_logprobs_and_heads_from_hidden,
    )

    torch.manual_seed(0)
    hidden = torch.randn(1, 5, 6, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(11, 6, dtype=torch.float32, requires_grad=True)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    response_index = torch.tensor([[2, 4, 0]], dtype=torch.long)
    head_ids = torch.tensor([[[3, 7, 9], [5, 0, 2], [0, 1, 2]]], dtype=torch.long)
    Fp32HeadLogProbs.CHUNK_ROWS = 1
    try:
        lp, _ent, head_lp = response_logprobs_and_heads_from_hidden(
            hidden, weight, input_ids, response_index, head_ids
        )
        ref_h = hidden.detach().requires_grad_(True)
        ref_w = weight.detach().requires_grad_(True)
        logits = ref_h[0] @ ref_w.t()
        log_probs_full = torch.log_softmax(logits, dim=-1)
        torch.testing.assert_close(lp[0, 0], log_probs_full[1, 3])
        torch.testing.assert_close(lp[0, 1], log_probs_full[3, 5])
        assert lp[0, 2].item() == 0.0
        torch.testing.assert_close(head_lp[0, 0], log_probs_full[1, head_ids[0, 0]])
        torch.testing.assert_close(head_lp[0, 1], log_probs_full[3, head_ids[0, 1]])
        assert torch.count_nonzero(head_lp[0, 2]) == 0

        (lp.sum() + 0.5 * head_lp.sum()).backward()
        ref_loss = (
            log_probs_full[1, 3]
            + log_probs_full[3, 5]
            + 0.5
            * (
                log_probs_full[1, head_ids[0, 0]].sum()
                + log_probs_full[3, head_ids[0, 1]].sum()
            )
        )
        ref_loss.backward()
        torch.testing.assert_close(hidden.grad, ref_h.grad)
        torch.testing.assert_close(weight.grad, ref_w.grad)
    finally:
        Fp32HeadLogProbs.CHUNK_ROWS = 4096


def test_incremental_episode_tokens_budget_and_topk_extraction():
    from rlinf.workers.rollout.session_server.payload import extract_topk_logprobs

    episode = IncrementalEpisodeTokens(response_budget=10)
    episode.start_episode(
        prompt_text="SYS+U0",
        inputs={
            "input_ids": torch.tensor([[10, 11, 12]]),
            "pixel_values": torch.ones(2, 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        },
    )
    assert episode.remaining_budget() == 10

    token_lps, topk_ids, topk_lps = extract_topk_logprobs(
        {
            "output_token_logprobs": [(-0.2, 20), (-0.3, 21)],
            "output_top_logprobs": [
                [(-0.2, 20), (-1.5, 22)],
                [(-0.3, 21), (-1.2, 23)],
            ],
        },
        [20, 21],
        topk=2,
    )
    episode.append_assistant_response(
        response_ids=[20, 21],
        response_text="A0",
        token_logprobs=token_lps,
        topk_ids=topk_ids,
        topk_logprobs=topk_lps,
    )
    assert episode.response_positions == [3, 4]
    assert episode.remaining_budget() == 8

    fits = episode.append_user_observation(
        delta_text="+U1",
        delta_inputs={
            "input_ids": torch.tensor([[30, 31, 32, 33]]),
            "pixel_values": torch.ones(2, 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "mm_token_type_ids": torch.tensor([[0, 1, 1, 0]]),
        },
    )
    assert fits is True
    assert episode.remaining_budget() == 4
    episode.append_assistant_response(
        response_ids=[40, 41],
        response_text="A1",
        token_logprobs=[-0.1, -0.4],
        topk_ids=[[40, 42], [41, 43]],
        topk_logprobs=[[-0.1, -2.0], [-0.4, -1.8]],
    )
    assert episode.response_positions == [3, 4, 9, 10]
    assert episode.remaining_budget() == 2

    fits_next = episode.append_user_observation(
        delta_text="+U2",
        delta_inputs={
            "input_ids": torch.tensor([[50, 51, 52]]),
            "pixel_values": torch.ones(2, 4),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
        },
    )
    assert fits_next is False
    assert episode.budget_exhausted is True
    sample = episode.build_sample()
    assert sample["input_ids"].tolist() == [10, 11, 12, 20, 21, 30, 31, 32, 33, 40, 41]
    assert sample["response_index"].tolist() == [3, 4, 9, 10]
    assert sample["rollout_topk_ids"].shape == (4, 2)
    assert sample["sampler_head_log_probs"].shape == (4, 2)


def test_fsdp2_fp32_module_matching_and_ulysses_window():
    from rlinf.hybrid_engines.fsdp.ulysses import local_response_window
    from rlinf.hybrid_engines.fsdp.utils import _matches_fp32_module

    assert _matches_fp32_module("model.visual", ("model.visual",))
    assert _matches_fp32_module("model.model.visual.blocks.0", ("model.visual",))
    assert not _matches_fp32_module("model.language_model.layers.0", ("model.visual",))

    response_index = torch.tensor([[2, 4, 6, 8, 0]])
    local_pos_r0, owns_r0 = local_response_window(
        response_index, local_seq_len=4, sp_rank=0
    )
    local_pos_r1, owns_r1 = local_response_window(
        response_index, local_seq_len=4, sp_rank=1
    )
    assert owns_r0.tolist() == [[True, True, False, False, False]]
    assert local_pos_r0[0, :2].tolist() == [1, 3]
    assert owns_r1.tolist() == [[False, False, True, True, False]]
    assert local_pos_r1[0, 2:4].tolist() == [1, 3]


def test_embodied_task_dataset_encodes_specs_for_collate():
    from rlinf.agents.embodied.task_dataset import EmbodiedTaskDataset
    from rlinf.data.datasets.reasoning.collate_fn import collate_fn
    from rlinf.data.schema.reasoning_requests import build_rollout_requests_from_batch

    specs = [
        {
            "embodiment": "libero",
            "task_suite_name": "libero_gso",
            "source_suite": "libero_goal",
            "task_id": 0,
            "trial_id": 0,
            "reset_state_id": 0,
            "instruction": "open the drawer",
        }
    ]
    dataset = EmbodiedTaskDataset(specs=specs, min_size=4)
    assert len(dataset) == 4
    batch = collate_fn([dataset[i] for i in range(4)])
    requests = build_rollout_requests_from_batch(batch, group_size=8, split_size=2)
    assert len(requests) == 2
    assert requests[0].n == 8
    decoded = json.loads(requests[0].answers[0])
    assert decoded["task_suite_name"] == "libero_gso"
    assert decoded["instruction"] == "open the drawer"


def test_embodied_env_tool_worker_session_lifecycle():
    from rlinf.agents.embodied.env_tool_worker import EmbodiedEnvToolWorker
    from rlinf.agents.tool_call.schema import ToolChannelRequest

    events: list[str] = []

    class _FakeBackend:
        def __init__(self, spec):
            self.spec = spec

        def open(self):
            events.append("open")
            return {
                "state": {"arm": {"x": 0.0}, "gripper": {"width": 8.0}},
                "image_data": ["b64a", "b64b"],
                "instruction": self.spec["instruction"],
                "done": False,
                "reward": 0.0,
            }

        def step(self, action):
            events.append("step")
            assert action["gripper"]["width"] == -4.0
            return {
                "state": {"arm": {"x": 1.0}, "gripper": {"width": 4.0}},
                "image_data": None,
                "done": True,
                "reward": 1.0,
                "success": True,
                "outcome": "done",
                "native_steps": 5,
                "remaining_native_budget": 215,
            }

        def close(self):
            events.append("close")

    worker = EmbodiedEnvToolWorker.__new__(EmbodiedEnvToolWorker)
    worker._backend_factory = _FakeBackend
    worker._sessions = {}
    worker._starting_sessions = {}
    worker._idle_backends = []
    worker._max_idle_envs = 0
    worker._semaphore = None
    worker._executor = None

    async def _run():
        r0 = await worker.handle_request(
            ToolChannelRequest(
                session_id="s1",
                request_type="session_start",
                tool_args={
                    "instruction": "pick cup",
                    "embodiment": "libero",
                    "task_suite_name": "libero_10",
                    "task_id": 0,
                },
            )
        )
        assert r0.success is True
        assert r0.result["instruction"] == "pick cup"
        r1 = await worker.handle_request(
            ToolChannelRequest(
                session_id="s1",
                request_type="execute",
                tool_name="embodied_env",
                tool_args={"action": {"gripper": {"width": -4.0}}},
            )
        )
        assert r1.success is True
        assert r1.result["done"] is True and r1.result["reward"] == 1.0
        r2 = await worker.handle_request(
            ToolChannelRequest(session_id="s1", request_type="session_end")
        )
        assert r2.success is True and r2.result == {"closed": True}
        # Idempotent second close.
        r3 = await worker.handle_request(
            ToolChannelRequest(session_id="s1", request_type="session_end")
        )
        assert r3.success is True and r3.result == {"closed": False}

    asyncio.run(_run())
    assert events == ["open", "step", "close"]


@pytest.mark.parametrize("thinking_budget", [None, 16, 0])
def test_embodied_vlm_agent_loop_multi_turn_and_cleanup_on_discard(thinking_budget):
    from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker
    from rlinf.agents.tool_call.schema import ToolChannelResponse
    from rlinf.workers.agent.agent_loop import GroupDiscarded
    from rlinf.workers.agent.session_server_client import (
        SessionBinding,
        SessionDiscardedError,
    )

    valid_json = (
        "<think>move</think>\n```json\n"
        '{"arm": {"x": 1.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, '
        '"gripper": {"width": 0.0}}\n```'
    )

    class _FakeProcessor:
        def apply_chat_template(
            self, messages, tokenize=False, add_generation_prompt=False, **kwargs
        ):
            del tokenize, kwargs
            return "|".join(m["role"] for m in messages) + (
                "|gen" if add_generation_prompt else ""
            )

    class _FakeTokenizer:
        eos_token_id = 99
        eos_token = "<eos>"

        @staticmethod
        def encode(text, add_special_tokens=False):
            del add_special_tokens
            return [1] * min(len(text), 4)

    def _make_worker(gen_responses):
        worker = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
        from omegaconf import OmegaConf

        worker.cfg = OmegaConf.create({"runner": {"seq_length": 131072}, "distill": {}})
        worker._embodiment = "libero"
        worker._env_worker_count = 1
        worker.tokenizer = _FakeTokenizer()
        worker._processor = _FakeProcessor()
        worker._schema = LIBERO_SCHEMA
        worker._cameras = cameras_for_schema(LIBERO_SCHEMA)
        worker._template_kwargs = chat_template_kwargs("xhigh")
        worker._response_budget = 100
        worker._max_thinking_tokens = thinking_budget
        worker._action_token_reserve = 8
        worker._student_model = None
        worker._max_turns = 8
        worker._tokens_per_image_estimate = 2
        worker.log_warning = lambda msg: None

        env_calls: list[str] = []
        gen_iter = iter(gen_responses)

        async def fake_call_env(env_sid, req_type, tool_args=None, *, env_rank=None):
            del env_sid, tool_args, env_rank
            env_calls.append(req_type)
            if req_type == "session_start":
                return ToolChannelResponse(
                    success=True,
                    result={
                        "state": {
                            "arm": {
                                "x": 0.0,
                                "y": 0.0,
                                "z": 0.0,
                                "roll": 0.0,
                                "pitch": 0.0,
                                "yaw": 0.0,
                            },
                            "gripper": {"width": 8.0},
                        },
                        "image_data": ["img0a", "img0b"],
                        "instruction": "pick cup",
                        "done": False,
                        "reward": 0.0,
                    },
                )
            if req_type == "execute":
                step_n = env_calls.count("execute")
                done = step_n >= 2
                return ToolChannelResponse(
                    success=True,
                    result={
                        "state": {
                            "arm": {
                                "x": float(step_n),
                                "y": 0.0,
                                "z": 0.0,
                                "roll": 0.0,
                                "pitch": 0.0,
                                "yaw": 0.0,
                            },
                            "gripper": {"width": 8.0},
                        },
                        "image_data": ["img1a", "img1b"],
                        "done": done,
                        "reward": 1.0 if done else 0.0,
                    },
                )
            return ToolChannelResponse(success=True, result={"closed": True})

        class _FakeSessionClient:
            async def generate_multimodal(self, *args, **kwargs):
                assert args == (1, "sid0")
                params = kwargs["sampling_params"]
                if thinking_budget is None:
                    assert "require_reasoning" not in kwargs
                    assert "max_thinking_tokens" not in kwargs
                else:
                    assert kwargs["require_reasoning"] is True
                    assert kwargs["max_thinking_tokens"] == thinking_budget
                    assert params["max_new_tokens"] == thinking_budget + 4 + 8
                nxt = next(gen_iter)
                if isinstance(nxt, BaseException):
                    raise nxt
                return nxt

        worker._call_env_tool = fake_call_env
        worker.session_server_client = _FakeSessionClient()
        return worker, env_calls

    binding = SessionBinding(group_id=1, traj_index=0, session_id="sid0")
    spec = json.dumps({"instruction": "pick cup"})

    # Normal 2-turn episode -> reward 1.0 and clean session_end.
    worker, env_calls = _make_worker(
        [
            {
                "output_ids": [10, 11, 99],
                "text": valid_json,
                "finish_reason": {"type": "stop"},
            },
            {
                "output_ids": [12, 13, 99],
                "text": valid_json,
                "finish_reason": {"type": "stop"},
            },
        ]
    )
    out, close_fields, reward = asyncio.run(
        worker.run_session_trajectory(binding, [0], spec)
    )
    assert out is None
    assert reward == 1.0
    assert close_fields == {"kept_lens": {0: 3, 1: 3}, "is_end": {0: False, 1: True}}
    assert env_calls == ["session_start", "execute", "execute", "session_end"]

    # Discard mid-episode still runs session_end in finally.
    worker2, env_calls2 = _make_worker([SessionDiscardedError("group aborted")])
    with pytest.raises(GroupDiscarded, match="group aborted"):
        asyncio.run(worker2.run_session_trajectory(binding, [0], spec))
    assert env_calls2 == ["session_start", "session_end"]


def test_assemble_group_payload_merge_continuous_turns_multimodal_and_topk():
    from rlinf.data.schema.reasoning_results import DynamicRolloutResult
    from rlinf.workers.rollout.session_server.assembly import assemble_group_payload
    from rlinf.workers.rollout.session_server.payload import GroupPayload, PayloadPart

    img = _tiny_png_b64()

    class _FakeProcessor:
        def __call__(self, text, images=None, return_tensors="pt", **kwargs):
            del return_tensors, kwargs
            t = text[0]
            ids = [10, 11, 12] if t == "SYS+U0" else [30, 31]
            n_imgs = len(images) if images else 1
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "pixel_values": torch.ones((n_imgs, 4), dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1, 2, 2]] * n_imgs, dtype=torch.long),
                "mm_token_type_ids": torch.tensor([[0] * len(ids)], dtype=torch.long),
            }

    parts = [
        PayloadPart(
            group_id=5,
            traj_index=0,
            turn_index=0,
            input_ids=[],
            output_ids=[20, 21],
            logprobs=[-0.2, -0.3],
            version_start=1,
            weight_version=1,
            finish_reason={"type": "stop"},
            delta_text="SYS+U0",
            image_data=[img, img],
            output_text="A0",
            topk_ids=[[20, 22], [21, 23]],
            topk_logprobs=[[-0.2, -1.5], [-0.3, -1.4]],
        ),
        PayloadPart(
            group_id=5,
            traj_index=0,
            turn_index=1,
            input_ids=[],
            output_ids=[40, 41],
            logprobs=[-0.1, -0.5],
            version_start=1,
            weight_version=2,
            finish_reason={"type": "stop"},
            delta_text="+U1",
            image_data=[img, img],
            output_text="A1",
            topk_ids=[[40, 42], [41, 43]],
            topk_logprobs=[[-0.1, -2.0], [-0.5, -1.8]],
        ),
        PayloadPart(
            group_id=5,
            traj_index=-1,
            turn_index=-1,
            input_ids=[],
            output_ids=[],
            logprobs=None,
            version_start=1,
            weight_version=2,
            finish_reason={},
            last=True,
            rewards=[1.0],
            verdicts={
                0: {
                    "kept_lens": {0: 2, 1: 2},
                    "continues_prev": [False, True],
                    "is_end": {0: False, 1: True},
                    "not_training": {},
                    "extra_fields_train": {},
                }
            },
        ),
    ]
    result = assemble_group_payload(
        GroupPayload(group_id=5, parts=parts),
        return_logprobs=True,
        merge_continuous_turns=True,
        processor=_FakeProcessor(),
    )
    assert result.num_sequence == 1
    assert result.input_ids == [[10, 11, 12, 20, 21, 30, 31, 40, 41]]
    assert result.prompt_lengths == [3]
    assert result.response_lengths == [6]
    assert result.response_mask == [
        [False, False, False, True, True, False, False, True, True]
    ]
    assert result.rollout_logprobs == [[-0.2, -0.3, 0.0, 0.0, -0.1, -0.5]]
    assert result.multi_modal_inputs is not None
    assert result.multi_modal_inputs[0]["pixel_values"].shape == (4, 4)
    assert result.multi_modal_inputs[0]["image_grid_thw"].shape == (4, 3)
    assert result.rollout_topk_ids is not None and len(result.rollout_topk_ids[0]) == 4

    actor_batch = result.to_actor_batch()
    assert actor_batch["response_mask"][0].tolist() == result.response_mask[0]
    assert actor_batch["rollout_topk_ids"][0].shape == (4, 2)
    mat = DynamicRolloutResult.materialize_actor_batch(
        actor_batch, seq_length=9, pad_token=0
    )
    assert mat["rollout_topk_ids"][0].shape == (4, 2)


def test_disaggregated_pear_configs_compose_and_match_session_server_contract():
    from hydra import compose, initialize_config_dir

    config_dir = (
        Path(__file__).resolve().parents[2] / "examples" / "embodiment" / "config"
    )
    shared = OmegaConf.load(config_dir / "hybrid_engines" / "sglang_router_server.yaml")
    assert shared.server.attention_backend == "triton"
    for name, expected_nodes, expected_batch in (
        ("libero_gso_grpo_pear_sglang", 2, 8),
        ("libero_gso_grpo_pear_sglang_paper", 4, 128),
        ("libero_10_grpo_pear_stage2", 2, 8),
        ("pear_stage3_libero_robodojo", 2, 8),
    ):
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            cfg = compose(config_name=name)
        assert cfg.cluster.num_nodes == expected_nodes
        assert cfg.data.rollout_batch_size == expected_batch
        assert cfg.runner.task_type == "reasoning"
        assert cfg.runner.async_mode is True
        assert cfg.session_server.enable is True
        assert cfg.session_server.merge_continuous_turns is True
        assert cfg.session_server.engine_streaming_session is True
        assert cfg.rollout.sglang.backend_type == "server"
        assert cfg.rollout.sglang.attention_backend is None
        assert cfg.rollout.sglang.max_mamba_cache_size == 256
        assert cfg.rollout.router.policy == "manual"
        assert cfg.algorithm.recompute_logprobs is False
        assert cfg.algorithm.loss_type == "pear_reinforce"
        assert cfg.actor.training_backend == "fsdp"
        assert cfg.actor.fsdp_config.strategy == "fsdp2"
        assert cfg.reward.reward_type == "embodied_vlm"


def test_incremental_delta_strips_eos_when_template_rewrites_history():
    from rlinf.data.multimodal_episode import render_incremental_user_delta

    class Processor:
        tokenizer = SimpleNamespace(eos_token="<|im_end|>")

        def apply_chat_template(self, messages, **kwargs):
            # A third-party chat template can strip old thinking when a user follows.
            assistant = (
                "<think>\n</think>\n__RLINF_A0__"
                if len(messages) == 3
                else "__RLINF_A0__"
            )
            text = assistant + "<|im_end|>\n"
            return text if len(messages) == 3 else text + "<|im_start|>user\nnext"

    full, without_eos = render_incremental_user_delta(
        Processor(), {"role": "user", "content": "next"}, {}
    )
    assert full == "<|im_end|>\n<|im_start|>user\nnext"
    assert without_eos == "\n<|im_start|>user\nnext"


def test_embodied_env_pool_reuses_scene_and_close_waits_for_startup():
    import threading

    from rlinf.agents.embodied.env_tool_worker import EmbodiedEnvToolWorker
    from rlinf.agents.tool_call.schema import ToolChannelRequest

    opening, release = threading.Event(), threading.Event()
    events = []

    class Backend:
        def __init__(self, spec):
            self.spec = spec

        def open(self):
            events.append("open")
            opening.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Expected the test to release simulator startup")
            return {"instruction": "task"}

        def reset(self, spec):
            self.spec = spec
            events.append("reset")
            return {"instruction": "task"}

        def close(self):
            events.append("close")

    worker = EmbodiedEnvToolWorker.__new__(EmbodiedEnvToolWorker)
    worker._backend_factory = Backend
    worker._sessions = {}
    worker._starting_sessions = {}
    worker._idle_backends = []
    worker._max_idle_envs = 1
    worker._semaphore = None
    worker._executor = None
    spec = {"embodiment": "libero", "task_suite_name": "libero_10", "task_id": 0}

    async def run():
        start = asyncio.create_task(
            worker.handle_request(
                ToolChannelRequest(
                    session_id="first", request_type="session_start", tool_args=spec
                )
            )
        )
        assert await asyncio.to_thread(opening.wait, 5)
        end = asyncio.create_task(
            worker.handle_request(
                ToolChannelRequest(session_id="first", request_type="session_end")
            )
        )
        await asyncio.sleep(0)
        assert not end.done()
        release.set()
        assert (await start).success
        assert (await end).result == {"closed": True}
        assert not worker._sessions
        assert not worker._starting_sessions
        assert len(worker._idle_backends) == 1
        assert (
            await worker.handle_request(
                ToolChannelRequest(
                    session_id="second",
                    request_type="session_start",
                    tool_args={**spec, "trial_id": 1},
                )
            )
        ).success
        worker._max_idle_envs = 0
        await worker.handle_request(
            ToolChannelRequest(session_id="second", request_type="session_end")
        )

    asyncio.run(run())
    assert events == ["open", "reset", "close"]


def test_embodied_env_shutdown_drains_startup_before_closing_scene():
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from rlinf.agents.embodied.env_tool_worker import EmbodiedEnvToolWorker
    from rlinf.agents.tool_call.schema import ToolChannelRequest

    opening, release = threading.Event(), threading.Event()
    events = []

    class Backend:
        def __init__(self, spec):
            pass

        def open(self):
            opening.set()
            if not release.wait(timeout=5):
                raise TimeoutError("Expected the test to release simulator startup")
            events.append("opened")
            return {}

        def close(self):
            events.append("closed")

    worker = EmbodiedEnvToolWorker.__new__(EmbodiedEnvToolWorker)
    worker._backend_factory = Backend
    worker._sessions = {}
    worker._starting_sessions = {}
    worker._idle_backends = []
    worker._max_idle_envs = 0
    worker._request_processor_task = None
    worker._inflight_tasks = set()
    worker._executor = ThreadPoolExecutor(max_workers=1)

    async def run():
        worker._semaphore = asyncio.Semaphore(1)
        start = asyncio.create_task(
            worker.handle_request(
                ToolChannelRequest(
                    session_id="starting",
                    request_type="session_start",
                    tool_args={"task_suite_name": "libero_10", "task_id": 0},
                )
            )
        )
        worker._inflight_tasks.add(start)
        assert await asyncio.to_thread(opening.wait, 5)
        stop = asyncio.create_task(worker.stop_server())
        await asyncio.sleep(0)
        assert not stop.done()
        assert not events
        release.set()
        await stop
        assert start.cancelled()
        assert not worker._sessions and not worker._starting_sessions
        assert worker._executor is None
        await asyncio.wait_for(worker._semaphore.acquire(), timeout=1)
        await worker.stop_server()

    asyncio.run(run())
    assert events == ["opened", "closed"]


@pytest.mark.parametrize("do_sample", [False, True])
@pytest.mark.parametrize("presence_penalty", [None, 0.0, 1.5])
def test_pear_sampling_forwards_presence_penalty(do_sample, presence_penalty):
    pytest.importorskip("sglang")
    from rlinf.workers.rollout.sglang.sglang_worker import SGLangWorker

    cfg = OmegaConf.create(
        {
            "do_sample": do_sample,
            "temperature": 1.0,
            "top_k": 20,
            "top_p": 0.95,
            "repetition_penalty": 1.0,
            "max_new_tokens": 128,
        }
    )
    if presence_penalty is not None:
        cfg.presence_penalty = presence_penalty
    actual = SGLangWorker.get_sampling_param_from_config(cfg)
    if presence_penalty is None:
        assert "presence_penalty" not in actual
    else:
        assert actual["presence_penalty"] == presence_penalty
    assert actual["temperature"] == (1.0 if do_sample else 0)


@pytest.mark.parametrize("remaining", [100, 30, 12, 7, 1])
def test_pear_thinking_reserves_action_within_episode_budget(remaining):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from rlinf.agents.embodied.vlm_agent_loop import EmbodiedVLMAgentLoopWorker

    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "</think>": 1}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    worker = EmbodiedVLMAgentLoopWorker.__new__(EmbodiedVLMAgentLoopWorker)
    worker.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer)
    worker._max_thinking_tokens = 16
    worker._action_token_reserve = 8
    options = worker._turn_generation_options(remaining)
    budget = options["max_thinking_tokens"]
    assert budget == min(16, max(0, remaining - 9))
    assert options["sampling_params"]["max_new_tokens"] == min(remaining, budget + 9)
    assert options["require_reasoning"] is True


@pytest.mark.parametrize("thinking_budget", [0, 3])
def test_pear_native_thinking_budget_closes_then_allows_action(thinking_budget):
    pytest.importorskip("sglang.srt.constrained.reasoner_grammar_backend")
    from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarBackend
    from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
    from sglang.srt.parser.reasoning_parser import ReasoningParser
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    if not hasattr(ReasonerGrammarBackend, "init_strict_reasoning_grammar"):
        pytest.skip("Installed SGLang does not support native strict thinking")

    tokens = [
        "[UNK]",
        "a",
        "</think>",
        "<think>",
        "<tool_call>",
        "</tool_call>",
        "<|im_end|>",
        "<|endoftext|>",
        "{",
    ]
    tokenizer = Tokenizer(
        models.WordLevel(
            {token: i for i, token in enumerate(tokens)}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="<|im_end|>"
    )
    backend = ReasonerGrammarBackend(
        grammar_backend=XGrammarGrammarBackend(tokenizer, len(tokenizer)),
        reasoning_parser=ReasoningParser(model_type="qwen3"),
        tokenizer=tokenizer,
        enable_strict_thinking=True,
    )
    grammar = backend.init_strict_reasoning_grammar(True)
    grammar.max_think_tokens = thinking_budget
    for _ in range(thinking_budget):
        grammar.accept_token(tokenizer.encode("a", add_special_tokens=False)[0])
    end = tokenizer.encode("</think>", add_special_tokens=False)[0]
    mask = grammar.allocate_vocab_mask(len(tokenizer), 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    assert torch.count_nonzero(mask).item() == 1
    assert int(mask[0, end // 32]) & (1 << (end % 32))
    grammar.accept_token(end)
    mask = grammar.allocate_vocab_mask(len(tokenizer), 1, "cpu")
    grammar.fill_vocab_mask(mask, 0)
    answer = tokenizer.encode("{", add_special_tokens=False)[0]
    assert int(mask[0, answer // 32]) & (1 << (answer % 32))
    grammar.accept_token(answer)
    assert grammar.tokens_after_end == 1
    assert backend.init_strict_reasoning_grammar(True).tokens_in_think == 0
