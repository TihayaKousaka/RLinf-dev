# Distill Native PEAR Rollouts

Collect Qwen3.8-27B LIBERO episodes, train Qwen3.5-4B on successful complete
sessions, and evaluate the exported checkpoint through the same native workers.
This is supervised trajectory distillation. Teacher logits are not required.
A base teacher checkpoint is not a PEAR-RL-trained policy; verify that collection
produces successful episodes before spending time on SFT.

## Environment

Use the Qwen3.8 + LIBERO environment from PR #1883. Keep its Torch 2.14.1,
SGLang 0.5.22, and Transformers 5.19.0 pins. Install the SFT additions into a
private environment, rather than modifying a shared OpenPI environment:

```bash
uv --no-config pip install -r toolkits/pear_distill/requirements.txt
```

These pins target the PR's CUDA 13 stack. Check CUDA initialization and an actual
GPU kernel before model loading. A working simulator is required for collection
and evaluation; dataset preparation needs no running simulator. Keep caches,
temporary files, and Ray's temporary directory on a filesystem with enough space.
On a shared host, start a private Ray head on unused ports and set `RAY_ADDRESS`
to its explicit address. Use a private `RAY_TMPDIR`, an unused session-server
port, and explicit GPU visibility. Avoid Ray auto-discovery when other clusters
are running; preserve any authentication required by the installed Ray version.

## Run a Small Experiment

Run these commands from the repository root in the activated environment. Replace
the model paths and output directories with local paths. Outputs must use a new
directory for each collection/evaluation run.

Collect two episodes with the native controller, two camera views, and action JSON:

```bash
MODEL=/path/to/Qwen3.8-27B OUTPUT=/path/to/teacher-episodes \
  NUM_EPISODES=2 bash toolkits/pear_distill/run.sh collect
```

The default uses one GPU, one task from `libero_spatial`, 16 macro-action turns,
and a 24576-token response budget. The small config uses low reasoning effort,
eager execution, and Triton attention for quick verification. These limits do
not reproduce the paper's results. Increase the budgets through Hydra overrides
after checking memory. Collection uses fixed checkpoint weights, no actor, and
no equal-reward group rejection.
All collected episodes contribute to `summary.json`, including unsuccessful ones;
interrupted groups appear in `manifest.jsonl` as discards. Truncation includes
generation limits and unfinished episodes cut off by the token or turn budget;
a stop token alone does not mark the robot episode complete. The native budget
also charges subsequent observations, not only generated tokens.

Prepare complete successful sessions and split by suite, task, and reset trial:

```bash
EPISODES=/path/to/teacher-episodes OUTPUT=/path/to/dataset \
  bash toolkits/pear_distill/run.sh prepare
```

`prepare_report.json` records rejected episodes. Failed, truncated, malformed, and
unparseable trajectories stay in the raw collection but are not training targets.
No successful training episodes makes preparation fail. Images are stored once as
PNG files; JSONL uses absolute paths, so keep the raw collection accessible.

Audit the actual student processor, then run one optimizer step of full BF16 SFT:

```bash
MODEL=/path/to/Qwen3.5-4B DATASET=/path/to/dataset/train.jsonl \
  OUTPUT=/path/to/sft-smoke MAX_STEPS=1 \
  bash toolkits/pear_distill/run.sh sft
```

The audit checks multimodal token counts, all assistant loss masks, native
incremental encoding, and sequence limits. It stops training on a mismatch or an
overlong session instead of truncating targets. Assistant thinking openers and
post-EOS newlines are supervised as part of the SFT assistant span; inference
prefills these fixed delimiters. System/user/image tokens are masked. Raw teacher
text remains in each episode record. For a longer run, set `MAX_STEPS=-1` and
`EPOCHS`; use `CUDA_VISIBLE_DEVICES` and `NPROC_PER_NODE` to select resources.
SFT and quota-based collection default to 32768 full-session student tokens,
including observations and delimiters. If collection uses another
`--student-max-length`, use the same `MAX_LENGTH` for SFT after checking memory.

Evaluate the saved standard HF checkpoint with the same rollout entry:

```bash
MODEL=/path/to/sft-smoke/checkpoint-1 OUTPUT=/path/to/student-eval \
  bash toolkits/pear_distill/run.sh eval data.specific_reset_id=2
```

Compare the teacher, base 4B, and SFT 4B on the same held-out reset specifications
with identical action and generation budgets. Check `manifest.jsonl` and the raw
turns for parse errors, truncations, and latency alongside success rate. A one-step
SFT smoke test checks integration, not distillation quality.

## Wait for a Shared GPU

`small_pilot.py` runs the bounded experiment after a card becomes idle. It checks
GPU UUIDs with a real CUDA kernel, sets native RLinf placement for the model and
simulator services, and owns a private Ray head. Collection uses Triton attention
and PyTorch sampling to avoid FlashInfer JIT's dependency on the host CUDA compiler.
The action protocol and SessionServer path remain unchanged.

Activate the native environment, then start one watcher per host. Use the same new
`RUN` directory on the shared filesystem, a distinct `HOST` label, each host's own
`NODE_IP`, and a short, private `RAY_TEMP` path (at most 40 characters):

```bash
nohup python toolkits/pear_distill/small_pilot.py \
  --run-dir "$RUN" --host "$HOST" --node-ip "$NODE_IP" --ray-tmp "$RAY_TEMP" \
  --teacher /path/to/teacher --student /path/to/Qwen3.5-4B \
  > "$HOST-pilot.log" 2>&1 < /dev/null &
```

Both hosts poll every 15 seconds for up to six hours. An atomic shared-directory
claim selects one host; the other watcher exits. The owner collects at most two
teacher episodes on `libero_object` task 0. With valid successful sessions, it
checks student encoding, evaluates the base student once, trains three optimizer
steps, and evaluates the saved checkpoint once on the same reset. This is a
training-reset overfit check, not held-out evaluation. A failed teacher collection
or empty success dataset stops the pipeline. Failed runs retain the ownership
record; inspect the failure and choose a new run directory before retrying.

Read status without connecting to Ray:

```bash
python toolkits/pear_distill/small_pilot.py --run-dir "$RUN" --status
```

Host records contain the current stage and the GPU snapshot from card selection.
While waiting, snapshots refresh on each poll; running stages update on transitions.
Stage logs and exit codes are saved under `logs/` and `stages/`; CPU preflight
logs live under `hosts/<host>/`. `teacher` means the native subprocess is running,
including initialization. Completed episodes appear in `runs/teacher/manifest.jsonl`.

## Collect 500 Successful Episodes

`collect_parallel.py` starts four native teacher replicas on one host. All four
pull work from the same ten `libero_object` tasks until each task has 50 accepted
successes. A worker that finishes an episode immediately claims another unfinished
task, including tasks previously handled by another worker. The controller,
observations, action parser, and SessionServer protocol remain native.

Set `TEACHER`, `STUDENT`, `RUN`, and `RAY_ROOT` to local paths. Ray discovers the
host's local address, and the launcher chooses available service and worker ports.
Use a new run directory and a private, short Ray root: each worker appends `/w0`
through `/w3`, and each resulting path must be at most 40 characters. Replace the
four physical GPU IDs below with allocated idle cards. Occupied cards fail the
launch; existing services are not stopped.

```bash
mkdir -p "$RUN"
python -u toolkits/pear_distill/collect_parallel.py \
  --run-dir "$RUN" --gpus 0 1 2 3 \
  --ray-root "$RAY_ROOT" \
  --teacher "$TEACHER" --student "$STUDENT" \
  --successes-per-task 50 --max-attempts-per-task 200 \
  --student-max-length 32768
```

Add `--dry-run` to inspect commands without starting Ray or using GPUs. For a
single-card smoke test, use one GPU ID, `--task-ids 2`,
`--successes-per-task 1`, and `--max-attempts-per-task 1`. Failure to obtain one
accepted success in that attempt reports a quota deficit.

### Length Budget

`--student-max-length` sets the student audit limit and the teacher's sequence and
response budgets. Before each generation, the worker uses the real student
processor to count the accumulated SFT sequence, including expanded image tokens,
observations, thinking openers, and delimiters. It reserves the final SFT newline
and caps `max_new_tokens` at the remaining allowance. If the next observation
cannot fit, the episode ends without another generation.

Teacher and student tokenizers differ. After each capped generation, the worker
counts the actual response again with the student tokenizer. An overlong response
or a generation ending at the engine's length limit discards the episode before
executing that action. This is a per-turn check, not streaming cancellation within
a generation; a response can temporarily exceed the student allowance. Rejected
partial sessions never become training targets. Accepted sessions retain all
reasoning and still pass the final processor/Swift token, loss-mask, image-grid,
and pixel audit. An encoding mismatch stops collection. Use the same `MAX_LENGTH`
for subsequent SFT.

### Shared Quotas and Resume

The shared scheduler reserves both a task quota slot and an unused reset before
generation. Completed tasks are no longer sampled, and in-flight reservations
prevent quota overshoot. Tasks visit different resets before repeating them;
the same reset is not assigned to two active workers. Worker manifests record
completed attempts. Shared state records reset cursors and outstanding claims;
worker leases let other collectors recover claims after a process exits.

Failures, length rejections, and invalid actions count as attempts but do not
consume success slots. Each task permits 200 completed attempts by default;
remaining deficits at that limit fail explicitly. Infrastructure errors also stop
the run. The default worker timeout is seven days. A generation has 3600 seconds
and an episode has 7200 seconds. Change these with `--generate-timeout-s` and
`--episode-timeout-s`; the episode limit must exceed the generation limit.

Resume with the original command plus `--resume`. Keep model paths, task selection,
length, quotas, and worker count unchanged; physical GPU IDs, ports, and timeouts
may change. Completed manifests are retained; an interrupted simulation or
generation is not resumed. Uncommitted raw files remain excluded from the dataset.
This shared-scheduler plan requires a new `RUN`; it cannot resume a run made with
the older static task assignment. Keep that run in its original workspace.

Read progress without connecting to Ray:

```bash
python toolkits/pear_distill/collect_parallel.py --run-dir "$RUN" --status
```

The parent refreshes `status.json` every 15 seconds. Each worker updates
`episodes/summary.json` and `episodes/manifest.jsonl` after every completed attempt.
Native inference logs are in `workers/worker-*/teacher.log`; scheduler state is in
`scheduler/`. Initialization does not count as an attempt. Each replica owns its
Ray credentials, ports, and temporary directory; cleanup stops only its private
Ray processes.

When every quota is met, the launcher exports only accepted manifest entries to
`dataset/train.jsonl` and `dataset/val.jsonl`; it does not start SFT. The 10%
validation split groups repeated resets together and does not guarantee exactly
450 training and 50 validation episodes. JSONL uses absolute image paths, so keep
the raw collection directory accessible during training.

## Evaluate an SFT checkpoint

Use four allocated consecutive GPUs for 500 fixed attempts: all 50 initial
states of each of the 10 LIBERO Object tasks. Set `MODEL` to the exported
checkpoint and `RUN` to a new directory. Set `TRAIN_DATA` to the SFT JSONL to
report training-reset and unseen-reset success rates separately.

```bash
python -u toolkits/pear_distill/evaluate.py \
  --model "$MODEL" --run-dir "$RUN" --train-data "$TRAIN_DATA" \
  --gpus 0 1 2 3 --episodes 500 --envs-per-gpu 8
```

The foreground launcher runs four TP1 engines with up to 32 concurrent
environments. It uses the native inference, session, and macro-action path.
Every completed attempt counts, including failures and discarded groups.
Infrastructure errors stop the run and leave partial results marked incomplete.
The launcher detects its local address, allocates private Ray ports, and cleans
up only its own processes. Keep the activation environment used for collection.

Add `--dry-run` to inspect the command without starting services. Progress is
available from another terminal:

```bash
python toolkits/pear_distill/evaluate.py --run-dir "$RUN" --status
```

Inference logs are in `eval.log`; `result.json` contains final per-task and
reset-overlap metrics. Attempts are saved in `episodes/manifest.jsonl` with
full reasoning and images. For a quick two-environment check, use one GPU,
`--episodes 2 --envs-per-gpu 2 --task-ids 0`. Fixed-attempt evaluation currently
requires a new run directory after interruption.

## Collect Long and RoboDojo at 128K

`long_robodojo_pear_distill_collect` combines all ten `libero_10` tasks with
RoboDojo `general_pickup` and `align_blocks`. It uses a fixed PEAR-trained 27B
teacher and xhigh reasoning. The total sequence limit is **131072 tokens** for
both teacher and student, including the system prompt, all camera observations,
reasoning, and actions. Each model’s processor counts the sequence tokens separately. Generation uses
the smaller remaining token budget.

### Install the Simulator Separately

Follow the [RoboDojo installation recipe](../../docs/source-en/rst_source/examples/embodied/robodojo.rst).
Use a new directory and the documented installer with mirrors; keep the teacher
runtime active in a different environment:

```bash
SIM_ROOT=/path/to/new-robodojo-install
export ROBODOJO_ASSETS_ROOT="$SIM_ROOT/assets"
bash requirements/install.sh embodied --env robodojo \
  --venv "$SIM_ROOT/venv" --use-mirror --no-root \
  --no-flash-attn --no-apex --no-natten
HF_ENDPOINT=https://hf-mirror.com "$SIM_ROOT/venv/bin/hf" download \
  RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --local-dir "$ROBODOJO_ASSETS_ROOT" --include 'Assets/**'
```

Only simulator assets are needed, not Pi_05 checkpoints or the full dataset.
The pinned runtime supports saved layout set 0. The pilot config uses
layout 0 for each RoboDojo task; expand `layout_ids` only after checking the
corresponding files under `Assets/Eval_Layout/RoboDojo/arx_x5/0/` and testing
those resets. This is not the full 328-episode PEAR evaluation suite.

The simulator does not inherit the teacher's `LD_LIBRARY_PATH`. If system graphics
libraries are installed in a private directory, set
`tools.embodied_env.robodojo.library_path` to that directory.

### Run the Mixed Collector

Activate the teacher environment and use an isolated RLinf Ray head as described
in [Environment](#environment). Set `TEACHER` to the previously trained PEAR 27B
checkpoint, `TEACHER_REVISION` to its revision, and `STUDENT` to Qwen3.5-4B.
Verify that Vulkan GPU indices match the physical GPU placement before starting
Ray; the renderer and CUDA have separate device selection. Start collection on
eight explicitly allocated GPUs:

```bash
bash examples/embodiment/run_vlm_policy.sh long_robodojo_pear_distill_collect \
  "rollout.model.model_path=$TEACHER" \
  "actor.model.model_path=$TEACHER" \
  "actor.tokenizer.tokenizer_model=$TEACHER" \
  "rollout.model.model_revision=$TEACHER_REVISION" \
  "actor.model.model_revision=$TEACHER_REVISION" \
  "distill.student_model=$STUDENT" \
  "tools.embodied_env.robodojo.python=$SIM_ROOT/venv/bin/python" \
  "tools.embodied_env.robodojo.assets_root=$ROBODOJO_ASSETS_ROOT" \
  "tools.embodied_env.robodojo.log_dir=$OUTPUT/simulator-logs" \
  "distill.output_dir=$OUTPUT/episodes"
```

GPUs 0–5 host three TP2 teacher replicas; GPUs 6–7 host two simulator shards.
Each shard admits six active episodes and caches at most two idle scenes.
The collector starts with 12 in-flight episodes. The default target is one accepted success
per task, with at most 20 attempts per task. Set `success_target` on individual
`data.task_sources` entries to change the source targets. Resume a quota run with the same config/output and
`distill.resume=True`.

### Check One GPU

Set `GPU` to an explicitly allocated physical GPU ID and `OUTPUT` to a new
run directory. The following command runs one fixed-attempt episode, using TP1
and one simulator worker without lowering the 131072-token limit:

```bash
bash examples/embodiment/run_vlm_policy.sh long_robodojo_pear_distill_collect \
  "rollout.model.model_path=$TEACHER" \
  "actor.model.model_path=$TEACHER" \
  "actor.tokenizer.tokenizer_model=$TEACHER" \
  "rollout.model.model_revision=$TEACHER_REVISION" \
  "actor.model.model_revision=$TEACHER_REVISION" \
  "distill.student_model=$STUDENT" \
  "tools.embodied_env.robodojo.python=$SIM_ROOT/venv/bin/python" \
  "tools.embodied_env.robodojo.assets_root=$ROBODOJO_ASSETS_ROOT" \
  "tools.embodied_env.robodojo.log_dir=$OUTPUT/simulator-logs" \
  "distill.output_dir=$OUTPUT/episodes" \
  "cluster.component_placement.actor=$GPU" \
  "cluster.component_placement.rollout=$GPU" \
  "cluster.component_placement.reward=$GPU" \
  "distill.gpu_id=$GPU" "distill.env_gpus=[$GPU]" \
  rollout.tensor_parallel_size=1 data.rollout_batch_size=1 \
  rollout.max_running_requests=1 rollout.cuda_graph_max_bs=1 \
  rollout.sglang.max_mamba_cache_size=8 rollout.gpu_memory_utilization=0.90 \
  tools.embodied_env.num_workers=1 tools.embodied_env.max_concurrent_envs=1 \
  tools.embodied_env.max_idle_envs=0 distill.max_concurrent_episodes=1 \
  distill.successes_per_task=null distill.num_episodes=1
```

The first episode is LIBERO Long. To test RoboDojo instead, also override
`data.task_sources` to `[{embodiment:robodojo,tasks:[align_blocks],layout_ids:[0]}]`.
Check SGLang's allocated KV-cache capacity separately: a short successful request
does not prove that a full 128K trajectory fits.

Raw records keep failures and cutoffs. Accepted data require a native successful
terminal verdict, valid actions for the active embodiment, and the student
encoding audit. A simulator timeout discards its episode. RoboDojo exports retain the instruction returned by the saved
layout and all three camera views.

Prepare and audit with the same limit, then pass it explicitly to SFT:

```bash
python toolkits/pear_distill/prepare_dataset.py \
  --episodes "$OUTPUT/episodes" --output "$OUTPUT/dataset"
python toolkits/pear_distill/validate_dataset.py \
  --model "$STUDENT" --dataset "$OUTPUT/dataset/train.jsonl" \
  --output "$OUTPUT/dataset/encoding-audit-128k.json" --max-length 131072
MODEL="$STUDENT" DATASET="$OUTPUT/dataset/train.jsonl" \
  OUTPUT="$OUTPUT/sft" MAX_LENGTH=131072 MAX_STEPS=1 \
  bash toolkits/pear_distill/run_sft.sh
```

For quota runs, add `--accepted-only` to dataset preparation so it uses the
collector's accepted rows. Omit it for the fixed-count check above.

Before scaling collection, complete a real optimizer step with a batch near
131072 tokens on the target hardware. A short sample does not exercise that
memory requirement.


## Limit thinking without resetting the task

`evaluate.py` accepts optional per-turn controls:

```bash
--max-thinking-tokens 16384 --action-token-reserve 1024 --presence-penalty 1.5
```

The thinking limit is disabled by default; the presence penalty defaults to 0.
With a thinking limit, SGLang's strict-reasoning decoder emits `</think>` at the
limit and continues generating the action in the same request. The simulator
session stays open. Each turn gets a fresh thinking allowance, bounded by the
remaining episode budget. Early completion of thinking still works normally.
The action reserve also bounds the turn's total generation allowance; unused
thinking tokens remain available to the answer. Invalid actions, exhausted
budgets, and simulator failures still end the episode normally.

Native configuration keys are `agentloop.max_thinking_tokens`,
`agentloop.action_token_reserve`, and
`algorithm.sampling_params.presence_penalty`. Enable
`rollout.sglang.enable_strict_thinking`, set
`rollout.sglang.reasoning_parser=qwen3` and
`rollout.sglang.grammar_backend=xgrammar`, and keep `rollout.detokenize=true`.
The evaluation launcher sets these backend options when a thinking limit is
provided. Unsupported strict-thinking backends fail instead of silently
ignoring the limit. `plan.json` records all three controls for comparison.
