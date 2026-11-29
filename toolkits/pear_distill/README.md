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
SFT defaults to 16384 full-session tokens, including image observations. Set
`MAX_LENGTH` explicitly for longer sessions after checking GPU memory.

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

`collect_parallel.py` runs four persistent native teacher replicas on one host. Each of the ten `libero_object` tasks has a quota of 50 accepted episodes. Tasks are assigned to replicas in round-robin order; a replica releases its GPU after finishing its assigned tasks. The controller, observations, action parser, and SessionServer protocol stay unchanged.

Set `TEACHER`, `STUDENT`, `RUN`, and `RAY_ROOT` for the host. Ray detects the local node address automatically; no host name or IP is required. The launcher selects a free port block, including Ray worker ports, without stopping existing services. Use a new run directory and an exclusive short Ray root; each worker appends `/w0` through `/w3`, and that full path must be at most 40 characters. Replace the four physical GPU IDs with GPUs allocated to your job. The launcher refuses occupied devices and does not wait for or preempt other jobs.

```bash
mkdir -p "$RUN"
python -u toolkits/pear_distill/collect_parallel.py \
  --run-dir "$RUN" --gpus 0 1 2 3 \
  --ray-root "$RAY_ROOT" \
  --teacher "$TEACHER" --student "$STUDENT" \
  --successes-per-task 50 --max-attempts-per-task 200 \
  --student-max-length 32768
```

Add `--dry-run` to print commands and port assignments without starting Ray or touching GPUs. Add `--resume` to the original command to continue a stopped run with the same collection plan. Completed attempts and accepted counts are restored from each worker's manifest. Uncommitted exports are retained but excluded from the dataset. Resume requires the original paths, quotas, and four-worker task assignment. The physical GPU IDs can change.

Each task visits its reset list before repeating resets. Failures, truncated generations, invalid actions, and samples longer than 32768 student tokens do not consume the success quota. Every accepted sample passes the real 4B processor/Swift token, loss-mask, image-grid, and pixel checks. An encoding mismatch stops the run. The attempt cap is 200 completed attempts per task; reaching the cap before the quota fails explicitly. Infrastructure errors also stop the run. The default worker timeout is seven days.

Inspect progress without connecting to Ray:

```bash
python toolkits/pear_distill/collect_parallel.py --run-dir "$RUN" --status
```

The supervisor refreshes `status.json` every 15 seconds. Each worker writes `episodes/summary.json` and `episodes/manifest.jsonl` after every completed attempt; initialization does not count as an episode. Native logs are in `workers/worker-*/teacher.log`. Each replica uses its own authenticated Ray head, ports, and temporary directory. Cleanup stops only this job's private Ray trees.

After all ten quotas finish, the launcher prepares `dataset/train.jsonl` and `dataset/val.jsonl` from accepted manifest entries only. The 10% validation split groups repetitions of the same task/reset together; it does not promise exactly 450 training and 50 validation rows. SFT is not started. Keep the raw image directories because the JSONL references them by absolute path.
