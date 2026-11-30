#!/usr/bin/env bash
# Full multimodal SFT. Run from the repo's dedicated Qwen/Swift environment.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${MODEL:?Set MODEL to the student HF model directory}"
: "${DATASET:?Set DATASET to prepared train.jsonl}"
: "${OUTPUT:?Set OUTPUT to a new checkpoint directory}"
MAX_LENGTH="${MAX_LENGTH:-32768}"
mkdir -p "${OUTPUT}"
python "${ROOT}/toolkits/pear_distill/validate_dataset.py" \
  --model "${MODEL}" --dataset "${DATASET}" \
  --output "${OUTPUT}/encoding_audit.json" --max-length "${MAX_LENGTH}"
torchrun --standalone --nnodes 1 --nproc_per_node "${NPROC_PER_NODE:-1}" \
  "${ROOT}/toolkits/pear_distill/sft_worker.py" \
  --model "${MODEL}" --model_type qwen3_5 --template qwen3_5 \
  --dataset "${DATASET}" --output_dir "${OUTPUT}" --add_version false \
  --tuner_type full --torch_dtype bfloat16 \
  --freeze_llm false --freeze_vit false --freeze_aligner false \
  --preserve_thinking true --enable_thinking true --loss_scale default \
  --gradient_checkpointing true --packing false --padding_free false \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE:-1}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
  --learning_rate "${LEARNING_RATE:-1e-5}" \
  --num_train_epochs "${EPOCHS:-1}" --max_steps "${MAX_STEPS:-1}" \
  --max_length "${MAX_LENGTH}" --truncation_strategy delete --strict true \
  --split_dataset_ratio 0 --save_only_model true \
  --save_strategy "${SAVE_STRATEGY:-steps}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-1}" \
  --save_steps "${SAVE_STEPS:-1}" --logging_steps 1 --report_to none \
  "$@"
