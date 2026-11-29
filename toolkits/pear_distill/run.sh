#!/usr/bin/env bash
# Use the same native rollout entry for teacher collection and checkpoint evaluation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
STAGE="${1:?Usage: run.sh collect|prepare|sft|eval [overrides...]}"
shift
case "${STAGE}" in
  collect|eval)
    : "${MODEL:?Set MODEL to a local HF checkpoint}"
    : "${OUTPUT:?Set OUTPUT to a new episode directory}"
    bash "${ROOT}/examples/embodiment/run_vlm_policy.sh" libero_pear_distill_collect \
      "rollout.model.model_path=${MODEL}" "actor.model.model_path=${MODEL}" \
      "actor.tokenizer.tokenizer_model=${MODEL}" \
      "rollout.model.model_revision=${MODEL_REVISION:-null}" \
      "actor.model.model_revision=${MODEL_REVISION:-null}" \
      "distill.output_dir=${OUTPUT}" "distill.num_episodes=${NUM_EPISODES:-2}" "$@"
    ;;
  prepare)
    : "${EPISODES:?Set EPISODES to collected raw episodes}"
    : "${OUTPUT:?Set OUTPUT to the prepared dataset directory}"
    python "${ROOT}/toolkits/pear_distill/prepare_dataset.py" \
      --episodes "${EPISODES}" --output "${OUTPUT}" "$@"
    ;;
  sft)
    bash "${ROOT}/toolkits/pear_distill/run_sft.sh" "$@"
    ;;
  *)
    echo "Unknown stage: ${STAGE}; expected collect, prepare, sft, or eval" >&2
    exit 2
    ;;
esac
