#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd -- "$PACKAGE_DIR/.." && pwd)"
SHARED="$REPO_ROOT/self_evolved_sft_7b/scripts"

# The reported 3B run uses the same prepared 7B trajectory datasets and B4.
: "${SOURCE_OUTPUT_ROOT:?Set SOURCE_OUTPUT_ROOT to the prepared 7B output directory}"
export DATA_ROOT="$SOURCE_OUTPUT_ROOT/sft_data"
export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$PACKAGE_DIR/outputs}"
export SKILL_BANK_PATH="${SKILL_BANK_PATH:-$REPO_ROOT/self_evolved_sft_7b/data/SkillBank_B4_final.md}"
export SEED="${SEED:-42}"
export NUM_GPUS="${NUM_GPUS:-4}"

for stage in stage1 stage2; do
  for split in train eval; do
    test -s "$DATA_ROOT/$stage/$split.jsonl" || {
      echo "Missing fixed 7B SFT data: $DATA_ROOT/$stage/$split.jsonl" >&2
      exit 2
    }
  done
done

bash "$SHARED/train_two_stage.sh"
export ADAPTER_PATH="$OUTPUT_ROOT/models/seed${SEED}/stage2"
bash "$SHARED/evaluate.sh"
