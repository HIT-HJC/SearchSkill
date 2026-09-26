#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-73531}"
NUM_GPUS="${NUM_GPUS:-4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PACKAGE_DIR/outputs}"
DATA_ROOT="${DATA_ROOT:-$OUTPUT_ROOT/sft_data}"
SKILL_BANK_PATH="${SKILL_BANK_PATH:-$PACKAGE_DIR/data/SkillBank_B4_final.md}"

PASSED_TRAJECTORIES="${PASSED_TRAJECTORIES:-$OUTPUT_ROOT/rollout/merged/trajectories.passed.jsonl}"
STAGE1_DATA="$DATA_ROOT/stage1"
STAGE2_DATA="$DATA_ROOT/stage2"
STAGE1_MODEL="$OUTPUT_ROOT/models/seed${SEED}/stage1"
STAGE2_MODEL="$OUTPUT_ROOT/models/seed${SEED}/stage2"

test -s "$SKILL_BANK_PATH" || { echo "Missing SkillBank: $SKILL_BANK_PATH" >&2; exit 2; }

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ ! -s "$STAGE1_DATA/train.jsonl" ]]; then
  test -s "$PASSED_TRAJECTORIES" || {
    echo "Missing successful rollout data: $PASSED_TRAJECTORIES" >&2
    echo "Run scripts/run_rollouts.sh first or set DATA_ROOT to prepared SFT data." >&2
    exit 2
  }
  "$PYTHON_BIN" "$PACKAGE_DIR/scripts/build_stage1_data.py" \
    --input-path "$PASSED_TRAJECTORIES" \
    --output-dir "$STAGE1_DATA" \
    --eval-count 64 \
    --seed 72541 \
    --max-retrieved-chars 4000
fi

test -s "$STAGE1_DATA/eval.jsonl" || { echo "Missing Stage 1 eval data: $STAGE1_DATA/eval.jsonl" >&2; exit 2; }

if [[ ! -s "$STAGE2_DATA/train.jsonl" ]]; then
  "$PYTHON_BIN" "$PACKAGE_DIR/scripts/build_stage2_data.py" \
    --input-train "$STAGE1_DATA/train.jsonl" \
    --input-eval "$STAGE1_DATA/eval.jsonl" \
    --skill-bank-path "$SKILL_BANK_PATH" \
    --output-dir "$STAGE2_DATA"
fi

test -s "$STAGE2_DATA/eval.jsonl" || { echo "Missing Stage 2 eval data: $STAGE2_DATA/eval.jsonl" >&2; exit 2; }

if [[ ! -s "$STAGE1_MODEL/adapter_model.safetensors" ]]; then
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node="$NUM_GPUS" \
    "$PACKAGE_DIR/scripts/train_lora.py" \
      --model-path "$MODEL_PATH" \
      --train-path "$STAGE1_DATA/train.jsonl" \
      --eval-path "$STAGE1_DATA/eval.jsonl" \
      --output-dir "$STAGE1_MODEL" \
      --max-length 8192 \
      --truncate-side left \
      --learning-rate 7e-5 \
      --num-train-epochs 2.0 \
      --per-device-train-batch-size 1 \
      --per-device-eval-batch-size 1 \
      --gradient-accumulation-steps 4 \
      --warmup-ratio 0.05 \
      --logging-steps 5 \
      --save-steps 100 \
      --eval-steps 100 \
      --dataloader-num-workers 0 \
      --answer-loss-weight 2.5 \
      --search-loss-weight 0.8 \
      --seed "$SEED"
fi

if [[ ! -s "$STAGE2_MODEL/adapter_model.safetensors" ]]; then
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node="$NUM_GPUS" \
    "$PACKAGE_DIR/scripts/train_lora.py" \
      --model-path "$MODEL_PATH" \
      --init-adapter-path "$STAGE1_MODEL" \
      --train-path "$STAGE2_DATA/train.jsonl" \
      --eval-path "$STAGE2_DATA/eval.jsonl" \
      --output-dir "$STAGE2_MODEL" \
      --max-length 12288 \
      --truncate-side left \
      --learning-rate 1e-5 \
      --num-train-epochs 1.0 \
      --per-device-train-batch-size 1 \
      --per-device-eval-batch-size 1 \
      --gradient-accumulation-steps 4 \
      --warmup-ratio 0.03 \
      --logging-steps 5 \
      --save-steps 100 \
      --eval-steps 100 \
      --dataloader-num-workers 0 \
      --answer-loss-weight 2.0 \
      --search-loss-weight 0.8 \
      --seed "$SEED"
fi

echo "stage2_adapter=$STAGE2_MODEL"
