#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
RETRIEVER_HOST="${RETRIEVER_HOST:-127.0.0.1}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8000}"
GPU_IDS_CSV="${GPU_IDS_CSV:-0}"
ROLLOUT_SEED="${ROLLOUT_SEED:-42}"
MAX_EXAMPLES="${MAX_EXAMPLES:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PACKAGE_DIR/outputs}"
SKILL_BANK_PATH="${SKILL_BANK_PATH:-$PACKAGE_DIR/data/SkillBank_B4_final.md}"
ROLLOUT_ROOT="$OUTPUT_ROOT/rollout"

test -s "$SKILL_BANK_PATH" || { echo "Missing SkillBank: $SKILL_BANK_PATH" >&2; exit 2; }

export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

RETRIEVER_HOST="$RETRIEVER_HOST" RETRIEVER_PORT="$RETRIEVER_PORT" \
  "$PYTHON_BIN" - <<'PY'
import os
import requests

session = requests.Session()
session.trust_env = False
url = f"http://{os.environ['RETRIEVER_HOST']}:{os.environ['RETRIEVER_PORT']}/retrieve"
response = session.post(
    url,
    json={"queries": ["retrieval readiness check"], "topk": 1, "return_scores": True},
    timeout=30,
)
response.raise_for_status()
print(f"retriever_ok {url}")
PY

IFS=',' read -r -a GPU_IDS <<< "$GPU_IDS_CSV"
if [[ "${#GPU_IDS[@]}" -lt 1 ]]; then
  echo "GPU_IDS_CSV must contain at least one GPU id" >&2
  exit 2
fi

mkdir -p "$ROLLOUT_ROOT/shards"
pids=()
for worker in "${!GPU_IDS[@]}"; do
  gpu="${GPU_IDS[$worker]}"
  (
    for ((shard=worker; shard<6; shard+=${#GPU_IDS[@]})); do
      name="$(printf '%02d' "$shard")"
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$PACKAGE_DIR/scripts/run_rollout.py" \
        --model-path "$MODEL_PATH" \
        --skill-bank-path "$SKILL_BANK_PATH" \
        --manifest-path "$PACKAGE_DIR/data/manifest/shard_${name}.jsonl" \
        --output-dir "$ROLLOUT_ROOT/shards/shard_${name}" \
        --retriever-host "$RETRIEVER_HOST" \
        --retriever-port "$RETRIEVER_PORT" \
        --retriever-topk 3 \
        --max-examples "$MAX_EXAMPLES" \
        --max-steps 5 \
        --temperature 0.2 \
        --top-p 0.95 \
        --seed "$ROLLOUT_SEED" \
        --resume
    done
  ) &
  pids+=("$!")
done

for pid in "${pids[@]}"; do
  wait "$pid"
done

"$PYTHON_BIN" "$PACKAGE_DIR/scripts/merge_rollouts.py" \
  --shards-root "$ROLLOUT_ROOT/shards" \
  --output-dir "$ROLLOUT_ROOT/merged"
