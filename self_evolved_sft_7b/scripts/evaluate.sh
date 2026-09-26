#!/usr/bin/env bash
set -euo pipefail

PACKAGE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd -- "$PACKAGE_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-73531}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PACKAGE_DIR/outputs}"
SKILL_BANK_PATH="${SKILL_BANK_PATH:-$PACKAGE_DIR/data/SkillBank_B4_final.md}"
ADAPTER_PATH="${ADAPTER_PATH:-$OUTPUT_ROOT/models/seed${SEED}/stage2}"
BENCHMARK_SPLIT="${BENCHMARK_SPLIT:-dev}"
RETRIEVER_HOST="${RETRIEVER_HOST:-127.0.0.1}"
RETRIEVER_PORT="${RETRIEVER_PORT:-8000}"
GPU_ID="${GPU_ID:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-0}"
EVAL_ROOT="$OUTPUT_ROOT/eval/seed${SEED}"

test -s "$SKILL_BANK_PATH" || { echo "Missing SkillBank: $SKILL_BANK_PATH" >&2; exit 2; }

if [[ "$BENCHMARK_SPLIT" != "dev" && "$BENCHMARK_SPLIT" != "full" ]]; then
  echo "BENCHMARK_SPLIT must be dev or full" >&2
  exit 2
fi
test -s "$ADAPTER_PATH/adapter_model.safetensors" || {
  echo "Missing Stage 2 adapter: $ADAPTER_PATH" >&2
  exit 2
}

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

for dataset in nq triviaqa popqa hotpotqa 2wiki musique bamboogle; do
  out="$EVAL_ROOT/$dataset"
  mkdir -p "$out"
  extra_args=()
  if [[ "$MAX_SAMPLES" -gt 0 ]]; then
    extra_args+=(--max-samples "$MAX_SAMPLES")
  fi
  CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" \
    "$REPO_ROOT/skill_bank/nq_eval/eval_nq_qwen_skillbank.py" \
      --model-path "$MODEL_PATH" \
      --adapter-path "$ADAPTER_PATH" \
      --data-path "$REPO_ROOT/benchmarks/$BENCHMARK_SPLIT/$dataset.jsonl" \
      --skill-bank-path "$SKILL_BANK_PATH" \
      --dataset-tag "$dataset" \
      --retriever-host "$RETRIEVER_HOST" \
      --retriever-port "$RETRIEVER_PORT" \
      --retriever-topk 3 \
      --out-jsonl "$out/trace.jsonl" \
      --out-json "$out/trace.json" \
      --summary-json "$out/summary.json" \
      --log-file "$out/run.log" \
      --temperature 0.0 \
      --top-p 0.95 \
      --dtype bfloat16 \
      --disable-thinking \
      --strict-em-only \
      --print-every 25 \
      "${extra_args[@]}"
done

"$PYTHON_BIN" "$PACKAGE_DIR/scripts/summarize_results.py" \
  --input-dir "$EVAL_ROOT" \
  --output "$EVAL_ROOT/all_summary.json" \
  --seed "$SEED"
