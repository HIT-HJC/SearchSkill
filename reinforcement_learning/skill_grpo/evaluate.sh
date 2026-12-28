#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"
source "$root/benchmarks/resolve.sh"
: "${MODEL_PATH:?Set MODEL_PATH to the merged SFT model or a GRPO checkpoint}"
case "${1:-all}" in
    all) datasets=(nq triviaqa popqa hotpotqa 2wiki musique bamboogle) ;;
    singlehop) datasets=(nq triviaqa popqa) ;;
    multihop) datasets=(hotpotqa 2wiki musique bamboogle) ;;
    nq|triviaqa|popqa|hotpotqa|2wiki|musique|bamboogle) datasets=("$1") ;;
    *) echo "Unknown dataset: $1" >&2; exit 2 ;;
esac
args=()
for name in "${datasets[@]}"; do
    path="$(benchmark_path "$name")"
    args+=(--dataset "$name" "$path")
done
model_name="$(basename "$MODEL_PATH")"
exec "${PYTHON_BIN:-python}" -u "$here/evaluate.py" \
    --model "$MODEL_PATH" \
    --out "${EVAL_ROOT:-$here/../runs/skill_grpo_eval}/$model_name/$BENCHMARK_LABEL" \
    --retriever-host "${RETRIEVER_HOST:-127.0.0.1}" \
    --retriever-port "${RETRIEVER_PORT:-8000}" \
    --max-samples "${MAX_SAMPLES:-0}" \
    "${args[@]}"
