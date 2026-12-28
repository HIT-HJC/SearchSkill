#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${MODEL_PATH:?Set MODEL_PATH to the merged 3B self-skill SFT checkpoint}"
export TOKENIZERS_PARALLELISM=false VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
exec "${PYTHON_BIN:-python}" -u "$here/grpo_skill.py" \
    --model "$MODEL_PATH" \
    --out "${OUTPUT_DIR:-$here/../runs/skill_grpo_3b}" \
    --gpus "${GPU_IDS_CSV:-${CUDA_VISIBLE_DEVICES:-0,1,2,3}}" \
    --retriever-host "${RETRIEVER_HOST:-127.0.0.1}" \
    --retriever-port "${RETRIEVER_PORT:-8000}" \
    "$@"
