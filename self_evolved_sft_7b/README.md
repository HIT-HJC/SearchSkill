# Minimal 7B Self-Evolved SFT Reproduction

This folder contains the smallest public reproduction path for the 7B self-evolved SearchSkill SFT experiment. It uses Qwen2.5-7B-Instruct locally for trajectory generation and does not require a closed-source teacher or an API key.

Included:

- the final self-evolved B4 SkillBank;
- the exact 8,000-example rollout manifest;
- local 7B trajectory generation and filtering;
- Stage 1 skill-execution SFT and Stage 2 select-read-act SFT;
- seven-benchmark evaluation and the three released seed summaries.

The complete B0-to-B4 construction workflow is available in [`skill_bank/self_evolution/`](../skill_bank/self_evolution/README.md). This SFT entry starts from the released B4 by default. Set `SKILL_BANK_PATH` to use a newly evolved bank throughout rollout, Stage 2 data construction, and evaluation, together with a fresh `OUTPUT_ROOT`.

## 1. Install One Environment

Run from the repository root on Linux with CUDA GPUs:

```bash
conda create -n searchskill-sft python=3.10 -y
conda activate searchskill-sft

# Match this wheel index to your CUDA driver when necessary.
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r self_evolved_sft_7b/requirements.txt
```

The released run used Python 3.10, PyTorch 2.6.0, Transformers 4.57.1, Datasets 3.4.1, PEFT 0.15.0, and Accelerate 1.10.1.

## 2. Start the Retriever

Download or build a Wikipedia-2018 E5 index and corpus, then use the repository retriever:

```bash
export HF_MODELS="$PWD/models"
export HF_CACHE="$PWD/.cache/huggingface"
export E5_INDEX_PATH="/path/to/e5_index"
export E5_CORPUS_PATH="/path/to/wiki18_corpus.jsonl"
export RETRIEVER_HOST="127.0.0.1"
export RETRIEVER_PORT="8000"
export FAISS_GPU=0

bash data_preparation/samples/trajectory_pruning/start_local_retriever.sh
```

The corpus is external because the Wikipedia index is too large for Git. No credential is read by any script in this folder.

## 3. Generate 7B Trajectories

In a second shell, activate the same environment and run a small smoke test first:

```bash
conda activate searchskill-sft
export MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export RETRIEVER_HOST="127.0.0.1"
export RETRIEVER_PORT="8000"
export GPU_IDS_CSV="0"
export MAX_EXAMPLES=2

bash self_evolved_sft_7b/scripts/run_rollouts.sh
```

`MAX_EXAMPLES` is applied to each of the six manifest shards. For the complete 8,000-example rollout, use all available rollout GPUs and set it to zero:

```bash
export GPU_IDS_CSV="0,1,2,3,4,5"
export MAX_EXAMPLES=0
bash self_evolved_sft_7b/scripts/run_rollouts.sh
```

The script resumes completed records and writes generated files under `self_evolved_sft_7b/outputs/rollout/`.

## 4. Run Two-Stage SFT

The default seed is the main reported seed, 73531. The released configuration used four GPUs:

```bash
export MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NUM_GPUS=4
export SEED=73531

bash self_evolved_sft_7b/scripts/train_two_stage.sh
```

Stage 1 trains skill-grounded search and answer actions for two epochs. Stage 2 starts from the Stage 1 adapter, repacks the same trajectories into the select-read-act protocol, and trains for one epoch. The final adapter is written to:

```text
self_evolved_sft_7b/outputs/models/seed73531/stage2
```

To reproduce the other stability runs, repeat training with `SEED=74531` and `SEED=42`. The rollout and constructed SFT datasets are reused.

`DATA_ROOT` defaults to `OUTPUT_ROOT/sft_data` and can point to already prepared Stage 1/Stage 2 data. The [3B training entry](../self_evolved_sft_3b/README.md) reuses these exact datasets and the 7B-evolved bank with a 3B policy backbone.

## 5. Evaluate Seven Tasks

The `dev` split matches the reported evaluation panels: 1,000 examples each for NQ, TriviaQA, and PopQA; 200 each for HotpotQA, 2Wiki, and MuSiQue; and 125 for Bamboogle.

```bash
export MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export ADAPTER_PATH="$PWD/self_evolved_sft_7b/outputs/models/seed73531/stage2"
export BENCHMARK_SPLIT=dev
export GPU_ID=0
export SEED=73531

bash self_evolved_sft_7b/scripts/evaluate.sh
```

The combined result is saved as `self_evolved_sft_7b/outputs/eval/seed73531/all_summary.json`. Compare it with `expected_results/seed73531.json`.

## Released 7B Result

| Seed | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 73531 | 38.0 | 59.2 | 47.4 | 39.5 | 40.0 | 12.5 | 31.2 | 38.26 |
| 74531 | 37.9 | 57.2 | 47.5 | 39.0 | 38.5 | 14.5 | 28.0 | 37.51 |
| 42 | 37.3 | 58.6 | 46.8 | 39.0 | 37.5 | 11.5 | 32.8 | 37.64 |
