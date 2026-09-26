# 3B policy with the 7B-evolved SkillBank

This entry reproduces the 3B training configuration by reusing the 7B-evolved B4 and the **same prepared Stage 1/Stage 2 datasets** as the 7B run. The policy backbone is Qwen2.5-3B-Instruct. The original 3B launch script fixes those inputs; it does not run an independent 3B B0-to-B4 evolution or generate new 3B trajectories.

Prepare the data using [`self_evolved_sft_7b/`](../self_evolved_sft_7b/README.md). Use the same environment and retriever. From the repository root:

```bash
export SOURCE_OUTPUT_ROOT="$PWD/self_evolved_sft_7b/outputs"
export OUTPUT_ROOT="$PWD/self_evolved_sft_3b/outputs"
export MODEL_PATH="Qwen/Qwen2.5-3B-Instruct"
export SKILL_BANK_PATH="$PWD/self_evolved_sft_7b/data/SkillBank_B4_final.md"
export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NUM_GPUS=4
export GPU_ID=0
export SEED=42
export BENCHMARK_SPLIT=dev
export RETRIEVER_HOST="127.0.0.1"
export RETRIEVER_PORT=8000

bash self_evolved_sft_3b/scripts/train_and_evaluate.sh
```

When using a newly evolved bank, set `SKILL_BANK_PATH` to that bank and `SOURCE_OUTPUT_ROOT` to its corresponding prepared 7B run. The wrapper checks that both training and validation files already exist for each stage. It uses the shared trainer and evaluator, with separate 3B model/evaluation output directories. Stage 1 uses 8,192-token sequences, learning rate 7e-5, and two epochs; Stage 2 uses 12,288-token sequences, learning rate 1e-5, and one epoch. These are the original 3B settings and match the 7B recipe.

## Reported result

| NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 35.80 | 53.90 | 43.90 | 39.50 | 35.50 | 11.50 | 24.00 | 34.87 |

Values are strict EM in percent, transcribed from the existing repository result plot into [`expected_results/reported_metrics.json`](expected_results/reported_metrics.json). This file records aggregate metrics, not original per-example traces. A new evaluation writes traces, dataset summaries, and `all_summary.json` under `OUTPUT_ROOT/eval/seed42/`.
