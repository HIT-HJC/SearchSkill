# SearchSkill-skillRL-3b-Instruct

Start with a merged 3B self-skill SFT checkpoint. Each rollout selects skills from the [13-card B4 bank](../../self_evolved_sft_7b/data/SkillBank_B4_final.md), reads the selected cards, and issues one search or answer. The reward combines exact match, evidence hits and efficient correct answers, with penalties for repeated queries, mismatched skills and unfinished episodes.

## Train

Use Linux, Python 3.11 and the [E5 retriever](../../README.md) with top-3 retrieval. Run from the repository root in a dedicated environment. The first GPU holds the policy and frozen reference. The other three generate rollouts with vLLM V0.

```bash
python -m pip install -r reinforcement_learning/skill_grpo/requirements.txt
export MODEL_PATH=/path/to/merged-3b-self-skill-sft
export RETRIEVER_HOST=127.0.0.1 RETRIEVER_PORT=8000
GPU_IDS_CSV=0,1,2,3 bash reinforcement_learning/skill_grpo/train.sh --hours 0
```

Training samples 24 questions per step from [3,400 training questions](data/train_pool.jsonl), with eight rollouts per question, learning rate `1e-6` and KL coefficient `0.001`. Steps 80 and 400 are saved under `reinforcement_learning/runs/skill_grpo_3b/`. Set `OUTPUT_DIR` to choose another run directory. The command above disables the wall-time limit.

## Evaluate

With the retriever running, evaluate the [released step 400 model](https://huggingface.co/HJCHJC/SearchSkill-skillRL-3b-Instruct) directly.

```bash
MODEL_PATH="HJCHJC/SearchSkill-skillRL-3b-Instruct" bash reinforcement_learning/skill_grpo/evaluate.sh all
```

To reproduce the [reported results](results/toolstar.json), evaluate the SFT checkpoint and both GRPO checkpoints.

```bash
run=reinforcement_learning/runs/skill_grpo_3b
for model in "$MODEL_PATH" "$run/step_0080" "$run/step_0400"; do
  MODEL_PATH="$model" BENCHMARK_SPLIT=toolstar \
    bash reinforcement_learning/skill_grpo/evaluate.sh all
done
```

Each evaluation writes predictions and `summary.json` under `reinforcement_learning/runs/skill_grpo_eval/<model>/<split>/`. EM and F1 are macro averages over datasets. Searches are averaged over all questions.

## Results

| Checkpoint | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Macro EM | Macro F1 | Searches/question |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 35.2 | 54.1 | 43.4 | 39.0 | 35.0 | 10.5 | 24.8 | 34.57 | 43.00 | 2.42 |
| GRPO step 80 | 36.2 | 57.7 | 44.4 | 35.0 | 38.0 | 13.5 | 25.6 | 35.77 | 44.76 | 1.19 |
| GRPO step 400 | 40.3 | 60.1 | 48.4 | 36.5 | 43.0 | 13.0 | 25.6 | **38.13** | **46.45** | **1.09** |

Run `python assets/results/plot_skill_grpo_results.py` from the repository root to regenerate the [comparison chart](../../assets/results/skill_grpo_3b_results.svg) from [step 400](results/toolstar.json) and the [three 3B baselines](../../assets/results/plot_self_evolved_results.py).
