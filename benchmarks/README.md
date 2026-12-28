# Benchmarks

| Dataset | [Tool-Star](dev/) | [Our expansion](expanded/) per batch |
|---|---:|---:|
| NQ | 1,000 | 1,000 |
| TriviaQA | 1,000 | 1,000 |
| PopQA | 1,000 | 1,000 |
| HotpotQA | 200 | 1,000 |
| 2WikiMultiHopQA | 200 | 1,000 |
| MuSiQue | 200 | 705 |
| Bamboogle | 125 | 125 |
| **Total** | **3,725** | **5,830** |

The 200-question samples come from the official Tool-Star benchmarks. We drew the larger samples at random from the corresponding development sets.

Run from the repository root with the [retriever](../README.md#2-start-the-retriever) running.

```bash
export MODEL_PATH="HJCHJC/SearchSkill-SFT-7B-Instruct"
bash reinforcement_learning/scripts/evaluate_policy.sh all
BENCHMARK_BATCH=2 bash reinforcement_learning/scripts/evaluate_policy.sh multihop
BENCHMARK_SPLIT=toolstar bash reinforcement_learning/scripts/evaluate_policy.sh all
```

`BENCHMARK_BATCH` accepts `1` (default), `2` or `3`. `BENCHMARK_SPLIT` accepts `expanded` (default), `toolstar` (alias `dev`) or [`full`](full/).
