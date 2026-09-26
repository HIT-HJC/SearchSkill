# Local 7B SkillBank evolution: B0 to B4

This package contains the local Qwen2.5-7B-Instruct bank-construction code used before the [two-stage SFT pipeline](../../self_evolved_sft_7b/README.md). It includes the original curriculum, discovery prompts, rollout-feedback packets, and refinement prompts. The launcher replaces the experiment's Slurm jobs and machine-specific paths with explicit model, GPU, retriever, and output arguments.

## Four rounds

Each round performs **discovery → candidate bank → retrieval rollouts → feedback → refined bank**. The refined bank becomes the next round's input.

| Output | Active dataset(s) | Discovery questions | Active rollouts | Replay rollouts |
|---|---|---:|---:|---:|
| B1 | NQ, TriviaQA | 120 | 240 | 120 |
| B2 | HotpotQA | 120 | 360 | 240 |
| B3 | 2WikiMultiHopQA | 120 | 360 | 280 |
| B4 | MuSiQue | 120 | 360 | 320 |

Sampling balances dataset-provided labels; NQ and TriviaQA use eight clusters from the same 7B model's question embeddings. Within each round, discovery questions and rollout questions are disjoint. Questions can be reused across rounds. Replay samples check skills on the other datasets.

All rollout outcomes contribute to feedback statistics. Each active label group supplies up to one successful and one failed trajectory; replay groups supply aggregate statistics. Successful examples include their training answers, while failed-example answers are hidden. A skill used in a successful, protocol-valid exact-match trajectory is recorded in a cumulative ledger and its ID is retained in subsequent banks. Each round has one discovery call and one refinement call, with one structural-repair call if a generated bank fails validation.

The six-card B0 is reused from [`../inputs/seed_skill_bank.md`](../inputs/seed_skill_bank.md). The archived final bank remains [`../../self_evolved_sft_7b/data/SkillBank_B4_final.md`](../../self_evolved_sft_7b/data/SkillBank_B4_final.md). Intermediate candidate/refined banks and feedback artifacts are produced by the commands below; historical B1–B3 artifacts are not included in this release.

## Run from the released training pool

Use the environment and retriever setup in the [7B SFT README](../../self_evolved_sft_7b/README.md). Commands below run from the repository root. No API model is called.

```bash
export EVOLUTION_OUTPUT="$PWD/skill_bank/self_evolution/outputs"
export MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"
export RETRIEVER_HOST="127.0.0.1"
export RETRIEVER_PORT=8000

# CPU only: verify the released manifest and prepare all four rounds.
python skill_bank/self_evolution/scripts/run_pipeline.py \
  --model-path "$MODEL_PATH" \
  --output-dir "$EVOLUTION_OUTPUT" --prepare-only

# Start model execution; select devices explicitly for your machine.
python skill_bank/self_evolution/scripts/run_pipeline.py \
  --model-path "$MODEL_PATH" \
  --output-dir "$EVOLUTION_OUTPUT" \
  --retriever-host "$RETRIEVER_HOST" --retriever-port "$RETRIEVER_PORT" \
  --gpu-ids 0,1,2,3,4,5 --resume
```

Pass the same retriever arguments to preparation if you use a nondefault endpoint. Use `--dry-run --gpu-ids ...` to inspect commands without writing files, loading a model, or contacting the retriever. The first listed GPU runs bank generation. During rollout, the six shards are distributed across the listed GPUs; each GPU runs one worker at a time. Fewer GPUs are supported.

The default source is the released 8,000-example SFT manifest, including its saved coverage labels. `restore_source_manifest.py` verifies the shard checksums and reverses the original four-shard concatenation and six-shard redistribution to recover the source order used for evolution. Pass `--source /path/to/manifest.jsonl` to use an already ordered source instead.

Generation uses temperature 0.2, top-p 0.95, a maximum of 10,000 new tokens, and the original evolution seed 75631 with its round offsets. Feedback rollouts use six decision steps and top-3 retrieval. The portable launcher explicitly seeds the shared rollout runner with 42; the original evolution launcher did not set a rollout seed. Regenerated banks therefore need not match the archived B4 byte for byte. To train with the archived bank, use the SFT package's default bank path.

Outputs:

```text
outputs/
  banks/B0.md
  banks/B1.candidate.md, B1.final.md, ..., B4.final.md
  banks/*.request.json, *.metadata.json, *.raw.json
  manifests/b1/... through manifests/b4/...
  packets/b*_discovery.json, b*_refine.json
  rollouts/b*_candidate/{shards,merged}/...
  reports/b*_success_ledger.json
  reports/skill_success_ledger.json
  SkillBank_B4_final.md
  run_config.json, completed/, logs/
```

Resume with the same arguments plus `--resume`. Completed steps are checked against their inputs and output hashes. Changed code, data, or configuration requires a new output directory. Run one launcher per output directory.

## Continue to trajectories, SFT, and evaluation

The shared scripts accept `SKILL_BANK_PATH`, so the selected bank is used consistently during rollout, Stage 2 data construction, and evaluation. Use a fresh `OUTPUT_ROOT` for a newly evolved bank.

```bash
export SKILL_BANK_PATH="$EVOLUTION_OUTPUT/SkillBank_B4_final.md"
export OUTPUT_ROOT="$PWD/self_evolved_sft_7b/outputs/new_bank"
export GPU_IDS_CSV="0,1,2,3,4,5"
export MAX_EXAMPLES=0
bash self_evolved_sft_7b/scripts/run_rollouts.sh

export CUDA_VISIBLE_DEVICES="0,1,2,3"
export NUM_GPUS=4
export SEED=73531
bash self_evolved_sft_7b/scripts/train_two_stage.sh

export ADAPTER_PATH="$OUTPUT_ROOT/models/seed${SEED}/stage2"
export GPU_ID=0
export BENCHMARK_SPLIT=dev
bash self_evolved_sft_7b/scripts/evaluate.sh
```

For the 3B policy trained on the shared 7B data and bank, see [`self_evolved_sft_3b/`](../../self_evolved_sft_3b/README.md).

## Optional: rebuild coverage labels and the source pool

The released manifest already contains the labels, so this step is unnecessary for the four-round workflow above. These upstream scripts expose the original same-model clustering and training-pool selection procedures:

```bash
for dataset in nq triviaqa; do
  CUDA_VISIBLE_DEVICES=0 python skill_bank/self_evolution/scripts/self_cluster_questions.py \
    --source "$dataset" --model-path "$MODEL_PATH" \
    --output-json "$PWD/skill_bank/self_evolution/outputs/preparation/${dataset}_clusters.json"
done

python skill_bank/self_evolution/scripts/prepare_training_pool.py \
  --source-root "$PWD/data_preparation/samples" \
  --eval-root "$PWD/benchmarks/full" \
  --self-cluster-json "$PWD/skill_bank/self_evolution/outputs/preparation/nq_clusters.json" \
  --self-cluster-json "$PWD/skill_bank/self_evolution/outputs/preparation/triviaqa_clusters.json" \
  --output-root "$PWD/skill_bank/self_evolution/outputs/preparation/pool"
```

Then supply `outputs/preparation/pool/sft/manifest.jsonl` as `--source`, with a separate evolution output directory. The upstream builder preserves the original reserved validation/discovery pools before selecting 8,000 SFT questions. Its reserved discovery files are not the four-round discovery sets above; `build_manifests.py` constructs those from the selected source pool. Evaluation questions are used only for overlap removal, and missing evaluation files cause an error. Rebuilding from changed samples or model embeddings can change the selected pool; the released shards are the fixed reference.

## Core files

| Script | Role |
|---|---|
| `self_cluster_questions.py` | Mean-pooled question embeddings and cosine k-means |
| `prepare_training_pool.py` | Metadata coverage, overlap removal, and source selection |
| `restore_source_manifest.py` | Recover the ordered source from released shards |
| `build_manifests.py` | Four-round active/replay and discovery sampling |
| `build_discovery_packet.py` | Representative training questions for bank discovery |
| `generate_bank.py` | Discovery/refinement prompts, local generation, and bank validation |
| `build_refine_packet.py` | Rollout feedback and cumulative successful-skill ledger |
| `run_pipeline.py` | Portable execution and checked resumption |

The first two scripts come from the original transferable training-pool preparation. The discovery, generation, feedback, and round-sampling scripts come from the original fourth-version 7B evolution experiment; their model decisions and sampling rules are retained. The existing SFT package supplies the shared rollout and merging code.

CPU checks can be run with `python -m unittest discover -s skill_bank/self_evolution/tests`.
