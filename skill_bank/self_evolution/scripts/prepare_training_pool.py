#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCES = ("nq", "triviaqa", "hotpotqa", "2wiki", "musique")
SPACE_RE = re.compile(r"\s+")


def normalize(text: Any) -> str:
    return SPACE_RE.sub(" ", str(text or "")).strip().lower()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def answer_list(row: dict[str, Any]) -> list[str]:
    answers = row.get("golden_answers") or row.get("gold_answers") or row.get("answers") or []
    if isinstance(answers, str):
        answers = [answers]
    return [str(answer).strip() for answer in answers if str(answer).strip()]


def structural_labels(row: dict[str, Any]) -> list[str]:
    """Use dataset-provided structure only; never infer a type from question words."""
    metadata = row.get("metadata") or {}
    labels: list[str] = []
    for key, value in sorted(metadata.items()):
        if key in {"context", "supporting_facts"}:
            continue
        if isinstance(value, (str, int, float, bool)) and str(value).strip():
            labels.append(f"{key}:{value}")
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            labels.append(f"{key}_length:{len(value)}")
    return labels or ["metadata:unlabeled"]


def profile_key(source: str, labels: list[str]) -> str:
    raw = source + "|" + "|".join(labels)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def load_eval_questions(source: str, eval_root: Path) -> set[str]:
    path = eval_root / f"{source}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation data for overlap filtering: {path}")
    return {
        normalize(row.get("question"))
        for row in load_jsonl(path)
        if normalize(row.get("question"))
    }


def load_source(
    source: str,
    self_clusters: dict[str, str],
    source_root: Path,
    eval_root: Path,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    path = source_root / source / "train_sample_full.jsonl"
    eval_questions = load_eval_questions(source, eval_root)
    rows: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    for raw in load_jsonl(path):
        source_id = str(raw.get("id") or "").strip()
        question = str(raw.get("question") or "").strip()
        answers = answer_list(raw)
        normalized_question = normalize(question)
        if not source_id or not question or not answers:
            drops["incomplete"] += 1
            continue
        if source_id in seen_ids or normalized_question in seen_questions:
            drops["duplicate_train"] += 1
            continue
        if normalized_question in eval_questions:
            drops["eval_question_overlap"] += 1
            continue
        seen_ids.add(source_id)
        seen_questions.add(normalized_question)
        labels = structural_labels(raw)
        cluster = self_clusters.get(f"{source}:{source_id}")
        if labels == ["metadata:unlabeled"] and cluster:
            labels = [f"same_7b_cluster:{cluster}"]
        rows.append(
            {
                "id": f"{source}:{source_id}",
                "source_id": source_id,
                "dataset": source,
                "question": question,
                "gold_answers": answers,
                "coverage_labels": labels,
                "profile_key": profile_key(source, labels),
            }
        )
    return rows, drops


def round_robin_strata(
    rows: list[dict[str, Any]],
    count: int,
    rng: random.Random,
    excluded: set[str],
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["id"] not in excluded:
            buckets[row["profile_key"]].append(row)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    keys = sorted(buckets)
    rng.shuffle(keys)
    selected: list[dict[str, Any]] = []
    while keys and len(selected) < count:
        next_keys: list[str] = []
        for key in keys:
            bucket = buckets[key]
            if bucket and len(selected) < count:
                selected.append(bucket.pop())
            if bucket:
                next_keys.append(key)
        keys = next_keys
    return selected


def source_allocations(rows: list[dict[str, Any]], total: int) -> dict[str, int]:
    capacities: Counter[str] = Counter()
    for row in rows:
        capacities[row["dataset"]] += 1
    weights = {source: math.sqrt(max(1, capacities[source])) for source in SOURCES}
    weight_sum = sum(weights.values())
    allocation = {
        source: min(capacities[source], int(total * weights[source] / weight_sum))
        for source in SOURCES
    }
    remaining = total - sum(allocation.values())
    while remaining > 0:
        progressed = False
        for source in sorted(SOURCES, key=lambda item: (-weights[item], item)):
            if allocation[source] < capacities[source]:
                allocation[source] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break
    return allocation


def shard_rows(rows: list[dict[str, Any]], output_dir: Path, shards: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "manifest.jsonl", rows)
    for shard in range(shards):
        write_jsonl(output_dir / f"shard_{shard:02d}.jsonl", rows[shard::shards])


def counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total": len(rows),
        "datasets": dict(Counter(row["dataset"] for row in rows)),
        "profiles": dict(Counter(row["profile_key"] for row in rows)),
        "unique_profiles": len({row["profile_key"] for row in rows}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT / "data_preparation/samples")
    parser.add_argument("--eval-root", type=Path, default=REPO_ROOT / "benchmarks/full")
    parser.add_argument("--seed", type=int, default=72531)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--validation-count", type=int, default=320)
    parser.add_argument("--discovery-counts", default="200,320,440,560")
    parser.add_argument("--sft-total", type=int, default=8000)
    parser.add_argument("--self-cluster-json", type=Path, action="append", default=[])
    args = parser.parse_args()

    rng = random.Random(args.seed)
    self_clusters: dict[str, str] = {}
    cluster_provenance: list[dict[str, Any]] = []
    for path in args.self_cluster_json:
        payload = json.loads(path.read_text(encoding="utf-8"))
        self_clusters.update(payload.get("assignments") or {})
        cluster_provenance.append(
            {
                "path": str(path),
                "source": payload.get("source"),
                "model_path": payload.get("model_path"),
                "method": payload.get("method"),
                "cluster_count": payload.get("cluster_count"),
            }
        )
    all_rows: list[dict[str, Any]] = []
    drop_summary: dict[str, dict[str, int]] = {}
    for source in SOURCES:
        source_rows, drops = load_source(source, self_clusters, args.source_root, args.eval_root)
        all_rows.extend(source_rows)
        drop_summary[source] = dict(drops)

    validation = round_robin_strata(all_rows, args.validation_count, rng, set())
    used = {row["id"] for row in validation}
    validation = [dict(row, round="bank_validation") for row in validation]
    shard_rows(validation, args.output_root / "bank_validation", args.shards)

    discovery_counts = [int(value) for value in args.discovery_counts.split(",") if value.strip()]
    discovery_summaries: dict[str, Any] = {}
    for index, target in enumerate(discovery_counts, start=1):
        selected = round_robin_strata(all_rows, target, rng, used)
        used.update(row["id"] for row in selected)
        selected = [dict(row, round=f"b{index}_discovery") for row in selected]
        shard_rows(selected, args.output_root / f"b{index}_discovery", args.shards)
        discovery_summaries[f"b{index}"] = counts(selected)

    allocation = source_allocations([row for row in all_rows if row["id"] not in used], args.sft_total)
    sft_rows: list[dict[str, Any]] = []
    for source in SOURCES:
        source_pool = [row for row in all_rows if row["dataset"] == source]
        selected = round_robin_strata(source_pool, allocation[source], rng, used)
        used.update(row["id"] for row in selected)
        sft_rows.extend(selected)
    rng.shuffle(sft_rows)
    sft_rows = [dict(row, round="sft") for row in sft_rows]
    shard_rows(sft_rows, args.output_root / "sft", args.shards)

    summary = {
        "seed": args.seed,
        "method": {
            "source": "official train-derived local copies",
            "coverage": "round-robin over dataset-provided structural metadata",
            "question_keyword_classification": False,
            "unlabeled_coverage": "same-7B hidden-state clustering without category names",
            "test_question_overlap_removed": True,
            "sft_source_allocation": "proportional to sqrt(available official-train pool size)",
        },
        "source_pool": counts(all_rows),
        "self_cluster_provenance": cluster_provenance,
        "drops": drop_summary,
        "validation": counts(validation),
        "discovery": discovery_summaries,
        "sft_allocation": allocation,
        "sft": counts(sft_rows),
    }
    write_json(args.output_root / "coverage_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
