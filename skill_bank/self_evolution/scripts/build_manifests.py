#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


STAGES: dict[str, dict[str, dict[str, int]]] = {
    "b1": {
        "active": {"nq": 120, "triviaqa": 120},
        "replay": {"hotpotqa": 40, "2wiki": 40, "musique": 40},
    },
    "b2": {
        "active": {"hotpotqa": 360},
        "replay": {"2wiki": 80, "musique": 80, "nq": 40, "triviaqa": 40},
    },
    "b3": {
        "active": {"2wiki": 360},
        "replay": {"hotpotqa": 120, "musique": 80, "nq": 40, "triviaqa": 40},
    },
    "b4": {
        "active": {"musique": 360},
        "replay": {"hotpotqa": 120, "2wiki": 120, "nq": 40, "triviaqa": 40},
    },
}


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def stable_seed(seed: int, *parts: str) -> int:
    payload = "|".join([str(seed), *parts]).encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def label_key(row: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    labels = tuple(sorted(str(x) for x in (row.get("coverage_labels") or [])))
    return str(row.get("dataset")), labels or ("unlabeled",)


def balanced_take(
    rows: list[dict[str, Any]],
    count: int,
    seed: int,
    excluded: set[str] | None = None,
) -> list[dict[str, Any]]:
    excluded = excluded or set()
    grouped: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row.get("id")) not in excluded:
            grouped[label_key(row)].append(row)
    for key, values in grouped.items():
        random.Random(stable_seed(seed, key[0], *key[1])).shuffle(values)

    keys = sorted(grouped)
    selected: list[dict[str, Any]] = []
    offsets = {key: 0 for key in keys}
    while len(selected) < count:
        progressed = False
        for key in keys:
            offset = offsets[key]
            if offset < len(grouped[key]):
                selected.append(grouped[key][offset])
                offsets[key] += 1
                progressed = True
                if len(selected) == count:
                    break
        if not progressed:
            break
    if len(selected) != count:
        raise RuntimeError(f"Requested {count} rows but selected {len(selected)}")
    return selected


def annotate(
    rows: list[dict[str, Any]], stage: str, role: str
) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        item = dict(row)
        item["round"] = stage
        item["curriculum_role"] = role
        dataset, labels = label_key(row)
        item["label_group"] = dataset + "|" + "|".join(labels)
        result.append(item)
    return result


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    datasets = Counter(str(row.get("dataset")) for row in rows)
    labels = Counter(str(row.get("label_group")) for row in rows)
    roles = Counter(str(row.get("curriculum_role")) for row in rows)
    return {
        "total": len(rows),
        "datasets": dict(sorted(datasets.items())),
        "roles": dict(sorted(roles.items())),
        "label_groups": dict(sorted(labels.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=75631)
    parser.add_argument("--discovery-count", type=int, default=120)
    parser.add_argument("--num-shards", type=int, default=6)
    args = parser.parse_args()

    source = load_jsonl(args.source)
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source:
        pools[str(row.get("dataset"))].append(row)

    report: dict[str, Any] = {
        "seed": args.seed,
        "source": str(args.source),
        "method": {
            "curriculum": "fixed_first_version_dataset_order",
            "sampling": "round_robin_over_official_train_labels",
            "labels_visible_to_bank_writer": True,
            "manual_bucket_descriptions": False,
            "anonymous_profile_curriculum": False,
            "discovery_disjoint_from_stage_rollout": True,
        },
        "stages": {},
    }

    for stage_index, (stage, spec) in enumerate(STAGES.items(), start=1):
        stage_seed = args.seed + stage_index * 1000
        rollout_rows: list[dict[str, Any]] = []
        active_ids: set[str] = set()
        for role in ("active", "replay"):
            for dataset, count in spec[role].items():
                selected = balanced_take(
                    pools[dataset],
                    count,
                    stable_seed(stage_seed, role, dataset),
                )
                if role == "active":
                    active_ids.update(str(row.get("id")) for row in selected)
                rollout_rows.extend(annotate(selected, stage, role))

        active_datasets = set(spec["active"])
        discovery_pool = [
            row
            for row in source
            if str(row.get("dataset")) in active_datasets
        ]
        discovery = balanced_take(
            discovery_pool,
            args.discovery_count,
            stable_seed(stage_seed, "discovery"),
            excluded=active_ids,
        )
        discovery = annotate(discovery, stage, "discovery")

        random.Random(stable_seed(stage_seed, "rollout_shuffle")).shuffle(rollout_rows)
        stage_dir = args.output_dir / stage
        write_jsonl(stage_dir / "manifest.jsonl", rollout_rows)
        write_jsonl(stage_dir / "discovery.jsonl", discovery)
        for shard in range(args.num_shards):
            write_jsonl(
                stage_dir / f"shard_{shard:02d}.jsonl",
                rollout_rows[shard :: args.num_shards],
            )
        report["stages"][stage] = {
            "active_spec": spec["active"],
            "replay_spec": spec["replay"],
            "rollout": summarize(rollout_rows),
            "discovery": summarize(discovery),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "manifest_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
