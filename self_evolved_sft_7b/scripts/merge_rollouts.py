#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge rollout shard directories into one rollout directory.")
    parser.add_argument("--shards-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw: list[dict[str, Any]] = []
    passed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    for shard_dir in sorted(path for path in args.shards_root.glob("shard_*") if path.is_dir()):
        raw.extend(load_jsonl(shard_dir / "trajectories.raw.jsonl"))
        passed.extend(load_jsonl(shard_dir / "trajectories.passed.jsonl"))
        failed.extend(load_jsonl(shard_dir / "trajectories.failed.jsonl"))

    append_rows(args.output_dir / "trajectories.raw.jsonl", raw)
    append_rows(args.output_dir / "trajectories.passed.jsonl", passed)
    append_rows(args.output_dir / "trajectories.failed.jsonl", failed)

    datasets: dict[str, dict[str, int]] = defaultdict(lambda: {"processed": 0, "passed": 0})
    skills: Counter[str] = Counter()
    for row in raw:
        dataset = row.get("dataset") or "unknown"
        datasets[dataset]["processed"] += 1
        if row.get("validation", {}).get("passed"):
            datasets[dataset]["passed"] += 1
        for step in row.get("steps", []) or []:
            if step.get("primary_skill"):
                skills[step["primary_skill"]] += 1
    summary = {
        "processed": len(raw),
        "passed": len(passed),
        "failed": len(failed),
        "answer_em": sum(1 for row in raw if row.get("validation", {}).get("em")),
        "datasets": dict(datasets),
        "skills": dict(skills.most_common()),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"event": "merge_done", "output_dir": str(args.output_dir), **summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
