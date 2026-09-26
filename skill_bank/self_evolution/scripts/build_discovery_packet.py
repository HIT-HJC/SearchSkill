#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--discovery", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.discovery)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("label_group") or "unlabeled")].append(row)

    groups = []
    for group, values in sorted(grouped.items()):
        labels = values[0].get("coverage_labels") or []
        groups.append(
            {
                "dataset": values[0].get("dataset"),
                "train_coverage_labels": labels,
                "example_count": len(values),
                "examples": [
                    {
                        "question": row.get("question"),
                        "gold_answers": row.get("gold_answers") or [],
                    }
                    for row in values
                ],
            }
        )

    packet = {
        "objective": (
            "Use available official training labels, same-model clusters for datasets "
            "without official type labels, and representative training questions to "
            "discover reusable retrieval behavior not covered by the current bank."
        ),
        "stage": args.stage,
        "provenance": {
            "source": str(args.discovery),
            "official_train_only": True,
            "test_examples_used": False,
            "teacher_model_used": False,
            "manual_bucket_names_or_descriptions": False,
            "labels_visible": True,
            "label_sources": (
                "Official author-provided train metadata where available; deterministic "
                "same-7B clusters for NQ and TriviaQA; no human-written label semantics."
            ),
        },
        "coverage": {
            "representative_questions": len(rows),
            "label_groups": len(groups),
            "datasets": sorted({str(row.get("dataset")) for row in rows}),
        },
        "label_groups": groups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(packet["coverage"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
