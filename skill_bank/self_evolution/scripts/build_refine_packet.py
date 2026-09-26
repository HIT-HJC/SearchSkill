#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SKILL_RE = re.compile(r"^`([^`\n]+)`\s*$", re.MULTILINE)


def skill_ids(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(1).strip() for match in SKILL_RE.finditer(text)))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clip(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def compact(
    row: dict[str, Any],
    manifest_row: dict[str, Any],
    reveal_gold: bool,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "question": clip(row.get("question"), 320),
        "train_coverage_labels": manifest_row.get("coverage_labels") or [],
        "model_answer": clip(row.get("final_answer"), 120),
        "passed": bool(row.get("validation", {}).get("passed")),
        "steps": [],
    }
    for step in (row.get("steps") or [])[:4]:
        item["steps"].append(
            {
                "skill": step.get("primary_skill"),
                "action": step.get("action"),
                "query": clip(step.get("query"), 140),
                "checkpoint": clip(step.get("checkpoint"), 100),
                "remaining_goal": clip(step.get("remaining_goal"), 100),
                "reason": clip(step.get("reason"), 100),
            }
        )
    if reveal_gold:
        item["gold_answers"] = [
            clip(answer, 140) for answer in (row.get("gold_answers") or [])[:4]
        ]
    return item


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollout-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bank-path", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.rollout_dir / "trajectories.raw.jsonl")
    manifest = load_jsonl(args.manifest)
    bank_ids = set(skill_ids(args.bank_path.read_text(encoding="utf-8")))
    role_by_id = {
        str(row.get("id")): str(row.get("curriculum_role") or "unknown")
        for row in manifest
    }
    manifest_by_id = {str(row.get("id")): row for row in manifest}

    if args.ledger.exists():
        ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    else:
        ledger = {
            "criterion": "skill appears in at least one strict-EM successful trajectory",
            "success_trajectory_counts": {},
            "stage_updates": [],
        }
    cumulative = Counter(
        {
            str(key): int(value)
            for key, value in ledger.get("success_trajectory_counts", {}).items()
        }
    )

    skill_pass = Counter()
    skill_fail = Counter()
    stage_success_trajectories = Counter()
    label_stats: dict[str, Counter[str]] = defaultdict(Counter)
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {"passed": [], "failed": []}
    )
    role_stats: dict[str, Counter[str]] = defaultdict(Counter)

    for row in rows:
        passed = bool(row.get("validation", {}).get("passed"))
        row_id = str(row.get("id"))
        manifest_row = manifest_by_id.get(row_id, {})
        label = str(manifest_row.get("label_group") or "unlabeled")
        role = role_by_id.get(row_id, "unknown")
        label_stats[label]["processed"] += 1
        label_stats[label]["passed" if passed else "failed"] += 1
        role_stats[role]["processed"] += 1
        role_stats[role]["passed" if passed else "failed"] += 1
        grouped[label]["passed" if passed else "failed"].append(row)

        used = {
            str(step.get("primary_skill") or "")
            for step in (row.get("steps") or [])
            if str(step.get("primary_skill") or "") in bank_ids
        }
        for skill in used:
            (skill_pass if passed else skill_fail)[skill] += 1
            if passed:
                stage_success_trajectories[skill] += 1

    prior_stages = {
        str(update.get("stage"))
        for update in ledger.get("stage_updates", [])
        if isinstance(update, dict)
    }
    if args.stage not in prior_stages:
        cumulative.update(stage_success_trajectories)
        ledger.setdefault("stage_updates", []).append(
            {
                "stage": args.stage,
                "source_bank": str(args.bank_path),
                "new_success_trajectory_counts": dict(
                    sorted(stage_success_trajectories.items())
                ),
            }
        )
    protected = sorted(skill for skill, count in cumulative.items() if count > 0)
    ledger["success_trajectory_counts"] = dict(sorted(cumulative.items()))
    ledger["protected_skill_ids"] = protected
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    args.ledger.write_text(
        json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    examples = []
    for label, outcomes in sorted(grouped.items()):
        role = role_by_id.get(
            str((outcomes["passed"] or outcomes["failed"])[0].get("id")),
            "unknown",
        )
        examples.append(
            {
                "label_group": label,
                "curriculum_role": role,
                "statistics": dict(label_stats[label]),
                "successful_trajectories": [
                    compact(
                        outcomes["passed"][0],
                        manifest_by_id.get(str(outcomes["passed"][0].get("id")), {}),
                        reveal_gold=True,
                    )
                ]
                if role == "active" and outcomes["passed"]
                else [],
                "failed_trajectories": [
                    compact(
                        outcomes["failed"][0],
                        manifest_by_id.get(str(outcomes["failed"][0].get("id")), {}),
                        reveal_gold=False,
                    )
                ]
                if role == "active" and outcomes["failed"]
                else [],
            }
        )

    packet = {
        "objective": (
            "Refine the candidate bank using its complete official-train rollout. "
            "Correct trajectories prove useful skills; failed gold answers stay hidden."
        ),
        "stage": args.stage,
        "source_bank": str(args.bank_path),
        "source_rollout": str(args.rollout_dir),
        "overall": {
            "processed": len(rows),
            "passed": sum(
                bool(row.get("validation", {}).get("passed")) for row in rows
            ),
        },
        "curriculum_roles": {
            role: dict(stats) for role, stats in sorted(role_stats.items())
        },
        "skill_usage_by_trajectory": {
            "successful": dict(sorted(skill_pass.items())),
            "failed": dict(sorted(skill_fail.items())),
        },
        "protected_skill_ids": protected,
        "protection_rule": (
            "Every protected skill id has appeared in at least one strict-EM successful "
            "trajectory in this or an earlier stage. It must remain in the bank."
        ),
        "evidence_representation": (
            "All rollout outcomes contribute to aggregate label, role, and skill-use "
            "statistics. Compact trajectory pairs are included for active-stage label "
            "groups; replay groups are represented by complete aggregate statistics."
        ),
        "label_group_evidence": examples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "overall": packet["overall"],
                "protected_skill_ids": protected,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
