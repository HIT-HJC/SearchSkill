#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


SYSTEM = (
    "You are a SearchSkill policy model. You never have direct access to search results unless "
    "they are given inside <information>...</information>. First emit "
    "<skill>skill-1|skill-2</skill>, then exactly one <search>query</search> or "
    "<answer>span</answer>, and stop. Do not output explanations or <information> yourself."
)
SPACE_RE = re.compile(r"\s+")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact(text: Any, limit: int) -> str:
    value = str(text or "").strip()
    return value if len(value) <= limit else value[:limit].rstrip()


def unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def search_steps(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        step
        for step in row.get("steps") or []
        if step.get("action") in {"search", "verify"}
        and str(step.get("query") or "").strip()
        and str(step.get("retrieved") or "").strip()
    ]


def build_messages(row: dict[str, Any], max_retrieved_chars: int) -> tuple[list[dict[str, str]], list[str]]:
    searches = search_steps(row)
    skills = unique(str(step.get("primary_skill") or "").strip() for step in row.get("steps") or [])
    budget = len(searches)
    initial = (
        f"Question: {row['question']}\n"
        f"Recommended skills: {', '.join(skills)}\n"
        f"Suggested search budget: {budget}\n"
        "Do not repeat an unchanged search. Continue only for a missing entity, relation, or attribute. "
        "Answer immediately once the exact span is supported."
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": initial},
    ]
    recent: list[str] = []
    for index, step in enumerate(searches, start=1):
        skill = str(step.get("primary_skill") or skills[0]).strip()
        query = str(step.get("query") or "").strip()
        messages.append({"role": "assistant", "content": f"<skill>{skill}</skill>\n<search>{query}</search>"})
        recent.append(query)
        info = compact(step.get("retrieved"), max_retrieved_chars)
        continuation = (
            f"<information>{info}</information>\n\n"
            f"Continue the same question. Searches used: {index}/{budget}. "
            f"Recent searches: {' | '.join(recent[-3:])}. "
            "If the exact answer is supported, answer now; otherwise search only for the unresolved link."
        )
        messages.append({"role": "user", "content": continuation})
    answer_skill = ""
    for step in reversed(row.get("steps") or []):
        if step.get("action") == "answer" and step.get("primary_skill"):
            answer_skill = str(step["primary_skill"]).strip()
            break
    answer_skill = answer_skill or (skills[-1] if skills else "answer-grounding-check")
    final_answer = str(row.get("final_answer") or "").strip()
    messages.append(
        {
            "role": "assistant",
            "content": f"<skill>{answer_skill}</skill>\n<answer>{final_answer}</answer>",
        }
    )
    return messages, skills


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=72541)
    parser.add_argument("--max-retrieved-chars", type=int, default=4000)
    args = parser.parse_args()

    raw = [
        row
        for row in load_jsonl(args.input_path)
        if row.get("validation", {}).get("passed")
        and row.get("final_answer")
        and search_steps(row)
    ]
    skill_counts = Counter(
        str(step.get("primary_skill") or "")
        for row in raw
        for step in row.get("steps") or []
        if step.get("primary_skill")
    )
    nonzero_counts = sorted(skill_counts.values())
    rare_threshold = nonzero_counts[max(0, len(nonzero_counts) // 4 - 1)] if nonzero_counts else 0

    packed: list[dict[str, Any]] = []
    for row in raw:
        messages, skills = build_messages(row, args.max_retrieved_chars)
        base = {
            "id": row.get("id"),
            "dataset": row.get("dataset"),
            "question": row.get("question"),
            "gold_answers": row.get("gold_answers") or [],
            "messages": messages,
            "final_answer": row.get("final_answer"),
            "profile_key": row.get("profile_key"),
            "trajectory_search_count": len(search_steps(row)),
            "trajectory_skills": skills,
            "sample_kind": "trajectory",
            "supervision_mode": "all_assistant",
            "repeat_factor": 1,
        }
        packed.append(base)
        packed.append(
            {
                **base,
                "id": f"{base['id']}__closure",
                "sample_kind": "closure_only",
                "supervision_mode": "final_only",
            }
        )
        if any(skill_counts[skill] <= rare_threshold for skill in skills):
            packed.append(
                {
                    **base,
                    "id": f"{base['id']}__rare_skill_repeat",
                    "sample_kind": "trajectory_repeat",
                    "repeat_reason": "empirically_rare_successful_skill",
                }
            )

    rng = random.Random(args.seed)
    rng.shuffle(packed)
    eval_rows = packed[: min(args.eval_count, len(packed))]
    train_rows = packed[len(eval_rows) :]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "train.jsonl", train_rows)
    write_jsonl(args.output_dir / "eval.jsonl", eval_rows)
    summary = {
        "raw_successes": len(raw),
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "sample_kinds": dict(Counter(row["sample_kind"] for row in packed)),
        "skill_counts": dict(skill_counts),
        "rare_skill_threshold": rare_threshold,
        "manual_question_rules": False,
        "dataset_specific_budget_rules": False,
        "budget_source": "successful trajectory search count",
        "recommended_skill_source": "skills actually selected by the same 7B trajectory",
    }
    (args.output_dir / "selection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
