#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed


SKILL_RE = re.compile(r"^`([^`\n]+)`\s*$", re.MULTILINE)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold_answers: list[str]) -> bool:
    pred = normalize_answer(prediction)
    return bool(pred) and any(pred == normalize_answer(str(gold)) for gold in gold_answers if gold is not None)


def skill_ids(bank_text: str) -> list[str]:
    ids = []
    seen = set()
    for match in SKILL_RE.finditer(bank_text):
        sid = match.group(1).strip()
        if sid and sid not in seen and re.fullmatch(r"[a-z0-9][a-z0-9-]*", sid):
            ids.append(sid)
            seen.add(sid)
    return ids


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    candidates = [cleaned]
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except Exception:
            pass
    raise ValueError(f"no json object: {text[:400]}")


class Retriever:
    def __init__(self, host: str, port: int, topk: int, timeout: int):
        self.url = f"http://{host}:{port}/retrieve"
        self.topk = topk
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    def search(self, query: str) -> str:
        response = self.session.post(
            self.url,
            json={"queries": [query], "topk": self.topk, "return_scores": True},
            timeout=self.timeout,
        )
        response.raise_for_status()
        rows = response.json()["result"][0]
        docs = []
        for idx, row in enumerate(rows, start=1):
            contents = row["document"]["contents"]
            parts = contents.split("\n")
            title = parts[0].strip().strip('"')
            body = "\n".join(parts[1:]).strip()
            docs.append(f'Doc {idx}(Title: "{title}") {body}')
        return "\n".join(docs)


def generate_json(tokenizer, model, messages: list[dict[str, str]], max_new_tokens: int, temperature: float, top_p: float) -> tuple[dict[str, Any], str]:
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
    input_len = int(input_ids.shape[-1])
    kwargs = {
        "input_ids": input_ids,
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "temperature": temperature if temperature > 0 else None,
        "top_p": top_p if temperature > 0 else None,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    with torch.inference_mode():
        output = model.generate(**kwargs)
    text = tokenizer.decode(output[0, input_len:], skip_special_tokens=False)
    return extract_json_object(text), text


def clip(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def build_step_prompt(bank_text: str, record: dict[str, Any], legal_skills: list[str], steps: list[dict[str, Any]], evidence: str) -> list[dict[str, str]]:
    system = (
        "You are Qwen-7B using your own retrieval skill bank to solve QA with a search tool. "
        "Return one JSON object only. Choose one primary_skill exactly from the legal skill ids. "
        "Use action=search or verify until evidence is enough; use action=answer only with a short exact span."
    )
    state = {
        "question": record["question"],
        "dataset": record.get("dataset"),
        "family_id": record.get("family_id"),
        "profile_key": record.get("profile_key"),
        "legal_skill_ids": legal_skills,
        "trace_so_far": steps,
        "latest_evidence": clip(evidence, 6000),
    }
    user = (
        f"Skill bank:\n```markdown\n{bank_text}\n```\n\n"
        f"State:\n```json\n{json.dumps(state, ensure_ascii=False, indent=2)}\n```\n\n"
        "Return JSON with schema:\n"
        "{\n"
        '  "primary_skill": "one legal skill id",\n'
        '  "action": "search|verify|answer",\n'
        '  "query": "non-empty for search/verify, empty for answer",\n'
        '  "checkpoint": "short resolved checkpoint or empty",\n'
        '  "remaining_goal": "short remaining goal or empty",\n'
        '  "draft_answer": "short answer only if action=answer",\n'
        '  "reason": "one sentence"\n'
        "}\n"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_final_prompt(record: dict[str, Any], steps: list[dict[str, Any]], evidence: str) -> list[dict[str, str]]:
    system = "Return one JSON object only. Finalize the shortest exact answer span supported by evidence."
    user = (
        f"Question: {record['question']}\n"
        f"Gold answer is hidden from you.\n"
        f"Trace:\n{json.dumps(steps, ensure_ascii=False, indent=2)}\n\n"
        f"Evidence:\n{clip(evidence, 10000)}\n\n"
        'Return {"final_answer": "short exact answer span", "reason": "short evidence reason"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def run_one(record: dict[str, Any], bank_text: str, legal_skills: list[str], retriever: Retriever, tokenizer, model, args: argparse.Namespace) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    evidence = ""
    raw_outputs: list[str] = []
    final_answer = ""
    for step_idx in range(args.max_steps):
        parsed, raw = generate_json(
            tokenizer,
            model,
            build_step_prompt(bank_text, record, legal_skills, steps, evidence),
            args.step_max_new_tokens,
            args.temperature,
            args.top_p,
        )
        raw_outputs.append(raw)
        step = {
            "step": step_idx,
            "primary_skill": str(parsed.get("primary_skill", "")).strip(),
            "action": str(parsed.get("action", "")).strip(),
            "query": str(parsed.get("query", "")).strip(),
            "checkpoint": str(parsed.get("checkpoint", "")).strip(),
            "remaining_goal": str(parsed.get("remaining_goal", "")).strip(),
            "draft_answer": str(parsed.get("draft_answer", "")).strip(),
            "reason": str(parsed.get("reason", "")).strip(),
        }
        if step["action"] in {"search", "verify"} and step["query"]:
            retrieved = retriever.search(step["query"])
            step["retrieved"] = retrieved
            evidence = retrieved
        else:
            step["retrieved"] = ""
        steps.append(step)
        if step["action"] == "answer":
            final_answer = step["draft_answer"]
            break
    if evidence:
        parsed, raw = generate_json(tokenizer, model, build_final_prompt(record, steps, evidence), args.final_max_new_tokens, 0.0, args.top_p)
        raw_outputs.append(raw)
        final_answer = str(parsed.get("final_answer", "")).strip() or final_answer
    validation = {
        "em": exact_match(final_answer, [str(x) for x in (record.get("gold_answers") or [])]),
        "has_search": any(step.get("action") in {"search", "verify"} and step.get("query") for step in steps),
        "unknown_skills": sorted({step.get("primary_skill", "") for step in steps if step.get("primary_skill") not in legal_skills}),
    }
    validation["passed"] = validation["em"] and validation["has_search"] and not validation["unknown_skills"]
    return {
        "id": record.get("id"),
        "dataset": record.get("dataset"),
        "round": record.get("round"),
        "family_id": record.get("family_id"),
        "question": record.get("question"),
        "gold_answers": record.get("gold_answers") or [],
        "profile_key": record.get("profile_key"),
        "steps": steps,
        "final_answer": final_answer,
        "raw_outputs": raw_outputs,
        "validation": validation,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate self-evolved SearchSkill trajectories with a local 7B model."
    )
    parser.add_argument("--model-path", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--skill-bank-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--retriever-host", default="127.0.0.1")
    parser.add_argument("--retriever-port", type=int, default=8000)
    parser.add_argument("--retriever-topk", type=int, default=3)
    parser.add_argument("--retriever-timeout", type=int, default=45)
    parser.add_argument(
        "--max-examples",
        type=int,
        default=0,
        help="Maximum examples to process; 0 uses the complete manifest.",
    )
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--step-max-new-tokens", type=int, default=420)
    parser.add_argument("--final-max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for 7B rollout generation.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bank_text = args.skill_bank_path.read_text(encoding="utf-8")
    legal_skills = skill_ids(bank_text)
    rows = load_jsonl(args.manifest_path)
    if args.max_examples > 0:
        rows = rows[: args.max_examples]

    raw_path = args.output_dir / "trajectories.raw.jsonl"
    passed_path = args.output_dir / "trajectories.passed.jsonl"
    failed_path = args.output_dir / "trajectories.failed.jsonl"
    existing_rows = load_jsonl(raw_path) if raw_path.exists() and args.resume else []
    if raw_path.exists() and not args.resume:
        raise FileExistsError(
            f"Output already exists: {raw_path}. Use --resume or choose a new directory."
        )
    completed_ids = {str(row.get("id")) for row in existing_rows}
    rows = [row for row in rows if str(row.get("id")) not in completed_ids]
    config = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in vars(args).items()
    }
    dump_json(
        args.output_dir / "run_config.json",
        config
        | {
            "legal_skills": legal_skills,
            "remaining_records": len(rows),
            "resumed_records": len(existing_rows),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation=args.attn_implementation,
    )
    model.eval()
    retriever = Retriever(args.retriever_host, args.retriever_port, args.retriever_topk, args.retriever_timeout)

    summary = {"processed": 0, "passed": 0, "failed": 0, "datasets": {}, "skills": Counter()}
    for result in existing_rows:
        dataset = result.get("dataset") or "unknown"
        summary["processed"] += 1
        summary["datasets"].setdefault(dataset, {"processed": 0, "passed": 0})
        summary["datasets"][dataset]["processed"] += 1
        for step in result.get("steps", []):
            if step.get("primary_skill"):
                summary["skills"][step["primary_skill"]] += 1
        if result.get("validation", {}).get("passed"):
            summary["passed"] += 1
            summary["datasets"][dataset]["passed"] += 1
        else:
            summary["failed"] += 1

    for record in rows:
        try:
            result = run_one(record, bank_text, legal_skills, retriever, tokenizer, model, args)
        except Exception as exc:
            result = {
                "id": record.get("id"),
                "dataset": record.get("dataset"),
                "question": record.get("question"),
                "gold_answers": record.get("gold_answers") or [],
                "steps": [],
                "final_answer": "",
                "error": {"type": type(exc).__name__, "message": str(exc)[:500]},
                "validation": {"passed": False, "em": False, "has_search": False, "unknown_skills": [], "runtime_error": True},
            }
        append_jsonl(raw_path, result)
        dataset = result.get("dataset") or "unknown"
        summary["processed"] += 1
        summary["datasets"].setdefault(dataset, {"processed": 0, "passed": 0})
        summary["datasets"][dataset]["processed"] += 1
        for step in result.get("steps", []):
            if step.get("primary_skill"):
                summary["skills"][step["primary_skill"]] += 1
        if result.get("validation", {}).get("passed"):
            append_jsonl(passed_path, result)
            summary["passed"] += 1
            summary["datasets"][dataset]["passed"] += 1
        else:
            append_jsonl(failed_path, result)
            summary["failed"] += 1
        dump_json(args.output_dir / "summary.json", {**summary, "skills": dict(summary["skills"].most_common())})
        print(json.dumps({"event": "record_done", "id": result.get("id"), "passed": result.get("validation", {}).get("passed"), "answer": result.get("final_answer")}, ensure_ascii=False), flush=True)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
