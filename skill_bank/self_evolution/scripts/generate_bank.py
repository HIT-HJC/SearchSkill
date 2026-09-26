#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SKILL_RE = re.compile(r"^`([^`\n]+)`\s*$", re.MULTILINE)
FIELDS = (
    "- When:",
    "- Procedure:",
    "- Checkpoints:",
    "- Continue:",
    "- Avoid:",
    "- Finalize:",
)


def skill_ids(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(1).strip() for match in SKILL_RE.finditer(text)))


def dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def extract_json(text: str) -> dict[str, Any]:
    cleaned = text.replace("<|im_end|>", "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        candidates.append(cleaned[start : end + 1])
    for candidate in candidates:
        try:
            payload, _ = json.JSONDecoder().raw_decode(candidate)
            if isinstance(payload, dict):
                return payload
        except Exception:
            pass
    match = re.search(
        r'"final_bank_markdown"\s*:\s*"((?:\\.|[^"\\])*)"',
        cleaned,
        flags=re.DOTALL,
    )
    if match:
        return {"final_bank_markdown": json.loads('"' + match.group(1) + '"')}
    raise ValueError("No JSON object found in model output")


def protected_ids(ledger: Path | None, packet: dict[str, Any]) -> list[str]:
    values = set(str(x) for x in (packet.get("protected_skill_ids") or []))
    if ledger and ledger.exists():
        payload = json.loads(ledger.read_text(encoding="utf-8"))
        values.update(str(x) for x in (payload.get("protected_skill_ids") or []))
    return sorted(x for x in values if x)


def prompts(
    mode: str,
    bank: str,
    packet: dict[str, Any],
    bank_title: str,
    protected: list[str],
) -> list[dict[str, str]]:
    shared = (
        "You are Qwen2.5-7B-Instruct constructing your own transferable retrieval-QA "
        "skill bank from training questions, available training metadata, same-model "
        "clusters where official type labels are absent, and your own rollouts. No "
        "teacher model, test example, benchmark solution, manually "
        "named behavior bucket, manually written target skill, or target skill count is "
        "provided. Official train labels are evidence, not skill templates. Add, split, "
        "rewrite, merge, or remove cards only according to reusable retrieval behavior. "
        "A subject domain, entity class, answer category, dataset name, label name, or "
        "surface wording alone never justifies a separate skill. Every new When condition "
        "must be observable from the question or current evidence; it cannot depend on an "
        "unavailable gold answer, hidden hop count, dataset identity, or train label at "
        "inference time. Return exactly one JSON object."
    )
    if mode == "discover":
        instruction = (
            "Read the current bank and all representative official-training questions. "
            "Decide whether each recurring retrieval behavior is already covered. Create "
            "a new skill only when the examples require a distinct query transition, "
            "evidence checkpoint, continuation rule, verification action, or stopping "
            "condition. Preserve useful existing cards and avoid duplicates."
        )
    else:
        instruction = (
            "Use successful trajectories as positive evidence and failed trajectories to "
            "repair query transitions, checkpoints, continuation, verification, and "
            "finalization. Failed gold answers are intentionally hidden. You may freely "
            "change or remove unprotected cards. Every protected skill id has been used in "
            "at least one strict-EM successful trajectory and must remain present with its "
            "core operational behavior."
        )
    protection = (
        "Protected skill ids that must remain unchanged as ids: "
        + (", ".join(protected) if protected else "(none)")
        + "."
    )
    schema = (
        "Every card must use exactly this shape:\n"
        "`skill-id`\n"
        "- When: observable trigger from the question or evidence.\n"
        "- Procedure: ordered retrieval and reasoning actions.\n"
        "- Checkpoints: evidence needed for intermediate goals.\n"
        "- Continue: missing-evidence condition and targeted next query.\n"
        "- Avoid: concrete failure mode.\n"
        "- Finalize: evidence condition for a short exact answer.\n"
    )
    user = (
        f"Current bank:\n```markdown\n{bank}\n```\n\n"
        f"Evidence packet:\n```json\n"
        f"{json.dumps(packet, ensure_ascii=False, indent=2)}\n```\n\n"
        f"{instruction}\n{protection}\n\n{schema}\n"
        "Return keys: strategy_summary, kept_skills, rewritten_skills, added_skills, "
        "merged_or_removed_skills, final_bank_markdown. "
        f"The complete bank heading should be `# {bank_title}`."
    )
    return [{"role": "system", "content": shared}, {"role": "user", "content": user}]


def generate(
    tokenizer,
    model,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[str, int, int]:
    import torch

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    context = int(getattr(model.config, "max_position_embeddings", 32768))
    available = context - int(input_ids.shape[-1]) - 192
    if available < 2500:
        raise RuntimeError(
            f"Insufficient generation room: input={input_ids.shape[-1]} context={context}"
        )
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "max_new_tokens": min(max_new_tokens, available),
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        kwargs.update(temperature=temperature, top_p=top_p)
    with torch.inference_mode():
        output = model.generate(**kwargs)
    new_ids = output[0, input_ids.shape[-1] :]
    return (
        tokenizer.decode(new_ids, skip_special_tokens=False),
        int(input_ids.shape[-1]),
        int(new_ids.numel()),
    )


def valid_bank(candidate: str, protected: list[str]) -> tuple[bool, list[str], list[str]]:
    raw_ids = [match.group(1).strip() for match in SKILL_RE.finditer(candidate)]
    ids = list(dict.fromkeys(raw_ids))
    missing_fields = [
        field for field in FIELDS if candidate.count(field) < max(1, len(ids))
    ]
    missing_protected = sorted(set(protected) - set(ids))
    duplicate_ids = sorted({item for item in raw_ids if raw_ids.count(item) > 1})
    invalid_ids = sorted(
        item for item in ids if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", item)
    )
    missing = (
        missing_fields
        + [f"protected:{item}" for item in missing_protected]
        + [f"duplicate:{item}" for item in duplicate_ids]
        + [f"invalid-id:{item}" for item in invalid_ids]
    )
    return candidate.startswith("#") and len(ids) >= 5 and not missing, ids, missing


def clean_markdown(text: str) -> str:
    value = text.replace("<|im_end|>", "").strip()
    value = re.sub(r"^```(?:markdown)?\s*", "", value)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("discover", "refine"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-bank", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--protected-ledger", type=Path)
    parser.add_argument("--output-bank", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--raw-response", type=Path, required=True)
    parser.add_argument("--bank-title", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=10000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=75631)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    bank = args.input_bank.read_text(encoding="utf-8")
    packet = json.loads(args.packet.read_text(encoding="utf-8"))
    protected = protected_ids(args.protected_ledger, packet)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    messages = prompts(args.mode, bank, packet, args.bank_title, protected)
    dump(
        args.metadata.with_suffix(".request.json"),
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "model": args.model_path,
            "seed": args.seed,
            "input_bank": str(args.input_bank),
            "packet": str(args.packet),
            "protected_skill_ids": protected,
            "messages": messages,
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
        attn_implementation="sdpa",
    )
    model.eval()

    started = time.time()
    raw, input_tokens, output_tokens = generate(
        tokenizer,
        model,
        messages,
        args.max_new_tokens,
        args.temperature,
        args.top_p,
    )
    dump(
        args.raw_response,
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "output_text": raw,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        },
    )
    parsed = extract_json(raw)
    candidate = clean_markdown(str(parsed.get("final_bank_markdown") or ""))
    ok, ids, missing = valid_bank(candidate, protected)
    if not ok:
        repair_messages = [
            {
                "role": "system",
                "content": (
                    "Repair only the structure and protected-skill omissions in your own "
                    "draft. Preserve its substantive decisions. Return markdown only."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original input bank:\n```markdown\n{bank}\n```\n\n"
                    f"Draft:\n```markdown\n{candidate}\n```\n\n"
                    f"Requirements not satisfied: {missing}\n"
                    f"Protected ids: {protected}\n"
                    "Return the complete bank. Every card must contain When, Procedure, "
                    "Checkpoints, Continue, Avoid, and Finalize."
                ),
            },
        ]
        repaired, _, _ = generate(
            tokenizer, model, repair_messages, args.max_new_tokens, 0.0, args.top_p
        )
        candidate = clean_markdown(repaired)
        ok, ids, missing = valid_bank(candidate, protected)
        payload = json.loads(args.raw_response.read_text(encoding="utf-8"))
        payload["repair_output_text"] = repaired
        dump(args.raw_response, payload)
        if not ok:
            raise RuntimeError(f"Invalid bank after repair: {missing}")

    dump(args.output_bank, candidate.rstrip() + "\n")
    dump(
        args.metadata,
        {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "mode": args.mode,
            "seed": args.seed,
            "input_skill_count": len(skill_ids(bank)),
            "output_skill_count": len(ids),
            "output_skill_ids": ids,
            "protected_skill_ids": protected,
            "strategy_summary": parsed.get("strategy_summary"),
            "kept_skills": parsed.get("kept_skills"),
            "rewritten_skills": parsed.get("rewritten_skills"),
            "added_skills": parsed.get("added_skills"),
            "merged_or_removed_skills": parsed.get("merged_or_removed_skills"),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "elapsed_seconds": round(time.time() - started, 3),
        },
    )
    print(
        json.dumps(
            {
                "event": f"{args.mode}_done",
                "output_bank": str(args.output_bank),
                "skill_count": len(ids),
                "skill_ids": ids,
                "protected_skill_ids": protected,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
