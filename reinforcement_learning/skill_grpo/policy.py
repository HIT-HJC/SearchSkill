"""Two-stage B4 prompts, search budgets, and exact-match scoring for the 3B policy."""
from __future__ import annotations

import argparse
import re
import string
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import transformers

EVAL_DIR = Path(__file__).resolve().parents[2] / "skill_bank" / "nq_eval"
sys.path.insert(0, str(EVAL_DIR))
from eval_common import build_chat_prompt, generate_text  # noqa: E402
from eval_nq_qwen_skillbank import (  # noqa: E402
    ANSWER_RE, SEARCH_RE, SKILL_RE, RetrieverClient, StopOnSequence,
    dedupe_keep_order, get_gold_answers,
)


THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def normalize_answer(text: str) -> str:
    def remove_articles(value: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value: str) -> str:
        return " ".join(value.split())

    def remove_punc(value: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    def lower(value: str) -> str:
        return value.lower()

    return white_space_fix(remove_articles(remove_punc(lower(text))))


def exact_match_multi(prediction: str, gold_list: Sequence[str]) -> int:
    if not gold_list:
        return 0
    norm_pred = normalize_answer(prediction)
    for gold in gold_list:
        if norm_pred == normalize_answer(gold):
            return 1
    return 0


def clean_prediction(text: str) -> str:
    value = text.strip()
    value = value.replace("**", "").replace("__", "").strip()
    value = THINK_RE.sub("", value).strip()
    value = re.sub(r"</?answer>", "", value, flags=re.I)
    value = re.sub(r"<\|[^>]+\|>", "", value)
    value = re.sub(r"^\s*\((?:answer|final answer)\)\s*", "", value, flags=re.I)
    value = value.strip("\"'` ")
    value = value.strip("<> ")
    value = re.sub(
        r"^\s*(?:the answer is|answer:|final answer:|it is|it was|this is|this was)\s+",
        "",
        value,
        flags=re.I,
    )
    if re.match(r"^\s*yes\b", value, flags=re.I):
        return "yes"
    if re.match(r"^\s*no\b", value, flags=re.I):
        return "no"
    value = re.sub(r"[.。!！?？]+\s*$", "", value)
    value = value.strip("\"'` ")
    return value.strip()


SKILL_HEADER_RE = re.compile(r"^`([a-z0-9][a-z0-9\-]*)`\s*$")
COMPARISON_CUE_RE = re.compile(r"\b(compare|same|both|older|younger|earlier|later|more|less|higher|lower|born first|released first|came out first)\b")
KINSHIP_CUE_RE = re.compile(r"\b(mother|father|spouse|wife|husband|daughter|son|grandfather|grandmother|maternal|paternal|in-law)\b")
RELATION_OF_CUE_RE = re.compile(r"\b(director|author|founder|creator|composer|performer|writer|actor|actress|producer|father|mother|spouse|wife|husband|place of birth|date of birth|nationality|alma mater|school|university|burial|headquarters|country|city|state|county)\b.*\bof\b")
RELATION_CONNECTOR_RE = re.compile(r"\b(of|whose|where|that|after|before|during|while)\b")
TEMPORAL_ANCHOR_CUE_RE = re.compile(r"\b(before|after|during|when|year|date|season|last|next|former|current)\b")


def parse_skill_bank_entries(skill_bank_text: str) -> Dict[str, str]:
    entries: Dict[str, str] = {}
    current_skill: Optional[str] = None
    current_lines: List[str] = []

    def flush() -> None:
        nonlocal current_skill, current_lines
        if current_skill:
            value = "\n".join(current_lines).strip()
            if value:
                entries[current_skill] = value
        current_skill = None
        current_lines = []

    for line in skill_bank_text.splitlines():
        match = SKILL_HEADER_RE.match(line.strip())
        if match:
            flush()
            current_skill = match.group(1)
            current_lines = []
            continue
        if current_skill:
            current_lines.append(line)
    flush()
    return entries


def relation_connector_count(question: str) -> int:
    return len(RELATION_CONNECTOR_RE.findall(question.lower()))


def question_complexity(question: str) -> int:
    q = question.lower()
    score = 0
    if COMPARISON_CUE_RE.search(q):
        score += 1
    if q.startswith(("is ", "are ", "was ", "were ", "do ", "does ", "did ", "has ", "have ", "had ", "can ", "could ")):
        score += 1
    if KINSHIP_CUE_RE.search(q):
        score += 1
    if RELATION_OF_CUE_RE.search(q):
        score += 1
    if TEMPORAL_ANCHOR_CUE_RE.search(q):
        score += 1
    if " or " in q:
        score += 1
    if relation_connector_count(q) >= 3:
        score += 1
    if len(q.split()) >= 18:
        score += 1
    return score


def estimate_search_budget(question: str, dataset_tag: str) -> int:
    score = question_complexity(question)
    if dataset_tag in {"nq", "triviaqa"}:
        return 2 if score == 0 else 3
    if score <= 1:
        return 3
    if score <= 3:
        return 4
    return 5


def normalize_query(text: str) -> str:
    value = str(text or "").lower()
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return " ".join(value.split())


def parse_generation_turn(text: str) -> Dict[str, Any]:
    stripped = str(text or "").strip()
    skill_match = SKILL_RE.search(stripped)
    search_match = SEARCH_RE.search(stripped)
    answer_match = ANSWER_RE.search(stripped)

    if skill_match is None:
        return {
            "action": "invalid",
            "format_ok": False,
            "selected_skills": [],
            "visible_output": stripped,
            "query": "",
            "answer": "",
            "reason": "missing_skill_tag",
        }

    selected_skills = dedupe_keep_order(part.strip() for part in skill_match.group(1).split("|"))
    action_match = None
    action_type = "invalid"
    if search_match and answer_match:
        if search_match.start() < answer_match.start():
            action_match = search_match
            action_type = "search"
        else:
            action_match = answer_match
            action_type = "final"
    elif search_match:
        action_match = search_match
        action_type = "search"
    elif answer_match:
        action_match = answer_match
        action_type = "final"

    if action_match is None or skill_match.start() > action_match.start():
        return {
            "action": "invalid",
            "format_ok": False,
            "selected_skills": selected_skills,
            "visible_output": stripped,
            "query": "",
            "answer": "",
            "reason": "missing_or_misordered_action_tag",
        }

    visible_output = stripped[: action_match.end()].strip()
    if action_type == "search":
        return {
            "action": "search",
            "format_ok": True,
            "selected_skills": selected_skills,
            "visible_output": visible_output,
            "query": action_match.group(1).strip(),
            "answer": "",
            "reason": "",
        }
    return {
        "action": "final",
        "format_ok": True,
        "selected_skills": selected_skills,
        "visible_output": visible_output,
        "query": "",
        "answer": action_match.group(1).strip(),
        "reason": "",
    }


def format_skill_cards(skill_ids: Sequence[str], skill_bank_entries: Dict[str, str], *, max_chars_per_skill: int) -> str:
    cards: List[str] = []
    for skill_id in skill_ids:
        description = " ".join(str(skill_bank_entries.get(skill_id, "")).split())
        if not description:
            continue
        if len(description) > max_chars_per_skill:
            description = description[: max_chars_per_skill].rstrip() + "..."
        cards.append(f"- {skill_id}: {description}")
    return "\n".join(cards)


SELECT_SKILL_RE = re.compile(r"<select_skill>(.*?)</select_skill>", re.DOTALL | re.IGNORECASE)
SYSTEM_PROMPT = (
    "You are a SearchSkill policy model using SkillBank B4 in two phases. "
    "In the skill-selection phase, output only <select_skill>skill-id</select_skill> "
    "or <select_skill>skill-id|skill-id</select_skill>, then stop. "
    "After the selected skill cards are provided, output exactly "
    "<skill>the-same-skill-ids</skill> followed by exactly one action tag, either "
    "<search>query</search> or <answer>span</answer>, and stop immediately after "
    "the closing action tag. Do not output explanations, markdown, natural-language "
    "tool descriptions, or <information> by yourself. Answer as soon as the evidence "
    "is sufficient."
)


SELECTION_INSTRUCTION = (
    "Selection phase: choose 1 to 3 skill ids from the SkillBank B4 index that should "
    "govern the next action. If the evidence is sufficient, choose a closure skill "
    "such as verbatim-evidence-span and/or answer-grounding-check. Output only "
    "<select_skill>skill-id</select_skill> or <select_skill>skill-id|skill-id</select_skill>. "
    "Do not search or answer in this turn."
)


ACTION_INSTRUCTION_TEMPLATE = (
    "Action phase. Read the selected SkillBank B4 card(s) and follow them for the next action.\n"
    "Selected skill ids: {skill_ids}\n"
    "Now output exactly <skill>{skill_ids}</skill> followed by exactly one "
    "<search>...</search> or <answer>...</answer>. Use the same skill ids in the "
    "<skill> tag. Do not output <select_skill> in this turn. Stop immediately after "
    "the closing action tag."
)


INITIAL_PROMPT_TEMPLATE = (
    "Question: {question}\n"
    "Suggested search budget: {search_budget}\n"
    "Easy questions usually finish in 2-3 searches; harder chain or comparison questions may need 4-5.\n"
    "For A-or-B comparison questions, keep the explicit options as anchors; the final answer should be one of those options.\n"
    "For bridge questions, do not answer with an intermediate entity copied from the question unless it is the requested final attribute.\n"
    "Do not repeat the same entity-attribute pair.\n"
    "If the answer span is already explicit in the evidence, select a closure skill and answer immediately.\n\n"
    "{skill_index}\n\n"
    "{selection_instruction}"
)


FOLLOWUP_PROMPT_TEMPLATE = (
    "<information>{search_results}</information>\n\n"
    "Continue the same question.\n"
    "Searches used: {searches_used}/{search_budget}\n"
    "Recent searches: {recent_searches}\n"
    "If the answer is now supported, select a closure skill and answer immediately.\n"
    "For A-or-B comparisons, keep checking the explicit options and do not introduce a third option as the answer.\n"
    "Otherwise make one targeted search for the remaining missing entity or attribute only.\n\n"
    "{skill_index}\n\n"
    "{selection_instruction}"
)


SELECT_STOP_STRINGS = (
    "</select_skill>",
    " </select_skill>",
    "</select_skill>\n",
    " </select_skill>\n",
    "<|im_end|>",
)


ACTION_STOP_STRINGS = (
    "</search>",
    " </search>",
    "</search>\n",
    " </search>\n",
    "</answer>",
    " </answer>",
    "</answer>\n",
    " </answer>\n",
    "<|im_end|>",
)


def compact_text(text: str, max_chars: int) -> str:
    value = " ".join(str(text or "").split())
    if max_chars > 0 and len(value) > max_chars:
        return value[:max_chars].rstrip() + "..."
    return value


def format_skill_index(skill_bank_entries: Dict[str, str], *, max_desc_chars: int) -> str:
    lines = ["Available SkillBank B4 index:"]
    for skill_id, description in skill_bank_entries.items():
        lines.append(f"- {skill_id}: {compact_text(description, max_desc_chars)}")
    return "\n".join(lines)


def format_selected_skill_cards(
    selected_skills: Sequence[str],
    skill_bank_entries: Dict[str, str],
    *,
    max_chars_per_skill: int,
) -> str:
    cards = format_skill_cards(
        selected_skills,
        skill_bank_entries,
        max_chars_per_skill=max_chars_per_skill,
    )
    if not cards.strip():
        return "Selected SkillBank B4 card(s):\n(none)"
    return "Selected SkillBank B4 card(s):\n" + "\n".join(
        f'<skill_card id="{line.split(":", 1)[0][2:]}">\n{line.split(":", 1)[1].strip()}\n</skill_card>'
        for line in cards.splitlines()
        if line.startswith("- ") and ":" in line
    )


def parse_skill_selection_turn(text: str) -> Dict[str, Any]:
    stripped = str(text or "").strip()
    match = SELECT_SKILL_RE.search(stripped)
    if match is None:
        return {
            "format_ok": False,
            "selected_skills": [],
            "visible_output": stripped,
            "reason": "missing_select_skill_tag",
        }
    selected_skills = dedupe_keep_order(part.strip() for part in match.group(1).split("|"))
    return {
        "format_ok": True,
        "selected_skills": selected_skills,
        "visible_output": stripped[: match.end()].strip(),
        "reason": "",
    }


def valid_selected_skills(selected_skills: Sequence[str], skill_bank_entries: Dict[str, str]) -> List[str]:
    available = set(skill_bank_entries)
    return [skill_id for skill_id in dedupe_keep_order(selected_skills) if skill_id in available][:3]


def build_initial_prompt(question: str, search_budget: int, skill_index: str) -> str:
    value = question.strip()
    if value and not value.endswith("?"):
        value += "?"
    return INITIAL_PROMPT_TEMPLATE.format(
        question=value,
        search_budget=search_budget,
        skill_index=skill_index,
        selection_instruction=SELECTION_INSTRUCTION,
    )


def build_followup_prompt(
    search_results: str,
    *,
    searches_used: int,
    search_budget: int,
    recent_searches: Sequence[str],
    skill_index: str,
) -> str:
    return FOLLOWUP_PROMPT_TEMPLATE.format(
        search_results=search_results,
        searches_used=searches_used,
        search_budget=search_budget,
        recent_searches=" | ".join(recent_searches[-3:]) or "(none)",
        skill_index=skill_index,
        selection_instruction=SELECTION_INSTRUCTION,
    )


def build_action_prompt(
    selected_skills: Sequence[str],
    skill_bank_entries: Dict[str, str],
    *,
    max_skill_card_chars: int,
) -> str:
    skill_ids_text = "|".join(selected_skills)
    return (
        f"{format_selected_skill_cards(selected_skills, skill_bank_entries, max_chars_per_skill=max_skill_card_chars)}\n\n"
        f"{ACTION_INSTRUCTION_TEMPLATE.format(skill_ids=skill_ids_text)}"
    )


def evaluate_example(
    *,
    question: str,
    dataset_tag: str,
    tokenizer: transformers.PreTrainedTokenizerBase,
    model: transformers.PreTrainedModel,
    retriever: RetrieverClient,
    action_stopping_criteria: transformers.StoppingCriteriaList,
    select_stopping_criteria: transformers.StoppingCriteriaList,
    skill_bank_entries: Dict[str, str],
    skill_index: str,
    args: argparse.Namespace,
) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    search_budget = estimate_search_budget(question, dataset_tag)
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_initial_prompt(question, search_budget, skill_index)},
    ]
    trace_steps: List[Dict[str, Any]] = []
    recent_queries: List[str] = []
    seen_queries = set()
    searches_used = 0
    final_prediction = ""
    final_reason = "no_answer"

    max_turns = search_budget + 1
    for step_idx in range(max_turns):
        select_prompt = build_chat_prompt(
            tokenizer,
            messages,
            enable_thinking=not args.disable_thinking,
        )
        raw_select_output = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=select_prompt,
            max_new_tokens=args.max_select_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stopping_criteria=select_stopping_criteria,
        )
        parsed_select = parse_skill_selection_turn(raw_select_output)
        selected_for_context = valid_selected_skills(parsed_select["selected_skills"], skill_bank_entries)

        record: Dict[str, Any] = {
            "step": step_idx,
            "skill_selection": {
                "generated": parsed_select["visible_output"],
                "selected_skills": parsed_select["selected_skills"],
                "selected_skills_for_context": selected_for_context,
                "format_ok": parsed_select["format_ok"],
                "reason": parsed_select["reason"],
            },
            "action": None,
            "selected_skills": [],
            "format_ok": None,
            "query": None,
            "retrieved": None,
            "reason": "",
        }
        if raw_select_output.strip() != parsed_select["visible_output"].strip():
            record["skill_selection"]["raw_generated"] = raw_select_output

        if not parsed_select["format_ok"] or not selected_for_context:
            record["action"] = "invalid_skill_selection"
            record["reason"] = parsed_select["reason"] or "no_valid_skill_selected"
            trace_steps.append(record)
            final_reason = record["reason"]
            break

        select_message = {"role": "assistant", "content": parsed_select["visible_output"]}
        action_user_message = {
            "role": "user",
            "content": build_action_prompt(
                selected_for_context,
                skill_bank_entries,
                max_skill_card_chars=args.max_skill_card_chars,
            ),
        }
        action_messages = [*messages, select_message, action_user_message]
        action_prompt = build_chat_prompt(
            tokenizer,
            action_messages,
            enable_thinking=not args.disable_thinking,
        )
        raw_action_output = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=action_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            stopping_criteria=action_stopping_criteria,
        )
        parsed_action = parse_generation_turn(raw_action_output)
        record.update(
            {
                "generated": parsed_action["visible_output"],
                "action": parsed_action["action"],
                "selected_skills": parsed_action["selected_skills"],
                "format_ok": parsed_action["format_ok"],
                "reason": parsed_action["reason"],
                "skill_context_ids": selected_for_context,
            }
        )
        if raw_action_output.strip() != parsed_action["visible_output"].strip():
            record["raw_generated"] = raw_action_output

        if parsed_action["action"] == "invalid":
            trace_steps.append(record)
            final_reason = parsed_action["reason"] or "invalid_action_turn"
            break

        messages.extend([select_message, action_user_message, {"role": "assistant", "content": parsed_action["visible_output"]}])

        if parsed_action["action"] == "final":
            final_prediction = clean_prediction(parsed_action["answer"])
            record["draft_prediction"] = final_prediction
            trace_steps.append(record)
            final_reason = "answered"
            break

        query = parsed_action["query"].strip()
        record["query"] = query
        normalized_query = normalize_query(query)
        if not normalized_query:
            record["action"] = "invalid_search"
            trace_steps.append(record)
            final_reason = "empty_search"
            break
        if searches_used >= search_budget:
            record["action"] = "budget_exhausted_search"
            trace_steps.append(record)
            final_reason = "budget_exhausted_search"
            break

        if normalized_query in seen_queries:
            record["duplicate_query"] = True
        try:
            search_results = retriever.search(query)
        except Exception as exc:
            record["action"] = "retriever_error"
            record["retrieved_error"] = str(exc)
            trace_steps.append(record)
            final_reason = "retriever_error"
            break
        seen_queries.add(normalized_query)
        searches_used += 1
        recent_queries.append(query)
        record["retrieved"] = search_results
        trace_steps.append(record)
        messages.append(
            {
                "role": "user",
                "content": build_followup_prompt(
                    search_results,
                    searches_used=searches_used,
                    search_budget=search_budget,
                    recent_searches=recent_queries,
                    skill_index=skill_index,
                ),
            }
        )

    extra = {
        "search_budget": search_budget,
        "searches_used": searches_used,
        "final_reason": final_reason,
        "skill_context_mode": "v8_two_stage_skillbank_b4",
    }
    return final_prediction, trace_steps, extra
