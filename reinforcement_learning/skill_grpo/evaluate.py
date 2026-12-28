"""Greedy evaluation with the same skill selection and action prompts as training."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from grpo_skill import CARD_CHARS, DEFAULT_BANK, DESC_CHARS, MAX_ACTION_TOKENS, MAX_SELECT_TOKENS


def token_f1(prediction, gold):
    pred_tokens = prediction.split()
    gold_tokens = gold.split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    shared = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    return 2 * shared / (len(pred_tokens) + len(gold_tokens))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--dataset", nargs=2, action="append", required=True, metavar=("NAME", "JSONL"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retriever-host", default="127.0.0.1")
    parser.add_argument("--retriever-port", type=int, default=8000)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    if args.max_samples < 0:
        parser.error("--max-samples must be nonnegative")
    args.disable_thinking = True
    args.max_select_tokens = MAX_SELECT_TOKENS
    args.max_new_tokens = MAX_ACTION_TOKENS
    args.max_skill_card_chars = CARD_CHARS
    args.temperature = 0.0
    args.top_p = 0.95

    import policy as ev
    import transformers
    from eval_common import dump_json, load_jsonl, load_model_and_tokenizer, setup_logger

    bank = ev.parse_skill_bank_entries(args.bank.read_text(encoding="utf-8"))
    if not bank:
        parser.error("Empty skill bank")
    index = ev.format_skill_index(bank, max_desc_chars=DESC_CHARS)
    retriever = ev.RetrieverClient(args.retriever_host, args.retriever_port, topk=3, timeout=180)
    logger = setup_logger(str(args.out / "evaluation.log"), "skill_grpo")
    tokenizer, model = load_model_and_tokenizer(
        args.model, dtype_name="bfloat16", trust_remote_code=False, logger=logger
    )
    model.generation_config = transformers.GenerationConfig.from_pretrained(args.model)
    select_stop = transformers.StoppingCriteriaList([ev.StopOnSequence(tokenizer, ev.SELECT_STOP_STRINGS)])
    action_stop = transformers.StoppingCriteriaList([ev.StopOnSequence(tokenizer, ev.ACTION_STOP_STRINGS)])

    summary = {}
    all_calls = []
    for name, path in args.dataset:
        rows = load_jsonl(path, max_samples=args.max_samples or None)
        if not rows:
            raise ValueError(f"No questions in {path}")
        scores, f1s, calls = [], [], []
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for position, row in enumerate(rows):
                gold = ev.get_gold_answers(row)
                if not gold:
                    raise ValueError(f"{name} row {position} has no gold answers")
                raw, trace, meta = ev.evaluate_example(
                    question=row["question"], dataset_tag=name, tokenizer=tokenizer, model=model,
                    retriever=retriever, action_stopping_criteria=action_stop, select_stopping_criteria=select_stop,
                    skill_bank_entries=bank, skill_index=index, args=args,
                )
                if meta["final_reason"] == "retriever_error":
                    raise RuntimeError(f"{name} row {position}: retrieval failed")
                pred = ev.clean_prediction(raw)
                scores.append(ev.exact_match_multi(pred, gold))
                f1s.append(max(token_f1(ev.normalize_answer(pred), ev.normalize_answer(g)) for g in gold))
                calls.append(meta["searches_used"])
                result = {
                    "id": row.get("id", position), "question": row["question"], "gold_answers": gold,
                    "prediction": pred, "em": scores[-1], "f1": f1s[-1], "search_count": calls[-1],
                    "final_reason": meta["final_reason"], "trace": trace,
                }
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
        summary[name] = {
            "n": len(scores), "correct": sum(scores), "em": 100 * mean(scores), "f1": 100 * mean(f1s),
            "searches": sum(calls), "searches_per_question": mean(calls),
        }
        all_calls.extend(calls)
        logger.info("%s %s", name, summary[name])

    report = {
        "n": len(all_calls),
        "datasets": summary,
        "macro_em": mean(r["em"] for r in summary.values()),
        "macro_f1": mean(r["f1"] for r in summary.values()),
        "searches_per_question": mean(all_calls),
    }
    dump_json(str(args.out / "summary.json"), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
