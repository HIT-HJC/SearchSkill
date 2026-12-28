#!/usr/bin/env python3
"""Train the 3B SearchSkill policy with GRPO over skill selection and search actions."""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_BANK = HERE.parents[1] / "self_evolved_sft_7b/data/SkillBank_B4_final.md"
SELECT_STOPS = ["</select_skill>"]
ACTION_STOPS = ["</search>", "</answer>"]
MAX_SELECT_TOKENS, MAX_ACTION_TOKENS, CARD_CHARS, DESC_CHARS = 64, 192, 900, 180


def norm(text):
    import string
    v = str(text or "").lower().translate(str.maketrans("", "", string.punctuation))
    v = re.sub(r"\b(a|an|the)\b", " ", v)
    return " ".join(v.split())


def evidence_hit(texts, gold):
    ev_text = norm(" ".join(texts))
    if not ev_text:
        return False
    for g in gold:
        a = norm(g)
        if a in {"yes", "no", "true", "false"} or len(a) < 3:
            continue
        if a in ev_text:
            return True
    return False


# ----------------------------------------------------------------------------- rollout worker (vLLM)
def rollout_worker(gpu, conn, model_path, bank_path, seed, host, port):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["VLLM_USE_V1"] = "0"
    from vllm import LLM
    from safetensors.torch import load_file
    import policy as ev
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    bank = ev.parse_skill_bank_entries(Path(bank_path).read_text(encoding="utf-8"))
    if not bank:
        raise ValueError("Empty skill bank")
    index = ev.format_skill_index(bank, max_desc_chars=DESC_CHARS)
    llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=16384,
              enable_prefix_caching=True, seed=seed, enforce_eager=False)
    retriever = ev.RetrieverClient(host, port, topk=3, timeout=180)
    conn.send({"ready": gpu})
    while True:
        msg = conn.recv()
        if msg is None:
            break
        try:
            if msg.get("weights"):
                sd = load_file(msg["weights"])
                model = llm.llm_engine.model_executor.driver_worker.model_runner.model
                model.load_weights(sd.items())
                del sd
                llm.llm_engine.reset_prefix_cache()
            trajs = run_episodes(llm, tok, ev, bank, index, msg["tasks"], msg["temperature"], retriever)
            conn.send({"trajs": trajs})
        except Exception:
            conn.send({"error": traceback.format_exc()})


def run_episodes(llm, tok, ev, bank, index, tasks, temperature, retriever):
    from vllm import SamplingParams
    sp_sel = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=MAX_SELECT_TOKENS, stop=SELECT_STOPS,
                            include_stop_str_in_output=True)
    sp_act = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=MAX_ACTION_TOKENS, stop=ACTION_STOPS,
                            include_stop_str_in_output=True)
    st = []
    for t in tasks:
        budget = ev.estimate_search_budget(t["question"], t["dataset_tag"])
        st.append({"task": t, "budget": budget, "turn": 0, "searches": 0, "seen": set(), "recent": [],
                   "messages": [{"role": "system", "content": ev.SYSTEM_PROMPT},
                                {"role": "user", "content": ev.build_initial_prompt(t["question"], budget, index)}],
                   "tail": [], "done": False, "reason": "no_answer", "pred": "", "infos": [], "dups": 0,
                   "skill_mismatch": 0, "turns": 0})
    while True:
        active = [s for s in st if not s["done"]]
        if not active:
            break
        prompts = [ev.build_chat_prompt(tok, s["messages"], enable_thinking=False) for s in active]
        outs = llm.generate(prompts, sp_sel, use_tqdm=False)
        act_ready = []
        for s, o in zip(active, outs):
            s["turns"] += 1
            raw = o.outputs[0].text
            ps = ev.parse_skill_selection_turn(raw)
            chosen = ev.valid_selected_skills(ps["selected_skills"], bank)
            if not ps["format_ok"] or not chosen:
                s["tail"] = [{"role": "assistant", "content": raw.strip() or raw}]
                s["done"], s["reason"] = True, ps["reason"] or "no_valid_skill_selected"
                continue
            s["sel_msg"] = {"role": "assistant", "content": ps["visible_output"]}
            s["act_user"] = {"role": "user", "content": ev.build_action_prompt(chosen, bank, max_skill_card_chars=CARD_CHARS)}
            s["chosen"] = chosen
            act_ready.append(s)
        if not act_ready:
            continue
        prompts = [ev.build_chat_prompt(tok, [*s["messages"], s["sel_msg"], s["act_user"]], enable_thinking=False) for s in act_ready]
        outs = llm.generate(prompts, sp_act, use_tqdm=False)
        searching = []
        for s, o in zip(act_ready, outs):
            raw = o.outputs[0].text
            pa = ev.parse_generation_turn(raw)
            if pa["action"] == "invalid":
                s["tail"] = [s["sel_msg"], s["act_user"], {"role": "assistant", "content": raw.strip() or raw}]
                s["done"], s["reason"] = True, pa["reason"] or "invalid_action_turn"
                continue
            if list(pa["selected_skills"]) != list(s["chosen"]):
                s["skill_mismatch"] += 1
            s["messages"].extend([s["sel_msg"], s["act_user"], {"role": "assistant", "content": pa["visible_output"]}])
            if pa["action"] == "final":
                s["pred"] = ev.clean_prediction(pa["answer"])
                s["done"], s["reason"] = True, "answered"
                continue
            q = pa["query"].strip()
            nq = ev.normalize_query(q)
            if not nq:
                s["done"], s["reason"] = True, "empty_search"
                continue
            if s["searches"] >= s["budget"]:
                s["done"], s["reason"] = True, "budget_exhausted_search"
                continue
            if nq in s["seen"]:
                s["dups"] += 1
            s["q"], s["nq"] = q, nq
            searching.append(s)
        for s in searching:
            text = retriever.search(s["q"])
            if not text.strip():
                raise RuntimeError("Empty retrieval result")
            s["seen"].add(s["nq"])
            s["searches"] += 1
            s["recent"].append(s["q"])
            s["infos"].append(text)
            s["messages"].append({"role": "user", "content": ev.build_followup_prompt(
                text, searches_used=s["searches"], search_budget=s["budget"], recent_searches=s["recent"], skill_index=index)})
            if s["turns"] >= s["budget"] + 1:
                s["done"], s["reason"] = True, "turn_limit"
    out = []
    for s in st:
        t = s["task"]
        acc = 1.0 if (s["pred"] and ev.exact_match_multi(s["pred"], t["gold"])) else 0.0
        out.append({"uid": t["uid"], "qid": t["qid"], "dataset_tag": t["dataset_tag"], "messages": s["messages"] + s["tail"],
                    "reason": s["reason"], "acc": acc, "searches": s["searches"], "budget": s["budget"],
                    "evidence": evidence_hit(s["infos"], t["gold"]), "dups": s["dups"],
                    "skill_mismatch": s["skill_mismatch"]})
    return out


def reward(tr):
    r = tr["acc"]
    r += 0.10 if tr["evidence"] else 0.0
    r -= min(0.15, 0.05 * tr["dups"])
    r -= min(0.10, 0.05 * tr["skill_mismatch"])
    if tr["reason"] not in {"answered"}:
        r -= 0.20 if tr["reason"] not in {"budget_exhausted_search", "turn_limit", "no_answer"} else 0.10
    if tr["acc"]:
        r += 0.05 * max(0.0, (tr["budget"] - tr["searches"]) / max(1, tr["budget"]))
    return r


# ----------------------------------------------------------------------------- trainer
def chat_segments(tok, messages):
    """Qwen2.5 chat text built piecewise so assistant spans are known exactly; verified against the template."""
    pieces, spans, pos = [], [], 0
    for m in messages:
        head = f"<|im_start|>{m['role']}\n"
        pieces.append(head); pos += len(head)
        start = pos
        pieces.append(m["content"]); pos += len(m["content"])
        if m["role"] == "assistant":
            spans.append((start, pos))
        tail = "<|im_end|>\n"
        pieces.append(tail); pos += len(tail)
    return "".join(pieces), spans


def token_lp(logits, targets, chunk=2048):
    import torch.nn.functional as F
    import torch
    return torch.cat([-F.cross_entropy(logits[i:i + chunk].float(), targets[i:i + chunk], reduction="none")
                      for i in range(0, logits.shape[0], chunk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bank", default=DEFAULT_BANK, type=Path)
    ap.add_argument("--retriever-host", default="127.0.0.1")
    ap.add_argument("--retriever-port", type=int, default=8000)
    ap.add_argument("--data", default=HERE / "data/train_pool.jsonl", type=Path)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", required=True, help="comma list of 4 physical indices: policy,rollout...")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--prompts", type=int, default=24)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--kl", type=float, default=0.001)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--save", default="80,400")
    ap.add_argument("--hours", type=float, default=9.5, help="Wall-time limit in hours; 0 disables the limit")
    ap.add_argument("--max-tokens", type=int, default=12288)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sync-dir", help="Parent for temporary rollout weight files (default: system temp directory)")
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",")]
    if len(gpus) < 2 or any(not g for g in gpus) or len(gpus) != len(set(gpus)):
        ap.error("Provide one policy GPU followed by one or more distinct rollout GPUs")
    if args.steps < 1 or args.prompts < 1 or args.n < 2 or args.hours < 0:
        ap.error("Require steps/prompts >= 1, n >= 2 and hours >= 0")
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        ap.error("Output directory is not empty. Choose a fresh run directory.")
    if not Path(args.model).is_dir():
        ap.error("--model must point to a local merged SFT checkpoint")
    if not args.bank.is_file() or not args.data.is_file():
        ap.error("Missing skill bank or training data")
    with args.data.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        ap.error("Training data is empty")
    tasks = [{"qid": row["id"], "question": row["question"],
              "dataset_tag": row["dataset_tag"], "gold": row["gold_answers"]} for row in rows]
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.sync_dir, prefix="skill_grpo_") as sync:
        train(args, out, gpus, tasks, Path(sync))


def train(args, out, gpus, tasks_all, shm):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    workers = []
    for i, g in enumerate(gpus[1:]):
        a, b = ctx.Pipe()
        p = ctx.Process(target=rollout_worker, args=(g, b, args.model, args.bank, args.seed + i,
                                      args.retriever_host, args.retriever_port), daemon=True)
        p.start()
        b.close()
        workers.append((p, a))
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus[0]

    import torch
    import transformers
    from safetensors.torch import save_file
    torch.manual_seed(args.seed); random.seed(args.seed)
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    dev = torch.device("cuda:0")
    policy = transformers.AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).to(dev)
    policy.gradient_checkpointing_enable()
    policy.config.use_cache = False
    ref = transformers.AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to(dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)

    # check the piecewise chat text against the tokenizer template once
    probe = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    assert chat_segments(tok, probe)[0] == tok.apply_chat_template(probe, tokenize=False), "chat template mismatch"

    for p, a in workers:
        print("worker ready", a.recv(), flush=True)

    save_steps = {int(x) for x in args.save.split(",") if x}
    log = (out / "train_log.jsonl").open("x", encoding="utf-8")
    order = list(range(len(tasks_all))); random.shuffle(order); cursor = 0
    t0 = time.time()
    weights = None
    step = 0
    while step < args.steps:
        step += 1
        batch = []
        for _ in range(args.prompts):
            if cursor >= len(order):
                random.shuffle(order); cursor = 0
            batch.append(tasks_all[order[cursor]]); cursor += 1
        expanded = []
        for gi, t in enumerate(batch):
            for k in range(args.n):
                expanded.append({**t, "uid": gi})
        shards = [expanded[i::len(workers)] for i in range(len(workers))]
        tr0 = time.time()
        for (p, a), sh in zip(workers, shards):
            a.send({"weights": weights, "tasks": sh, "temperature": args.temperature})
        trajs = []
        for p, a in workers:
            msg = a.recv()
            if "error" in msg:
                raise RuntimeError(msg["error"])
            trajs.extend(msg["trajs"])
        t_roll = time.time() - tr0
        groups = {}
        for tr in trajs:
            tr["reward"] = reward(tr)
            groups.setdefault(tr["uid"], []).append(tr)
        train = []
        for g in groups.values():
            rs = [x["reward"] for x in g]
            mu = sum(rs) / len(rs)
            sd = (sum((x - mu) ** 2 for x in rs) / len(rs)) ** 0.5
            if sd < 1e-6:
                continue
            for x in g:
                x["adv"] = (x["reward"] - mu) / (sd + 1e-6)
                train.append(x)
        # tokenize with assistant masks
        items, total_tokens = [], 0
        for x in train:
            text, spans = chat_segments(tok, x["messages"])
            enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            if len(ids) > args.max_tokens:
                continue
            mask = [1 if any(s <= o[0] < e for s, e in spans) else 0 for o in offs]
            n_act = sum(mask)
            if n_act == 0:
                continue
            items.append((ids, mask, x["adv"]))
            total_tokens += n_act
        policy.train()
        opt.zero_grad(set_to_none=True)
        kl_sum, pg_sum = 0.0, 0.0
        tt0 = time.time()
        for ids, mask, adv in items:
            inp = torch.tensor([ids], device=dev)
            m = torch.tensor(mask[1:], device=dev, dtype=torch.float32)
            tgt = inp[0, 1:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = policy(inp).logits[0, :-1]
            lp = token_lp(logits, tgt)
            del logits
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                rl = ref(inp).logits[0, :-1]
                rlp = token_lp(rl, tgt)
                del rl
            diff = rlp - lp
            kl = torch.exp(diff) - diff - 1.0  # low-variance KL estimator
            loss_tok = -adv * lp + args.kl * kl
            loss = (loss_tok * m).sum() / max(1, total_tokens)
            loss.backward()
            kl_sum += float((kl * m).sum()); pg_sum += float((-adv * lp * m).sum())
        gn = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)) if items else 0.0
        if items:
            opt.step()
        t_train = time.time() - tt0
        # publish weights for the rollout engines
        sd = {k: v.detach().to(torch.bfloat16).contiguous() for k, v in policy.state_dict().items()}
        wpath = shm / f"w_{step % 2}.safetensors"
        save_file(sd, str(wpath)); del sd
        weights = str(wpath)
        n = len(trajs)
        rec = {"step": step, "time_h": round((time.time() - t0) / 3600, 3), "t_roll": round(t_roll, 1), "t_train": round(t_train, 1),
               "reward": round(sum(t["reward"] for t in trajs) / n, 4), "acc": round(sum(t["acc"] for t in trajs) / n, 4),
               "evidence": round(sum(t["evidence"] for t in trajs) / n, 4),
               "answered": round(sum(t["reason"] == "answered" for t in trajs) / n, 4),
               "searches": round(sum(t["searches"] for t in trajs) / n, 3), "mismatch": round(sum(t["skill_mismatch"] for t in trajs) / n, 4),
               "train_traj": len(items), "tokens": total_tokens, "kl": round(kl_sum / max(1, total_tokens), 6), "grad_norm": round(gn, 4)}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        over = args.hours > 0 and (time.time() - t0) / 3600 >= args.hours
        if step in save_steps or step == args.steps or over:
            d = out / f"step_{step:04d}"
            sdb = {k: v.detach().to(torch.bfloat16).cpu() for k, v in policy.state_dict().items()}
            policy_cfg = policy.config
            model_b = transformers.AutoModelForCausalLM.from_config(policy_cfg, torch_dtype=torch.bfloat16)
            model_b.load_state_dict(sdb, strict=False)
            model_b.save_pretrained(d, safe_serialization=True)
            tok.save_pretrained(d)
            generation_config = Path(args.model) / "generation_config.json"
            if generation_config.is_file():
                shutil.copy(generation_config, d / "generation_config.json")
            del model_b, sdb
            (d / "STEP.json").write_text(json.dumps(rec))
            print("saved", d, flush=True)
        if over:
            break
    log.close()
    for p, a in workers:
        a.send(None)
        a.close()
    for p, _ in workers:
        p.join()
    status = "TRAIN_COMPLETE" if step == args.steps else "TIME_LIMIT"
    (out / status).write_text(json.dumps({"steps": step, "hours": (time.time() - t0) / 3600}))


if __name__ == "__main__":
    main()
