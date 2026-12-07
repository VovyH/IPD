#!/usr/bin/env python3
"""ACE-IPD: Agentic Playbook-to-Weight Online Distillation (G <= 2, vLLM-accelerated).

Standalone script — does NOT touch or interfere with original IPD.
Combines:
  - Original IPD: Dual-level (shared system + per-task user format hint) -> zero-overhead default deployment
  - ACE: Incremental structured Playbook (Reflector + Curator JSON delta edits, helpful/harmful tracking)
  - GEPA: Per-task balanced error reflection across all source tasks
  - Streaming IPD v2: G <= 2 vLLM rollouts, Dynamic 1-2 shot teacher scaffold,
    Monotonic teacher lock, Bidirectional Verified Distillation (FKL + 0.25*RKL + 0.04*Anchor).
"""
import argparse
import collections
import hashlib
import json
import os
import urllib.request
import random
import re
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import torch
import torch.nn.functional as F
sys.path.append("/opt/venv/lib/python3.12/site-packages")
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

PROJECT2 = Path("/data/wuyuhang/projects/project-2")
REPO = PROJECT2 / "IPD"
sys.path[:0] = [str(REPO), str(REPO / "experiments/vendor/reference")]

DOMAINS = ("amazon", "medmcqa", "bigbench", "grounding", "crossner")
DOMAIN_DIRS = dict(zip(DOMAINS, ("review_analysis", "medical", "reasoning", "grounding", "crossner")))
DEFAULT_PROMPTS = json.loads((REPO / "prompts/grpo/default-prompts.json").read_text())
S0 = DEFAULT_PROMPTS["system"]
BASE_06B = Path("/data/wuyuhang/projects/models/backbone/Qwen3.5-4B")
WRITER_8B = Path("/data/wuyuhang/projects/models/backbone/Qwen3-8B")
OUT_ROOT = REPO / "runs" / "ace-ipd-0.6b"

QUESTIONS = 16
LR = 5e-6
MICRO = int(os.environ.get("FASTIPD_MICRO", "4"))
LAMBDA_RKL = 0.25
BETA_ANCHOR = 0.04
MAX_BULLETS = 6


def read_json(p: Path):
    return json.loads(p.read_bytes())


def save_json(p: Path, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(p)


def digest(q: str) -> str:
    return hashlib.sha256(q.encode()).hexdigest()


def runpath(domain: str, seed: int) -> Path:
    if domain == "amazon":
        return REPO / "runs/ipd-0.6b-cluster/review_analysis" / f"matched_seed{seed}"
    return REPO / "runs/ipd-0.6b-cluster" / domain / f"ipd_seed{seed}"


def dataset_dir(domain: str) -> Path:
    if domain in ("amazon", "crossner"):
        return REPO / "datasets" / domain
    return PROJECT2 / "backup/in-domain-benchmark/datasets" / domain


def get_k_steps(domain: str, seed: int) -> int:
    p = runpath(domain, seed)
    if domain != "amazon":
        return read_json(p / "training_budget.json")["retained_steps"]
    return 20


def load_rows(domain: str, seed: int, mode: str):
    from src.tasks import get_task

    src_dir = dataset_dir(domain)
    if domain == "crossner":
        sub_tasks = ["politics", "science", "music", "literature"] if mode == "train" else ["ai", "conll2003"]
        result = {}
        for task in sub_tasks:
            rows = read_json(src_dir / f"{task}.json")
            if mode == "train":
                random.Random(seed).shuffle(rows)
            cls = get_task(task)

            class LoadedTask(cls):
                def _get_dataset(self, selected_rows=rows):
                    self.train_dataset = selected_rows if mode == "train" else []
                    self.test_dataset = selected_rows if mode == "test" else []

            impl = LoadedTask(task_name=task, train_size=50, test_size=500, seed=seed)
            result[task] = (impl, rows)
        return result
    manifest = read_json(runpath(domain, seed) / "data_manifest.json")
    key, split = ("train_and_selection", "train") if mode == "train" else ("test", "test")
    result = {}
    for task, fields in manifest.items():
        if key not in fields:
            continue
        hashes = fields[key]
        wanted = set(hashes)
        rows = read_json(src_dir / f"{task}.json")[split]
        random.Random(seed if mode == "train" else 42).shuffle(rows)
        found = collections.defaultdict(list)
        for row in rows:
            h = digest(row["question"])
            if h in wanted:
                found[h].append(row)
        chosen = [found[h].pop(0) for h in hashes]
        cls = get_task(task)

        class LoadedTask(cls):
            def _get_dataset(self, selected_rows=chosen):
                self.train_dataset = selected_rows if mode == "train" else []
                self.test_dataset = selected_rows if mode == "test" else []

        impl = LoadedTask(task_name=task, train_size=50, test_size=500, seed=seed)
        result[task] = (impl, chosen)
    return result


def encode_chat(tok, system_prompt: str, user_content: str) -> list[int]:
    txt = tok.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(txt, add_special_tokens=False)


def gold_text(label) -> str:
    if isinstance(label, list):
        for x in label:
            if str(x).strip():
                return str(x).strip()
        return str(label[0]) if label else ""
    return str(label).strip()


class Playbook:
    """ACE-style structured incremental Playbook (shared rules + per-task hints + few-shot pool)."""

    def __init__(self, domain: str, task_names: list[str], max_shots: int = 2):
        self.domain = domain
        self.task_names = task_names
        self.next_id = 1
        self.rules: list[dict] = []  # {id, text, helpful, harmful}
        self.task_hints: dict[str, str] = {t: "" for t in task_names}
        self.max_shots = max_shots
        self.solved_pool: dict[str, list[tuple[str, str]]] = {t: [] for t in task_names}

    def add_solved(self, task: str, question: str, answer_text: str):
        pool = self.solved_pool[task]
        q_short = question[:220].replace("\n", " ").strip()
        a_short = answer_text[:120].strip()
        if any(q_short == existing[0] for existing in pool):
            return
        pool.append((q_short, a_short))
        if len(pool) > self.max_shots:
            pool.pop(0)

    def render_system(self, task: str) -> str:
        parts = [S0]
        if self.rules:
            parts.append("Guidelines:\n" + "\n".join(f"- {r['text']}" for r in self.rules))
        hint = self.task_hints.get(task, "").strip()
        if hint:
            parts.append(f"Task-specific rule ({task}): {hint}")
        return "\n\n".join(parts)

    def render_user(self, task: str, base_user_prompt: str, question: str, include_shots: bool = True) -> str:
        body = base_user_prompt.replace("{question}", question)
        shots = self.solved_pool.get(task, []) if include_shots else []
        if not shots:
            return body
        demo_lines = ["Solved examples for reference (follow the exact answer format):"]
        for idx, (q_ex, a_ex) in enumerate(shots, 1):
            demo_lines.append(f"Example {idx} Input: {q_ex}\nExample {idx} Output: {a_ex}")
        return "\n".join(demo_lines) + "\n\nNow solve:\n" + body

    def apply_delta(self, delta: dict):
        prune_ids = set(delta.get("prune_ids", []) or [])
        if prune_ids:
            self.rules = [r for r in self.rules if r["id"] not in prune_ids]
        for txt in (delta.get("add_rules", []) or [])[:2]:
            txt = str(txt).strip()
            if 10 <= len(txt) <= 220 and not any(r["text"].lower() == txt.lower() for r in self.rules):
                self.rules.append({"id": self.next_id, "text": txt, "helpful": 0, "harmful": 0})
                self.next_id += 1
        for t, h in (delta.get("task_hints", {}) or {}).items():
            if t in self.task_hints and isinstance(h, str) and 8 <= len(h.strip()) <= 220:
                self.task_hints[t] = h.strip()
        # Prune harmful or overflow bullets
        self.rules = [r for r in self.rules if r["harmful"] <= r["helpful"] + 3]
        if len(self.rules) > MAX_BULLETS:
            self.rules.sort(key=lambda r: (r["helpful"] - r["harmful"], r["id"]), reverse=True)
            self.rules = self.rules[:MAX_BULLETS]

    def record_outcome(self, helpful_fixes: int, unfixed: int):
        for r in self.rules:
            if helpful_fixes > 0:
                r["helpful"] += 1
            elif unfixed > 0:
                r["harmful"] += 1

    def clone(self) -> "Playbook":
        cp = Playbook(self.domain, list(self.task_names))
        cp.next_id = self.next_id
        cp.rules = [dict(r) for r in self.rules]
        cp.task_hints = dict(self.task_hints)
        cp.solved_pool = {k: list(v) for k, v in self.solved_pool.items()}
        return cp

    def snapshot(self) -> dict:
        return {
            "rules": [dict(r) for r in self.rules],
            "task_hints": dict(self.task_hints),
            "solved_counts": {k: len(v) for k, v in self.solved_pool.items()},
            "solved_pool": {k: [{"question": q, "answer": a} for q, a in v] for k, v in self.solved_pool.items()},
            "rendered_system_prompts": {t: self.render_system(t) for t in self.task_names},
        }


@torch.no_grad()
def _call_api_optimizer(api_base: str, api_key: str, api_model: str, sys_msg: str, user_msg: str,
                        reasoning_effort: str | None = None,
                        max_retries: int = 1, retry_sleep: float = 10.0) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    body = {
        "model": api_model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.6,
        "max_tokens": 1200,
    }
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    payload = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            last_err = exc
            print(f"[API Optimizer] attempt {attempt}/{max_retries} failed: {exc}", flush=True)
            if attempt < max_retries:
                time.sleep(retry_sleep)
    raise RuntimeError(f"API optimizer failed after {max_retries} attempts: {last_err}")


def ace_delta_evolve(writer, writer_tok, playbook: Playbook, errors_by_task: dict[str, list[dict]],
                     api_cfg: dict | None = None, student_self=None) -> dict:
    """Single 8B call: GEPA balanced per-task errors -> ACE Reflector+Curator JSON delta."""
    t0 = time.monotonic()
    err_lines = []
    for t in playbook.task_names:
        for e in errors_by_task.get(t, [])[:2]:
            q_s = e["question"][:220].replace("\n", " ")
            p_s = e["pred"][:100].replace("\n", " ")
            err_lines.append(f"[{t}] Q: {q_s} | Pred: {p_s} | Gold: {e['gold']}")
    err_block = "\n".join(err_lines) if err_lines else "No failures recorded yet; add concise format and accuracy rules."

    cur_rules = "\n".join(
        f"id={r['id']} (helpful={r['helpful']}, harmful={r['harmful']}): {r['text']}"
        for r in playbook.rules
    ) or "(empty)"
    cur_hints = json.dumps(playbook.task_hints, ensure_ascii=False)

    meta_user = (
        f"You are the ACE Reflector+Curator improving a Playbook for domain '{playbook.domain}'.\n"
        f"Current shared rules:\n{cur_rules}\n\n"
        f"Current per-task format/strategy hints:\n{cur_hints}\n\n"
        f"Balanced recent failure cases across tasks:\n{err_block}\n\n"
        "Emit ONLY a valid JSON object with incremental delta edits (do NOT rewrite everything):\n"
        '{"add_rules": ["1-2 concise new domain rules (<=30 words each)"], '
        '"prune_ids": [list of harmful rule ids to delete, or []], '
        '"task_hints": {"<task_name>": "concise exact-format & reasoning hint (<=25 words)"}}\n'
        "Focus strictly on fixing both reasoning mistakes AND exact output format so the parser always succeeds."
    )
    sys_msg = "You output strict JSON delta edits for an Agentic Playbook."
    if api_cfg is not None:
        txt = _call_api_optimizer(api_cfg["base"], api_cfg["key"], api_cfg["model"], sys_msg, meta_user, reasoning_effort=api_cfg.get("reasoning_effort"))
    else:
        use_model = student_self if writer is None else writer
        prompt_ids = writer_tok.apply_chat_template(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": meta_user}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )
        if isinstance(prompt_ids, dict) or hasattr(prompt_ids, "input_ids"):
            prompt_ids = list(prompt_ids["input_ids"])
        torch.cuda.empty_cache()
        if writer is not None:
            writer.to("cuda")
        inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        if writer is None and hasattr(use_model, "disable_adapter"):
            with use_model.disable_adapter():
                gen = use_model.generate(
                    input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=320,
                    do_sample=True, temperature=0.6, top_p=0.9,
                    pad_token_id=writer_tok.pad_token_id, eos_token_id=writer_tok.eos_token_id, use_cache=True,
                )
        else:
            gen = use_model.generate(
                input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=320,
                do_sample=True, temperature=0.6, top_p=0.9,
                pad_token_id=writer_tok.pad_token_id, eos_token_id=writer_tok.eos_token_id, use_cache=True,
            )
        txt = writer_tok.decode(gen[0, len(prompt_ids) :], skip_special_tokens=True).strip()
        del inp, gen
        if writer is not None:
            writer.to("cpu")
        torch.cuda.empty_cache()
    delta = {}
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if m:
        try:
            delta = json.loads(m.group(0))
        except Exception:
            delta = {}
    playbook.apply_delta(delta)
    return {"elapsed_sec": time.monotonic() - t0, "raw_delta": delta, "playbook": playbook.snapshot()}


@torch.no_grad()
def hf_generate(model, tok, prefixes: list[list[int]], adapter_name: str | None,
                max_tokens: int, temperature: float, seed: int, batch_size: int = 32) -> tuple[list[list[int]], list[str]]:
    if not prefixes:
        return [], []
    pad_id = tok.pad_token_id
    eos_id = tok.eos_token_id
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]), reverse=True)
    out_ids = [None] * len(prefixes)
    out_texts = [None] * len(prefixes)
    if adapter_name is not None:
        model.set_adapter(adapter_name)

    def _run():
        pos = 0
        while pos < len(order):
            bs = batch_size
            if len(prefixes[order[pos]]) > 1200:
                bs = min(bs, 16)
            chunk_idx = order[pos : pos + bs]
            pos += len(chunk_idx)
            chunk = [prefixes[i] for i in chunk_idx]
            max_len = max(len(x) for x in chunk)
            inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
            for r, ids in enumerate(chunk):
                inp[r, max_len - len(ids) :] = torch.tensor(ids, dtype=torch.long, device="cuda")
                mask[r, max_len - len(ids) :] = 1
            gen_kwargs = dict(
                input_ids=inp, attention_mask=mask, max_new_tokens=max_tokens,
                pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True,
            )
            if temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=temperature, top_p=1.0)
            else:
                gen_kwargs.update(do_sample=False)
            gen = model.generate(**gen_kwargs)
            for r, orig_i in enumerate(chunk_idx):
                ans = gen[r, max_len:].tolist()
                if eos_id in ans:
                    ans = ans[: ans.index(eos_id) + 1]
                else:
                    while ans and ans[-1] == pad_id:
                        ans.pop()
                if not ans:
                    ans = [eos_id]
                out_ids[orig_i] = ans
                out_texts[orig_i] = tok.decode(ans, skip_special_tokens=True)

    if adapter_name is None:
        with model.disable_adapter():
            _run()
    else:
        _run()
    return out_ids, out_texts


def copy_lora_weights(model):
    sd = model.state_dict()
    for k, v in list(sd.items()):
        if ".student." in k:
            tk = k.replace(".student.", ".teacher.")
            if tk in sd:
                sd[tk].copy_(v.detach())


def batched_kl_chunk(model, pad_id: int, seqs_a: list[list[int]], seqs_b: list[list[int]],
                     ans_lens: list[int], mode: str, weight_scale: float, disable_b_adapter: bool = False):
    """Compute FKL (teacher||student) or RKL (student||teacher) in one padded GPU forward."""
    max_a = max(len(s) for s in seqs_a)
    max_b = max(len(s) for s in seqs_b)
    max_L = max(ans_lens)

    def pack(seqs, max_len):
        inp = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((len(seqs), max_len), dtype=torch.long, device="cuda")
        for r, s in enumerate(seqs):
            left = max_len - len(s)
            inp[r, left:] = torch.tensor(s, dtype=torch.long, device="cuda")
            mask[r, left:] = 1
        pos = mask.cumsum(1).sub(1).clamp_min(0)
        return inp, mask, pos

    inp_a, mask_a, pos_a = pack(seqs_a, max_a)
    inp_b, mask_b, pos_b = pack(seqs_b, max_b)

    with torch.no_grad():
        if disable_b_adapter:
            with model.disable_adapter():
                logits_b = model(input_ids=inp_b, attention_mask=mask_b, position_ids=pos_b,
                                 use_cache=False, logits_to_keep=max_L + 1).logits[:, :-1]
        else:
            model.set_adapter("teacher")
            logits_b = model(input_ids=inp_b, attention_mask=mask_b, position_ids=pos_b,
                             use_cache=False, logits_to_keep=max_L + 1).logits[:, :-1]

    model.set_adapter("student")
    logits_a = model(input_ids=inp_a, attention_mask=mask_a, position_ids=pos_a,
                     use_cache=False, logits_to_keep=max_L + 1).logits[:, :-1]

    losses = []
    for r, L in enumerate(ans_lens):
        lp = F.log_softmax(logits_a[r, -L:, :].float(), dim=-1)
        lq = F.log_softmax(logits_b[r, -L:, :].float(), dim=-1)
        if mode == "fkl":
            kl = (lq.exp() * (lq - lp)).sum(dim=-1).mean()
        else:
            kl = (lp.exp() * (lp - lq)).sum(dim=-1).mean()
        losses.append(kl)
    total = torch.stack(losses).sum() * weight_scale
    assert torch.isfinite(total)
    total.backward()
    return [float(x.item()) for x in losses]


def run_seed(domain: str, seed: int, writer, writer_tok, stu_tok, base_model, api_cfg: dict | None = None, hard_replay: bool = False, steps_override: int | None = 20, paired_budget: bool = False, max_shots: int = 2):
    out = OUT_ROOT / domain / f"seed{seed}"
    if (out / "result.json").is_file():
        print(f"[ACE-IPD {domain} s{seed}] already complete, skipping.", flush=True)
        return read_json(out / "result.json")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    random.seed(seed)

    k = get_k_steps(domain, seed) if paired_budget else (steps_override if steps_override is not None else 20)
    cap = 64 if domain == "amazon" else (128 if domain == "crossner" else 512)
    initial_adapter = runpath(domain, seed) / "adapters/initial"
    tasks = load_rows(domain, seed, "train")
    task_names = list(tasks.keys())

    lookup = {}
    all_train_items = []
    for task, (impl, rows) in tasks.items():
        for r in rows:
            h = digest(r["question"])
            item = {
                "task": task,
                "hash": h,
                "impl": impl,
                "user_prompt": impl.initial_prompt,
                "question": r["question"],
                "label": r.get("answer", r.get("answers")),
                "gold_str": gold_text(r.get("answer", r.get("answers"))),
                "default_prefix": encode_chat(stu_tok, S0, impl.initial_prompt.replace("{question}", r["question"])),
            }
            lookup[(task, h)] = item
            all_train_items.append(item)

    sb_path = REPO / "results/lora/Qwen3-0.6B/domain" / DOMAIN_DIRS[domain] / f"seed{seed}" / "source_batches.json"
    if sb_path.is_file():
        raw_batches = read_json(sb_path)[:k]
        paired = [[(t, h) for i, t in enumerate(task_names) for h in b[4 * i : 4 * i + 4]] for b in raw_batches]
    else:
        rng_b = random.Random(seed)
        task_orders = {}
        for t in task_names:
            hs = [it["hash"] for it in all_train_items if it["task"] == t]
            order = []
            while len(order) < k * 4:
                chunk = hs[:]
                rng_b.shuffle(chunk)
                order.extend(chunk)
            task_orders[t] = order[: k * 4]
        paired = [[(t, task_orders[t][4 * step + j]) for t in task_names for j in range(4)] for step in range(k)]

    # Balanced 16-question monitor slice (4 per task) for monotonic teacher lock
    mon_slice = []
    by_task = collections.defaultdict(list)
    for it in all_train_items:
        by_task[it["task"]].append(it)
    for t in task_names:
        mon_slice.extend(by_task[t][:4])

    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, cfg, adapter_name="student")
    model.add_adapter("teacher", cfg)
    copy_lora_weights(model)
    model.set_adapter("student")
    model.eval()
    for n, p in model.named_parameters():
        p.requires_grad_(".student." in n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    student = model

    playbook = Playbook(domain, task_names, max_shots=max_shots)
    errors_by_task = collections.defaultdict(list)
    seen_hashes = {t: set() for t in task_names}
    hard_pool = {t: [] for t in task_names}
    hard_cursor = {t: 0 for t in task_names}
    playbook_history = []
    trace = []
    prompt_total_sec = 0.0
    distill_total_sec = 0.0
    t_e2e_start = time.monotonic()

    # Warm-start: 16-question greedy pass on batch 0 to populate initial errors & solved exemplars
    warm_batch = [lookup[x] for x in paired[0]]
    _, warm_texts = hf_generate(model, stu_tok, [x["default_prefix"] for x in warm_batch], "student", cap, 0.0, seed * 100)
    mon_tea_acc = 0.0
    for item, txt in zip(warm_batch, warm_texts):
        ok = int(item["impl"].cal_correct(item["impl"].batch_clean_responses([txt]), [item["label"]])[0])
        seen_hashes[item["task"]].add(item["hash"])
        if ok:
            playbook.add_solved(item["task"], item["question"], txt)
            mon_tea_acc += 1
        else:
            errors_by_task[item["task"]].append({
                "task": item["task"], "question": item["question"], "pred": txt, "gold": item["gold_str"]
            })
            if item["hash"] not in hard_pool[item["task"]]:
                hard_pool[item["task"]].append(item["hash"])
    mon_tea_acc /= len(warm_batch)

    low_fix_streak = 0
    last_evolve_step = -999

    for step in range(k):
        should_evolve = (
            step == 0
            or (step % 10 == 0)
            or (low_fix_streak >= 2 and (step - last_evolve_step) >= 5)
        )
        if should_evolve:
            # Monotonic teacher snapshot check (after step 0)
            if step > 0:
                _, mon_texts = hf_generate(model, stu_tok, [x["default_prefix"] for x in mon_slice], "student", cap, 0.0, seed * 100 + step)
                stu_mon_acc = mean(
                    int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0])
                    for it, tx in zip(mon_slice, mon_texts)
                )
                if stu_mon_acc >= mon_tea_acc:
                    copy_lora_weights(model)
                    mon_tea_acc = stu_mon_acc
                    tea_updated = True
                else:
                    tea_updated = False
            else:
                tea_updated = True

            # Evaluate old Playbook on 16-question monitor slice with frozen teacher
            t_gate0 = time.monotonic()
            old_pb_prefixes = [
                encode_chat(
                    stu_tok,
                    playbook.render_system(it["task"]),
                    playbook.render_user(it["task"], it["user_prompt"], it["question"], include_shots=True),
                )
                for it in mon_slice
            ]
            _, old_pb_texts = hf_generate(model, stu_tok, old_pb_prefixes, "teacher", cap, 0.0, seed * 100 + step * 7)
            old_pb_acc = mean(
                int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0])
                for it, tx in zip(mon_slice, old_pb_texts)
            )

            cand_pb = playbook.clone()
            ev_info = ace_delta_evolve(writer, writer_tok, cand_pb, errors_by_task, api_cfg=api_cfg, student_self=student)

            new_pb_prefixes = [
                encode_chat(
                    stu_tok,
                    cand_pb.render_system(it["task"]),
                    cand_pb.render_user(it["task"], it["user_prompt"], it["question"], include_shots=True),
                )
                for it in mon_slice
            ]
            _, new_pb_texts = hf_generate(model, stu_tok, new_pb_prefixes, "teacher", cap, 0.0, seed * 100 + step * 7 + 1)
            new_pb_acc = mean(
                int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0])
                for it, tx in zip(mon_slice, new_pb_texts)
            )
            pb_accepted = new_pb_acc >= old_pb_acc
            if pb_accepted:
                playbook = cand_pb
            gate_sec = time.monotonic() - t_gate0
            ev_info["step"] = step + 1
            ev_info["teacher_updated"] = tea_updated
            ev_info["mon_tea_acc"] = mon_tea_acc
            ev_info["old_pb_acc"] = old_pb_acc
            ev_info["new_pb_acc"] = new_pb_acc
            ev_info["playbook_accepted"] = pb_accepted
            ev_info["total_evolve_sec"] = gate_sec
            playbook_history.append(ev_info)
            prompt_total_sec += gate_sec
            errors_by_task.clear()
            low_fix_streak = 0
            last_evolve_step = step
            print(
                f"[ACE-IPD {domain} s{seed}] step {step+1}/{k} pb_gate={pb_accepted} "
                f"({old_pb_acc*100:.1f}%->{new_pb_acc*100:.1f}%, {gate_sec:.1f}s, "
                f"rules={len(playbook.rules)}, tea_upd={tea_updated})",
                flush=True,
            )

        t_step = time.monotonic()
        if hard_replay and all(len(seen_hashes[t]) >= len(by_task[t]) for t in task_names):
            batch = []
            for t in task_names:
                pool = hard_pool[t]
                if len(pool) >= 4:
                    chosen_h = [pool[(hard_cursor[t] + j) % len(pool)] for j in range(4)]
                    hard_cursor[t] = (hard_cursor[t] + 4) % len(pool)
                elif pool:
                    chosen_h = [pool[(hard_cursor[t] + j) % len(pool)] for j in range(len(pool))]
                    extra = [it["hash"] for it in by_task[t] if it["hash"] not in chosen_h][: 4 - len(chosen_h)]
                    chosen_h.extend(extra)
                else:
                    chosen_h = [h for tt, h in paired[step % len(paired)] if tt == t]
                batch.extend(lookup[(t, h)] for h in chosen_h)
        else:
            batch = [lookup[x] for x in paired[step % len(paired)]]
        stu_prefixes = [x["default_prefix"] for x in batch]

        # 1. Student G=1 on-policy rollout via vLLM
        stu_ans_ids, stu_ans_texts = hf_generate(model, stu_tok, stu_prefixes, "student", cap, 1.0, seed * 10000 + step * 32)
        stu_rewards = []
        wrong_indices = []
        for i, (item, txt) in enumerate(zip(batch, stu_ans_texts)):
            ok = int(item["impl"].cal_correct(item["impl"].batch_clean_responses([txt]), [item["label"]])[0])
            stu_rewards.append(ok)
            seen_hashes[item["task"]].add(item["hash"])
            if ok:
                playbook.add_solved(item["task"], item["question"], txt)
                if item["hash"] in hard_pool[item["task"]]:
                    hard_pool[item["task"]].remove(item["hash"])
            else:
                wrong_indices.append(i)
                errors_by_task[item["task"]].append({
                    "task": item["task"], "question": item["question"], "pred": txt, "gold": item["gold_str"]
                })
                if item["hash"] not in hard_pool[item["task"]]:
                    hard_pool[item["task"]].append(item["hash"])

        # 2. Strong Teacher (Playbook + 1-2 dynamic few-shot) greedy verification on wrong questions only
        tea_prefixes_wrong = [
            encode_chat(
                stu_tok,
                playbook.render_system(batch[i]["task"]),
                playbook.render_user(batch[i]["task"], batch[i]["user_prompt"], batch[i]["question"], include_shots=True),
            )
            for i in wrong_indices
        ]
        tea_ans_ids_wrong, tea_ans_texts_wrong = hf_generate(model, stu_tok, tea_prefixes_wrong, "teacher", cap, 0.0, seed * 10000 + step * 32 + 16)

        verified = []  # (batch_idx, tea_prefix, tea_ans_ids)
        for pos, bi in enumerate(wrong_indices):
            item = batch[bi]
            t_txt = tea_ans_texts_wrong[pos]
            t_ok = int(item["impl"].cal_correct(item["impl"].batch_clean_responses([t_txt]), [item["label"]])[0])
            if t_ok:
                verified.append((bi, tea_prefixes_wrong[pos], tea_ans_ids_wrong[pos]))
                playbook.add_solved(item["task"], item["question"], t_txt)

        n_ver = len(verified)
        playbook.record_outcome(n_ver, len(wrong_indices) - n_ver)
        low_fix_streak = low_fix_streak + 1 if n_ver < 2 else 0

        # 3. Bidirectional Verified Distillation + Trust-Region Anchor (microbatch=4)
        opt.zero_grad(set_to_none=True)
        fkl_vals, rkl_vals, anc_vals = [], [], []
        grad_norm = 0.0
        pad_id = stu_tok.pad_token_id

        if n_ver > 0:
            # 3a. Forward KL on verified teacher trajectories y_tea
            for s_i in range(0, n_ver, MICRO):
                sub = verified[s_i : s_i + 4]
                if max(len(tp) + len(ta) for _, tp, ta in sub) > 1600:
                    sub_chunks = [[x] for x in sub]
                else:
                    sub_chunks = [sub]
                for ch in sub_chunks:
                    fkl_vals.extend(
                        batched_kl_chunk(
                            model, pad_id,
                            [stu_prefixes[bi] + ta for bi, _, ta in ch],
                            [tp + ta for _, tp, ta in ch],
                            [len(ta) for _, _, ta in ch],
                            mode="fkl", weight_scale=1.0 / n_ver,
                        )
                    )
            # 3b. Reverse KL on student wrong trajectories y_stu
            for s_i in range(0, n_ver, MICRO):
                sub = verified[s_i : s_i + 4]
                if max(len(tp) + len(stu_ans_ids[bi]) for bi, tp, _ in sub) > 1600:
                    sub_chunks = [[x] for x in sub]
                else:
                    sub_chunks = [sub]
                for ch in sub_chunks:
                    rkl_vals.extend(
                        batched_kl_chunk(
                            model, pad_id,
                            [stu_prefixes[bi] + stu_ans_ids[bi] for bi, _, _ in ch],
                            [tp + stu_ans_ids[bi] for bi, tp, _ in ch],
                            [len(stu_ans_ids[bi]) for bi, _, _ in ch],
                            mode="rkl", weight_scale=LAMBDA_RKL / n_ver,
                        )
                    )
            # 3c. Trust-Region Anchor on student-correct trajectories
            anc_idx = [i for i, r in enumerate(stu_rewards) if r == 1] or list(range(min(4, len(batch))))
            n_anc = len(anc_idx)
            for s_i in range(0, n_anc, MICRO):
                ch = anc_idx[s_i : s_i + 4]
                if max(len(stu_prefixes[bi]) + len(stu_ans_ids[bi]) for bi in ch) > 1600:
                    ch_list = [[x] for x in ch]
                else:
                    ch_list = [ch]
                for sub_c in ch_list:
                    seqs = [stu_prefixes[bi] + stu_ans_ids[bi] for bi in sub_c]
                    anc_vals.extend(
                        batched_kl_chunk(
                            model, pad_id, seqs, seqs,
                            [len(stu_ans_ids[bi]) for bi in sub_c],
                            mode="rkl", weight_scale=BETA_ANCHOR / n_anc, disable_b_adapter=True,
                        )
                    )
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if torch.isfinite(torch.tensor(grad_norm)):
                opt.step()

        step_sec = time.monotonic() - t_step
        distill_total_sec += step_sec
        trace.append({
            "step": step + 1,
            "K": k,
            "student_reward": mean(stu_rewards),
            "wrong_count": len(wrong_indices),
            "verified_teacher_fixes": n_ver,
            "mean_fkl": mean(fkl_vals) if fkl_vals else 0.0,
            "mean_rkl": mean(rkl_vals) if rkl_vals else 0.0,
            "mean_anchor_kl": mean(anc_vals) if anc_vals else 0.0,
            "grad_norm": grad_norm,
            "elapsed_sec": step_sec,
        })

    e2e_train_sec = time.monotonic() - t_e2e_start
    final_dir = out / "adapters/final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("student")
    model.save_pretrained(str(final_dir), selected_adapters=["student"])
    save_json(out / "playbook_history.json", playbook_history)
    save_json(out / "training_trace.json", trace)

    # Held-out test evaluation via vLLM under default (S0, U0), greedy
    t_eval = time.monotonic()
    test_tasks = load_rows(domain, seed, "test")
    task_scores = {}
    for tname, (impl, rows) in test_tasks.items():
        prefixes = [encode_chat(stu_tok, S0, impl.initial_prompt.replace("{question}", r["question"])) for r in rows]
        _, preds = hf_generate(model, stu_tok, prefixes, "student", cap, 0.0, 42)
        golds = [r.get("answer", r.get("answers")) for r in rows]
        cleaned = impl.batch_clean_responses(preds)
        if domain == "crossner" and hasattr(impl, "cal_metric"):
            task_scores[tname] = float(impl.cal_metric(cleaned, golds))
        else:
            correct = list(map(int, impl.cal_correct(cleaned, golds)))
            task_scores[tname] = sum(correct) / len(correct)
    eval_sec = time.monotonic() - t_eval
    domain_mean = mean(task_scores.values())

    res = {
        "domain": domain,
        "seed": seed,
        "K": k,
        "method": "ace_ipd",
        "lr": LR,
        "lambda_rkl": LAMBDA_RKL,
        "beta_anchor": BETA_ANCHOR,
        "task_scores": task_scores,
        "domain_mean_percent": domain_mean * 100.0,
        "timing": {
            "prompt_evolution_sec": prompt_total_sec,
            "distill_sec": distill_total_sec,
            "end_to_end_train_sec": e2e_train_sec,
            "eval_sec": eval_sec,
        },
        "final_playbook": playbook.snapshot(),
    }
    save_json(out / "result.json", res)
    print(
        f"[ACE-IPD {domain} s{seed}] DONE! score={domain_mean*100:.2f}% | "
        f"e2e_train={e2e_train_sec/60:.2f}m (prompt={prompt_total_sec/60:.2f}m + distill={distill_total_sec/60:.2f}m) | "
        f"eval={eval_sec/60:.2f}m | tasks={ {k: round(v*100,2) for k,v in task_scores.items()} }",
        flush=True,
    )
    model.unload()
    del model, opt
    torch.cuda.empty_cache()
    return res


def main():
    global OUT_ROOT
    global BASE_06B, WRITER_8B
    p = argparse.ArgumentParser()
    p.add_argument("domain", choices=DOMAINS)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--out-dir", type=str, default=str(OUT_ROOT))
    p.add_argument("--student-model", type=str, default=str(BASE_06B), help="Student/teacher backbone path")
    p.add_argument("--optimizer-model", type=str, default=str(WRITER_8B), help="Local optimizer path (set equal to --student-model for self-evolution)")
    p.add_argument("--api-model", type=str, default=None, help="Closed-source/API optimizer model name (e.g. gpt-4o, claude-3-5-sonnet, deepseek-chat)")
    p.add_argument("--api-base", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    p.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    p.add_argument("--reasoning-effort", type=str, default=None, help="Optional API reasoning_effort (e.g. low, medium, high)")
    p.add_argument("--hard-replay", action="store_true", help="After covering all 50 questions/task, replay 100% unresolved student errors")
    p.add_argument("--steps", type=int, default=20, help="Fixed distillation steps per seed across all domains (default: 20, ~1.6 epochs over 50-question/task train set)")
    p.add_argument("--paired-budget", action="store_true", help="Legacy: match Original IPD v1 per-seed retained_steps instead of fixed --steps")
    p.add_argument("--max-shots", type=int, default=2, help="Max few-shot solved examples per task in Playbook (default: 2)")
    p.add_argument("--eval-default", action="store_true", help="Evaluate untrained Default baseline (S0, U0) and exit")
    args = p.parse_args()

    BASE_06B = Path(args.student_model)
    WRITER_8B = Path(args.optimizer_model)
    OUT_ROOT = Path(args.out_dir)

    stu_tok = AutoTokenizer.from_pretrained(BASE_06B)
    if stu_tok.pad_token_id is None:
        stu_tok.pad_token = stu_tok.eos_token

    if args.eval_default:
        out = OUT_ROOT / args.domain
        out.mkdir(parents=True, exist_ok=True)
        print(f"=== Evaluating Default {BASE_06B.name} on domain={args.domain}, out={out} ===", flush=True)
        base_model = Qwen3_5ForCausalLM.from_pretrained(str(BASE_06B), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
        base_model.eval()
        cap = 64 if args.domain == "amazon" else (128 if args.domain == "crossner" else 512)
        t0 = time.monotonic()
        test_tasks = load_rows(args.domain, 42, "test")
        task_scores = {}
        pad_id, eos_id = stu_tok.pad_token_id, stu_tok.eos_token_id
        for tname, (impl, rows) in test_tasks.items():
            prefixes = [encode_chat(stu_tok, S0, impl.initial_prompt.replace("{question}", r["question"])) for r in rows]
            order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]), reverse=True)
            preds = [None] * len(prefixes)
            pos = 0
            while pos < len(order):
                bs = 16 if len(prefixes[order[pos]]) > 1200 else 32
                chunk_idx = order[pos : pos + bs]
                pos += len(chunk_idx)
                chunk = [prefixes[i] for i in chunk_idx]
                max_len = max(len(x) for x in chunk)
                inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
                mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
                for r, ids in enumerate(chunk):
                    inp[r, max_len - len(ids) :] = torch.tensor(ids, dtype=torch.long, device="cuda")
                    mask[r, max_len - len(ids) :] = 1
                with torch.no_grad():
                    gen = base_model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=cap, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True, do_sample=False)
                for r, orig_i in enumerate(chunk_idx):
                    ans = gen[r, max_len:].tolist()
                    if eos_id in ans: ans = ans[: ans.index(eos_id) + 1]
                    preds[orig_i] = stu_tok.decode(ans, skip_special_tokens=True)
            golds = [r.get("answer", r.get("answers")) for r in rows]
            cleaned = impl.batch_clean_responses(preds)
            if args.domain == "crossner" and hasattr(impl, "cal_metric"):
                task_scores[tname] = float(impl.cal_metric(cleaned, golds))
            else:
                correct = list(map(int, impl.cal_correct(cleaned, golds)))
                task_scores[tname] = sum(correct) / len(correct)
        domain_mean = mean(task_scores.values())
        res = {"domain": args.domain, "method": "default", "student": BASE_06B.name, "task_scores": task_scores, "domain_mean_percent": domain_mean * 100.0, "eval_sec": time.monotonic() - t0}
        save_json(out / "result.json", res)
        print(f"[Default {BASE_06B.name} {args.domain}] DONE! score={domain_mean*100:.2f}% | eval={(time.monotonic()-t0)/60:.2f}m | tasks={ {k: round(v*100,2) for k,v in task_scores.items()} }", flush=True)
        return

    api_cfg = {"model": args.api_model, "base": args.api_base, "key": args.api_key, "reasoning_effort": args.reasoning_effort} if args.api_model else None
    writer = writer_tok = None
    opt_desc = f"API({args.api_model})" if args.api_model else f"Self({BASE_06B.name})"
    print(f"=== Starting Fast-IPD-4B on domain={args.domain}, seeds={args.seeds}, student={BASE_06B.name}, optimizer={opt_desc}, out={OUT_ROOT} ===", flush=True)
    results = []
    for s in args.seeds:
        base_model = Qwen3_5ForCausalLM.from_pretrained(str(BASE_06B), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
        results.append(run_seed(args.domain, s, writer, writer_tok, stu_tok, base_model, api_cfg=api_cfg, hard_replay=args.hard_replay, steps_override=args.steps, paired_budget=args.paired_budget, max_shots=args.max_shots))
        del base_model
        torch.cuda.empty_cache()
    scores = [r["domain_mean_percent"] for r in results]
    times = [r["timing"]["end_to_end_train_sec"] / 60.0 for r in results]
    summary = {
        "domain": args.domain,
        "method": "ace_ipd",
        "seeds": args.seeds,
        "mean_percent": mean(scores),
        "std_percent": stdev(scores) if len(scores) > 1 else 0.0,
        "mean_e2e_train_min": mean(times),
        "per_seed": results,
    }
    save_json(OUT_ROOT / args.domain / "summary.json", summary)
    print(
        f"=== [ACE-IPD {args.domain}] COMPLETE: mean={summary['mean_percent']:.2f}%, "
        f"mean_e2e_train={summary['mean_e2e_train_min']:.2f} min ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
