#!/usr/bin/env python3
"""三基准统一 IPD 训练与评测脚本（Qwen3.5-4B + DeepSeek API 优化器）。

将三个不同范式的基准任务统一纳入同一次 IPD 在线蒸馏训练：
  1. 实体抽取（CrossNER）：从 politics/science/music/literature 共抽 200 条训练，在 AI / CoNLL-2003 各 500 条测试（Entity F1）
  2. 意图分类（BANKING77）：从 train_200.json 抽 200 条训练，在 test_500.json（500 条）测试（Accuracy）
  3. 结构化抽取（InstructUIE-RE）：从 train_200.json 抽 200 条训练，在 test_500.json（500 条）测试（Triple F1）

每步从 3 个任务各抽 4 题（共 12 题/步），通过共享 Playbook 规则 + 跨任务提示词演进 + 三项 KL 蒸馏联合优化单个 LoRA 适配器。
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from statistics import mean

import torch
sys.path.append("/opt/venv/lib/python3.12/site-packages")
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

PROJECT2 = Path("/data/wuyuhang/projects/project-2")
REPO = PROJECT2 / "IPD"
sys.path[:0] = [str(REPO), str(REPO / "experiments/paired_controls"), str(REPO / "experiments/vendor/reference")]

import train_fast_ipd_4b as base_ipd

# ---------- T1 probe helpers (gold-answer log-prob, differentiable) ----------
def _probe_build(tok, test_tasks, n_per=2):
    """固定 probe batch: 每任务取 n_per 条 test 的 (prefix_ids, answer_ids)."""
    ex = []
    for tname, (impl, rows, _group) in test_tasks.items():
        for r in rows[:n_per]:
            pref = base_ipd.encode_chat(tok, base_ipd.S0, impl.initial_prompt.replace("{question}", r["question"]))
            ans = tok.encode(str(r["answer"]), add_special_tokens=False)
            if ans:
                ex.append((pref, ans))
    assert ex, "empty probe batch"
    return ex


def _probe_tensors(ex, pad_id):
    W = max(len(p) + len(a) for p, a in ex)
    ids, attn, mask = [], [], []
    for pref, ans in ex:
        seq = pref + ans
        am = [0]*len(pref) + [1]*len(ans)
        pad = W - len(seq)
        ids.append(seq + [pad_id]*pad)
        attn.append([1]*len(seq) + [0]*pad)
        mask.append((am + [0]*pad)[1:])   # 与 ids[:,1:] 对齐
    return (torch.tensor(ids, device="cuda"), torch.tensor(attn, device="cuda"), torch.tensor(mask, device="cuda", dtype=torch.bool))


def _probe_score_grad(model, params, T):
    ids, attn, mask = T
    pos = attn.long().cumsum(1).sub(1).clamp_min(0)
    logits = model(input_ids=ids, attention_mask=attn, position_ids=pos,
                   use_cache=False, logits_to_keep=ids.size(1)).logits[:, :-1].float()
    tgt = ids[:, 1:].masked_fill(~mask, 0)
    chosen = logits.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, -1)
    score = (chosen * mask).sum() / mask.sum()
    grads = torch.autograd.grad(score, tuple(params), allow_unused=True)
    clean = [torch.zeros_like(p) if g is None else g.detach().clone() for g, p in zip(grads, params)]
    return float(score.item()), clean


def _snap(params):
    return [p.detach().to("cpu", torch.float32, copy=True) for p in params]


def _delta(before, after):
    return [b.new_tensor(a) - b for a, b in zip(after, before)]


def _dot_norm(grads, delta):
    dot = gn = dn = 0.0
    for g, d in zip(grads, delta):
        dd = d.to(device=g.device, dtype=g.dtype)
        dot += float((g * dd).sum().item()); gn += float((g*g).sum().item()); dn += float((dd*dd).sum().item())
    return dot, gn**0.5, dn**0.5


def _parse_json_obj(text: str):
    """从模型输出中提取首个合法 JSON 对象。"""
    text = text.strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


class Banking77Task:
    """BANKING77 细粒度银行意图分类任务（Accuracy）。"""

    def __init__(self, labels: list[str]):
        self.labels = sorted(set(labels))
        label_str = ", ".join(self.labels)
        self.initial_prompt = (
            f"Classify the customer banking query into exactly one of these 77 intents: {label_str}.\n"
            "Return ONLY the exact intent label name, with no explanation.\n"
            "Query: {question}"
        )

    def batch_clean_responses(self, preds: list[str]) -> list[str]:
        out = []
        for p in preds:
            s = p.strip().splitlines()[0].strip().strip("\"'`. ") if p.strip() else ""
            out.append(s)
        return out

    def cal_correct(self, cleaned: list[str], golds: list[str]) -> list[int]:
        return [int(c.lower() == str(g).strip().lower()) for c, g in zip(cleaned, golds)]


class InstructUIERETask:
    """InstructUIE-RE 结构化关系三元组抽取任务（Micro-F1）。"""

    def __init__(self):
        self.initial_prompt = (
            "Extract all relation triples from the text using ONLY the allowed relation types.\n"
            "Return ONLY a JSON object {\"triples\": [[\"head\", \"relation\", \"tail\"], ...]}.\n"
            "{question}"
        )

    def batch_clean_responses(self, preds: list[str]) -> list[list[tuple[str, str, str]]]:
        cleaned = []
        for p in preds:
            obj = _parse_json_obj(p)
            triples = []
            if isinstance(obj, dict) and isinstance(obj.get("triples"), list):
                for item in obj["triples"]:
                    if isinstance(item, (list, tuple)) and len(item) == 3:
                        h, r, t = (str(x).strip().lower() for x in item)
                        if h and r and t:
                            triples.append((h, r, t))
            cleaned.append(triples)
        return cleaned

    @staticmethod
    def _gold_set(gold) -> set[tuple[str, str, str]]:
        if isinstance(gold, str):
            obj = _parse_json_obj(gold)
            items = obj.get("triples", []) if isinstance(obj, dict) else []
            return {(str(x[0]).strip().lower(), str(x[1]).strip().lower(), str(x[2]).strip().lower()) for x in items if len(x) == 3}
        return {(str(r["head"]["name"]).strip().lower(), str(r["type"]).strip().lower(), str(r["tail"]["name"]).strip().lower()) for r in gold}

    def cal_correct(self, cleaned, golds) -> list[int]:
        """单条样本判定：用于在线训练筛选错题（Micro-F1 >= 0.5 视为正确）。"""
        res = []
        for pred_list, g in zip(cleaned, golds):
            pset, gset = set(pred_list), self._gold_set(g)
            if not gset:
                res.append(int(len(pset) == 0))
                continue
            tp = len(pset & gset)
            f1 = (2 * tp / (len(pset) + len(gset))) if (pset or gset) else 0.0
            res.append(int(f1 >= 0.5))
        return res

    def cal_metric(self, cleaned, golds) -> float:
        """数据集级 Micro-F1（评测指标）。"""
        tp = fp = fn = 0
        for pred_list, g in zip(cleaned, golds):
            pset, gset = set(pred_list), self._gold_set(g)
            tp += len(pset & gset)
            fp += len(pset - gset)
            fn += len(gset - pset)
        return (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0


def load_multibench_data(seed: int = 42):
    """加载三基准统一数据：每任务 200 训练、500 测试（CrossNER 测试为 AI 500 + CoNLL-2003 500）。"""
    ds_dir = REPO / "datasets"

    # 1. CrossNER：复用 base_ipd.load_rows 合并 4 个源域（各 50 条 = 200 条）
    crossner_train_dict = base_ipd.load_rows("crossner", seed, "train")
    ner_impl = next(iter(crossner_train_dict.values()))[0]
    ner_train_rows = [r for _, rows in crossner_train_dict.values() for r in rows]

    # 2. BANKING77：200 训练 / 500 测试
    b77_train_raw = json.loads((ds_dir / "banking77/train_200.json").read_text())
    b77_test_raw = json.loads((ds_dir / "banking77/test_500.json").read_text())
    all_b77_labels = [r["label_text"] for r in b77_train_raw + b77_test_raw]
    b77_impl = Banking77Task(all_b77_labels)
    b77_train_rows = [{"question": r["text"], "answer": r["label_text"]} for r in b77_train_raw]
    b77_test_rows = [{"question": r["text"], "answer": r["label_text"]} for r in b77_test_raw]

    # 3. InstructUIE-RE：200 训练 / 500 测试
    re_impl = InstructUIERETask()
    def _fmt_re(r):
        types_str = ", ".join(r["types"])
        q = f"Allowed relation types: {types_str}\nText: {r['sentence']}"
        triples = [[rel["head"]["name"], rel["type"], rel["tail"]["name"]] for rel in r["relations"]]
        return {"question": q, "answer": json.dumps({"triples": triples}, ensure_ascii=False), "raw_relations": r["relations"]}

    re_train_rows = [_fmt_re(r) for r in json.loads((ds_dir / "instructuie_re/train_200.json").read_text())]
    re_test_rows = [_fmt_re(r) for r in json.loads((ds_dir / "instructuie_re/test_500.json").read_text())]

    train_tasks = {
        "crossner": (ner_impl, ner_train_rows),
        "banking77": (b77_impl, b77_train_rows),
        "instructuie_re": (re_impl, re_train_rows),
    }

    crossner_test_dict = base_ipd.load_rows("crossner", seed, "test")
    ai_impl, ai_rows = crossner_test_dict["ai"]
    conll_impl, conll_rows = crossner_test_dict["conll2003"]
    test_tasks = {
        "crossner_ai": (ai_impl, ai_rows, "crossner"),
        "crossner_conll2003": (conll_impl, conll_rows, "crossner"),
        "banking77": (b77_impl, b77_test_rows, "banking77"),
        "instructuie_re": (re_impl, re_test_rows, "instructuie_re"),
    }
    return train_tasks, test_tasks


def evaluate_all(model, tok, test_tasks, cap=128):
    """在三个基准测试集上统一评测当前学生模型（默认 prompt，贪心解码）。"""
    t0 = time.monotonic()
    pad_id, eos_id = tok.pad_token_id, tok.eos_token_id
    scores = {}
    for tname, (impl, rows, _) in test_tasks.items():
        prefixes = [base_ipd.encode_chat(tok, base_ipd.S0, impl.initial_prompt.replace("{question}", r["question"])) for r in rows]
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
            with torch.inference_mode():
                gen = model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=cap, pad_token_id=pad_id, eos_token_id=eos_id, use_cache=True, do_sample=False)
            for r, orig_i in enumerate(chunk_idx):
                ans = gen[r, max_len:].tolist()
                if eos_id in ans:
                    ans = ans[: ans.index(eos_id) + 1]
                preds[orig_i] = tok.decode(ans, skip_special_tokens=True)
        golds = [r.get("answer", r.get("answers")) for r in rows]
        cleaned = impl.batch_clean_responses(preds)
        if hasattr(impl, "cal_metric"):
            scores[tname] = float(impl.cal_metric(cleaned, golds))
        else:
            correct = list(map(int, impl.cal_correct(cleaned, golds)))
            scores[tname] = sum(correct) / len(correct)

    crossner_avg = (scores["crossner_ai"] + scores["crossner_conll2003"]) / 2.0
    bench_scores = {
        "crossner": crossner_avg,
        "crossner_ai": scores["crossner_ai"],
        "crossner_conll2003": scores["crossner_conll2003"],
        "banking77": scores["banking77"],
        "instructuie_re": scores["instructuie_re"],
    }
    macro_avg = (crossner_avg + scores["banking77"] + scores["instructuie_re"]) / 3.0
    return bench_scores, macro_avg * 100.0, time.monotonic() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--max-shots", type=int, default=2)
    p.add_argument("--student-model", type=str, default=str(base_ipd.BASE_06B))
    p.add_argument("--api-model", type=str, default="codex/deepseek-v4-flash")
    p.add_argument("--api-base", type=str, default="https://newapi.ibot.ai/v1")
    p.add_argument("--api-key", type=str, default="")
    p.add_argument("--out-dir", type=str, default=str(REPO / "runs/ipd-4b-multibench"))
    p.add_argument("--eval-default", action="store_true")
    p.add_argument("--run-sft", action="store_true", help="在 IPD 完成后接续 1-epoch SFT，并与 Direct SFT 对比")
    p.add_argument("--sft-only", action="store_true", help="跳过 IPD（直接加载已有 adapter），仅跑 IPD+SFT vs Direct SFT")
    p.add_argument("--sft-then-ipd", action="store_true", help="先跑 1-epoch Direct SFT，再在其上跑 IPD (SFT+IPD)")
    p.add_argument("--sft-lr", type=float, default=5e-5)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.student_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_tasks, test_tasks = load_multibench_data(args.seed)
    base_model = Qwen3_5ForCausalLM.from_pretrained(args.student_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()

    if args.eval_default:
        base_model.eval()
        scores, macro_pct, eval_sec = evaluate_all(base_model, tok, test_tasks)
        res = {"method": "default", "seed": args.seed, "scores": scores, "macro_avg_percent": macro_pct, "eval_sec": eval_sec}
        base_ipd.save_json(out_dir / "default_result.json", res)
        print(f"[Default 4B Multibench] DONE! macro_avg={macro_pct:.2f}% | eval={eval_sec/60:.2f}m | { {k: round(v*100,2) for k,v in scores.items()} }", flush=True)
        return

    # 统一 IPD 训练：每步 3 个任务各抽 4 题（共 12 题/步）
    api_cfg = {"model": args.api_model, "base": args.api_base, "key": args.api_key}
    if args.sft_then_ipd:
        # 先跑 1-epoch Direct SFT 并 merge 进底座，再在此基础上挂载新 LoRA 跑 IPD (SFT+IPD)
        sft_items = []
        for _, (impl, rows) in train_tasks.items():
            for r in rows:
                pref = base_ipd.encode_chat(tok, base_ipd.S0, impl.initial_prompt.replace("{question}", r["question"]))
                ans_ids = tok.encode(str(r["answer"]), add_special_tokens=False) + [tok.eos_token_id]
                sft_items.append((pref, ans_ids))
        sft_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        )
        sft_model = get_peft_model(base_model, sft_cfg)
        sft_losses, sft_sec = _run_one_sft(sft_model, tok, sft_items, args.sft_lr, args.seed)
        print(f"[SFT+IPD] Stage-1 Direct SFT done in {sft_sec/60:.2f}m (mean_loss={mean(sft_losses):.4f}), merging into base...", flush=True)
        base_model = sft_model.merge_and_unload()
        del sft_model
        torch.cuda.empty_cache()
    task_names = list(train_tasks.keys())
    all_items, lookup = [], {}
    for tname, (impl, rows) in train_tasks.items():
        for idx, r in enumerate(rows):
            h = hashlib.md5(f"{tname}_{idx}_{r['question']}".encode()).hexdigest()[:12]
            item = {
                "task": tname, "hash": h, "impl": impl,
                "user_prompt": impl.initial_prompt,
                "question": r["question"], "label": r["answer"], "gold_str": str(r["answer"]),
                "default_prefix": base_ipd.encode_chat(tok, base_ipd.S0, impl.initial_prompt.replace("{question}", r["question"])),
            }
            all_items.append(item)
            lookup[(tname, h)] = item

    rng_b = random.Random(args.seed)
    task_orders = {}
    for t in task_names:
        hs = [it["hash"] for it in all_items if it["task"] == t]
        order = []
        while len(order) < args.steps * 4:
            chunk = hs[:]
            rng_b.shuffle(chunk)
            order.extend(chunk)
        task_orders[t] = order[: args.steps * 4]
    paired = [[(t, task_orders[t][4 * s + j]) for t in task_names for j in range(4)] for s in range(args.steps)]

    # 监控切片：每任务取 4 条（共 12 条）
    mon_slice = []
    for t in task_names:
        mon_slice.extend([it for it in all_items if it["task"] == t][:4])

    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, cfg, adapter_name="student")
    model.add_adapter("teacher", cfg)
    base_ipd.copy_lora_weights(model)
    model.set_adapter("student")
    model.eval()
    for n, param in model.named_parameters():
        param.requires_grad_(".student." in n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=base_ipd.LR, weight_decay=0.0)
    probe_ex = _probe_build(tok, test_tasks, n_per=int(os.environ.get('T1_PROBE_N','2')))
    probe_T = _probe_tensors(probe_ex, tok.pad_token_id)
    t1_trace = []

    playbook = base_ipd.Playbook("multibench", task_names, max_shots=args.max_shots)
    errors_by_task = collections.defaultdict(list)
    t_start = time.monotonic()

    warm_batch = [lookup[x] for x in paired[0]]
    _, warm_texts = base_ipd.hf_generate(model, tok, [x["default_prefix"] for x in warm_batch], "student", 128, 0.0, args.seed * 100)
    mon_tea_acc = 0.0
    for item, txt in zip(warm_batch, warm_texts):
        ok = int(item["impl"].cal_correct(item["impl"].batch_clean_responses([txt]), [item["label"]])[0])
        if ok:
            playbook.add_solved(item["task"], item["question"], txt)
            mon_tea_acc += 1
        else:
            errors_by_task[item["task"]].append({"task": item["task"], "question": item["question"], "pred": txt, "gold": item["gold_str"]})
    mon_tea_acc /= len(warm_batch)

    low_fix_streak = 0
    last_evolve = -999
    for step in range(args.steps):
        if step == 0 or (step % 10 == 0) or (low_fix_streak >= 2 and (step - last_evolve) >= 5):
            if step > 0:
                _, mon_texts = base_ipd.hf_generate(model, tok, [x["default_prefix"] for x in mon_slice], "student", 128, 0.0, args.seed * 100 + step)
                stu_acc = mean(int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0]) for it, tx in zip(mon_slice, mon_texts))
                if stu_acc >= mon_tea_acc:
                    base_ipd.copy_lora_weights(model)
                    mon_tea_acc = stu_acc
            cand_pb = playbook.clone()
            base_ipd.ace_delta_evolve(None, None, cand_pb, errors_by_task, api_cfg=api_cfg, student_self=model)
            tea_prefixes_old = [base_ipd.encode_chat(tok, playbook.render_system(it["task"]), playbook.render_user(it["task"], it["user_prompt"], it["question"], include_shots=True)) for it in mon_slice]
            tea_prefixes_new = [base_ipd.encode_chat(tok, cand_pb.render_system(it["task"]), cand_pb.render_user(it["task"], it["user_prompt"], it["question"], include_shots=True)) for it in mon_slice]
            _, t_old = base_ipd.hf_generate(model, tok, tea_prefixes_old, "teacher", 128, 0.0, args.seed * 100 + step)
            _, t_new = base_ipd.hf_generate(model, tok, tea_prefixes_new, "teacher", 128, 0.0, args.seed * 100 + step)
            acc_old = mean(int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0]) for it, tx in zip(mon_slice, t_old))
            acc_new = mean(int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0]) for it, tx in zip(mon_slice, t_new))
            if acc_new >= acc_old:
                playbook = cand_pb
            last_evolve = step

        batch = [lookup[x] for x in paired[step]]
        stu_prefixes = [x["default_prefix"] for x in batch]
        stu_ids, stu_texts = base_ipd.hf_generate(model, tok, stu_prefixes, "student", 128, 1.0, args.seed * 1000 + step)
        stu_ok = [int(it["impl"].cal_correct(it["impl"].batch_clean_responses([tx]), [it["label"]])[0]) for it, tx in zip(batch, stu_texts)]
        wrong_idx = [i for i, ok in enumerate(stu_ok) if ok == 0]

        verified = []  # (batch_idx, tea_prefix, tea_ans_ids)
        for i, ok in enumerate(stu_ok):
            if ok == 1:
                playbook.add_solved(batch[i]["task"], batch[i]["question"], stu_texts[i])

        if wrong_idx:
            tea_prefixes = [base_ipd.encode_chat(tok, playbook.render_system(batch[i]["task"]), playbook.render_user(batch[i]["task"], batch[i]["user_prompt"], batch[i]["question"], include_shots=True)) for i in wrong_idx]
            tea_ids, tea_texts = base_ipd.hf_generate(model, tok, tea_prefixes, "teacher", 128, 0.0, args.seed * 1000 + step)
            for j, i in enumerate(wrong_idx):
                ok_t = int(batch[i]["impl"].cal_correct(batch[i]["impl"].batch_clean_responses([tea_texts[j]]), [batch[i]["label"]])[0])
                if ok_t == 1:
                    verified.append((i, tea_prefixes[j], tea_ids[j]))
                    playbook.add_solved(batch[i]["task"], batch[i]["question"], tea_texts[j])
                else:
                    errors_by_task[batch[i]["task"]].append({"task": batch[i]["task"], "question": batch[i]["question"], "pred": stu_texts[i], "gold": batch[i]["gold_str"]})

        n_ver = len(verified)
        playbook.record_outcome(n_ver, len(wrong_idx) - n_ver)
        low_fix_streak = (low_fix_streak + 1) if (len(wrong_idx) > 0 and n_ver == 0) else 0
        if n_ver > 0:
            opt.zero_grad(set_to_none=True)
            pad_id = tok.pad_token_id
            for s_i in range(0, n_ver, base_ipd.MICRO):
                sub = verified[s_i : s_i + 4]
                for ch in ([[x] for x in sub] if max(len(tp) + len(ta) for _, tp, ta in sub) > 1600 else [sub]):
                    base_ipd.batched_kl_chunk(model, pad_id, [stu_prefixes[bi] + ta for bi, _, ta in ch], [tp + ta for _, tp, ta in ch], [len(ta) for _, _, ta in ch], mode="fkl", weight_scale=1.0 / n_ver)
            for s_i in range(0, n_ver, base_ipd.MICRO):
                sub = verified[s_i : s_i + 4]
                for ch in ([[x] for x in sub] if max(len(tp) + len(stu_ids[bi]) for bi, tp, _ in sub) > 1600 else [sub]):
                    base_ipd.batched_kl_chunk(model, pad_id, [stu_prefixes[bi] + stu_ids[bi] for bi, _, _ in ch], [tp + stu_ids[bi] for bi, tp, _ in ch], [len(stu_ids[bi]) for bi, _, _ in ch], mode="rkl", weight_scale=base_ipd.LAMBDA_RKL / n_ver)
            anc_idx = [i for i, ok in enumerate(stu_ok) if ok == 1] or list(range(min(4, len(batch))))
            n_anc = len(anc_idx)
            for s_i in range(0, n_anc, base_ipd.MICRO):
                ch = anc_idx[s_i : s_i + 4]
                for sub_c in ([[x] for x in ch] if max(len(stu_prefixes[bi]) + len(stu_ids[bi]) for bi in ch) > 1600 else [ch]):
                    seqs = [stu_prefixes[bi] + stu_ids[bi] for bi in sub_c]
                    base_ipd.batched_kl_chunk(model, pad_id, seqs, seqs, [len(stu_ids[bi]) for bi in sub_c], mode="rkl", weight_scale=base_ipd.BETA_ANCHOR / n_anc, disable_b_adapter=True)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if torch.isfinite(torch.tensor(grad_norm)):
                model.set_adapter("student")
                p_before, grad_J = _probe_score_grad(model, params, probe_T)
                th_t = _snap(params)
                opt.step()
                th_t1 = _snap(params)
                dth = _delta(th_t, th_t1)
                t1, gn, dn = _dot_norm(grad_J, dth)
                t1_trace.append({"step": step+1, "T1": t1, "J_B_before": p_before,
                                 "grad_J_norm": gn, "delta_norm": dn,
                                 "grad_norm_train": grad_norm, "verified_fixes": n_ver})
        if step % 10 == 0 or step == args.steps - 1:
            print(f"[IPD 4B Multibench] step {step+1}/{args.steps} | stu_acc={mean(stu_ok)*100:.1f}% | verified={n_ver}/{len(wrong_idx)}", flush=True)

    train_sec = time.monotonic() - t_start
    model.set_adapter("student")
    model.eval()
    # 保存 Student LoRA 权重与完整 Playbook 提示词快照
    adapter_dir = out_dir / f"adapters_t{args.steps}_s{args.seed}"
    model.save_pretrained(str(adapter_dir), selected_adapters=["student"])
    base_ipd.save_json(out_dir / f"playbook_t{args.steps}_s{args.seed}.json", playbook.snapshot())
    base_ipd.save_json(out_dir / f"t1_trace_t{args.steps}_s{args.seed}.json", t1_trace)

    scores, macro_pct, eval_sec = evaluate_all(model, tok, test_tasks)
    tag = "sft_then_ipd" if args.sft_then_ipd else "ipd"
    res = {"method": tag, "seed": args.seed, "steps": args.steps, "scores": scores, "macro_avg_percent": macro_pct, "train_sec": train_sec, "eval_sec": eval_sec}
    base_ipd.save_json(out_dir / f"{tag}_t{args.steps}_s{args.seed}_result.json", res)
    print(f"[{tag.upper()} 4B Multibench] DONE! macro_avg={macro_pct:.2f}% | train={train_sec/60:.2f}m | eval={eval_sec/60:.2f}m | { {k: round(v*100,2) for k,v in scores.items()} }", flush=True)

    if args.run_sft:
        del model, base_model, opt
        torch.cuda.empty_cache()
        run_sft_comparison(tok, args, train_tasks, test_tasks, out_dir, adapter_dir)


def _run_one_sft(model, tok, sft_items, lr, seed):
    """在 600 条三基准训练数据上跑 1 个 epoch 的标准监督微调（LoRA r=16, alpha=32），返回每步 CE loss。"""
    rng = random.Random(seed)
    order = sft_items[:]
    rng.shuffle(order)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    pad_id = tok.pad_token_id
    bs = 8
    losses = []
    t0 = time.monotonic()
    for step_idx, pos in enumerate(range(0, len(order), bs)):
        chunk = order[pos : pos + bs]
        full_seqs, prompt_lens = [], []
        for pref, ans_ids in chunk:
            full_seqs.append(pref + ans_ids)
            prompt_lens.append(len(pref))
        max_len = max(len(s) for s in full_seqs)
        inp = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device="cuda")
        labels = torch.full((len(chunk), max_len), -100, dtype=torch.long, device="cuda")
        for r, (seq, plen) in enumerate(zip(full_seqs, prompt_lens)):
            inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long, device="cuda")
            mask[r, : len(seq)] = 1
            labels[r, plen : len(seq)] = torch.tensor(seq[plen:], dtype=torch.long, device="cuda")
        opt.zero_grad(set_to_none=True)
        out = model(input_ids=inp, attention_mask=mask, labels=labels)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
    model.eval()
    return losses, time.monotonic() - t0


def run_sft_comparison(tok, args, train_tasks, test_tasks, out_dir: Path, adapter_dir: Path):
    """对比 IPD+SFT（接续 IPD LoRA）与 Direct SFT（从 Base LoRA 起步）在 1 个 epoch 上的效果与 loss。"""
    from peft import PeftModel
    sft_items = []
    for tname, (impl, rows) in train_tasks.items():
        for r in rows:
            pref = base_ipd.encode_chat(tok, base_ipd.S0, impl.initial_prompt.replace("{question}", r["question"]))
            ans_ids = tok.encode(str(r["answer"]), add_special_tokens=False) + [tok.eos_token_id]
            sft_items.append((pref, ans_ids))

    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )

    # 1. IPD + SFT
    torch.cuda.empty_cache()
    base_1 = Qwen3_5ForCausalLM.from_pretrained(args.student_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
    ipd_sft_model = PeftModel.from_pretrained(base_1, str(adapter_dir / "student"), is_trainable=True)
    ipd_losses, ipd_sft_sec = _run_one_sft(ipd_sft_model, tok, sft_items, args.sft_lr, args.seed)
    ipd_scores, ipd_macro, ipd_eval_sec = evaluate_all(ipd_sft_model, tok, test_tasks)
    del ipd_sft_model, base_1
    torch.cuda.empty_cache()

    # 2. Direct SFT
    base_2 = Qwen3_5ForCausalLM.from_pretrained(args.student_model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda()
    dir_sft_model = get_peft_model(base_2, cfg)
    dir_losses, dir_sft_sec = _run_one_sft(dir_sft_model, tok, sft_items, args.sft_lr, args.seed)
    dir_scores, dir_macro, dir_eval_sec = evaluate_all(dir_sft_model, tok, test_tasks)
    del dir_sft_model, base_2
    torch.cuda.empty_cache()

    sft_res = {
        "seed": args.seed, "sft_lr": args.sft_lr, "num_samples": len(sft_items), "num_steps": len(ipd_losses),
        "ipd_sft": {"scores": ipd_scores, "macro_avg_percent": ipd_macro, "mean_loss": mean(ipd_losses), "losses": ipd_losses, "train_sec": ipd_sft_sec},
        "direct_sft": {"scores": dir_scores, "macro_avg_percent": dir_macro, "mean_loss": mean(dir_losses), "losses": dir_losses, "train_sec": dir_sft_sec},
    }
    base_ipd.save_json(out_dir / f"sft_compare_t{args.steps}_s{args.seed}.json", sft_res)
    print(f"[SFT Compare] IPD+SFT macro={ipd_macro:.2f}% (mean_loss={mean(ipd_losses):.4f}) | Direct SFT macro={dir_macro:.2f}% (mean_loss={mean(dir_losses):.4f})", flush=True)


if __name__ == "__main__":
    main()
