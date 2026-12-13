#!/usr/bin/env python3
"""4B three-benchmark GRPO with T1 probe (paired with train_fast_ipd_4b_multibench_t1).

CrossNER + BANKING77 + InstructUIE-RE, Qwen3.5-4B, HF-generation GRPO (no vLLM),
same probe objective as the IPD T1 script so T1 is comparable.
"""
import argparse, hashlib, json, os, random, time
from pathlib import Path
from statistics import mean

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

import train_fast_ipd_4b_multibench as mb
import train_fast_ipd_4b as base_ipd
from train_fast_ipd_4b_multibench_t1 import (
    _probe_build, _probe_tensors, _probe_score_grad, _snap, _delta, _dot_norm,
)

PROJECT2 = Path("/data/wuyuhang/projects/project-2")
REPO = PROJECT2 / "IPD"
BASE = Path("/data/wuyuhang/projects/models/backbone/Qwen3.5-4B")
GROUP = int(os.environ.get("GRPO_GROUP", "8"))
BETA = 0.04
LR = 5e-6

def token_logps(model, ids, attn, labels):
    length = labels.size(1)
    pos = attn.long().cumsum(1).sub(1).clamp_min(0)
    logits = model(input_ids=ids, attention_mask=attn, position_ids=pos,
                   use_cache=False, logits_to_keep=length + 1).logits[:, :-1].float()
    chosen = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return chosen - torch.logsumexp(logits, dim=-1)

def pack(rows, pad):
    """rows: (prefix_ids, answer_ids, old_logps(list), advantage(float))"""
    W = max(len(p) + len(a) for p, a, _, _ in rows)
    N = max(len(a) for _, a, _, _ in rows)
    ids, attn, labels, old, live, adv = [], [], [], [], [], []
    for p, a, ol, av in rows:
        left = W - len(p) - len(a)
        ids.append([pad]*left + p + a)
        attn.append([0]*left + [1]*(W-left))
        labels.append([pad]*(N-len(a)) + a)
        old.append([0.0]*(N-len(a)) + ol)
        live.append([False]*(N-len(a)) + [True]*len(a))
        adv.append(av)
    return [torch.tensor(x, device="cuda") for x in (ids, attn, labels, old, live, adv)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", nargs="?", default="multibench", help="ignored; always three tasks")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out-dir", type=str, default=str(REPO / "runs/grpo-4b-multibench-t1"))
    args = ap.parse_args()
    out = Path(args.out_dir) / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed)

    train_tasks, test_tasks = mb.load_multibench_data(args.seed)
    tok = AutoTokenizer.from_pretrained(str(BASE))
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token

    base_model = Qwen3_5ForCausalLM.from_pretrained(str(BASE), dtype=torch.bfloat16,
                    attn_implementation="sdpa", local_files_only=True).cuda()
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(base_model, cfg, adapter_name="student")
    model.eval()
    for n, p in model.named_parameters(): p.requires_grad_(".student." in n)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    ref_model = base_model  # base weights, no adapter via disable_adapter

    probe_ex = _probe_build(tok, test_tasks, n_per=int(os.environ.get("T1_PROBE_N", "2")))
    probe_T = _probe_tensors(probe_ex, tok.pad_token_id)
    t1_trace = []

    # 训练题目: 每步从三任务各取 QUESTIONS//3 条
    rng = random.Random(args.seed)
    pools = {}
    for tname, (impl, rows) in train_tasks.items():
        pref = [base_ipd.encode_chat(tok, base_ipd.S0, impl.initial_prompt.replace("{question}", r["question"])) for r in rows]
        pools[tname] = [(pref[i], str(rows[i]["answer"]), impl) for i in range(len(rows))]
    task_names = list(pools.keys())

    t0 = time.monotonic()
    for step in range(args.steps):
        # 采样: 每个任务抽 2 题, 每题 G 条回答
        groups = []
        for t in task_names:
            for _ in range(2):
                prefix, gold, impl = rng.choice(pools[t])
                _, texts = base_ipd.hf_generate(model, tok, [prefix]*GROUP, "student", 128, 1.0,
                                                args.seed*10000 + step*100 + len(groups))
                rewards = [float(impl.cal_correct(impl.batch_clean_responses([tx]), [gold])[0]) for tx in texts]
                rs = [float(x) for x in rewards]
                m = mean(rs)
                sd = max(1e-6, (sum((x-m)**2 for x in rs)/len(rs))**0.5)
                adv = [(x-m)/sd for x in rs]
                groups.append((prefix, texts, impl, gold, adv))
        # 计算 old logps (当前 policy, 作为 ratio 分母, 本轮单次更新 => old=policy 初始)
        samples = []
        for prefix, texts, impl, gold, adv in groups:
            ans_ids = [tok.encode(tx.strip(), add_special_tokens=False) or [tok.eos_token_id] for tx in texts]
            # old logps on its own answer
            for j, a in enumerate(ans_ids):
                ids = prefix + a
                attn = [1]*len(ids)
                labels = a
                with torch.no_grad():
                    olp = token_logps(model, torch.tensor([ids], device="cuda"),
                                      torch.tensor([attn], device="cuda"),
                                      torch.tensor([labels], device="cuda"))[0].tolist()
                samples.append((prefix, a, olp, adv[j]))
        # policy gradient
        stats = []
        opt.zero_grad(set_to_none=True)
        off = 0
        while off < len(samples):
            grp = samples[off:off+2]
            if max(len(p)+len(a) for p,a,_,_ in grp) > 1500: grp = grp[:1]
            off += len(grp)
            ids, attn, labels, old, live, av = pack(grp, tok.pad_token_id)
            with torch.no_grad(), model.disable_adapter():
                ref = token_logps(model, ids, attn, labels)
            policy = token_logps(model, ids, attn, labels)
            logratio = (policy - old).masked_fill(~live, 0.0); ratio = logratio.exp()
            gain = torch.minimum(ratio*av[:,None], ratio.clamp(0.8,1.2)*av[:,None])
            gap = (ref - policy).masked_fill(~live, 0.0); kl = torch.expm1(gap) - gap
            loss = (((-gain + BETA*kl)*live).sum(1)/live.sum(1)).sum()/len(samples)
            assert torch.isfinite(loss), f"non-finite loss at step {step}"
            loss.backward(); stats.append(loss.item())
            del ref, policy, loss, kl, ratio, gain, gap, logratio
        # probe + step (同 IPD)
        p_before, grad_J = _probe_score_grad(model, params, probe_T)
        th_t = _snap(params)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        assert torch.isfinite(torch.tensor(norm))
        opt.step()
        th_t1 = _snap(params); dth = _delta(th_t, th_t1)
        t1, gn, dn = _dot_norm(grad_J, dth)
        t1_trace.append({"step": step+1, "T1": t1, "J_B_before": p_before,
                         "grad_J_norm": gn, "delta_norm": dn, "grad_norm_train": norm,
                         "loss": mean(stats), "seconds": 0.0})
        print(f"[GRPO-4B multibench] seed{args.seed} step {step+1}/{args.steps} T1={t1:+.5f} loss={mean(stats):.5f} gn={norm:.3f}", flush=True)

    base_ipd.save_json(out / f"t1_trace_s{args.seed}.json", t1_trace)
    res = {"method":"grpo", "seed":args.seed, "steps":args.steps,
           "mean_T1": mean([r["T1"] for r in t1_trace]), "minutes":(time.monotonic()-t0)/60}
    base_ipd.save_json(out / f"result_s{args.seed}.json", res)
    print(f"[GRPO-4B multibench] seed{args.seed} DONE mean_T1={res['mean_T1']:+.5f} {res['minutes']:.2f}m", flush=True)

if __name__ == "__main__":
    main()
