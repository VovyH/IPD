"""Paired single-update GRPO, with eight vLLM samples per source question."""

import argparse
import gzip
import json
import os
import time
from pathlib import Path
from statistics import mean, stdev

from t1_probe import (
    PROBE_ROOT,
    dot_and_norm,
    delta_from,
    ensure_probe,
    gold_text,
    probe_score,
    probe_score_and_grad,
    probe_tensors,
    save_step_state,
    snapshot,
)
from common import (
    BASE,
    DOMAIN_DIRECTORIES,
    DOMAINS,
    OUTPUT_ROOT,
    REPO,
    budget,
    digest,
    encode,
    load_rows,
    read,
    runpath,
    save,
)

GROUP = 8
QUESTIONS = 16
BETA = 0.04
LR = 5e-6


def token_logps(model, prefix_answer_ids, attention, labels):
    import torch

    length = labels.size(1)
    positions = attention.long().cumsum(1).sub(1).clamp_min(0)
    logits = (
        model(
            input_ids=prefix_answer_ids,
            attention_mask=attention,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=length + 1,
        )
        .logits[:, :-1]
        .float()
    )
    chosen = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return chosen - torch.logsumexp(logits, dim=-1)


def tensors(rows, pad):
    import torch

    width = max(len(prefix) + len(answer) for prefix, answer, _, _ in rows)
    n = max(len(answer) for _, answer, _, _ in rows)
    ids = []
    masks = []
    labels = []
    old = []
    live = []
    adv = []
    for prefix, answer, old_logps, advantage in rows:
        left = width - len(prefix) - len(answer)
        ids.append([pad] * left + prefix + answer)
        masks.append([0] * left + [1] * (width - left))
        labels.append([pad] * (n - len(answer)) + answer)
        old.append([0.0] * (n - len(answer)) + old_logps)
        live.append([False] * (n - len(answer)) + [True] * len(answer))
        adv.append(advantage)
    return [
        torch.tensor(x, device="cuda") for x in (ids, masks, labels, old, live, adv)
    ]


def train(domain, seed, out):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    if (out / "locked.json").is_file():
        return
    assert torch.cuda.device_count() == 1
    torch.manual_seed(seed)
    k, _ = budget(domain, seed)
    k = int(os.environ.get("T1_STEPS", str(k)))
    original = runpath(domain, seed)
    cap = 64 if domain == "amazon" else 512
    tok = AutoTokenizer.from_pretrained(BASE)
    tasks = load_rows(domain, seed, "train")
    lookup = {}
    for task, (impl, rows) in tasks.items():
        for r in rows:
            lookup[task, digest(r["question"])] = (
                impl,
                encode(tok, impl.initial_prompt, r["question"]),
                r.get("answer", r.get("answers")),
            )
    batches = read(
        REPO
        / "results/lora/Qwen3-0.6B/domain"
        / DOMAIN_DIRECTORIES[domain]
        / f"seed{seed}"
        / "source_batches.json"
    )[:k]
    assert len(batches) == k and all(len(b) == 16 for b in batches)
    paired = [
        [(t, h) for i, t in enumerate(tasks) for h in b[4 * i : 4 * i + 4]]
        for b in batches
    ]
    assert all(key in lookup for batch in paired for key in batch)
    save(out / "source_batches.json", paired)
    save(
        out / "config.json",
        {
            "domain": domain,
            "seed": seed,
            "steps": k,
            "questions": QUESTIONS,
            "group": GROUP,
            "updates_per_batch": 1,
            "lr": LR,
            "kl_beta": BETA,
            "clip": 0.2,
            "max_new_tokens": cap,
            "temperature": 1,
            "top_p": 1,
            "thinking": False,
            "model": str(BASE),
            "initial": str(original / "adapters/initial"),
            "source_manifest": str(original / "data_manifest.json"),
            "score": "task correctness, normalized EM for grounding",
        },
    )
    current = (
        read(out / "state.json")
        if (out / "state.json").exists()
        else {"step": 0, "adapter": str(original / "adapters/initial")}
    )
    engine = LLM(
        model=str(BASE),
        dtype="bfloat16",
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        max_cpu_loras=2,
        gpu_memory_utilization=0.16,
        max_model_len=16384,
        max_num_seqs=64,
        max_num_batched_tokens=4096,
        enable_prefix_caching=False,
        enforce_eager=True,
        generation_config="vllm",
        seed=seed,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model = PeftModel.from_pretrained(model, current["adapter"], is_trainable=True)
    model.eval()  # Disable dropout for rollout log probabilities and policy updates.
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    t1_trace = []
    probe_examples = ensure_probe(PROBE_ROOT, domain, seed, tok, load_rows, gold_text)
    probe_t = probe_tensors(probe_examples, tok.pad_token_id)
    if current["step"]:
        opt.load_state_dict(
            torch.load(
                Path(current["adapter"]) / "optimizer.pt",
                map_location="cuda",
                weights_only=True,
            )
        )
    for idx in range(current["step"], k):
        start = time.monotonic()
        batch = [lookup[x] for x in paired[idx]]
        req = LoRARequest(f"{domain}-{seed}-{idx}", idx + 1, current["adapter"])
        sampling = [
            SamplingParams(
                n=GROUP,
                temperature=1.0,
                top_p=1.0,
                max_tokens=cap,
                logprobs=0,
                seed=seed * 100000 + idx * QUESTIONS + j,
            )
            for j in range(QUESTIONS)
        ]
        generations = engine.generate(
            [{"prompt_token_ids": prefix} for _, prefix, _ in batch],
            sampling,
            lora_request=req,
            use_tqdm=False,
        )
        samples = []
        rewards = []
        audit = []
        mixed = 0
        for key, (impl, prefix, label), generation in zip(
            paired[idx], batch, generations, strict=True
        ):
            completions = generation.outputs
            assert len(completions) == GROUP
            scores = list(
                map(
                    int,
                    impl.cal_correct(
                        impl.batch_clean_responses([c.text for c in completions]),
                        [label] * GROUP,
                    ),
                )
            )
            sigma = stdev(scores)
            mu = mean(scores)
            mixed += int(sigma > 0)
            for c, r in zip(completions, scores, strict=True):
                ids = list(c.token_ids)
                logps = [m[t].logprob for t, m in zip(ids, c.logprobs, strict=True)]
                assert ids and len(prefix) + len(ids) <= 16384
                samples.append((prefix, ids, logps, (r - mu) / (sigma + 1e-4)))
            rewards += scores
            audit.append(
                {
                    "task": key[0],
                    "hash": key[1],
                    "rewards": scores,
                    "answers": [c.text for c in completions],
                }
            )
        engine.llm_engine.remove_lora(req.lora_int_id)
        assert len(samples) == 128
        samples.sort(key=lambda r: (len(r[1]) // 16, (len(r[0]) + len(r[1])) // 128))
        opt.zero_grad(set_to_none=True)
        stats = []
        offset = 0
        while offset < len(samples):
            group = samples[offset : offset + 2]
            if max(len(prefix) + len(answer) for prefix, answer, _, _ in group) > 1500:
                group = group[:1]
            offset += len(group)
            ids, mask, labels, old, live, adv = tensors(group, tok.pad_token_id)
            with torch.no_grad(), model.disable_adapter():
                ref = token_logps(model, ids, mask, labels)
            policy = token_logps(model, ids, mask, labels)
            logratio = (policy - old).masked_fill(~live, 0.0)
            ratio = logratio.exp()
            gain = torch.minimum(
                ratio * adv[:, None], ratio.clamp(0.8, 1.2) * adv[:, None]
            )
            gap = (ref - policy).masked_fill(~live, 0.0)
            kl = torch.expm1(gap) - gap
            loss = (((-gain + BETA * kl) * live).sum(1) / live.sum(1)).sum() / len(
                samples
            )
            assert torch.isfinite(loss)
            loss.backward()
            stats.append(loss.item())
            del ref, policy, loss, kl, ratio, gain, gap, logratio
        probe_before, grad_J = probe_score_and_grad(model, params, probe_t)
        theta_t = snapshot(params)
        norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        assert torch.isfinite(torch.tensor(norm))
        opt.step()
        theta_t1 = snapshot(params)
        delta = delta_from(theta_t, theta_t1)
        t1, grad_J_norm, delta_norm = dot_and_norm(grad_J, delta)
        probe_after = probe_score(model, probe_t)
        state_file = save_step_state(out, idx + 1, theta_t, theta_t1, delta)
        t1_trace.append({
            "step": idx + 1,
            "updated": True,
            "T1": t1,
            "J_B_before": probe_before,
            "J_B_after": probe_after,
            "delta_J_B": probe_after - probe_before,
            "grad_J_norm": grad_J_norm,
            "delta_norm": delta_norm,
            "grad_norm_train": norm,
            "state_file": state_file,
        })
        path = out / f"checkpoint-{(idx + 1) % 2}"
        model.save_pretrained(path)
        torch.save(opt.state_dict(), path / "optimizer.pt")
        with gzip.open(out / f"rollout-{idx + 1:03}.json.gz", "wt") as f:
            json.dump(audit, f, ensure_ascii=False)
        step = {
            "step": idx + 1,
            "K": k,
            "answers": len(samples),
            "reward": mean(rewards),
            "mixed_groups": mixed,
            "rollout_tokens": sum(len(v[1]) for v in samples),
            "loss": sum(stats),
            "grad_norm": norm,
            "seconds": round(time.monotonic() - start, 2),
        }
        save(out / f"step-{idx + 1:03}.json", step)
        current = {"step": idx + 1, "adapter": str(path)}
        save(out / "state.json", current)
        print(domain, seed, step, flush=True)
    save(out / "locked.json", current)
    save(out / "t1_trace.json", t1_trace)


def evaluate(domain, seed, out):
    from prompt_distill.runtime import Runtime

    if (out / "result.json").is_file():
        return
    state = read(out / "locked.json")
    runtime = Runtime(BASE, 0.15, seed, lora=True)
    runtime.use_adapter(state["adapter"])
    targets = load_rows(domain, seed, "test")
    scores = {}
    for name, (impl, rows) in targets.items():
        prompts = [
            encode(runtime.tokenizer, impl.initial_prompt, r["question"]) for r in rows
        ]
        outputs = runtime.complete(
            prompts, temperature=0, max_tokens=64 if domain == "amazon" else 512
        )
        texts = [g.outputs[0].text for g in outputs]
        preds = impl.batch_clean_responses(texts)
        labels = [r.get("answer", r.get("answers")) for r in rows]
        correct = list(map(int, impl.cal_correct(preds, labels)))
        scores[name] = 100 * mean(correct)
        with gzip.open(out / f"test-{name}.json.gz", "wt") as f:
            json.dump(
                [
                    {"hash": digest(r["question"]), "response": t, "correct": c}
                    for r, t, c in zip(rows, texts, correct, strict=True)
                ],
                f,
            )
    save(
        out / "result.json",
        {
            "domain": domain,
            "seed": seed,
            "steps": state["step"],
            "scores": scores,
            "mean": mean(scores.values()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    parser.add_argument("domain", choices=DOMAINS)
    parser.add_argument("seed", type=int, choices=(42, 43, 44))
    args = parser.parse_args()
    out = OUTPUT_ROOT / "grpo" / args.domain / f"seed{args.seed}"
    out.mkdir(exist_ok=True, parents=True)
    (train if args.mode == "train" else evaluate)(args.domain, args.seed, out)
