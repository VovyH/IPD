"""Train paired supervised LoRA controls and evaluate their fixed endpoints."""

import argparse
import gzip
import json
import math
import random
from statistics import mean

from common import (
    BASE,
    DOMAINS,
    OUTPUT_ROOT,
    budget,
    digest,
    encode,
    load_rows,
    read,
    runpath,
    save,
)

OUT = OUTPUT_ROOT / "lora"


def train(d, s):
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    k, total = budget(d, s)
    dest = OUT / d / f"seed{s}"
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "locked.json").exists():
        return
    tok = AutoTokenizer.from_pretrained(BASE)
    train = load_rows(d, s, "train")
    data = {}
    for task, (impl, rows) in train.items():
        values = []
        for row in rows:
            label = row.get("answer", row.get("answers"))
            if isinstance(label, list):
                label = next(str(x) for x in label if str(x).strip())
            target = str(label) if d == "grounding" else f"<answer>{label}</answer>"
            prefix = encode(tok, impl.initial_prompt, row["question"])
            response = tok.encode(target, add_special_tokens=False) + [tok.eos_token_id]
            assert len(prefix) + len(response) <= 16384
            values.append((prefix, response, digest(row["question"])))
        assert len(values) == 50
        data[task] = values
    assert len(data) == 4
    rng = random.Random(s + 100)
    schedule = [
        [e for task in data for e in rng.sample(data[task], 4)] for _ in range(2 * k)
    ]
    save(dest / "batches.json", [[item[2] for item in batch] for batch in schedule])
    for arm, init, steps in [("ipd_sft", "final", k), ("direct", "initial", 2 * k)]:
        torch.manual_seed(s)
        model = AutoModelForCausalLM.from_pretrained(
            BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).cuda()
        model = PeftModel.from_pretrained(
            model, runpath(d, s) / "adapters" / init, is_trainable=True
        )
        model.train()
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=5e-6, weight_decay=0)
        trace = []
        for step, batch in enumerate(schedule[:steps], 1):
            opt.zero_grad(set_to_none=True)
            losses = []
            for prefix, response, _ in batch:
                ids = torch.tensor([prefix + response], device="cuda")
                positions = torch.arange(
                    len(prefix) - 1, ids.shape[1] - 1, device="cuda"
                )
                logits = (
                    model(input_ids=ids, use_cache=False, logits_to_keep=positions)
                    .logits[0]
                    .float()
                )
                loss = F.cross_entropy(logits, torch.tensor(response, device="cuda"))
                (loss / len(batch)).backward()
                losses.append(loss.item())
                del logits, loss
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            assert math.isfinite(norm) and norm > 0
            opt.step()
            trace.append({"step": step, "loss": mean(losses), "grad_norm": norm})
            if step in (k, 2 * k):
                model.save_pretrained(dest / f"{arm}_{step}")
            if step % 5 == 0:
                print(d, s, arm, step, steps, flush=True)
        save(dest / f"{arm}_trace.json", trace)
        del params, opt, model
        torch.cuda.empty_cache()
    save(
        dest / "locked.json",
        {
            "distill_retained": k,
            "distill_search_total": total,
            "source": str(runpath(d, s)),
            "batch": 16,
            "lr": 5e-6,
            "arms": {
                "ipd_sft": f"ipd_sft_{k}",
                "direct_k": f"direct_{k}",
                "direct_2k": f"direct_{2 * k}",
            },
        },
    )


def evaluate(d):
    from prompt_distill.runtime import Runtime

    runtime = Runtime(BASE, 0.14, 42, lora=True)
    for s in (42, 43, 44):
        dest = OUT / d / f"seed{s}"
        lock = read(dest / "locked.json")
        test = load_rows(d, s, "test")
        results = {}
        for arm, path in {
            "ipd_only": runpath(d, s) / "adapters/final",
            **{n: dest / v for n, v in lock["arms"].items()},
        }.items():
            f = dest / f"test_{arm}.json"
            if f.exists():
                results[arm] = read(f)
                continue
            runtime.use_adapter(path)
            scores = {}
            preds = {}
            for task, (impl, rows) in test.items():
                ids = [
                    encode(runtime.tokenizer, impl.initial_prompt, r["question"])
                    for r in rows
                ]
                out = runtime.complete(
                    ids, temperature=0, max_tokens=64 if d == "amazon" else 512
                )
                texts = [v.outputs[0].text for v in out]
                labels = [r.get("answer", r.get("answers")) for r in rows]
                answers = impl.batch_clean_responses(texts)
                correct = list(map(int, impl.cal_correct(answers, labels)))
                preds[task] = [
                    {
                        "hash": digest(r["question"]),
                        "response": t,
                        "prediction": a,
                        "label": l,
                        "correct": c,
                    }
                    for r, t, a, l, c in zip(
                        rows, texts, answers, labels, correct, strict=True
                    )
                ]
                scores[task] = mean(correct) * 100
            with gzip.open(dest / f"pred_{arm}.json.gz", "wt") as g:
                json.dump(preds, g, ensure_ascii=False)
            results[arm] = {"tasks": scores, "avg": mean(scores.values())}
            save(f, results[arm])
            print(d, s, arm, results[arm]["avg"], flush=True)
        save(dest / "results.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    train_parser = sub.add_parser(
        "train", help="Train both supervised branches for one seed."
    )
    train_parser.add_argument("domain", choices=DOMAINS)
    train_parser.add_argument("seed", type=int, choices=(42, 43, 44))
    eval_parser = sub.add_parser(
        "eval", help="Evaluate all four endpoints for the three trained seeds."
    )
    eval_parser.add_argument("domain", choices=DOMAINS)
    args = parser.parse_args()
    if args.mode == "train":
        train(args.domain, args.seed)
    else:
        evaluate(args.domain)
