"""Instrumentation for measuring the first-order term T1 = <grad J_B(theta_t), delta theta_t>.

The probe objective J_B is the mean log-likelihood of fixed gold answers under the
default prompt, i.e. J_B = -CE_B. It is differentiable on the answer tokens.
"""
from pathlib import Path
from statistics import mean
import json
import torch

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PROMPTS = json.loads((REPO / "prompts/grpo/default-prompts.json").read_text())
S0 = DEFAULT_PROMPTS["system"]

# Shared root so IPD and GRPO read the exact same fixed probe batch.
PROBE_ROOT = REPO / "runs" / "t1_probe_shared"


def gold_text(label) -> str:
    """Identical to the helper in train_fast_ipd.py so both methods probe the same gold answers."""
    if isinstance(label, list):
        for x in label:
            if str(x).strip():
                return str(x).strip()
        return str(label[0]) if label else ""
    return str(label).strip()


def read_json(p):
    return json.loads(Path(p).read_bytes())


def save_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(p)


def encode_chat(tok, system_prompt, user_content):
    return tok.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def probe_path(out_root, domain, seed):
    return Path(out_root) / "t1_probe" / f"{domain}_seed{seed}_gold_probe.json"


def ensure_probe(out_root, domain, seed, tok, load_rows, gold_text, n_per_task=4):
    """Create or load one fixed probe batch shared by IPD and GRPO."""
    path = probe_path(out_root, domain, seed)
    if path.is_file():
        return read_json(path)
    tasks = load_rows(domain, seed, "test")
    examples = []
    for task, (impl, rows) in tasks.items():
        for r in rows[:n_per_task]:
            question = r["question"]
            label = r.get("answer", r.get("answers"))
            answer = gold_text(label)
            prefix = encode_chat(tok, S0, impl.initial_prompt.replace("{question}", question))
            answer_ids = tok.encode(answer, add_special_tokens=False)
            if not answer_ids:
                continue
            examples.append(
                {
                    "task": task,
                    "question": question,
                    "answer": answer,
                    "prefix_ids": [int(x) for x in prefix],
                    "answer_ids": [int(x) for x in answer_ids],
                }
            )
    assert examples, "empty probe batch"
    save_json(path, examples)
    return examples


def probe_tensors(examples, pad_id, device="cuda"):
    width = max(len(e["prefix_ids"]) + len(e["answer_ids"]) for e in examples)
    ids, attn, target_mask = [], [], []
    for e in examples:
        seq = e["prefix_ids"] + e["answer_ids"]
        answer_mask = [0] * len(e["prefix_ids"]) + [1] * len(e["answer_ids"])
        pad = width - len(seq)
        ids.append(seq + [pad_id] * pad)
        attn.append([1] * len(seq) + [0] * pad)
        answer_mask = answer_mask + [0] * pad
        # ids[:, 1:] has length width-1; answer_mask[1:] aligns answer tokens
        # with their predicted positions. No extra pad element here.
        target_mask.append(answer_mask[1:])
    return {
        "ids": torch.tensor(ids, dtype=torch.long, device=device),
        "attn": torch.tensor(attn, dtype=torch.long, device=device),
        "target": torch.tensor(target_mask, dtype=torch.bool, device=device),
    }


def _probe_logps(model, tensors):
    ids = tensors["ids"]
    attn = tensors["attn"]
    mask = tensors["target"]
    positions = attn.long().cumsum(1).sub(1).clamp_min(0)
    logits = model(
        input_ids=ids,
        attention_mask=attn,
        position_ids=positions,
        use_cache=False,
        logits_to_keep=ids.size(1),
    ).logits[:, :-1].float()
    targets = ids[:, 1:].masked_fill(~mask, 0)
    chosen = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    chosen = chosen - torch.logsumexp(logits, dim=-1)
    return chosen, mask


def probe_score(model, tensors):
    """J_B(theta) = mean log p(gold answer tokens | default prompt)."""
    with torch.no_grad():
        chosen, mask = _probe_logps(model, tensors)
        return float(((chosen * mask).sum() / mask.sum()).item())


def probe_score_and_grad(model, params, tensors):
    """Return J_B(theta_t) and grad_theta J_B(theta_t), without touching param.grad."""
    chosen, mask = _probe_logps(model, tensors)
    score = (chosen * mask).sum() / mask.sum()
    grads = torch.autograd.grad(score, tuple(params), allow_unused=True, retain_graph=False)
    clean = []
    for g, p in zip(grads, params):
        clean.append(torch.zeros_like(p) if g is None else g.detach().clone())
    return float(score.item()), clean


def snapshot(params):
    return [p.detach().to(device="cpu", dtype=torch.float32, copy=True) for p in params]


def delta_from(before, after):
    return [b.new_tensor(a) - b for a, b in zip(after, before)]


def dot_and_norm(grads, delta):
    dot = 0.0
    gnorm = 0.0
    dnorm = 0.0
    for g, d in zip(grads, delta):
        gd = d.to(device=g.device, dtype=g.dtype)
        dot += float(torch.sum(g * gd).item())
        gnorm += float(torch.sum(g * g).item())
        dnorm += float(torch.sum(gd * gd).item())
    return dot, gnorm ** 0.5, dnorm ** 0.5


def save_step_state(out_root, step, before, after, delta):
    out_root = Path(out_root)
    state_dir = out_root / "t1_states"
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / f"step-{step:03d}.pt"
    torch.save(
        {
            "theta_t": before,
            "theta_t1": after,
            "delta_theta_t": delta,
        },
        path,
    )
    return str(path)
