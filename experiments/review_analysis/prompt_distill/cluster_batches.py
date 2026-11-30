"""Schedule balanced source-task batches from the block's initial student."""
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.nn.functional import normalize


def question_vectors(exp, rows, system, user):
    # Right padding preserves the original absolute positions. Gather each real
    # final token, including the shared assistant generation prefix.
    backbone = exp.student.get_base_model().model
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(rows), 4):
            texts = [exp.base.encode(system, user.replace("{question}", r["question"]))
                     for r in rows[start:start + 4]]
            lengths = torch.tensor([len(x) for x in texts], device="cuda")
            width = max(map(len, texts))
            ids = torch.tensor([x + [exp.base.tokenizer.eos_token_id] * (width - len(x))
                                for x in texts], device="cuda")
            mask = torch.arange(width, device="cuda")[None, :] < lengths[:, None]
            hidden = backbone(input_ids=ids, attention_mask=mask.long(), use_cache=False,
                              return_dict=True).last_hidden_state
            last = hidden[torch.arange(len(texts), device="cuda"), lengths - 1]
            vectors.append(normalize(last.float(), dim=-1).cpu().numpy())
    return np.concatenate(vectors)


def cluster_order(vectors, k, steps, seed):
    labels = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(vectors)
    groups = [np.flatnonzero(labels == i) for i in range(k)]
    if any(len(g) == 0 for g in groups):
        raise ValueError("Not enough distinct question representations for the batch quota")
    rng = np.random.default_rng(seed)
    columns = []
    for group in groups:
        draws = []
        while len(draws) < steps:
            draws.extend(rng.permutation(group).tolist())
        columns.append(draws[:steps])
    return labels.tolist(), [list(batch) for batch in zip(*columns)]


def batch_schedule(exp, system, prompts, block_seed):
    # Outer candidates use the exact same starting weights and block seed.
    if getattr(exp, "_cluster_block_seed", None) == block_seed:
        return exp._cluster_batches
    steps = exp.args.steps
    k, remainder = divmod(exp.args.batch_size, len(prompts))
    assert not remainder
    batches = [[] for _ in range(steps)]
    audit = {}
    for i, (task, prompt) in enumerate(prompts.items()):
        rows = exp.train[task]
        vectors = question_vectors(exp, rows, system, prompt)
        labels, indices = cluster_order(vectors, k, steps, block_seed + i)
        for batch, positions in zip(batches, indices):
            batch.extend((task, rows[j]) for j in positions)
        audit[task] = dict(clusters=labels, draws=indices, question_sha256=[
            hashlib.sha256(r["question"].encode()).hexdigest() for r in rows])
    path = Path(exp.out) / f"cluster_batches_{block_seed}.json"
    path.write_text(json.dumps(audit))
    exp._cluster_block_seed, exp._cluster_batches = block_seed, batches
    return batches
