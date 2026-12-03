import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch


def eval_tokens(domain):
    return 64 if domain == "review" else 512


def paired(items, left, right):
    """Return results in reference order, keeping full tasks/batches on one GPU."""
    if right is None or len(items) < 2:
        return [left(item) for item in items]

    def second():
        with torch.cuda.device(1):
            return [right(item) for item in items[1::2]]

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(second)
        a = [left(item) for item in items[::2]]
        b = pending.result()
    return [b[i // 2] if i % 2 else a[i // 2] for i in range(len(items))]


class DualRuntime:
    def __init__(self, left, right):
        self.left, self.right = left, right

    def __getattr__(self, key):
        return getattr(self.left, key)

    def complete(self, ids, **kw):
        if kw.get("temperature", 0) or len(ids) <= 50:
            return self.left.complete(ids, **kw)
        groups = [ids[i : i + 50] for i in range(0, len(ids), 50)]
        vals = paired(
            groups,
            lambda g: self.left.complete(g, **kw),
            lambda g: self.right.complete(g, **kw),
        )
        return [row for group in vals for row in group]


def metadata(domain):
    return dict(
        eval_batch=50,
        padded_input_token_budget=16384,
        context=16384,
        answer_tokens=eval_tokens(domain),
        greedy_evaluation=True,
        thinking=False,
        writer_tokens=1024,
        seed=42,
        batching="consecutive task rows in blocks of 50; recursively halve oversized padded inputs",
    )
