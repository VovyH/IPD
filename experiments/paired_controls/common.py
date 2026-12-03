"""Shared source manifests, task scoring and retained IPD step budgets."""

import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "experiments/vendor/reference")]
DOMAINS = ("amazon", "medmcqa", "bigbench", "grounding")
DOMAIN_DIRECTORIES = dict(
    zip(DOMAINS, ("review_analysis", "medical", "reasoning", "grounding"))
)
REF = Path(os.environ.get("IPD_BATCH_ROOT", "ipd-cluster-batch-20261128")).resolve()
BASE = Path(os.environ.get("QWEN_MODEL_PATH", "models/Qwen3-0.6B")).resolve()
OUTPUT_ROOT = Path(os.environ.get("CONTROL_OUTPUT_DIR", "control-runs")).resolve()
DEFAULT_PROMPTS = json.loads((REPO / "prompts/grpo/default-prompts.json").read_text())


def read(p):
    return json.loads(p.read_bytes())


def save(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x, ensure_ascii=False, indent=2))
    tmp.replace(p)


def digest(q):
    return hashlib.sha256(q.encode()).hexdigest()


def runpath(domain, seed):
    return REF / (
        f"iterative-prompt-distillation/runs/matched_seed{seed}"
        if domain == "amazon"
        else f"benchmark/runs/{domain}/ipd_seed{seed}"
    )


def budget(d, s):
    p = runpath(d, s)
    if d != "amazon":
        b = read(p / "training_budget.json")
        return b["retained_steps"], b["total_steps"]
    history = read(p / "history.json")
    steps = {
        f.stem: len(read(f).get("trace", [])) for f in (p / "trials").glob("*.json")
    }
    selected = []
    for r in history:
        n = r["round"]
        if r["inner_accepted"]:
            selected.append(f"r{n}_inner")
        final = Path(r["selected_adapter"]).name
        if final.startswith(f"r{n}_system"):
            selected.append(final)
    return sum(steps[k] for k in selected), sum(steps.values())


def load_rows(domain, seed, mode):
    from src.tasks import get_task

    source = (
        REF
        / ("iterative-prompt-distillation" if domain == "amazon" else "benchmark")
        / "datasets"
        / domain
    )
    manifest = read(runpath(domain, seed) / "data_manifest.json")
    key, split = (
        ("train_and_selection", "train") if mode == "train" else ("test", "test")
    )
    result = {}
    for task, fields in manifest.items():
        if key not in fields:
            continue
        hashes = fields[key]
        wanted = set(hashes)
        rows = read(source / f"{task}.json")[split]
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


def encode(tok, prompt, q):
    return tok.apply_chat_template(
        [
            {"role": "system", "content": DEFAULT_PROMPTS["system"]},
            {"role": "user", "content": prompt.replace("{question}", q)},
        ],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
