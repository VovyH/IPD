"""Build the IPD benchmark scorecards from runs/<benchmark>/seed*/result.json."""
import json
from pathlib import Path
from statistics import mean

TASKS = {
    "review_analysis": ("electronics", "pet", "sports"),
    "medical": ("dental", "anatomy", "surgery", "pediatrics"),
    "reasoning": ("object_counting", "reasoning_colored_objects", "epistemic"),
    "grounding": ("natural_questions", "web_qa"),
    "crossner_ai": ("ner_ai",),
}
NAMES = dict(review_analysis="Review Analysis", medical="Medical", reasoning="Reasoning",
             grounding="Grounding", crossner_ai="CrossNER-AI", global_="Global",
             ifbench="IFBench", livebench_math="LiveBench-Math", hotpotqa="HotpotQA")
NAMES["global"] = NAMES.pop("global_")
UNITS = dict.fromkeys(TASKS, "accuracy")
UNITS.update(grounding="normalized EM", crossner_ai="entity micro-F1")


def read(path):
    return json.loads(path.read_bytes())


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def scorecard(bench, variant, seed, targets, source=None):
    if "original_U0" in targets:
        u0, fixed, metric = targets["original_U0"], targets["fixed_10UP"], "accuracy"
    elif "final_original_user" in targets:
        u0, fixed, metric = targets["final_original_user"], targets["final_fixed_qwen_users"], "mean"
    else:
        u0, fixed, metric = targets["original_user"], targets["fixed_users"], "mean"
    domains = TASKS if bench == "global" else {bench: TASKS[bench]}
    expected = {t for tasks in domains.values() for t in tasks}
    if set(u0) != expected or set(fixed) != expected:
        raise ValueError(f"Unexpected targets in {bench}/{seed}/{variant}")
    tasks = {t: {"metric": UNITS[d], "U0": 100*u0[t]["accuracy"], "fixed_10UP": 100*fixed[t][metric]}
             for d,names in domains.items() for t in names}
    domain_scores = {d: {k: mean(tasks[t][k] for t in names) for k in ("U0","fixed_10UP")}
                     for d,names in domains.items()}
    overall = {k: mean(d[k] for d in domain_scores.values()) for k in ("U0","fixed_10UP")}
    row = dict(seed=seed, variant=variant, target=overall, domains=domain_scores, tasks=tasks)
    if source is not None:
        row["source_selection"] = 100*source["mean"]
    return row


def as_table(header, rows):
    return ["| "+" | ".join(header)+" |", "| "+" | ".join(["---"]*len(header))+" |",
            *["| "+" | ".join(map(str,r))+" |" for r in rows]]
