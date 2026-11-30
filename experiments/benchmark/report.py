"""Read-only progress, source-data audit and completed-result aggregation."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import re
import statistics
import time
from pathlib import Path
from common import DOMAINS, ROOT, DomainData, dump


def validate():
    records = {}
    for domain in DOMAINS:

        def key(row):
            q = row["question"]
            if domain == "grounding" and "\n\nQuestion:" in q:
                q = q.rsplit("\n\nQuestion:", 1)[1]
            return " ".join(q.split()).casefold()

        for seed in (42, 43, 44):
            data = DomainData(domain, seed)
            data.save_manifest(ROOT / "manifests/audit" / domain / f"seed{seed}")
            heldout = {key(r) for rows in data.test.values() for r in rows}
            assert all(key(row) not in heldout for row in data.flat)
            for name in data.sources + data.targets:
                rows = data.train[name] if name in data.sources else data.test[name]
                gold = [
                    r["answer"][0] if isinstance(r["answer"], list) else r["answer"]
                    for r in rows
                ]
                texts = [
                    str(x) if domain == "grounding" else f"<answer>{x}</answer>"
                    for x in gold
                ]
                assert data.score(name, rows, texts)["accuracy"] == 1.0, (
                    domain,
                    seed,
                    name,
                )
            records[f"{domain}/{seed}"] = {
                "sources": {t: len(x) for t, x in data.train.items()},
                "targets": {t: len(x) for t, x in data.test.items()},
                "no_source_target_overlap": True,
                "gold_roundtrip": True,
            }
    dump(ROOT / "provenance/paired_data_audit.json", records)
    versions = {
        p: importlib.metadata.version(p)
        for p in ["torch", "transformers", "peft", "vllm", "numpy"]
    }
    dump(ROOT / "provenance/environment.json", versions)
    files = (
        list(ROOT.glob("*.py"))
        + list((ROOT / "reference").rglob("*.py"))
        + list(
            (ROOT.parent / "iterative-prompt-distillation/prompt_distill").glob("*.py")
        )
    )
    dump(
        ROOT / "provenance/code_at_launch.json",
        {
            str(p.relative_to(ROOT))
            if p.is_relative_to(ROOT)
            else str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
    )
    print(json.dumps({"validated_pairs": len(records), "versions": versions}))


def status():
    result = {}
    for domain in DOMAINS:
        p = ROOT / "queue" / f"{domain}.json"
        if not p.exists():
            result[domain] = {"status": "not_started"}
            continue
        j = json.loads(p.read_text())
        current = j.get("current")
        job = j["jobs"].get(current, {})
        result[domain] = {
            "status": j["status"],
            "current": current,
            "completed": sum(v["status"] == "complete" for v in j["jobs"].values()),
            "total_stages": len(
                json.loads((ROOT / "queue/plan.json").read_text())[domain]
            ),
            "stage_elapsed_minutes": round(
                (time.time() - job.get("started", time.time())) / 60, 1
            ),
            "gpu_uuid": j["gpu_uuid"],
        }
        if "metaspo_train" in (current or ""):
            log = Path(job["log"])
            text = log.read_text(errors="replace") if log.exists() else ""
            result[domain]["optimizer_pairs"] = len(
                re.findall(r"Optimize (?:Instruction|System) Prompt", text)
            )
            result[domain]["source_eval_calls"] = text.count("Model Output")
    print(json.dumps(result, indent=2))
    return result


def summarize():
    rows = []
    for p in (ROOT / "runs").glob("*/*/result.json"):
        j = json.loads(p.read_text())
        if "targets" not in j:
            continue
        for setting, tasks in j["targets"].items():
            for task, m in tasks.items():
                rows.append(
                    {
                        "domain": j["domain"],
                        "method": j["method"].replace("metaspo_eval", "metaspo"),
                        "seed": j["seed"],
                        "input": setting,
                        "task": task,
                        "score": m["accuracy"],
                    }
                )
    out = ROOT / "comparison"
    out.mkdir(exist_ok=True)
    if rows:
        with (out / "metrics.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    lines = [
        "# In-domain 结果",
        "",
        "仅汇总已完成文件；缺失项不填估计值。Medical/Reasoning 为 accuracy，Grounding 为规范化 EM。",
        "",
        "|Domain|Method|Input|Completed seeds|Task-macro mean|Seed SD|",
        "|---|---|---|---|---:|---:|",
    ]
    for domain in DOMAINS:
        for method in ["baseline", "metaspo", "ipd", "sft", "gepa"]:
            for setting in ["original_U0", "fixed_10UP"]:
                r = [
                    x
                    for x in rows
                    if x["domain"] == domain
                    and x["method"] == method
                    and x["input"] == setting
                ]
                seeds = sorted({x["seed"] for x in r})
                scores = [
                    statistics.mean(x["score"] for x in r if x["seed"] == s)
                    for s in seeds
                ]
                mean = f"{100 * statistics.mean(scores):.2f}%" if scores else "pending"
                sd = f"{100 * statistics.stdev(scores):.2f}" if len(scores) > 1 else "—"
                lines.append(
                    f"|{DOMAINS[domain]['name']}|{method}|{setting}|{seeds}|{mean}|{sd}|"
                )
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    dump(out / "status.json", status())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--validate-data", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    if a.watch:
        import fcntl

        (ROOT / "comparison").mkdir(exist_ok=True)
        lock = (ROOT / "comparison/report.lock").open("w")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            summarize()
            states = [
                json.loads((ROOT / "queue" / f"{d}.json").read_text())["status"]
                for d in DOMAINS
            ]
            if all(x in ("complete", "failed") for x in states):
                break
            time.sleep(60)
    elif a.validate_data:
        validate()
    elif a.summarize:
        summarize()
    else:
        status()
