"""Paired target scores; check inputs and cluster sampling before reporting them."""
import os
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
old = root.parent
rows = []
for domain in ("medmcqa", "bigbench", "grounding", "review"):
    for seed in (42, 43, 44):
        if domain == "review":
            subdir = Path(f"review_analysis/runs/matched_seed{seed}")
            before, after = old/"iterative-prompt-distillation"/"runs"/f"matched_seed{seed}", root/subdir
            u0, prompts = "final_original_user", "final_fixed_qwen_users"
        else:
            subdir = Path(f"single_domain/runs/{domain}/ipd_seed{seed}")
            before, after = old/"rerun-20261128"/"benchmark"/"runs"/domain/f"ipd_seed{seed}", root/subdir
            u0, prompts = "original_U0", "fixed_10UP"
        if not (after/"result.json").exists():
            continue
        def read(folder, name):
            return json.loads((folder/name).read_text())
        assert read(before, "data_manifest.json") == read(after, "data_manifest.json")
        prior, current = read(before, "config.json"), read(after, "config.json")
        for key in ("rounds", "steps", "batch_size", "lr", "train_size", "seed",
                    "user_candidates", "system_candidates"):
            assert prior[key] == current[key], (domain, seed, key)
        assert prior.get("early_stop", False) == current["early_stop"]
        assert prior.get("user_error_examples", 3) == current["user_error_examples"]
        assert prior.get("system_error_examples", 2) == current["system_error_examples"]
        schedules = list(after.glob("cluster_batches_*.json"))
        assert schedules
        for schedule in schedules:
            tasks = json.loads(schedule.read_text())
            assert len(tasks) == 4
            for task, audit in tasks.items():
                labels = audit["clusters"]
                assert len(labels) == 50 and len(audit["draws"]) == 10
                assert all(len(batch) == 4 and len(set(labels[i] for i in batch)) == 4
                           for batch in audit["draws"])
        prior_targets, new_targets = (read(path, "result.json")["targets"] for path in (before, after))
        for subset, metric in [(u0, "accuracy"), (prompts, "mean" if domain == "review" else "accuracy")]:
            a,b = prior_targets[subset], new_targets[subset]
            assert set(a) == set(b)
            for target in a:
                rows.append(dict(domain=domain, seed=seed, prompt=subset, target=target,
                                 random=a[target][metric], cluster=b[target][metric],
                                 delta_pp=100*(b[target][metric]-a[target][metric])))
out=root/"paired_scores.json"
tmp=out.with_suffix(f".{os.getpid()}.tmp")
tmp.write_text(json.dumps(rows,indent=2))
tmp.replace(out)
for domain in ("medmcqa", "bigbench", "grounding", "review"):
    selected=[r for r in rows if r["domain"]==domain and r["prompt"] in ("final_original_user","original_U0")]
    if selected:
        print(domain, sorted({r["seed"] for r in selected}), round(mean(r["delta_pp"] for r in selected),3))
