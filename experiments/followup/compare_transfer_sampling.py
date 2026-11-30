"""Summarize completed matched seeds with one row per task, prompt condition and seed."""
from pathlib import Path
import json
from statistics import mean
from time import sleep
import subprocess
import sys

root=Path(__file__).resolve().parent
first=root.parent
previous=None
while True:
    snapshot=(tuple(sorted(f.name for f in (first/"logs").glob("*.done"))),
              tuple(sorted(f.name for f in (root/"logs").glob("*.done"))))
    if snapshot==previous:
        sleep(60)
        continue
    previous=snapshot
    subprocess.run([sys.executable,str(first/'scripts/compare_domain_sampling.py')],check=True,stdout=subprocess.DEVNULL)
    front=json.loads((first/'paired_scores.json').read_text())
    rows=[]
    for r in front:
        prompt="U0" if r["prompt"] in ("original_U0","final_original_user") else "10UP"
        rows.append(dict(**{k:r[k] for k in ("domain","seed","target","random","cluster","delta_pp")},
                         stage="domain",prompt=prompt))
    for stage in ("ner","global"):
        for seed in (42,43,44):
            files=[root/'runs'/stage/f'{arm}_seed{seed}'/'result.json' for arm in ("random","cluster")]
            if not all((root/'logs'/f'{stage}_{arm}_{seed}.done').exists() for arm in ("random","cluster")):continue
            a,b=[json.loads(f.read_text())["targets"] for f in files]
            for section in ("original_U0","fixed_10UP"):
                for target,r in a[section].items():
                    old=r["accuracy"];new=b[section][target]["accuracy"]
                    if target.startswith("ner_"): group="ner"
                    else:group=next(d["domain"] for d in front if d["target"]==target)
                    rows.append(dict(stage=stage,domain=group,seed=seed,target=target,
                                     prompt="U0" if section=="original_U0" else "10UP",
                                     random=old,cluster=new,delta_pp=100*(new-old)))
    old=first/"sampling-comparison.json";tmp=old.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows,indent=2));tmp.replace(old)
    out=["| Experiment | Domain | Prompts | Paired seeds | Random (%) | Cluster (%) | Difference (pp) |",
         "|---|---|---|---|---:|---:|---:|"]
    for stage,domain,p in sorted({(r['stage'],r['domain'],r['prompt']) for r in rows}):
        subset=[r for r in rows if (r['stage'],r['domain'],r['prompt'])==(stage,domain,p)]
        seeds=sorted({r['seed'] for r in subset})
        out.append(f"| {stage} | {domain} | {p} | {', '.join(map(str,seeds))} | "
                   f"{100*mean(r['random'] for r in subset):.2f} | {100*mean(r['cluster'] for r in subset):.2f} | "
                   f"{mean(r['delta_pp'] for r in subset):+.2f} |")
    old=first/"sampling-comparison.md";tmp=old.with_suffix(".md.tmp")
    tmp.write_text("\n".join(out)+"\n");tmp.replace(old)
    if all((root/'logs'/f'global_cluster_{s}.done').exists() for s in (42,43,44)):break
    sleep(60)
