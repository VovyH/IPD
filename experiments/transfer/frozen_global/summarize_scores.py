import json
import sys
from pathlib import Path
from statistics import mean
from paths import RESULTS_DIR

root = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR
groups = ['medmcqa','review','bigbench','grounding','ner']
rows = []
for seed in (42,43,44):
    run = json.loads((root/f'seed{seed}'/'finished.json').read_text())
    for name, arm in run.items():
        d = arm['domains']
        row = dict(seed=seed,arm=name,prompt=arm['origin'][0],source=100*arm['validation'])
        row.update({g:100*d[g] for g in groups})
        row['four'] = mean(row[g] for g in groups[:4])
        row['five'] = mean(row[g] for g in groups)
        rows.append(row)
for row in rows:
    print(row['seed'], row['arm'],row['prompt'],*[round(row[k],3) for k in ['source',*groups,'four','five']])
for arm in ['baseline','selected','best_nondefault']:
    subset = [r for r in rows if r['arm']==arm]
    print(arm, *[round(mean(r[k] for r in subset),3) for k in ['source',*groups,'four','five']])
