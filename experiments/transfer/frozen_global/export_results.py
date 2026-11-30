"""Collect all three paired evaluations once all held-out tasks have scored."""
import json
from statistics import mean

from paths import RESULTS_DIR as root
load = lambda path: json.loads(path.read_text())
protocol = load(root/'protocol.json')
expected_tasks = set(protocol['target_hashes'])
seeds = {}
for seed in (42,43,44):
    dest = root/f'seed{seed}'
    scores = load(dest/'finished.json')
    pool = protocol['pools'][str(seed)]
    ranked = sorted(((load(dest/f"val_{c['id']}.json")['overall'], c) for c in pool),
                    key=lambda pair:-pair[0])
    assert ranked[0][1]['id'] == scores['selected']['id']
    for arm in scores.values():
        assert set(arm['tasks']) == expected_tasks
        dom = arm['domains']
        arm['mean_four_without_ner'] = mean(v for k,v in dom.items() if k != 'ner')
        arm['mean_five'] = mean(dom.values())
        for n in expected_tasks:
            details = load(dest/f"test_{arm['id']}_{n}.json")
            assert len(details['predictions']) == len(protocol['target_hashes'][n]['test'])
    seeds[seed] = dict(arms=scores, validation_ranking=[
        dict(origin=c['origin'],id=c['id'],score=score) for score,c in ranked])
out=dict(model='Qwen3-0.6B (original, no adapter)',bench='Global four-cluster IPD, archived prompts, post hoc source reranking',user='U0',temperature=0,thinking=False,max_new_tokens=512,validation_questions=400,selection=protocol['selection'],target_count=len(expected_tasks),target_questions=sum(len(r['test']) for r in protocol['target_hashes'].values()),units='0–1 scores',seeds=seeds)
print(json.dumps(out,ensure_ascii=False,indent=2))
