"""Evaluate archived Global system prompts on the original Qwen3-0.6B with U0."""
import hashlib
import json
from pathlib import Path
import sys
import time
from statistics import mean

from paths import RESULTS_DIR

OUT = RESULTS_DIR
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from run_transfer import TransferData, prompt_identity
from common import MODELS, S0, Runtime
SEEDS = (42, 43, 44)
QUOTA = 20


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def store(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def load_data(seed):
    data = TransferData('global', seed)
    assert data.manifest == read(ROOT / 'manifests/global' / f'seed{seed}.json')
    return data


def prepare():
    excluded = set()
    target_hashes = None
    for seed in SEEDS:
        data = load_data(seed)
        hashes = {n: data.manifest[n] for n in data.targets}
        if target_hashes is not None:
            assert hashes == target_hashes
        target_hashes = hashes
        for n, rows in (data.train | data.test).items():
            excluded.update(prompt_identity(r['question'], data.task_domains[n]) for r in rows)
    validation = {}
    assigned = set()
    for n in data.sources:
        group = data.task_domains[n]
        rows = data.rows(data.tasks[n].test_dataset, n)
        eligible = {}
        for row in rows:
            key = prompt_identity(row['question'], group)
            if key not in excluded and key not in assigned:
                eligible.setdefault(key, row)
        chosen = sorted(eligible, key=lambda key: digest('20261130|' + n + '|' + key))[:QUOTA]
        assert len(chosen) == QUOTA, (n, len(eligible))
        assigned.update(chosen)
        validation[n] = [eligible[k] for k in chosen]
    assert len(assigned) == len(data.sources) * QUOTA and not excluded.intersection(assigned)
    pools = {}
    for seed in SEEDS:
        prompts = {S0: ['S0']}
        paths = sorted((ROOT / 'runs/global' / f'cluster_seed{seed}').glob('round_*_systems.json'))
        assert paths
        for path in paths:
            round_id = path.stem.split('_')[1]
            for i, prompt in enumerate(read(path)):
                assert isinstance(prompt, str) and prompt.strip()
                prompts.setdefault(prompt, []).append(f'r{round_id}_system{i}')
        pools[str(seed)] = [{'text': p, 'id': digest(p), 'origin': ids} for p,ids in prompts.items()]
    store(OUT/'validation.json', validation)
    store(OUT/'protocol.json', dict(pools=pools, selection='Mean of five domain macro scores; tie favors original, then earliest pool entry. Also lock best nondefault.', validation_per_task=QUOTA, target_hashes=target_hashes, validation_split='source task test split; normalized questions disjoint from all three seeds and all targets'))
    print('READY', {s:len(p) for s,p in pools.items()}, flush=True)


def scoring(data, rows, outputs):
    result = data.score(rows[0]['task'], rows, outputs)
    return {k:result[k] for k in ('metric','accuracy','invalid','entity_counts') if k in result}


def domain_means(data, tasks):
    return {g:mean(v['accuracy'] for n,v in tasks.items() if data.task_domains[n] == g) for g in data.domains}


def run(seed):
    protocol = read(OUT/'protocol.json')
    validation = read(OUT/'validation.json')
    pool = protocol['pools'][str(seed)]
    dest = OUT / f'seed{seed}'
    dest.mkdir(exist_ok=True)
    data = load_data(seed)
    assert protocol['target_hashes'] == {n:data.manifest[n] for n in data.targets}
    runtime = Runtime(MODELS/'Qwen3-0.6B', .20, seed, lora=False)
    for idx, candidate in enumerate(pool):
        path = dest / f"val_{candidate['id']}.json"
        if path.exists():
            continue
        ids = [runtime.encode(candidate['text'], data.prompts[n].replace('{question}', row['question'])) for n,rows in validation.items() for row in rows]
        outputs = [o.outputs[0].text for o in runtime.complete(ids)]
        assert len(outputs) == len(ids)
        offset = 0
        tasks = {}
        for n,rows in validation.items():
            tasks[n] = scoring(data, rows, outputs[offset:offset+len(rows)])
            offset += len(rows)
        domains = domain_means(data,tasks)
        store(path, dict(id=candidate['id'], tasks=tasks, domains=domains, overall=mean(domains.values())))
        print('VAL', seed, idx+1, len(pool), time.time(), flush=True)
    def score(c):
        return read(dest / f"val_{c['id']}.json")['overall']
    best = max(pool, key=score)
    challenger = max((c for c in pool if c['text'] != S0), key=score)
    arms = {'baseline':pool[0], 'selected':best, 'best_nondefault':challenger}
    store(dest/'locked.json', arms)
    print('LOCKED', {k:v['origin'][0] for k,v in arms.items()}, flush=True)
    scores = {}
    for arm, candidate in arms.items():
        tasks = {}
        for n in data.targets:
            path = dest / f"test_{candidate['id']}_{n}.json"
            if not path.exists():
                result = data.predict(runtime, data.test[n], system=candidate['text'])
                store(path, {k:result[k] for k in ('accuracy','metric','predictions','correct','invalid','entity_counts') if k in result})
                print('TEST', seed, arm, n, result['accuracy'], time.time(), flush=True)
            task = read(path)
            tasks[n] = {k:task[k] for k in ('accuracy','metric','invalid','entity_counts') if k in task}
        scores[arm] = dict(origin=candidate['origin'], id=candidate['id'], text=candidate['text'], validation=score(candidate), domains=domain_means(data,tasks), tasks=tasks)
    store(dest/'finished.json', scores)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        run(int(sys.argv[1]))
