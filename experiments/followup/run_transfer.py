"""Cross-domain IPD on frozen MetaSPO source and held-out target tasks."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

import common
from common import DOMAINS, ROOT, DomainData, dump, text_hash
from prompt_distill.cluster_batches import cluster_order, question_vectors
from src.tasks import get_task

SPECS = dict(DOMAINS)
SPECS["review"] = dict(sources=["beauty","game","baby","office"],
                       targets=dict(electronics=500,pet=500,sports=500))
SPECS["ner"] = dict(sources=["ner_politics","ner_science","ner_music","ner_literature"],
                    targets={"ner_ai":430})


def prompt_identity(q, domain):
    if domain == "grounding":
        q = q.rsplit("\n\nQuestion:", 1)[-1]
    return " ".join(q.split()).casefold()


class TransferData(DomainData):
    def __init__(self, domain, seed, train_size=50):
        self.domain, self.seed = domain, seed
        self.domains = list(SPECS) if domain == "global" else ["ner"]
        self.sources, self.targets, self.task_domains = [], [], {}
        self.tasks, self.train, self.test, self.prompts, self.manifest = {}, {}, {}, {}, {}
        self.excluded = {}
        for group in self.domains:
            spec = SPECS[group]
            self.sources.extend(spec["sources"])
            self.targets.extend(spec["targets"])
            for name in [*spec["sources"],*spec["targets"]]:
                task = get_task(name)(task_name=name, train_size=train_size,
                                      test_size=spec["targets"].get(name,500),
                                      data_dir=str(ROOT/"datasets"), seed=seed)
                self.tasks[name], self.task_domains[name] = task, group
                self.prompts[name] = task.initial_prompt
                if name in spec["targets"]:
                    self.test[name] = self.rows(task.test_dataset, name)
                    self.manifest[name] = {"test":[text_hash(x["question"]) for x in self.test[name]]}
        # Check the input strings only. Maintain the historical ordering, filling
        # any collisions from later items in the same seeded source permutation.
        heldout = {prompt_identity(r["question"], self.task_domains[n])
                   for n,rows in self.test.items() for r in rows}
        for name in self.sources:
            group = self.task_domains[name]
            source = self.tasks[name]
            candidates = source.train_dataset
            def keep(row):
                return prompt_identity(row["question"], group) not in heldout
            removed = [text_hash(row["question"]) for row in candidates if not keep(row)]
            if removed:
                dataset_name = "amazon" if group=="review" else group
                available = len(json.loads((ROOT/"datasets"/dataset_name/f"{name}.json").read_text())["train"])
                source = get_task(name)(task_name=name,train_size=available,test_size=1,
                                        data_dir=str(ROOT/"datasets"),seed=seed)
                candidates = source.train_dataset
            rows = self.rows([row for row in candidates if keep(row)][:train_size],name)
            assert len(rows)==train_size
            self.train[name]=rows
            self.manifest[name]={"train_and_selection":[text_hash(x["question"]) for x in rows]}
            self.excluded[name]=removed
        assert set(self.sources).isdisjoint(self.targets)
        self.flat=[r for n in self.sources for r in self.train[n]]
        self.by_hash={(r["task"],text_hash(r["question"])):r for r in self.flat}

    @staticmethod
    def rows(records, name):
        return [dict(x,task=name,answer=x.get("answer",x.get("answers"))) for x in records]

    def save_manifest(self,out):
        canonical=ROOT/"manifests"/self.domain/f"seed{self.seed}.json"
        assert self.manifest==json.loads(canonical.read_text())
        dump(Path(out)/"data_manifest.json", self.manifest)
        dump(Path(out)/"excluded_train_overlaps.json",self.excluded)

    def score(self,name,rows,texts):
        result=super().score(name,rows,texts)
        domain=self.task_domains[name]
        if domain=="grounding":
            result["metric"]="normalized_EM"
        if domain=="ner":
            counts=self.tasks[name].entity_counts(result["predictions"],[r["answer"] for r in rows])
            result.update(accuracy=counts["micro_f1"],metric="entity_micro_f1",
                          invalid=counts["invalid_count"],entity_counts=counts)
        return result


def schedules(exp,system,prompts,block_seed):
    if getattr(exp,"_plan_seed",None)==block_seed:
        return exp._plan
    rng=random.Random(block_seed)
    steps=exp.args.steps
    groups=exp.data.domains
    if len(groups)==1:
        per_step=[exp.data.sources[:] for _ in range(steps)]
    else:
        # In each five-step cycle, each domain skips one step. Each of its
        # four tasks appears once, for exactly two visits per task in ten steps.
        per_step=[]
        while len(per_step)<steps:
            omissions=rng.sample(groups,len(groups))
            task_orders={g:iter(rng.sample(SPECS[g]["sources"],4)) for g in groups}
            per_step.extend([[next(task_orders[g]) for g in groups if g!=omitted]
                             for omitted in omissions])
        per_step=per_step[:steps]
    draws={}
    audit={}
    for i,t in enumerate(exp.data.sources):
        n=sum(t in tasks for tasks in per_step)
        labels=None
        rows=exp.train[t]
        if exp.args.sampling=="cluster":
            x=question_vectors(exp,rows,system,prompts[t])
            labels,idx=cluster_order(x,4,n,block_seed+i)
        else:
            sampler=random.Random(block_seed+i)
            idx=[sampler.sample(range(len(rows)),4) for _ in range(n)]
        draws[t]=iter(idx)
        audit[t]=dict(labels=labels,indices=idx)
    plan=[[(t,exp.train[t][i]) for t in tasks for i in next(draws[t])] for tasks in per_step]
    assert all(len(b)==exp.args.batch_size for b in plan)
    dump(exp.out/f"batches_{block_seed}.json",dict(tasks=per_step,draws=audit))
    exp._plan_seed,exp._plan=block_seed,plan
    return plan


def main():
    import trainers
    p=argparse.ArgumentParser()
    p.add_argument("domain",choices=["ner","global"])
    p.add_argument("sampling",choices=["random","cluster"])
    p.add_argument("seed",type=int,choices=[42,43,44])
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    if a.preflight:
        data=TransferData(a.domain,a.seed)
        canonical=ROOT/"manifests"/a.domain/f"seed{a.seed}.json"
        if canonical.exists():
            assert json.loads(canonical.read_text())==data.manifest
        else: dump(canonical,data.manifest)
        for task in data.targets:
            rows=data.test[task][:4]
            assert data.score(task,rows,[r["answer"] if data.task_domains[task]=="ner"
                     else "placeholder" for r in rows])["metric"] in ("accuracy","entity_micro_f1","normalized_EM")
            if data.task_domains[task]=="ner":
                assert data.score(task,rows,[r["answer"] for r in rows])["accuracy"]==1
            path=ROOT/"evaluation_prompts"/data.task_domains[task]/f"up_for_unseen_gen_{task}.json"
            prompts=json.loads(path.read_text())[:10]
            assert len(prompts)==10 and all("{question}" in u for u in prompts)
        print(a.domain,a.seed,len(data.sources),len(data.targets),{k:len(v) for k,v in data.excluded.items() if v})
        return
    a.method="ipd";a.rounds=3;a.steps=10;a.batch_size=16;a.train_size=50;a.lr=5e-6
    a.user_candidates=3;a.system_candidates=9;a.user_error_examples=3;a.system_error_examples=2
    a.early_stop=True;a.resume=False
    a.out=str(ROOT/"runs"/a.domain/f"{a.sampling}_seed{a.seed}")
    trainers.DomainData=TransferData
    exp=trainers.DomainExperiment(a)
    exp.run()

if __name__=="__main__":
    main()
