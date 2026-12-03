"""Official GEPA system-only optimization with the Review Analysis budgets."""

import json
import random
import time
from data_protocol import WORK, dataset
from common import S0, dump, emit, text_hash
from runtime import Runtime
from model import load, MODEL
from evaluation_protocol import metadata, eval_tokens
import torch
from gepa import optimize
from gepa.core.adapter import EvaluationBatch


class BalancedSampler:
    def __init__(self, seed, size=50):
        self.rng = random.Random(seed)
        self.size = size

    def next_minibatch_ids(self, loader, state):
        return [
            j * self.size + i
            for j in range(4)
            for i in self.rng.sample(range(self.size), 2)
        ]


class Adapter:
    propose_new_texts = None

    def __init__(self, data, model, out):
        self.data = data
        self.model = model
        self.out = out
        self.count = 0
        self.evals = 0
        self.best = -1

    def evaluate(self, batch, candidate, capture_traces=False):
        assert set(candidate) == {"system_prompt"}
        if self.count + len(batch) > 18200:
            raise RuntimeError("Source evaluation hard budget exceeded")
        ids = [
            self.model.encode(
                candidate["system_prompt"],
                self.data.prompts[r["task"]].replace("{question}", r["question"]),
            )
            for r in batch
        ]
        texts = [o.outputs[0].text for o in self.model.complete(ids)]
        results = {}
        for task in self.data.sources:
            indices = [i for i, r in enumerate(batch) if r["task"] == task]
            if not indices:
                continue
            scored = self.data.score(
                task, [batch[i] for i in indices], [texts[i] for i in indices]
            )
            for i, text, pred, score in zip(
                indices, scored["responses"], scored["predictions"], scored["correct"]
            ):
                results[i] = (text, pred, float(score))
        outputs = [
            {"response": results[i][0], "prediction": results[i][1]}
            for i in range(len(batch))
        ]
        scores = [results[i][2] for i in range(len(batch))]
        traces = (
            [
                dict(
                    r,
                    response=results[i][0],
                    prediction=results[i][1],
                    score=results[i][2],
                )
                for i, r in enumerate(batch)
            ]
            if capture_traces
            else None
        )
        self.count += len(batch)
        self.evals += 1
        row = {
            "evaluation": self.evals,
            "metric_calls": self.count,
            "size": len(batch),
            "score": sum(scores) / len(scores),
            "candidate_hash": text_hash(candidate["system_prompt"]),
            "capture_traces": capture_traces,
        }
        if len(batch) == len(self.data.flat):
            row["tasks"] = {
                t: sum(s for r, s in zip(batch, scores) if r["task"] == t)
                / len(self.data.train[t])
                for t in self.data.sources
            }
            if row["score"] > self.best:
                self.best = row["score"]
                dump(
                    self.out / "best_source_so_far.json",
                    dict(row, system_prompt=candidate["system_prompt"]),
                )
        with (self.out / "evaluations.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        emit("source_eval", **row)
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=traces)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        assert eval_batch.trajectories is not None
        return {
            k: [
                {
                    "Inputs": {
                        "task": t["task"],
                        "user_prompt": self.data.prompts[t["task"]].replace(
                            "{question}", t["question"]
                        ),
                    },
                    "Generated Outputs": t["response"],
                    "Feedback": f"Prediction={t['prediction']}; correct answer={t['answer']}; score={t['score']}. Follow the answer format requested in the user prompt.",
                }
                for t in eval_batch.trajectories
            ]
            for k in components_to_update
        }


class Reflector:
    def __init__(self, model, out):
        self.model = model
        self.out = out
        self.calls = 0

    def __call__(self, prompt):
        if self.calls >= 126:
            raise RuntimeError("Reflection budget exceeded")
        self.calls += 1
        messages = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
        answer = self.model.generate(messages)
        with (self.out / "reflections.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {"call": self.calls, "messages": messages, "response": answer},
                    ensure_ascii=False,
                )
                + "\n"
            )
        emit("reflection", call=self.calls)
        return answer


def run_gepa(args, data, out):
    all_start = time.time()
    base = Runtime(load().requires_grad_(False), eval_tokens(args.domain))
    writer = Runtime(base.model, eval_tokens(args.domain))
    adapter = Adapter(data, base, out)
    reflector = Reflector(writer, out)

    def stop(state):
        return reflector.calls >= 126 or adapter.count >= 18200 - 416

    start = time.time()
    result = optimize(
        seed_candidate={"system_prompt": S0},
        trainset=data.flat,
        valset=data.flat,
        adapter=adapter,
        reflection_lm=reflector,
        candidate_selection_strategy="pareto",
        frontier_type="instance",
        batch_sampler=BalancedSampler(args.seed, args.train_size),
        use_merge=True,
        max_merge_invocations=5,
        max_metric_calls=18200,
        stop_callbacks=stop,
        run_dir=str(out / "gepa_state"),
        seed=args.seed,
        cache_evaluation=False,
        raise_on_exception=True,
        track_best_outputs=False,
    )
    elapsed = time.time() - start
    assert reflector.calls <= 126 and adapter.count <= 18200
    dump(out / "gepa_result.json", result.to_dict())
    system = result.best_candidate["system_prompt"]
    lock = {
        "system_prompt": system,
        "source_score": result.best_score,
        "candidate_index": result.best_idx,
        "num_candidates": result.num_candidates,
        "target_used_for_selection": False,
        "seed": args.seed,
        "optimization_seconds": elapsed,
        "metric_calls_actual": adapter.count,
        "reflection_calls_actual": reflector.calls,
        "answerer_usage_optimization": dict(base.usage),
        "writer_usage": dict(writer.usage),
    }
    dump(out / "selection_locked.json", lock)
    start = time.time()
    targets = data.evaluate_targets(base, out, system)
    dump(
        out / "result.json",
        {
            "method": "gepa",
            "domain": args.domain,
            "seed": args.seed,
            "selection": lock,
            "targets": targets,
            "optimization_seconds": elapsed,
            "target_eval_seconds": time.time() - start,
            "total_seconds": time.time() - all_start,
        },
    )
    emit("complete", method="gepa", optimization_seconds=elapsed)


if __name__ == "__main__":
    import sys
    from types import SimpleNamespace

    domain = sys.argv[1]
    assert domain in ("review", "medmcqa", "bigbench", "grounding")
    data = dataset(domain)
    if "--check" in sys.argv:
        print("GEPA protocol validated", domain, len(data.flat), len(data.targets))
    else:
        out = WORK / "runs" / f"gepa-{domain}"
        out.mkdir(parents=True, exist_ok=False)
        dump(
            out / "config.json",
            dict(
                method="gepa",
                domain=domain,
                model=MODEL,
                reflector=MODEL,
                max_metric_calls=18200,
                max_reflections=126,
                **metadata(domain),
            ),
        )
        dump(out / "data_manifest.json", data.manifest)
        torch.manual_seed(42)
        run_gepa(SimpleNamespace(seed=42, train_size=50, domain=domain), data, out)
