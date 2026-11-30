"""Shared data, scoring, decoding and artifact contracts for all four methods."""

import json
import os
import sys
import time
from pathlib import Path

from experiment_protocol import ROOT, prompt_domain
IPD = ROOT.parent / "iterative-prompt-distillation"
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "gepa/src"), str(IPD)]
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from prompt_distill.constants import S0  # noqa: E402
from prompt_distill.runtime import Runtime as ReviewRuntime  # noqa: E402
from prompt_distill.trainer import dump, text_hash  # noqa: E402

MODELS = Path(
    os.environ.get(
        "PROMPT_DISTILL_MODEL_ROOT", "/data/wuyuhang/projects/models/backbone"
    )
)
DOMAINS = {
    "medmcqa": {
        "name": "Medical",
        "sources": ["ob_gyn", "medicine", "pharmacology", "pathology"],
        "targets": {"dental": 500, "anatomy": 234, "surgery": 369, "pediatrics": 234},
    },
    "bigbench": {
        "name": "Reasoning",
        "sources": [
            "logic_grid_puzzle",
            "tracking_shuffled_objects",
            "logical_deduction",
            "temporal_sequences",
        ],
        "targets": {
            "object_counting": 200,
            "reasoning_colored_objects": 400,
            "epistemic": 400,
        },
    },
    "grounding": {
        "name": "Grounding",
        "sources": ["squad", "hotpot_qa", "trivia_qa", "drop"],
        "targets": {"natural_questions": 500, "web_qa": 500},
    },
}
ANSWER_TOKENS = 512
CONTEXT_TOKENS = 16384


def emit(event, **values):
    print(
        json.dumps(
            {
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "epoch": time.time(),
                "event": event,
                **values,
            }
        ),
        flush=True,
    )


class Runtime(ReviewRuntime):
    """Same runtime as Review Analysis, with a shared 512-token answer budget."""

    def _token_ids(self, messages):
        # Transformers 5 defaults to BatchEncoding; vLLM expects a flat integer list.
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        if (
            not isinstance(ids, list)
            or not ids
            or not all(isinstance(x, int) for x in ids)
        ):
            raise TypeError("Expected a nonempty flat list of token IDs")
        return ids

    def encode(self, system, user):
        return self._token_ids(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )

    def generate(self, messages):
        self.calls += 1
        from writer_context import fit_writer_input
        ids = fit_writer_input(self._token_ids(messages))
        return (
            self.complete(
                [ids], temperature=1, max_tokens=1024, seed=self.seed + self.calls
            )[0]
            .outputs[0]
            .text
        )

    def complete(
        self, token_prompts, temperature=0, max_tokens=ANSWER_TOKENS, seed=None
    ):
        if any(len(p) + max_tokens > CONTEXT_TOKENS for p in token_prompts):
            raise ValueError(
                "Input plus generation budget exceeds context; no silent truncation"
            )
        return super().complete(token_prompts, temperature, max_tokens, seed)


class DomainData:
    def __init__(self, domain, seed, train_size=50):
        from src.tasks import get_task

        self.domain, self.seed = domain, seed
        spec = DOMAINS[domain]
        self.sources, self.targets = spec["sources"], list(spec["targets"])
        self.tasks, self.train, self.test, self.prompts = {}, {}, {}, {}
        self.manifest = {}
        for name in self.sources + self.targets:
            task = get_task(name)(
                task_name=name,
                train_size=train_size,
                test_size=spec["targets"].get(name, 500),
                data_dir=str(ROOT / "datasets"),
                seed=seed,
            )
            self.tasks[name] = task
            self.prompts[name] = task.initial_prompt

            def rows(items):
                return [
                    dict(x, answer=x.get("answer", x.get("answers")), task=name)
                    for x in items
                ]

            if name in self.sources:
                self.train[name] = rows(task.train_dataset)
                self.manifest[name] = {
                    "train_and_selection": [
                        text_hash(x["question"]) for x in self.train[name]
                    ]
                }
            else:
                self.test[name] = rows(task.test_dataset)
                self.manifest[name] = {
                    "test": [text_hash(x["question"]) for x in self.test[name]]
                }
        self.flat = [x for t in self.sources for x in self.train[t]]
        self.by_hash = {(x["task"], text_hash(x["question"])): x for x in self.flat}
        assert len(self.flat) == len(self.by_hash) == 4 * train_size

    def save_manifest(self, out):
        canonical = ROOT / "manifests" / self.domain / f"seed{self.seed}.json"
        if canonical.exists():
            assert json.loads(canonical.read_text()) == self.manifest, (
                "Paired data manifest mismatch"
            )
        else:
            dump(canonical, self.manifest)
        dump(Path(out) / "data_manifest.json", self.manifest)

    def score(self, name, rows, texts):
        task = self.tasks[name]
        predictions = task.batch_clean_responses(texts)
        correct = [
            int(x) for x in task.cal_correct(predictions, [x["answer"] for x in rows])
        ]
        wrong = [
            dict(question=r["question"], response=t, prediction=p, label=r["answer"])
            for r, t, p, c in zip(rows, texts, predictions, correct)
            if not c
        ]
        return {
            "accuracy": sum(correct) / len(correct),
            "metric": "normalized_EM" if self.domain == "grounding" else "accuracy",
            "predictions": predictions,
            "responses": texts,
            "correct": correct,
            "wrong": wrong,
            "invalid": sum(
                isinstance(p, str) and p.startswith("N/A") for p in predictions
            ),
        }

    def predict(self, runtime, rows, system=S0, user=None):
        name = rows[0]["task"]
        assert all(x["task"] == name for x in rows)
        user = user if user is not None else self.prompts[name]
        ids = [
            runtime.encode(system, user.replace("{question}", x["question"]))
            for x in rows
        ]
        outputs = runtime.complete(ids)
        return self.score(name, rows, [o.outputs[0].text for o in outputs])

    def evaluate_targets(self, runtime, out, system=S0):
        out = Path(out)
        assert (out / "selection_locked.json").exists(), (
            "Lock source selection before any target evaluation"
        )
        result = {"original_U0": {}, "fixed_10UP": {}}
        for name in self.targets:
            rows = self.test[name]
            result["original_U0"][name] = self.predict(runtime, rows, system)
            prompts = json.loads(
                (
                    ROOT
                    / "evaluation_prompts"
                    / prompt_domain(self, name)
                    / f"up_for_unseen_gen_{name}.json"
                ).read_text()
            )
            assert len(prompts) >= 10
            details = [self.predict(runtime, rows, system, u) for u in prompts[:10]]
            result["fixed_10UP"][name] = {
                "accuracy": sum(x["accuracy"] for x in details) / 10,
                "details": details,
            }
            dump(out / "target_partial.json", result)
            emit(
                "target",
                task=name,
                original_U0=result["original_U0"][name]["accuracy"],
                fixed_10UP=result["fixed_10UP"][name]["accuracy"],
            )
        return result
