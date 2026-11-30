"""CPU integration checks for the actual distillation/SFT code and retained budgets."""

import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM
from common import S0, dump, text_hash
from trainers import DomainExperiment, PairedSFT, retained_blocks


class FakeRuntime:
    tokenizer = SimpleNamespace(
        encode=lambda text, add_special_tokens=False: [5], eos_token_id=2
    )

    def encode(self, system, user):
        return [1, 2, 3 + sum(map(ord, user)) % 50]

    def use_adapter(self, path):
        pass

    def complete(self, prefixes, **kwargs):
        return [
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[4, 5])])
            for _ in prefixes
        ]


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
        )
        self.initial = get_peft_model(
            Qwen3ForCausalLM(cfg),
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        self.sources = ["a", "b", "c", "d"]
        self.prompts = {t: "Default {question}" for t in self.sources}
        self.train = {
            t: [{"task": t, "question": t + str(i), "answer": "A"} for i in range(2)]
            for t in self.sources
        }
        self.data = SimpleNamespace(
            sources=self.sources,
            prompts=self.prompts,
            manifest={},
            by_hash={
                (t, text_hash(x["question"])): x
                for t in self.sources
                for x in self.train[t]
            },
        )
        self.data.evaluate_targets = lambda base, out: (
            {}
            if (out / "selection_locked.json").exists()
            else self.fail("Target evaluated before lock")
        )
        tensor = torch.tensor
        arange = torch.arange

        def cpu_tensor(*args, **kw):
            if kw.get("device") == "cuda":
                kw["device"] = "cpu"
            return tensor(*args, **kw)

        def cpu_arange(*args, **kw):
            if kw.get("device") == "cuda":
                kw["device"] = "cpu"
            return arange(*args, **kw)

        for target, fn in [("torch.tensor", cpu_tensor), ("torch.arange", cpu_arange)]:
            context = patch(target, fn)
            context.start()
            self.addCleanup(context.stop)

    def experiment(self, cls, name):
        e = object.__new__(cls)
        e.out = self.root / name
        e.out.mkdir()
        e.data = self.data
        e.train = self.train
        e.base = FakeRuntime()
        e.args = SimpleNamespace(
            steps=2, batch_size=4, lr=1e-3, domain="medmcqa", seed=42, train_size=2
        )
        e.student = copy.deepcopy(self.initial)
        e.student.eval()
        e.teacher = copy.deepcopy(self.initial)
        e.teacher.eval()
        e.teacher.requires_grad_(False)
        e.initial_state = e.state()
        e.validate = lambda: {"mean": 0.5, "tasks": {t: 0.5 for t in self.sources}}
        e.all_started = e.optimization_started = time.time()
        return e

    def test_actual_reverse_kl_and_paired_sft_steps_and_batches(self):
        e = self.experiment(DomainExperiment, "ipd")
        result, _ = e.distill(
            e.initial_state,
            S0,
            {t: "Improved {question}" for t in self.sources},
            "r1_inner",
            142,
        )
        self.assertEqual(len(result["trace"]), 2)
        self.assertEqual(result["teacher_max_delta"], 0)
        self.assertGreater(result["delta_l2"], 0)
        self.assertEqual(len(result["batches"]), 2)
        self.assertTrue(
            all(
                {x["task"] for x in step} == set(self.sources)
                for step in result["batches"]
            )
        )
        self.assertTrue(all(p.grad is None for p in e.teacher.parameters()))
        dump(
            e.out / "history.json",
            [
                {
                    "round": 1,
                    "inner_accepted": True,
                    "selected_adapter": result["adapter"],
                }
            ],
        )
        dump(e.out / "training_budget.json", {"retained_steps": 2})
        dump(e.out / "data_manifest.json", {})
        sft = self.experiment(PairedSFT, "sft")
        with patch.object(
            PairedSFT, "ipd_path", new_callable=PropertyMock, return_value=e.out
        ):
            sft.train_sft()
        self.assertEqual(
            json.loads((sft.out / "batch_manifest.json").read_text()), result["batches"]
        )
        budget = json.loads((sft.out / "training_budget.json").read_text())
        self.assertEqual(budget["gradient_steps"], 2)
        self.assertEqual(budget["gradient_steps"], budget["ipd_retained_steps"])
        self.assertTrue((sft.out / "selection_locked.json").exists())

    def test_identical_context_skips_gradient_updates(self):
        e = self.experiment(DomainExperiment, "noop")
        result, _ = e.distill(e.initial_state, S0, self.prompts, "r1_inner", 142)
        self.assertEqual(result["trace"], [])
        self.assertEqual(result["batches"], [])
        self.assertEqual(result["delta_l2"], 0)

    def test_retained_path_does_not_count_rejected_rounds(self):
        out = self.root / "retention"
        (out / "trials").mkdir(parents=True)
        for n in ["r1_inner", "r1_system2", "r3_inner"]:
            dump(out / "trials" / f"{n}.json", {"name": n, "trace": [{}] * 10})
        dump(
            out / "history.json",
            [
                {"round": 1, "inner_accepted": True, "selected_adapter": "r1_system2"},
                {"round": 2, "inner_accepted": False, "selected_adapter": "r1_system2"},
                {"round": 3, "inner_accepted": True, "selected_adapter": "r3_inner"},
            ],
        )
        self.assertEqual(
            [x["name"] for x in retained_blocks(out)],
            ["r1_inner", "r1_system2", "r3_inner"],
        )


class CompatibilityTests(unittest.TestCase):
    def test_transformers5_answer_and_optimizer_tokens_are_flat_ids(self):
        from common import Runtime, MODELS
        from transformers import AutoTokenizer

        for name in ("Qwen3-0.6B", "Qwen3-8B"):
            runtime = object.__new__(Runtime)
            runtime.tokenizer = AutoTokenizer.from_pretrained(str(MODELS / name))
            runtime.calls, runtime.seed = 0, 42
            ids = runtime.encode("system", "question")
            self.assertTrue(ids and all(isinstance(x, int) for x in ids))

            def complete(prompts, **kwargs):
                self.assertTrue(all(isinstance(x, int) for row in prompts for x in row))
                return [SimpleNamespace(outputs=[SimpleNamespace(text="ok")])]

            runtime.complete = complete
            self.assertEqual(
                runtime.generate([{"role": "user", "content": "question"}]), "ok"
            )
            self.assertEqual(runtime.calls, 1)

    def test_worker_detects_traceback_hang_and_records_failure(self):
        import os
        import sys
        import worker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "queue").mkdir()
            (root / "fail.py").write_text(
                "import time\nprint('Traceback (most recent call last):', flush=True)\nprint('TypeError: simulated stalled finalizer', flush=True)\ntime.sleep(60)\n"
            )
            dump(
                root / "queue/plan.json",
                {"test": [{"id": "failing", "args": ["fail.py"]}]},
            )
            start = time.time()
            with (
                patch.object(worker, "ROOT", root),
                patch.object(
                    sys, "argv", ["worker.py", "--domain", "test", "--gpu", ""]
                ),
                patch.dict(
                    os.environ,
                    {
                        "BENCH_EXCEPTION_GRACE_SECONDS": "1",
                        "BENCH_STALL_SECONDS": "5",
                        "BENCH_POLL_SECONDS": "0.1",
                    },
                ),
            ):
                worker.main()
            result = json.loads((root / "queue/test.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertIn("stalled exit", result["jobs"]["failing"]["failure_reason"])
            self.assertNotEqual(result["jobs"]["failing"]["exit_code"], 0)
            self.assertLess(time.time() - start, 15)


if __name__ == "__main__":
    unittest.main()
