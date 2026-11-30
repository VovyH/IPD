"""Predeclared same-data supervised LoRA controls; no prompt optimizer or teacher."""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prompt_distill.constants import MODEL_ROOT, S0, SOURCES, TARGETS, U0
from prompt_distill.runtime import Runtime
from prompt_distill.scoring import Amazon
from prompt_distill.trainer import Experiment, dump, emit, text_hash

LRS = [5e-6, 2e-5, 1e-4]


class SFT(Experiment):
    def __init__(self, args):
        import torch
        from peft import (
            LoraConfig,
            get_peft_model,
        )
        from peft.utils.save_and_load import load_peft_weights
        from transformers import AutoModelForCausalLM

        self.args = args
        self.out = (ROOT / args.out).resolve()
        if self.out.exists() and any(self.out.iterdir()):
            raise RuntimeError("Output directory must be new")
        self.out.mkdir(parents=True)
        ref = ROOT / f"runs/matched_seed{args.seed}"
        audit = json.loads((ROOT / "analysis/completion_audit.json").read_text())[
            str(args.seed)
        ]
        self.total_steps = audit["gradient_steps"]
        self.short_steps = audit["retained_steps"]
        blocks = self.total_steps // 10
        self.arm_steps = [10 * (blocks // 3 + (i < blocks % 3)) for i in range(3)]
        self.train = {}
        self.val = {}
        self.test = {}
        manifest = {}
        for task in SOURCES + TARGETS:
            d = json.loads((ROOT / f"datasets/amazon/{task}.json").read_text())
            if task in SOURCES:
                random.Random(args.seed).shuffle(d["train"])
                self.train[task] = d["train"][:50]
                self.val[task] = self.train[task]
                manifest[task] = {
                    "train_and_selection": [
                        text_hash(x["question"]) for x in self.train[task]
                    ]
                }
            else:
                random.Random(42).shuffle(d["test"])
                self.test[task] = d["test"][:500]
                manifest[task] = {
                    "test": [text_hash(x["question"]) for x in self.test[task]]
                }
        assert manifest == json.loads((ref / "data_manifest.json").read_text())
        dump(self.out / "data_manifest.json", manifest)
        self.config = {
            "seed": args.seed,
            "loss": "answer-only teacher-forced cross-entropy including EOS",
            "source_labels": 200,
            "extra_validation_labels": 0,
            "lrs": LRS,
            "arm_steps": self.arm_steps,
            "total_gradient_steps": self.total_steps,
            "short_control_steps": self.short_steps,
            "short_control_lr": LRS[0],
            "batch_size": 16,
            "microbatch": 1,
            "initial_adapter": str(ref / "adapters/initial"),
            "selection": "source mean accuracy, strict improvement; earlier candidate wins ties",
            "target_used_for_selection": False,
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_dropout": 0,
            "weight_decay": 0,
            "gradient_clip": 1,
            "learning_rate_schedule": "constant",
            "prompt": "S0 + U0, identical during training and inference",
        }
        dump(self.out / "config.json", self.config)
        emit("sft_loading", seed=args.seed, arm_steps=self.arm_steps)
        self.base = Runtime(MODEL_ROOT / "Qwen3-0.6B", 0.15, args.seed, lora=True)
        self.clean = Amazon.clean_response
        torch.manual_seed(args.seed)
        cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )

        def load(dtype):
            m = AutoModelForCausalLM.from_pretrained(
                str(MODEL_ROOT / "Qwen3-0.6B"),
                torch_dtype=dtype,
                attn_implementation="sdpa",
            ).cuda()
            m = get_peft_model(m, cfg)
            m.eval()
            return m

        self.student = load(torch.bfloat16)
        self.validator = load(torch.float16)
        self.validator.requires_grad_(False)
        self.initial_state = {
            k: v.detach().cpu().clone()
            for k, v in load_peft_weights(
                str(ref / "adapters/initial"), device="cpu"
            ).items()
        }
        self.restore(self.initial_state)
        assert all(
            torch.equal(v, self.initial_state[k]) for k, v in self.state().items()
        )
        self.initial_path = self.save_adapter("initial")
        self.current_path = self.initial_path
        self.current_score = self.validate()
        self.initial_score = self.current_score
        expected = json.loads((ref / "result.json").read_text())["initial_selection"]
        assert self.initial_score == expected, (self.initial_score, expected)
        self.records = []
        self.trace = []
        self.batches = []
        self.short_path = None
        self.short_score = None
        self.optimization_start = time.time()
        emit("sft_initial", seed=args.seed, selection=self.initial_score)

    def fit(self):
        import torch
        import torch.nn.functional as F

        best_state = self.initial_state
        best_path = self.initial_path
        best_score = self.initial_score
        tok = self.base.tokenizer
        params = [p for p in self.student.parameters() if p.requires_grad]
        for arm, (lr, steps) in enumerate(zip(LRS, self.arm_steps)):
            self.restore(self.initial_state)
            optim = torch.optim.AdamW(params, lr=lr, weight_decay=0)
            # Same task-balanced batch sequence for all LR arms.
            rng = random.Random(self.args.seed + 100)
            for step in range(1, steps + 1):
                if step == 11 and self.short_steps == 20:
                    rng = random.Random(self.args.seed + 1000)
                batch = [(t, x) for t in SOURCES for x in rng.sample(self.train[t], 4)]
                self.batches.append(
                    {
                        "arm": arm,
                        "step": step,
                        "hashes": [text_hash(x["question"]) for t, x in batch],
                    }
                )
                optim.zero_grad(set_to_none=True)
                losses = []
                ntokens = 0
                response_tokens = 0
                for task, row in batch:
                    prefix = self.base.encode(
                        S0, U0.replace("{question}", row["question"])
                    )
                    response = tok.encode(
                        f"<answer>{row['answer']}</answer>", add_special_tokens=False
                    ) + [tok.eos_token_id]
                    assert (
                        tok.decode(response[:-1]) == f"<answer>{row['answer']}</answer>"
                    )
                    assert len(prefix) + len(response) <= 16384
                    ids = torch.tensor([prefix + response], device="cuda")
                    pos = torch.arange(
                        len(prefix) - 1, len(prefix) + len(response) - 1, device="cuda"
                    )
                    logits = (
                        self.student(input_ids=ids, logits_to_keep=pos, use_cache=False)
                        .logits[0]
                        .float()
                    )
                    assert logits.shape[0] == len(response)
                    loss = F.cross_entropy(
                        logits, torch.tensor(response, device="cuda")
                    )
                    assert torch.isfinite(loss)
                    (loss / 16).backward()
                    losses.append(loss.item())
                    ntokens += len(prefix) + len(response)
                    response_tokens += len(response)
                    del logits, loss, ids
                grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                assert math.isfinite(grad) and grad > 0
                optim.step()
                rec = {
                    "arm": arm,
                    "lr": lr,
                    "step": step,
                    "loss": sum(losses) / 16,
                    "grad_norm": grad,
                    "input_tokens": ntokens,
                    "supervised_tokens": response_tokens,
                }
                self.trace.append(rec)
                if step % 10 == 0:
                    name = f"lr{arm}_step{step:03d}"
                    path = self.save_adapter(name)
                    score = self.validate()
                    candidate = {
                        "name": name,
                        "adapter": path,
                        "arm": arm,
                        "lr": lr,
                        "step": step,
                        "selection": score,
                        "last_loss": rec["loss"],
                    }
                    self.records.append(candidate)
                    if score["mean"] > best_score["mean"] + 1e-12:
                        best_state = self.state()
                        best_path = path
                        best_score = score
                    if arm == 0 and step == self.short_steps:
                        self.short_path = path
                        self.short_score = score
                    dump(self.out / "source_history.json", self.records)
                    dump(self.out / "training_trace.json", self.trace)
                    emit(
                        "sft_checkpoint",
                        seed=self.args.seed,
                        **candidate,
                        best_source=best_score["mean"],
                    )
        assert len(self.trace) == self.total_steps and self.short_path is not None
        self.restore(best_state)
        self.final_path = self.save_adapter("final")
        self.current_score = best_score
        lock = {
            "seed": self.args.seed,
            "source_selected": {
                "adapter": self.final_path,
                "selected_from": best_path,
                "selection": best_score,
            },
            "retained_step_control": {
                "adapter": self.short_path,
                "selection": self.short_score,
                "steps": self.short_steps,
            },
            "target_used_for_selection": False,
        }
        dump(self.out / "selection_locked.json", lock)
        dump(self.out / "batch_manifest.json", self.batches)
        dump(
            self.out / "training_budget.json",
            {
                "gradient_steps": len(self.trace),
                "batch_query_presentations": len(self.trace) * 16,
                "source_selection_evaluations": 1 + len(self.records),
                "input_tokens": sum(x["input_tokens"] for x in self.trace),
                "supervised_tokens": sum(x["supervised_tokens"] for x in self.trace),
                "optimization_and_selection_seconds": time.time()
                - self.optimization_start,
                "optimizer_8b_calls": 0,
                "teacher_calls": 0,
            },
        )
        emit("sft_selection_locked", **lock)
        result = {
            "config": self.config,
            "initial_selection": self.initial_score,
            "lock": lock,
            "controls": {},
        }
        for tag, path in [
            ("retained_steps", self.short_path),
            ("total_steps_source_selected", self.final_path),
        ]:
            self.base.use_adapter(path)
            out = {"original_user": {}, "fixed_users": {}}
            for task in TARGETS:
                out["original_user"][task] = self.evaluate(self.test[task], S0, U0)
                emit(
                    "sft_target",
                    seed=self.args.seed,
                    control=tag,
                    task=task,
                    accuracy=out["original_user"][task]["accuracy"],
                )
            for task in TARGETS:
                prompts = json.loads(
                    (
                        ROOT / f"evaluation_prompts/up_for_unseen_gen_{task}.json"
                    ).read_text()
                )[:10]
                details = [self.evaluate(self.test[task], S0, u) for u in prompts]
                out["fixed_users"][task] = {
                    "details": details,
                    "mean": sum(x["accuracy"] for x in details) / 10,
                }
                emit(
                    "sft_target_fixed",
                    seed=self.args.seed,
                    control=tag,
                    task=task,
                    mean=out["fixed_users"][task]["mean"],
                )
            result["controls"][tag] = out
            dump(self.out / "partial_result.json", result)
        result["evaluation_runtime"] = self.base.usage
        dump(self.out / "result.json", result)
        emit("sft_complete", seed=self.args.seed, path=str(self.out / "result.json"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True, choices=[42, 43, 44])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    SFT(args).fit()


if __name__ == "__main__":
    main()
