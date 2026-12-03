"""Single-GPU Amazon pilot: prompt search, on-policy reverse-KL, source selection.

Reuses MetaSPO's optimizer agents and task scoring. Does not rerun MetaSPO.
All teacher and student gradients use local Qwen3-0.6B; Qwen3-8B writes prompts.
"""

import argparse
import hashlib
import json
import logging
import os
import random
import time
from pathlib import Path

from .constants import MODEL_ROOT, S0, SOURCES, SUFFIX, TARGETS, U0
from .prompt_writer import OptimizationModel, PromptSearch
from .runtime import Runtime
from .stopping import early_stop_decision

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.replace(path)


def emit(event, **values):
    print(
        json.dumps({"time": time.strftime("%H:%M:%S"), "event": event, **values}),
        flush=True,
    )


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Experiment:
    def __init__(self, args):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        from .scoring import Amazon

        self.args, self.out = args, Path(args.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.history = []
        self.rng = random.Random(args.seed)
        self.train, self.val, self.test = {}, {}, {}
        manifest = {}
        source_data = {}
        # Exactly match BaseTask's train/test shuffle, with the same samples for source selection.
        for task in SOURCES + TARGETS:
            data = json.loads((ROOT / "datasets/amazon" / f"{task}.json").read_text())
            random.Random(args.seed).shuffle(data["train"])
            random.Random(42).shuffle(data["test"])
            if task in SOURCES:
                source_data[task] = data["train"]
            else:
                self.test[task] = data["test"][: args.test_size]
                manifest[task] = {
                    "test": [text_hash(x["question"]) for x in self.test[task]]
                }
        # Match the historical source subset exactly: no extra labels or replacement.
        for task in SOURCES:
            self.train[task] = source_data[task][: args.train_size]
            self.val[task] = self.train[task]
            manifest[task] = {
                "train_and_selection": [
                    text_hash(x["question"]) for x in self.train[task]
                ]
            }
        target_hashes = {h for t in TARGETS for h in manifest[t]["test"]}
        exclusions = {
            t: [h for h in manifest[t]["train_and_selection"] if h in target_hashes]
            for t in SOURCES
        }
        # Audit known inherited text duplicates without changing the baseline subset.
        dump(self.out / "config.json", vars(args))
        dump(self.out / "data_manifest.json", manifest)
        dump(self.out / "overlap_exclusions.json", exclusions)
        emit("loading_inference")
        self.base = Runtime(MODEL_ROOT / "Qwen3-0.6B", 0.15, args.seed, lora=True)
        self.writer_runtime = Runtime(MODEL_ROOT / "Qwen3-8B", 0.32, args.seed)
        logger = logging.getLogger("optimizer")
        logger.setLevel(logging.INFO)
        logger.addHandler(logging.FileHandler(self.out / "optimizer.log"))
        self.writer = OptimizationModel(self.writer_runtime, logger)
        self.clean = Amazon.clean_response
        emit("loading_training")
        torch.manual_seed(args.seed)
        cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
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

        def load(dtype=torch.bfloat16):
            m = AutoModelForCausalLM.from_pretrained(
                str(MODEL_ROOT / "Qwen3-0.6B"),
                torch_dtype=dtype,
                attn_implementation="sdpa",
            ).cuda()
            m = get_peft_model(m, cfg)
            m.eval()
            return m

        self.student, self.teacher = load(), load()
        self.validator = load(torch.float16)
        self.validator.requires_grad_(False)
        self.teacher.requires_grad_(False)
        self.initial_state = self.state()
        self.initial_path = self.save_adapter("initial")
        self.base.use_adapter(None)
        checks = self.evaluate(self.val[SOURCES[0]][:8], S0, U0)
        self.base.use_adapter(self.initial_path)
        checks_lora = self.evaluate(self.val[SOURCES[0]][:8], S0, U0)
        assert checks["responses"] == checks_lora["responses"], (
            "Zero LoRA changed inference"
        )
        self.current_path = self.initial_path
        self.current_score = self.validate()
        self.initial_score = self.current_score
        emit(
            "initial",
            selection=self.current_score,
            trainable=sum(
                p.numel() for p in self.student.parameters() if p.requires_grad
            ),
        )

    def state(self):
        from peft import get_peft_model_state_dict

        return {
            k: v.detach().cpu().clone()
            for k, v in get_peft_model_state_dict(self.student).items()
        }

    def restore(self, state, model=None):
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(model or self.student, state)

    def save_adapter(self, name):
        p = self.out / "adapters" / name
        self.student.save_pretrained(p)
        return str(p)

    def evaluate(self, examples, system, user):
        ids = [
            self.base.encode(system, user.replace("{question}", x["question"]))
            for x in examples
        ]
        outputs = self.base.complete(ids)
        texts = [o.outputs[0].text for o in outputs]
        preds = [self.clean(None, x) for x in texts]
        accuracy = sum(p == e["answer"] for p, e in zip(preds, examples)) / len(
            examples
        )
        wrong = [
            dict(question=e["question"], label=e["answer"], response=s, prediction=p)
            for e, s, p in zip(examples, texts, preds)
            if p != e["answer"]
        ]
        return {
            "accuracy": accuracy,
            "responses": texts,
            "predictions": preds,
            "wrong": wrong,
            "invalid": sum(p == -1 for p in preds),
        }

    def validate(self):
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        # Fixed batches through the training backend avoid one-example changes
        # caused by dynamically batched vLLM/FP16 inference during checkpoint selection.
        model = getattr(self, "validator", self.student)
        if model is not self.student:
            set_peft_model_state_dict(model, get_peft_model_state_dict(self.student))
        model.eval()
        scores = {}
        tok = self.base.tokenizer
        for task in SOURCES:
            pred = []
            for start in range(0, len(self.val[task]), 25):
                rows = self.val[task][start : start + 25]
                prefixes = [
                    tok.apply_chat_template(
                        [
                            {"role": "system", "content": S0},
                            {
                                "role": "user",
                                "content": U0.replace("{question}", x["question"]),
                            },
                        ],
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                    for x in rows
                ]
                width = max(map(len, prefixes))
                ids = torch.tensor(
                    [[tok.eos_token_id] * (width - len(x)) + x for x in prefixes],
                    device="cuda",
                )
                mask = torch.tensor(
                    [[0] * (width - len(x)) + [1] * len(x) for x in prefixes],
                    device="cuda",
                )
                with torch.no_grad():
                    generated = model.generate(
                        input_ids=ids,
                        attention_mask=mask,
                        max_new_tokens=64,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                texts = tok.batch_decode(generated[:, width:], skip_special_tokens=True)
                pred.extend(self.clean(None, x) for x in texts)
            scores[task] = sum(
                p == e["answer"] for p, e in zip(pred, self.val[task])
            ) / len(pred)
        return {"mean": sum(scores.values()) / len(scores), "tasks": scores}

    def prompt_search(self):
        """Share the experiment RNG so refactoring preserves search sampling."""
        return PromptSearch(
            self.writer, self.evaluate, self.train, self.rng, self.args, emit
        )

    def search_users(self, round_id):
        cached = self.out / f"round_{round_id}_users.json"
        if self.args.resume and cached.exists():
            logs = json.loads(cached.read_text())
            emit("reuse_user_search", round=round_id)
            return {
                t: max(c, key=lambda x: x["score"])["prompt"] for t, c in logs.items()
            }
        users, logs = self.prompt_search().search_users(round_id)
        dump(cached, logs)
        return users

    def search_systems(self, users, round_id):
        candidates = self.prompt_search().search_systems(users, round_id)
        dump(self.out / f"round_{round_id}_systems.json", candidates)
        return candidates

    def distill(self, start_state, system, users, name, block_seed):
        import torch
        from peft import get_peft_model_state_dict

        self.restore(start_state)
        self.restore(start_state, self.teacher)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.student.eval()
        if system == S0 and all(users[t] == U0 for t in SOURCES):
            # Identical teacher/student contexts at the identical checkpoint have
            # exactly zero KL. Do not let Adam amplify floating-point residuals.
            path = self.save_adapter(name)
            self.base.use_adapter(path)
            validation = self.validate()
            result = {
                "name": name,
                "adapter": path,
                "selection": validation,
                "delta_l2": 0.0,
                "teacher_max_delta": 0.0,
                "seconds": 0,
                "trace": [],
                "teacher_system": system,
                "teacher_users": users,
                "skipped_identical_context": True,
            }
            dump(self.out / "trials" / f"{name}.json", result)
            emit("candidate_noop", name=name, selection=validation)
            return result, {k: v.clone() for k, v in start_state.items()}
        params = [p for p in self.student.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.args.lr, weight_decay=0)
        sampling = getattr(self.args, "sampling", "random")
        if sampling == "cluster":
            from prompt_distill.cluster_batches import batch_schedule

            batches = batch_schedule(self, S0, {task: U0 for task in SOURCES}, block_seed)
        else:
            rng = random.Random(block_seed)
            per_task = self.args.batch_size // len(SOURCES)
        trace = []
        start = time.time()
        for step in range(self.args.steps):
            # New adapter ID after each update prevents stale vLLM weights.
            live = self.save_adapter("live")
            self.base.use_adapter(live)
            if sampling == "cluster":
                batch = batches[step]
            else:
                batch = [
                    (t, e) for t in SOURCES for e in rng.sample(self.train[t], per_task)
                ]
            student_prefixes = [
                self.base.encode(S0, U0.replace("{question}", e["question"]))
                for t, e in batch
            ]
            rollouts = self.base.complete(
                student_prefixes, temperature=1, max_tokens=64, seed=block_seed + step
            )
            optimizer.zero_grad(set_to_none=True)
            losses, lengths = [], []
            for (task, example), sp, output in zip(batch, student_prefixes, rollouts):
                response = list(output.outputs[0].token_ids)
                if not response:
                    raise RuntimeError("Empty on-policy trajectory")
                tp = self.base.encode(
                    system, users[task].replace("{question}", example["question"])
                )
                assert len(tp) + len(response) <= 16384, (
                    "Teacher sequence exceeds context"
                )

                def logits(model, prefix):
                    ids = torch.tensor([prefix + response], device="cuda")
                    positions = torch.arange(
                        len(prefix) - 1, len(prefix) + len(response) - 1, device="cuda"
                    )
                    return (
                        model(input_ids=ids, logits_to_keep=positions, use_cache=False)
                        .logits[0]
                        .float()
                    )

                with torch.no_grad():
                    teacher_logp = logits(self.teacher, tp).log_softmax(-1)
                student_logp = logits(self.student, sp).log_softmax(-1)
                loss = (
                    (student_logp.exp() * (student_logp - teacher_logp)).sum(-1).mean()
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite KL at {name}/{step}")
                (loss / len(batch)).backward()
                losses.append(loss.item())
                lengths.append(len(response))
                del student_logp, teacher_logp, loss
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if not (0 <= grad < float("inf")):
                raise RuntimeError("Nonfinite gradient")
            optimizer.step()
            item = {
                "step": step,
                "kl": sum(losses) / len(losses),
                "grad_norm": grad,
                "mean_response_tokens": sum(lengths) / len(lengths),
            }
            trace.append(item)
            emit("distill_step", candidate=name, **item)
        state = self.state()
        teacher_state = get_peft_model_state_dict(self.teacher)
        teacher_delta = max(
            (teacher_state[k].detach().cpu().float() - start_state[k].float())
            .abs()
            .max()
            .item()
            for k in start_state
        )
        assert teacher_delta == 0, "Teacher parameters changed during distillation"
        delta = (
            sum(
                (state[k].float() - start_state[k].float()).square().sum().item()
                for k in state
            )
            ** 0.5
        )
        path = self.save_adapter(name)
        self.base.use_adapter(path)
        validation = self.validate()
        result = {
            "name": name,
            "adapter": path,
            "selection": validation,
            "delta_l2": delta,
            "teacher_max_delta": teacher_delta,
            "seconds": time.time() - start,
            "trace": trace,
            "teacher_system": system,
            "teacher_users": users,
        }
        dump(self.out / "trials" / f"{name}.json", result)
        emit(
            "candidate_done",
            name=name,
            selection=validation,
            delta_l2=delta,
            seconds=result["seconds"],
        )
        return result, state

    def run(self):
        state = self.initial_state
        first_round = 1
        self.stop_info = None
        early_stop_enabled = getattr(self.args, "early_stop", True)
        history_path = self.out / "history.json"
        if self.args.resume and history_path.exists():
            from peft.utils.save_and_load import load_peft_weights

            self.history = json.loads(history_path.read_text())
            self.stop_info = early_stop_decision(self.history, early_stop_enabled)
            if (
                self.stop_info
                and self.history[-1]["round"] > self.stop_info["stopped_after_round"]
            ):
                raise ValueError(
                    "History contains rounds beyond the early-stop point; preserve this historical run and use a new output directory, or --no-early-stop for its original protocol"
                )
            latest = self.history[-1]
            state = {
                k: v.detach().cpu().clone()
                for k, v in load_peft_weights(
                    latest["selected_adapter"], device="cpu"
                ).items()
            }
            self.restore(state)
            self.current_path = latest["selected_adapter"]
            self.base.use_adapter(self.current_path)
            self.current_score = self.validate()
            assert (
                abs(self.current_score["mean"] - latest["selection"]["mean"]) < 1e-10
            ), (self.current_score, latest["selection"])
            first_round = latest["round"] + 1
            self.writer_runtime.calls = 2 * (
                self.out / "optimizer.log"
            ).read_text().count("Optimize ")
            self.rng.seed(self.args.seed + 100000 * latest["round"])
            emit(
                "resumed",
                first_round=first_round,
                checkpoint=self.current_path,
                optimizer_calls=self.writer_runtime.calls,
                selection=self.current_score,
            )
        for r in range(first_round, self.args.rounds + 1):
            if self.stop_info is not None:
                emit("early_stop_resumed", **self.stop_info)
                break
            self.restore(state)
            self.base.use_adapter(self.current_path)
            emit("round_start", round=r, selection=self.current_score)
            users = self.search_users(r)
            inner, inner_state = self.distill(
                state, S0, users, f"r{r}_inner", self.args.seed + 100 * r
            )
            accepted_inner = (
                inner["selection"]["mean"] > self.current_score["mean"] + 1e-12
            )
            if accepted_inner:
                state, self.current_path, self.current_score = (
                    inner_state,
                    inner["adapter"],
                    inner["selection"],
                )
            self.restore(state)
            self.base.use_adapter(self.current_path)
            emit(
                "inner_selection",
                round=r,
                accepted=accepted_inner,
                selection=self.current_score,
            )
            systems = self.search_systems(users, r)
            start_state = {k: v.clone() for k, v in state.items()}
            best_state, best_path, best_score = (
                state,
                self.current_path,
                self.current_score,
            )
            trials = []
            for k, system in enumerate(systems):
                result, candidate_state = self.distill(
                    start_state,
                    system,
                    users,
                    f"r{r}_system{k}",
                    self.args.seed + 1000 * r,
                )
                trials.append(
                    {
                        "name": result["name"],
                        "selection": result["selection"],
                        "is_default": k == 0,
                    }
                )
                if result["selection"]["mean"] > best_score["mean"] + 1e-12:
                    best_state, best_path, best_score = (
                        candidate_state,
                        result["adapter"],
                        result["selection"],
                    )
            state, self.current_path, self.current_score = (
                best_state,
                best_path,
                best_score,
            )
            self.restore(state)
            self.base.use_adapter(self.current_path)
            record = {
                "round": r,
                "inner_accepted": accepted_inner,
                "trials": trials,
                "selected_adapter": self.current_path,
                "selection": self.current_score,
            }
            self.history.append(record)
            dump(self.out / "history.json", self.history)
            emit("round_done", **record)
            self.stop_info = early_stop_decision(self.history, early_stop_enabled)
            if self.stop_info is not None:
                emit("early_stop", **self.stop_info)
                break
        if self.stop_info is None:
            self.stop_info = {
                "reason": "max_rounds",
                "stopped_after_round": self.history[-1]["round"],
                "max_rounds": self.args.rounds,
            }
        dump(self.out / "stopping.json", self.stop_info)
        self.restore(state)
        self.final_path = self.save_adapter("final")
        dump(
            self.out / "selection_locked.json",
            {
                "adapter": self.final_path,
                "selection": self.current_score,
                "seed": self.args.seed,
                "target_used_for_selection": False,
                "stopping": self.stop_info,
            },
        )
        self.test_final()

    def test_final(self):
        result = {
            "initial_selection": self.initial_score,
            "final_selection": self.current_score,
            "targets": {},
            "history": self.history,
            "stopping": self.stop_info,
        }
        # Target data are first used after selection is locked; no target-driven updates.
        for tag, adapter in [
            ("initial_original_user", None),
            ("final_original_user", self.final_path),
        ]:
            self.base.use_adapter(adapter)
            result["targets"][tag] = {}
            for task in TARGETS:
                score = self.evaluate(self.test[task], S0, U0)
                result["targets"][tag][task] = score
                emit("target", tag=tag, task=task, accuracy=score["accuracy"])
        self.base.use_adapter(self.final_path)
        result["targets"]["final_fixed_qwen_users"] = {}
        for task in TARGETS:
            prompts = json.loads(
                (
                    ROOT / "evaluation_prompts" / f"up_for_unseen_gen_{task}.json"
                ).read_text()
            )[:10]
            details = [self.evaluate(self.test[task], S0, u) for u in prompts]
            scores = [x["accuracy"] for x in details]
            result["targets"]["final_fixed_qwen_users"][task] = {
                "scores": scores,
                "mean": sum(scores) / len(scores),
                "details": details,
            }
            emit("target_fixed_prompts", task=task, mean=sum(scores) / len(scores))
        result["budget"] = {
            "source_labels": len(SOURCES) * self.args.train_size,
            "extra_validation_labels": 0,
            "optimizer": self.writer_runtime.usage,
            "answerer": self.base.usage,
        }
        dump(self.out / "result.json", result)
        emit("complete", output=str(self.out / "result.json"))


def parse_args(argv=None):
    """Parse and validate the experiment contract before loading any models."""
    p = argparse.ArgumentParser(
        description="Review Analysis prompt search and on-policy prompt distillation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument(
        "--sampling",
        choices=["random", "cluster"],
        default="random",
        help="Source batch sampling mode: random or 4-cluster",
    )
    p.add_argument(
        "--user-candidates",
        type=int,
        default=3,
        help="New U candidates per source task; U0 is also evaluated",
    )
    p.add_argument(
        "--system-candidates",
        type=int,
        default=9,
        help="New shared S generation attempts; S0 is also included",
    )
    p.add_argument(
        "--user-error-examples",
        type=int,
        default=3,
        help="Wrong examples per task for U feedback; capped by available errors",
    )
    p.add_argument(
        "--system-error-examples",
        type=int,
        default=2,
        help="Wrong examples PER TASK pooled for S feedback (4 tasks by default)",
    )
    p.add_argument(
        "--distill-steps",
        "--steps",
        dest="steps",
        type=int,
        default=10,
        help="Gradient updates per inner block and per outer candidate; --steps is an alias",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--train-size", type=int, default=50)
    p.add_argument("--val-size", type=int, default=0)
    p.add_argument("--test-size", type=int, default=500)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--no-early-stop",
        dest="early_stop",
        action="store_false",
        help="Use the historical fixed-round protocol",
    )
    p.set_defaults(early_stop=True)
    args = p.parse_args(argv)
    for name in ("rounds", "steps", "batch_size", "train_size", "test_size"):
        if getattr(args, name) < 1:
            p.error(f"{name.replace('_', '-')} must be at least 1")
    for name in (
        "user_candidates",
        "system_candidates",
        "user_error_examples",
        "system_error_examples",
    ):
        if getattr(args, name) < 0:
            p.error(f"{name.replace('_', '-')} must be nonnegative")
    if args.val_size != 0:
        p.error("Matched budget permits no additional validation data (--val-size=0)")
    if args.batch_size % len(SOURCES):
        p.error(f"--batch-size must be divisible by {len(SOURCES)} source tasks")
    if args.batch_size // len(SOURCES) > args.train_size:
        p.error("Per-task batch size cannot exceed --train-size")
    if not 0 < args.lr < float("inf"):
        p.error("--lr must be positive and finite")
    return args


def check_run_config(args):
    """Reject overwrites or resuming a cached search with changed hyperparameters."""
    out = Path(args.out)
    if not out.exists():
        if args.resume:
            raise ValueError("--resume requires an existing run directory")
        return
    if not args.resume:
        if any(out.iterdir()):
            raise ValueError(
                "Use a new --out directory, or --resume for the same configuration"
            )
        return
    config_path = out / "config.json"
    if not config_path.exists():
        raise ValueError("--resume requires config.json")
    previous = json.loads(config_path.read_text())
    # Historical runs predate these explicit flags and used these exact constants.
    previous.setdefault("user_error_examples", 3)
    previous.setdefault("system_error_examples", 2)
    previous.setdefault("early_stop", False)
    previous.setdefault("sampling", "random")
    ignored = {"out", "resume"}
    changed = [
        k for k, v in vars(args).items() if k not in ignored and previous.get(k) != v
    ]
    if changed:
        raise ValueError("Resume configuration differs: " + ", ".join(changed))


def main():
    args = parse_args()
    check_run_config(args)
    exp = Experiment(args)
    if args.smoke:
        import torch

        # One real update with explicit rating criteria, not a mock loss.
        users = {
            t: "Classify the review rating: very negative 1, negative 2, mixed or neutral 3, positive 4, strongly positive 5. "
            + SUFFIX
            for t in SOURCES
        }
        result, state = exp.distill(exp.initial_state, S0, users, "smoke", args.seed)
        assert result["delta_l2"] > 0 and result["trace"][0]["grad_norm"] > 0
        diagnostics = []
        for task in SOURCES:
            example = exp.val[task][0]
            v = exp.evaluate([example], S0, U0)
            ids = exp.base.encode(S0, U0.replace("{question}", example["question"]))
            with torch.no_grad():
                inp = torch.tensor([ids], device="cuda")
                out = exp.student.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=exp.base.tokenizer.eos_token_id,
                )
            hf_text = exp.base.tokenizer.decode(
                out[0, len(ids) :], skip_special_tokens=True
            )
            diagnostics.append(
                {"task": task, "vllm": v["responses"][0], "transformers": hf_text}
            )
        result["inference_crosscheck"] = diagnostics
        emit("inference_crosscheck", outputs=diagnostics)
        dump(exp.out / "smoke_passed.json", result)
        emit("smoke_passed")
    else:
        exp.run()


if __name__ == "__main__":
    main()
