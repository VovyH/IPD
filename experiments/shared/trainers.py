"""Domain IPD and strictly paired, retained-step LoRA-SFT.

The original IPD round/acceptance/early-stop controller is inherited unchanged.
Only task prompts, scoring, response limit and batch auditing are generalized.
"""

import json
import logging
import random
import time
from pathlib import Path

from experiment_protocol import source_label_count
from common import (
    ANSWER_TOKENS,
    CONTEXT_TOKENS,
    MODELS,
    ROOT,
    S0,
    DomainData,
    Runtime,
    dump,
    emit,
    text_hash,
)
from prompt_distill.prompt_writer import OptimizationModel
from prompt_distill.trainer import Experiment


class DomainExperiment(Experiment):
    def __init__(self, args):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        self.args, self.out = args, Path(args.out).resolve()
        if self.out.exists() and any(self.out.iterdir()):
            raise ValueError(f"Refuse to overwrite run: {self.out}")
        self.out.mkdir(parents=True, exist_ok=True)
        self.data = DomainData(args.domain, args.seed, args.train_size)
        self.data.save_manifest(self.out)
        self.train, self.val, self.test = (
            self.data.train,
            self.data.train,
            self.data.test,
        )
        self.rng = random.Random(args.seed)
        self.history = []
        dump(self.out / "config.json", vars(args))
        self.all_started = time.time()
        emit("loading_models", method=args.method, domain=args.domain, seed=args.seed)
        self.base = Runtime(MODELS / "Qwen3-0.6B", 0.15, args.seed, lora=True)
        if args.method != "sft":
            self.writer_runtime = Runtime(MODELS / "Qwen3-8B", 0.32, args.seed)
            logger = logging.getLogger("optimizer")
            logger.setLevel(logging.INFO)
            logger.addHandler(logging.FileHandler(self.out / "optimizer.log"))
            self.writer = OptimizationModel(self.writer_runtime, logger)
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

        def load(dtype):
            model = AutoModelForCausalLM.from_pretrained(
                str(MODELS / "Qwen3-0.6B"),
                torch_dtype=dtype,
                attn_implementation="sdpa",
            ).cuda()
            model = get_peft_model(model, cfg)
            model.eval()
            return model

        self.student = load(torch.bfloat16)
        if args.method != "sft":
            self.teacher = load(torch.bfloat16)
            self.teacher.requires_grad_(False)
        self.validator = load(torch.float16)
        self.validator.requires_grad_(False)
        if args.method == "sft":
            from peft.utils.save_and_load import load_peft_weights

            self.restore(
                load_peft_weights(str(self.ipd_path / "adapters/initial"), device="cpu")
            )
        self.initial_state = self.state()
        self.initial_path = self.save_adapter("initial")
        self.base.use_adapter(None)
        name = self.data.sources[0]
        rows = self.train[name][:8]
        user = self.data.prompts[name]
        initial = self.evaluate(rows, S0, user)
        self.base.use_adapter(self.initial_path)
        initial_lora = self.evaluate(rows, S0, user)
        assert initial["responses"] == initial_lora["responses"], (
            "Zero LoRA changed inference"
        )
        self.current_path = self.initial_path
        self.current_score = self.validate()
        self.initial_score = self.current_score
        self.optimization_started = time.time()
        emit(
            "initial",
            selection=self.initial_score,
            loading_seconds=time.time() - self.all_started,
        )

    @property
    def ipd_path(self):
        return ROOT / "runs" / self.args.domain / f"ipd_seed{self.args.seed}"

    def evaluate(self, examples, system, user):
        return self.data.predict(self.base, examples, system, user)

    def validate(self):
        import torch
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        set_peft_model_state_dict(
            self.validator, get_peft_model_state_dict(self.student)
        )
        self.validator.eval()
        tok = self.base.tokenizer
        scores = {}
        for task in self.data.sources:
            rows = self.val[task]
            texts = []
            for start in range(0, len(rows), 25):
                chunk = rows[start : start + 25]
                prefixes = [
                    self.base.encode(
                        S0, self.data.prompts[task].replace("{question}", x["question"])
                    )
                    for x in chunk
                ]
                assert max(map(len, prefixes)) + ANSWER_TOKENS <= CONTEXT_TOKENS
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
                    output = self.validator.generate(
                        input_ids=ids,
                        attention_mask=mask,
                        max_new_tokens=ANSWER_TOKENS,
                        do_sample=False,
                        pad_token_id=tok.eos_token_id,
                    )
                texts.extend(
                    tok.batch_decode(output[:, width:], skip_special_tokens=True)
                )
            scores[task] = self.data.score(task, rows, texts)["accuracy"]
        return {"mean": sum(scores.values()) / len(scores), "tasks": scores}

    def wrong_string(self, wrong, system, user, n):
        sample = self.rng.sample(wrong, min(n, len(wrong)))
        return "\n".join(
            f"<Example>\nSystem prompt:\n{system}\n\nUser prompt:\n{user.replace('{question}', e['question'])}\n\nResponse:\n{e['response']}\n\nPrediction:\n{e['prediction']}\n\nThe correct label is :\n{e['label']}\n</Example>"
            for e in sample
        )

    def search_users(self, round_id):
        users, logs = {}, {}
        for task in self.data.sources:
            default = self.data.prompts[task]
            original = self.evaluate(self.train[task], S0, default)
            candidates = [
                {"prompt": default, "score": original["accuracy"], "valid": True}
            ]
            examples = self.wrong_string(
                original["wrong"], S0, default, self.args.user_error_examples
            )
            for k in range(self.args.user_candidates):
                user = self.writer.instruction_writer_agent(S0, default, examples)
                valid = "{question}" in user and "N/A : Format wrong" not in user
                score = (
                    self.evaluate(self.train[task], S0, user)["accuracy"]
                    if valid
                    else -1
                )
                candidates.append({"prompt": user, "score": score, "valid": valid})
                emit(
                    "user_candidate",
                    round=round_id,
                    task=task,
                    candidate=k,
                    score=score,
                )
            users[task] = max(candidates, key=lambda x: x["score"])["prompt"]
            logs[task] = candidates
        dump(self.out / f"round_{round_id}_users.json", logs)
        return users

    def search_systems(self, users, round_id):
        strings = []
        for task in self.data.sources:
            result = self.evaluate(self.train[task], S0, users[task])
            strings.append(
                self.wrong_string(
                    result["wrong"], S0, users[task], self.args.system_error_examples
                )
            )
        self.rng.shuffle(strings)
        candidates = [S0]
        for k in range(self.args.system_candidates):
            system = self.writer.system_writer_agent(S0, "\n".join(strings))
            valid = bool(system.strip()) and "N/A : Format wrong" not in system
            if valid and system not in candidates:
                candidates.append(system)
            emit("system_candidate", round=round_id, candidate=k, valid=valid)
        dump(self.out / f"round_{round_id}_systems.json", candidates)
        return candidates

    def test_final(self):
        # Inherited run() writes selection_locked.json before reaching here.
        optimization_seconds = time.time() - self.optimization_started
        blocks = retained_blocks(self.out)
        total_steps = sum(
            len(json.loads(p.read_text())["trace"])
            for p in (self.out / "trials").glob("*.json")
        )
        retained_steps = sum(len(x["trace"]) for x in blocks)
        dump(
            self.out / "training_budget.json",
            {
                "retained_steps": retained_steps,
                "total_steps": total_steps,
                "source_labels": source_label_count(self),
                "retained_blocks": [x["name"] for x in blocks],
                "optimization_seconds": optimization_seconds,
                "writer_usage": self.writer_runtime.usage,
                "answerer_usage_optimization": dict(self.base.usage),
            },
        )
        self.base.use_adapter(self.final_path)
        start = time.time()
        targets = self.data.evaluate_targets(self.base, self.out)
        dump(
            self.out / "result.json",
            {
                "method": "ipd",
                "domain": self.args.domain,
                "seed": self.args.seed,
                "initial_selection": self.initial_score,
                "final_selection": self.current_score,
                "history": self.history,
                "targets": targets,
                "retained_steps": retained_steps,
                "total_steps": total_steps,
                "optimization_seconds": optimization_seconds,
                "target_eval_seconds": time.time() - start,
                "total_seconds": time.time() - self.all_started,
            },
        )
        emit(
            "complete",
            method="ipd",
            retained_steps=retained_steps,
            total_steps=total_steps,
        )

    def distill(self, start_state, system, users, name, block_seed):
        import torch
        from peft import get_peft_model_state_dict

        batch_history = []
        self.restore(start_state)
        self.restore(start_state, self.teacher)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.student.eval()
        if system == S0 and all(
            (users[t] == self.data.prompts[t] for t in self.data.sources)
        ):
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
                "batches": batch_history,
                "teacher_system": system,
                "teacher_users": users,
                "skipped_identical_context": True,
            }
            dump(self.out / "trials" / f"{name}.json", result)
            emit("candidate_noop", name=name, selection=validation)
            return (result, {k: v.clone() for (k, v) in start_state.items()})
        params = [p for p in self.student.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=self.args.lr, weight_decay=0)
        from experiment_protocol import batch_schedule
        batches = batch_schedule(self, S0, {task: self.data.prompts[task] for task in self.data.sources}, block_seed)
        trace = []
        start = time.time()
        for step in range(self.args.steps):
            live = self.save_adapter("live")
            self.base.use_adapter(live)
            batch = batches[step]
            batch_history.append(
                [
                    {"task": t, "question_sha256": text_hash(e["question"])}
                    for t, e in batch
                ]
            )
            student_prefixes = [
                self.base.encode(
                    S0, self.data.prompts[t].replace("{question}", e["question"])
                )
                for (t, e) in batch
            ]
            rollouts = self.base.complete(
                student_prefixes,
                temperature=1,
                max_tokens=ANSWER_TOKENS,
                seed=block_seed + step,
            )
            optimizer.zero_grad(set_to_none=True)
            (losses, lengths) = ([], [])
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
            if not 0 <= grad < float("inf"):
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
            (
                (teacher_state[k].detach().cpu().float() - start_state[k].float())
                .abs()
                .max()
                .item()
                for k in start_state
            )
        )
        assert teacher_delta == 0, "Teacher parameters changed during distillation"
        delta = (
            sum(
                (
                    (state[k].float() - start_state[k].float()).square().sum().item()
                    for k in state
                )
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
            "batches": batch_history,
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
        return (result, state)


def retained_blocks(out):
    out = Path(out)
    blocks = []
    for h in json.loads((out / "history.json").read_text()):
        r = h["round"]
        if h["inner_accepted"]:
            blocks.append(json.loads((out / f"trials/r{r}_inner.json").read_text()))
        name = Path(h["selected_adapter"]).name
        if name.startswith(f"r{r}_system"):
            blocks.append(json.loads((out / "trials" / f"{name}.json").read_text()))
    return blocks


class PairedSFT(DomainExperiment):
    def train_sft(self):
        import torch
        from torch.nn import functional as F

        blocks = retained_blocks(self.ipd_path)
        assert self.data.manifest == json.loads(
            (self.ipd_path / "data_manifest.json").read_text()
        )
        budget = json.loads((self.ipd_path / "training_budget.json").read_text())
        expected_steps = budget["retained_steps"]
        optimizer = torch.optim.AdamW(
            [p for p in self.student.parameters() if p.requires_grad],
            lr=self.args.lr,
            weight_decay=0,
        )
        tok = self.base.tokenizer
        trace = []
        batch_log = []
        for block in blocks:
            assert len(block["trace"]) == len(block["batches"])
            for samples in block["batches"]:
                batch = [
                    self.data.by_hash[(x["task"], x["question_sha256"])]
                    for x in samples
                ]
                assert len(batch) == self.args.batch_size
                optimizer.zero_grad(set_to_none=True)
                losses = []
                tokens = 0
                for row in batch:
                    prefix = self.base.encode(
                        S0,
                        self.data.prompts[row["task"]].replace(
                            "{question}", row["question"]
                        ),
                    )
                    gold = (
                        row["answer"][0]
                        if isinstance(row["answer"], list)
                        else row["answer"]
                    )
                    answer = (
                        str(gold)
                        if self.args.domain == "grounding"
                        else f"<answer>{gold}</answer>"
                    )
                    response = tok.encode(answer, add_special_tokens=False) + [
                        tok.eos_token_id
                    ]
                    assert len(prefix) + len(response) <= CONTEXT_TOKENS
                    ids = torch.tensor([prefix + response], device="cuda")
                    pos = torch.arange(
                        len(prefix) - 1, len(prefix) + len(response) - 1, device="cuda"
                    )
                    logits = (
                        self.student(input_ids=ids, logits_to_keep=pos, use_cache=False)
                        .logits[0]
                        .float()
                    )
                    loss = F.cross_entropy(
                        logits, torch.tensor(response, device="cuda")
                    )
                    assert torch.isfinite(loss)
                    (loss / len(batch)).backward()
                    losses.append(loss.item())
                    tokens += len(response)
                grad = float(
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
                )
                assert 0 <= grad < float("inf")
                optimizer.step()
                trace.append(
                    {
                        "step": len(trace) + 1,
                        "loss": sum(losses) / len(losses),
                        "grad_norm": grad,
                        "supervised_tokens": tokens,
                        "paired_ipd_block": block["name"],
                    }
                )
                batch_log.append(samples)
                emit("sft_step", **trace[-1])
                dump(self.out / "training_trace.json", trace)
        assert len(trace) == expected_steps
        self.final_path = self.save_adapter("final")
        selection = self.validate()
        optimization_seconds = time.time() - self.optimization_started
        dump(self.out / "batch_manifest.json", batch_log)
        dump(
            self.out / "selection_locked.json",
            {
                "adapter": self.final_path,
                "selection": selection,
                "target_used_for_selection": False,
                "selection_rule": "fixed endpoint at IPD retained steps; no target or intermediate checkpoint selection",
            },
        )
        dump(
            self.out / "training_budget.json",
            {
                "gradient_steps": len(trace),
                "ipd_retained_steps": expected_steps,
                "source_labels": source_label_count(self),
                "same_initial_adapter": str(self.ipd_path / "adapters/initial"),
                "same_batch_order": True,
                "lr": self.args.lr,
                "r": 16,
                "alpha": 32,
            },
        )
        self.base.use_adapter(self.final_path)
        start = time.time()
        targets = self.data.evaluate_targets(self.base, self.out)
        dump(
            self.out / "result.json",
            {
                "method": "sft",
                "domain": self.args.domain,
                "seed": self.args.seed,
                "final_selection": selection,
                "targets": targets,
                "steps": len(trace),
                "optimization_seconds": optimization_seconds,
                "target_eval_seconds": time.time() - start,
                "total_seconds": time.time() - self.all_started,
            },
        )
        emit("complete", method="sft", steps=len(trace))
