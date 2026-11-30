"""Single-domain command entry point. All execution is inside wuyuhang_gpu0346."""

import argparse
import json
import logging
import random
import time
from common import DOMAINS, MODELS, ROOT, S0, DomainData, Runtime, dump, emit


def ensure_target_prompts(data, writer, out):
    """Reuse frozen prompts; generate missing ones from target TRAIN examples only."""
    from src.language_model.agents import OptimizationModel

    agent = OptimizationModel.__new__(OptimizationModel)
    agent.optim_model = writer
    agent.logger = logging.getLogger("target_prompt_writer")
    agent.logger.setLevel(logging.INFO)
    agent.logger.addHandler(logging.FileHandler(out / "target_prompt_generation.log"))
    rng = random.Random(42)
    for name in data.targets:
        p = ROOT / "evaluation_prompts" / data.domain / f"up_for_unseen_gen_{name}.json"
        if p.exists():
            prompts = json.loads(p.read_text())
            assert len(prompts) >= 10 and all("{question}" in x for x in prompts[:10])
            continue
        task = data.tasks[name]
        prompts = []
        audit = []
        # Mirrors MetaSPO Analyser._get_example_ape: 10 demonstrations per prompt.
        for index in range(10):
            indices = rng.sample(range(len(task.train_dataset)), 10)
            demo = []
            for i in indices:
                row = task.train_dataset[i]
                answer = row.get("answer", row.get("answers"))
                if isinstance(answer, list):
                    answer = ", ".join(answer)
                demo.append(f"Input :\n{row['question']}\nOutput :\n{answer}\n")
            for attempt in range(3):
                instruction = agent.instruction_ape_generation_agent("\n".join(demo))
                if instruction and not instruction.startswith("N/A"):
                    break
            else:
                raise RuntimeError(f"Target prompt generation failed: {name}/{index}")
            prompts.append(instruction + task.suffix_prompt)
            audit.append(
                {"prompt": index, "train_indices": indices, "target_test_used": False}
            )
        dump(p, prompts)
        dump(out / f"{name}_prompt_generation_audit.json", audit)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument(
        "--method",
        choices=["baseline", "metaspo_eval", "ipd", "sft", "gepa", "smoke"],
        required=True,
    )
    p.add_argument("--seed", type=int, choices=[42, 43, 44], default=42)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--distill-steps", "--steps", dest="steps", type=int, default=10)
    p.add_argument("--user-error-examples", type=int, default=3)
    p.add_argument("--system-error-examples", type=int, default=2)
    p.add_argument("--user-candidates", type=int, default=3)
    p.add_argument("--system-candidates", type=int, default=9)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--train-size", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-6)
    a = p.parse_args()
    a.early_stop = True
    a.resume = False
    assert a.batch_size % 4 == 0 and 0 < a.batch_size // 4 <= a.train_size
    assert (
        a.steps > 0
        and a.rounds > 0
        and min(
            a.user_error_examples,
            a.system_error_examples,
            a.user_candidates,
            a.system_candidates,
        )
        >= 0
    )
    name = "baseline" if a.method == "baseline" else f"{a.method}_seed{a.seed}"
    out = ROOT / "runs" / a.domain / name
    a.out = str(out)
    if a.method in ["ipd", "sft", "smoke"]:
        from trainers import DomainExperiment, PairedSFT

        if a.method == "smoke":
            a.steps = 1
            a.batch_size = 4
        exp = PairedSFT(a) if a.method == "sft" else DomainExperiment(a)
        if a.method == "ipd":
            exp.run()
        elif a.method == "sft":
            exp.train_sft()
        else:
            users = {
                t: "Read carefully and give the correct answer. " + exp.data.prompts[t]
                for t in exp.data.sources
            }
            result, _ = exp.distill(exp.initial_state, S0, users, "smoke", a.seed + 100)
            assert (
                len(result["trace"]) == 1
                and result["delta_l2"] > 0
                and result["teacher_max_delta"] == 0
                and result["trace"][0]["grad_norm"] > 0
            )
            dump(out / "result.json", result)
            emit("smoke_passed", domain=a.domain)
        return
    if out.exists():
        raise ValueError(f"Refuse to overwrite {out}")
    out.mkdir(parents=True)
    data = DomainData(a.domain, a.seed, a.train_size)
    data.save_manifest(out)
    dump(out / "config.json", vars(a))
    if a.method == "gepa":
        from gepa_baseline import run_gepa

        run_gepa(a, data, out)
        return
    start = time.time()
    base = Runtime(MODELS / "Qwen3-0.6B", 0.15, a.seed)
    if a.method == "baseline":
        if any(
            not (
                ROOT / "evaluation_prompts" / a.domain / f"up_for_unseen_gen_{t}.json"
            ).exists()
            for t in data.targets
        ):
            writer = Runtime(MODELS / "Qwen3-8B", 0.32, 42)
            ensure_target_prompts(data, writer, out)
        system = S0
    else:
        source = (
            ROOT / "runs" / a.domain / f"metaspo_seed{a.seed}" / "bilevel_nodes_0.json"
        )
        system = json.loads(source.read_text())["optimized_system_prompt"]
        data.save_manifest(source.parent)
    dump(
        out / "selection_locked.json",
        {
            "system_prompt": system,
            "target_used_for_selection": False,
            "method": a.method,
            "seed": a.seed,
        },
    )
    evalstart = time.time()
    targets = data.evaluate_targets(base, out, system)
    dump(
        out / "result.json",
        {
            "method": a.method,
            "domain": a.domain,
            "seed": a.seed,
            "targets": targets,
            "target_eval_seconds": time.time() - evalstart,
            "total_seconds": time.time() - start,
        },
    )
    emit("complete", method=a.method, domain=a.domain)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Do not wait on vLLM multiprocessing finalizers after a fatal exception.
        # The worker owns this process group and reaps its GPU children.
        import os
        import sys
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
