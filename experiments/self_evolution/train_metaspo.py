import json, logging, os, random, runpy, sys, types
from types import SimpleNamespace
import yaml
from evaluation_protocol import DualRuntime, metadata, eval_tokens

DOMAIN = None
from data_protocol import WORK, FOLLOW, dataset, dump
from common import emit
from runtime import Runtime
from model import MODEL, load
from writer_context import fit_writer_input
import torch

# Load the same audited task definitions and prompt-search implementation as the paired runs.
shim = types.ModuleType("src.language_model.vllm_model")
shared = None


def runtime():
    global shared
    if shared is None:
        if "METASPO_MEMORY_FRACTION" in os.environ:
            torch.cuda.set_per_process_memory_fraction(
                float(os.environ["METASPO_MEMORY_FRACTION"])
            )
        torch.manual_seed(42)
        cap = eval_tokens(DOMAIN)
        local = Runtime(load().requires_grad_(False), cap)
        if DOMAIN == "global":
            assert torch.cuda.device_count() == 2
            with torch.cuda.device(1):
                remote = Runtime(load().requires_grad_(False), cap)
            shared = DualRuntime(local, remote)
        else:
            shared = local
    return shared


class Handle:
    def __init__(self, model_name, temperature, **kwargs):
        assert model_name == MODEL
        self.temperature = temperature
        self.tokenizer = runtime().tokenizer
        self.model = SimpleNamespace(generate=self.proposals)
        self.params = temperature

    @staticmethod
    def postprocess_output(outputs):
        return [o.outputs[0].text for o in outputs]

    def proposals(self, inputs, params, use_tqdm=False):
        rt = runtime()
        rows = [
            x["prompt_token_ids"]
            if isinstance(x, dict)
            else self.tokenizer.encode(x, add_special_tokens=False)
            for x in inputs
        ]
        counter = rt.left if isinstance(rt, DualRuntime) else rt
        counter.calls += 1
        return rt.complete(
            rows,
            temperature=params,
            max_tokens=1024 if params else eval_tokens(DOMAIN),
            seed=42 + counter.calls if params else None,
        )

    def generate(self, prompt):
        return runtime().generate(prompt)

    def batch_forward_func(self, batch_prompts, use_tqdm=False):
        rt = runtime()
        return self.postprocess_output(
            rt.complete([rt.messages(m) for m in batch_prompts])
        )


shim.VLLM = Handle
sys.modules[shim.__name__] = shim
from src.taskmanager import TaskManager
from src.language_model import agents

# TransferData can import agents before the local backend is installed.
agents.LANGUAGE_MODELS["vllm"] = Handle
assert agents.get_language_model("vllm") is Handle
from src.methods.metaspo.metaspo import MetaSPO
from metaspo_batch_search import activate


def main(domain, check):
    global DOMAIN
    DOMAIN = domain
    data = dataset(domain)
    # TransferData refills some source examples. Construct the reference task's
    # dataloaders from those final rows and check the questions used by MetaSPO.
    for name in data.sources:
        task = data.tasks[name]
        rows = data.train[name]
        task.train_dataset = rows
        task.train_data, task.test_data = task._get_data(
            dict(train=rows, test=task.test_dataset)
        )
        assert list(task.train_data["question"]) == [r["question"] for r in rows]
    TaskManager._prepare_task = lambda manager, task_name: data.tasks[task_name]
    if check:
        print("META CHECK OK", domain, len(data.sources), len(data.targets))
        return
    out = WORK / "runs" / f"metaspo-{domain}"
    out.mkdir(parents=True, exist_ok=False)
    dump(
        out / "config.json",
        dict(
            method="metaspo",
            seed=42,
            domain=domain,
            base_model=MODEL,
            optimizer=MODEL,
            thinking=False,
            iteration=3,
            num_system_candidate=9,
            num_user_candidate=3,
            user_top_k=3,
            source_size=50,
            source_tasks=data.sources,
            target_tasks=data.targets,
            backend="transformers",
            dtype="bfloat16",
        ),
    )
    dump(out / "evaluation_protocol.json", metadata(domain))
    dump(out / "data_manifest.json", data.manifest)
    (out / "tasks.yaml").write_text(
        yaml.safe_dump(
            dict(meta_train_tasks=data.sources, meta_test_tasks=data.targets)
        )
    )
    runtime()
    activate(out)
    emit("meta_start", domain=domain)
    bench = FOLLOW.parent / "single_domain"
    logdir = out / "train"
    sys.argv = [
        "entry.py",
        "train",
        "--method",
        "metaspo",
        "--seed",
        "42",
        "--train_size",
        "50",
        "--test_size",
        "500",
        "--iteration",
        "3",
        "--num_system_candidate",
        "9",
        "--num_user_candidate",
        "3",
        "--user_top_k",
        "3",
        "--task_config_path",
        str(out / "tasks.yaml"),
        "--dataset_dir",
        str(FOLLOW / "datasets"),
        "--log_dir",
        str(logdir),
        "--init_system_prompt_path",
        str(bench / "reference/prompts/default.json"),
        "--base_model_type",
        "vllm",
        "--base_model_name",
        MODEL,
        "--optim_model_type",
        "vllm",
        "--optim_model_name",
        MODEL,
    ]
    runpy.run_path(str(bench / "entry.py"), run_name="__main__")
    system = json.loads((logdir / "bilevel_nodes_0.json").read_text())[
        "optimized_system_prompt"
    ]
    assert system.strip()
    dump(
        out / "selection_locked.json",
        dict(seed=42, system=system, target_used_for_selection=False),
    )
    emit("meta_selected", domain=domain)
    rt = runtime()
    scores = {}
    for name in data.targets:
        rr = data.predict(rt, data.test[name], system)
        scores[name] = rr["accuracy"]
        dump(out / f"heldout_{name}.json", rr)
        dump(out / "scores_partial.json", scores)
        emit("target", task=name, original_U0=rr["accuracy"])
    table = {name: v * 100 for name, v in scores.items() if name != "ner_ai"}
    dump(
        out / "result.json",
        dict(
            seed=42,
            domain=domain,
            method="metaspo",
            scores=scores,
            table2_percent=table,
            avg_percent=sum(table.values()) / len(table),
        ),
    )


if __name__ == "__main__":
    main(sys.argv[1], "--check" in sys.argv)
