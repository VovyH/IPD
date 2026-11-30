"""Run frozen MetaSPO with deterministic seeds and full prediction logging."""

import os, sys, json, gzip, random, runpy
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
stage = sys.argv.pop(1)
seed = int(sys.argv[sys.argv.index("--seed") + 1])
os.environ["REPRO_SEED"] = str(seed)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
sys.path.insert(0, str(ROOT / "reference"))
from src.language_model.agents import BaseModel, OptimizationModel

original = BaseModel.forward
logdir = Path(sys.argv[sys.argv.index("--log_dir") + 1])
logdir.mkdir(parents=True, exist_ok=True)


def serial(v):
    if hasattr(v, "tolist"):
        return v.tolist()
    return str(v)


def forward(self, batch, cur_prompt, task):
    result = original(self, batch, cur_prompt, task)
    if hasattr(task, "entity_counts"):
        result["entity_metrics"] = task.entity_counts(
            [e["pred"] for e in result["examples"]], batch["answer"]
        )
    payload = {
        "task": task.task_name,
        "split": "train" if batch is task.train_data else "test",
        "seed": seed,
        **result,
    }
    with gzip.open(logdir / "predictions.jsonl.gz", "at") as f:
        f.write(json.dumps(payload, default=serial) + "\n")
    return result


BaseModel.forward = forward
# Narrow, logged repairs of observed serialization mistakes.
original_clean = OptimizationModel._clean_response


def clean(self, optim_response, tag_name):
    if tag_name == "instruction" and "<intstruction>" in optim_response:
        with open(logdir / "format_repairs.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {"repair": "intstruction opening tag", "raw": optim_response}
                )
                + "\n"
            )
        optim_response = optim_response.replace("<intstruction>", "<instruction>")
    return original_clean(self, optim_response, tag_name)


OptimizationModel._clean_response = clean


# Parsing failures are retried, never treated as candidate prompts; keep counts for auditing.
def retry_valid(method):
    def call(self, *a, **kw):
        for attempt in range(3):
            result = method(self, *a, **kw)
            if result and not result.startswith("N/A"):
                if "question" in kw and "{question}" not in result:
                    with open(logdir / "format_repairs.jsonl", "a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "repair": "append missing question placeholder",
                                    "raw": result,
                                }
                            )
                            + "\n"
                        )
                    result += "\n<Question>{question}</Question>"
                return result
            with open(logdir / "generation_retries.jsonl", "a") as f:
                f.write(
                    json.dumps(
                        {
                            "method": method.__name__,
                            "attempt": attempt + 1,
                            "result": result,
                        }
                    )
                    + "\n"
                )
        raise RuntimeError(
            "Optimizer failed to produce a valid tagged prompt after 3 attempts"
        )

    return call


OptimizationModel._optimize_instruction = retry_valid(
    OptimizationModel._optimize_instruction
)
OptimizationModel._optimize_system_prompt = retry_valid(
    OptimizationModel._optimize_system_prompt
)
if "--unseen_gen_up_dir" in sys.argv:
    Path(sys.argv[sys.argv.index("--unseen_gen_up_dir") + 1]).mkdir(
        parents=True, exist_ok=True
    )
try:
    runpy.run_path(
        str(
            ROOT
            / "reference"
            / ("meta_train.py" if stage == "train" else "meta_test.py")
        ),
        run_name="__main__",
    )
except Exception:
    import traceback

    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
