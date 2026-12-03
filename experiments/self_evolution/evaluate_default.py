"""Frozen Qwen3.5-9B / default system and user prompts on the paired held-out sets."""

import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from statistics import mean

from data_protocol import WORK, S0, dataset
from evaluation_protocol import metadata
from runtime import Runtime
from model import MODEL, load
import torch


CONTROL = WORK / "default-u0"
SCOPES = ("review", "bigbench", "medmcqa", "grounding", "global")


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False) + "\n")
    tmp.replace(path)


def check_score(data, task, detail):
    rows = data.test[task]
    assert len(detail["responses"]) == len(rows)
    scored = data.score(task, rows, detail["responses"])
    for key in ("predictions", "correct", "accuracy", "metric"):
        assert scored[key] == detail[key], (task, key)
    return scored


def prepare():
    domains = {scope: dataset(scope) for scope in SCOPES}
    glob = domains["global"]
    tasks, scopes = {}, {}
    for scope, data in domains.items():
        cap = metadata(scope)["answer_tokens"]
        scopes[scope] = []
        for task in data.targets:
            assert data.test[task] == glob.test[task]
            assert data.prompts[task] == glob.prompts[task]
            ids = data.manifest[task]["test"]
            assert ids == glob.manifest[task]["test"]
            key = f"{task}-{cap}"
            tasks[key] = dict(
                task=task,
                tokens=cap,
                count=len(ids),
                user_prompt=data.prompts[task],
                test_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            )
            scopes[scope].append(key)
    plan = dict(model=str(Path(MODEL).resolve()), system=S0, tasks=tasks, scopes=scopes)
    if (CONTROL / "plan.json").exists():
        assert read(CONTROL / "plan.json") == plan
    save(CONTROL / "plan.json", plan)

    for scope, tag in (
        ("review", "initial_original_user"),
        ("bigbench", "original_U0"),
    ):
        root = WORK / "runs" / ("ipd-" + scope)
        if not (root / "result.json").is_file():
            continue
        cfg = read(root / "config.json")
        assert cfg["model"] == MODEL and all(
            cfg[k] == v for k, v in metadata(scope).items()
        )
        assert read(root / "data_manifest.json") == domains[scope].manifest
        result = read(root / "result.json")
        if scope == "bigbench":
            from safetensors.torch import load_file

            a = root / "adapters/initial/adapter_model.safetensors"
            b = root / "adapters/final/adapter_model.safetensors"
            if result["retained_steps"] or not (a.is_file() and b.is_file()):
                continue
            assert (
                hashlib.sha256(a.read_bytes()).digest()
                == hashlib.sha256(b.read_bytes()).digest()
            )
            weights = load_file(str(a))
            assert all("lora_A." in k or "lora_B." in k for k in weights)
            matrices = [v for k, v in weights.items() if "lora_B." in k]
            assert matrices and all(
                torch.count_nonzero(v).item() == 0 for v in matrices
            )
        for key in scopes[scope]:
            task = tasks[key]["task"]
            detail = check_score(domains[scope], task, result["targets"][tag][task])
            save(
                CONTROL / "tasks" / (key + ".json"),
                dict(
                    spec=tasks[key],
                    source=f"runs/ipd-{scope}/result.json#targets/{tag}/{task}",
                    detail=detail,
                ),
            )
    return plan


def publish(plan):
    with (CONTROL / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for scope, keys in plan["scopes"].items():
            folder = WORK / "runs" / ("default-" + scope)
            target = folder / "result.json"
            if target.exists() or any(
                not (CONTROL / "tasks" / (k + ".json")).is_file() for k in keys
            ):
                continue
            scores, sources = {}, {}
            for k in keys:
                record = read(CONTROL / "tasks" / (k + ".json"))
                assert record["spec"] == plan["tasks"][k]
                name = record["spec"]["task"]
                scores[name] = record["detail"]["accuracy"]
                sources[name] = f"default-u0/tasks/{k}.json"
            table = {k: 100 * v for k, v in scores.items() if k != "ner_ai"}
            result = dict(
                method="default",
                domain=scope,
                model=plan["model"],
                seed=42,
                system_prompt=S0,
                user_prompt="original_U0",
                weights="base",
                protocol=metadata(scope),
                predictions=sources,
                scores=scores,
                table2_percent=table,
                avg_percent=mean(table.values()),
            )
            save(target, result)
            print(
                f"Default {scope} 留出 U₀ 宏平均 {result['avg_percent']:.2f}%（{len(table)} 个计入主表的任务），已保存 runs/default-{scope}/result.json。"
            )


def work():
    plan = read(CONTROL / "plan.json")
    data = dataset("global")
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(0.40)
    rt = Runtime(load().requires_grad_(False), 512)
    rt.use_adapter(None)
    assert not rt.enabled
    print(f"Default worker ready on {torch.cuda.get_device_name()}", flush=True)
    # Whole B50 groups always stay intact. Independent tasks may run on different GPUs.
    for key, spec in plan["tasks"].items():
        final = CONTROL / "tasks" / (key + ".json")
        if final.exists():
            continue
        with (CONTROL / (key + ".lock")).open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if final.exists():
                continue
            task = spec["task"]
            rows = data.test[task]
            assert (
                len(rows) == spec["count"] and spec["user_prompt"] == data.prompts[task]
            )
            texts = []
            for i in range(0, len(rows), 50):
                chunk = rows[i : i + 50]
                part = CONTROL / "parts" / key / f"{i:05}.json"
                if part.exists():
                    responses = read(part)
                else:
                    ids = [
                        rt.encode(
                            S0,
                            data.prompts[task].replace("{question}", row["question"]),
                        )
                        for row in chunk
                    ]
                    responses = [
                        o.outputs[0].text
                        for o in rt.complete(ids, max_tokens=spec["tokens"])
                    ]
                    save(part, responses)
                assert len(responses) == len(chunk)
                texts.extend(responses)
                print(f"{key} {len(texts)}/{len(rows)}", flush=True)
            detail = data.score(task, rows, texts)
            save(
                final,
                dict(
                    spec=spec, source="frozen Qwen3.5-9B; LoRA disabled", detail=detail
                ),
            )
            print(f"{key} score {detail['accuracy']:.6f}", flush=True)
            publish(plan)
    publish(plan)


if __name__ == "__main__":
    CONTROL.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "prepare":
        publish(prepare())
    elif sys.argv[1] == "work":
        work()
    else:
        raise ValueError(sys.argv[1])
