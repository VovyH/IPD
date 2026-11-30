"""JSONL inference: one query string per row, no teacher or optimizer."""

import argparse
import json
import os

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
from pathlib import Path

from prompt_distill.constants import MODEL_ROOT, S0, U0
from prompt_distill.runtime import Runtime
from prompt_distill.scoring import Amazon


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    adapter = Path(args.adapter).resolve()
    assert (adapter / "adapter_config.json").exists(), (
        "Expected a PEFT adapter directory"
    )
    rows = [
        json.loads(s) for s in Path(args.input).read_text().splitlines() if s.strip()
    ]
    for x in rows:
        if (
            set(x) - {"id", "query"}
            or not isinstance(x.get("query"), str)
            or not x["query"].strip()
        ):
            raise ValueError(
                "Each row must contain nonempty query and optional id only"
            )
    model = Runtime(MODEL_ROOT / "Qwen3-0.6B", 0.25, 42, lora=True)
    model.use_adapter(adapter)
    output = Path(args.output)
    if output.exists():
        raise ValueError("Output already exists; choose another path")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            ids = [
                model.encode(S0, U0.replace("{question}", x["query"])) for x in batch
            ]
            if any(len(x) + 64 > 16384 for x in ids):
                raise ValueError("Input exceeds context limit")
            for x, o in zip(batch, model.complete(ids)):
                text = o.outputs[0].text
                rating = Amazon.clean_response(None, text)
                valid = rating in range(1, 6)
                f.write(
                    json.dumps(
                        {
                            "id": x.get("id"),
                            "rating": rating if valid else None,
                            "valid": valid,
                            "response": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
