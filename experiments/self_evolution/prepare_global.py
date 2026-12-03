import hashlib, json, sys, time
from data_protocol import WORK, S0, dump, dataset
from model import load
from runtime import Runtime
import torch


def main(parity):
    torch.manual_seed(42)
    (WORK / "bootstrap").mkdir(parents=True, exist_ok=True)
    data = dataset("global")
    digest = hashlib.sha256(
        json.dumps(data.manifest, sort_keys=True).encode()
    ).hexdigest()
    rt = Runtime(load())
    for name in data.sources[parity::2]:
        path = WORK / "bootstrap" / f"{name}.json"
        if path.exists():
            continue
        start = time.monotonic()
        result = data.predict(rt, data.train[name], S0, data.prompts[name])
        dump(
            path,
            dict(
                manifest_digest=digest,
                task=name,
                seed=42,
                eval_batch=50,
                model=rt.model.get_base_model().config._name_or_path,
                score=result,
                seconds=time.monotonic() - start,
            ),
        )
        print(
            "baseline50", name, result["accuracy"], time.monotonic() - start, flush=True
        )


if __name__ == "__main__":
    main(int(sys.argv[1]))
