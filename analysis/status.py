import json
from pathlib import Path

r = Path(__file__).resolve().parents[1]
for seed in [42, 43, 44]:
    p = r / f"runs/matched_seed{seed}"
    if not p.exists():
        continue
    trials = [json.loads(f.read_text()) for f in (p / "trials").glob("*.json")]
    best = max(trials, key=lambda x: x["selection"]["mean"]) if trials else None
    events = []
    log = r / f"runs/matched_seed{seed}.log"
    for line in log.read_text().splitlines():
        if line.startswith('{"time":'):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    last = events[-1] if events else {}
    item = {
        "seed": seed,
        "complete": (p / "result.json").exists(),
        "latest": {
            k: v
            for k, v in last.items()
            if k
            in [
                "time",
                "event",
                "round",
                "task",
                "candidate",
                "name",
                "step",
                "accuracy",
                "mean",
            ]
        },
        "best_source": None
        if best is None
        else [best["name"], best["selection"]["mean"]],
    }
    print(json.dumps(item))
