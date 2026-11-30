"""Report completed seeds; this script never selects a checkpoint."""

import csv
import json
import random
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["electronics", "pet", "sports"]


def metrics(pred, gold):
    per = {}
    for k in range(1, 6):
        tp = sum(a == b == k for a, b in zip(pred, gold))
        n = gold.count(k)
        m = pred.count(k)
        per[k] = {
            "recall": tp / n if n else 0,
            "f1": 2 * tp / (n + m) if n + m else 0,
            "support": n,
            "predicted": m,
        }
    return {
        "accuracy": sum(a == b for a, b in zip(pred, gold)) / len(gold),
        "macro_f1": sum(v["f1"] for v in per.values()) / 5,
        "invalid": sum(x not in range(1, 6) for x in pred),
        "per_class": per,
    }


def main():
    old = json.loads((ROOT / "analysis/historical_metaspo.json").read_text())
    all_results = {}
    lines = [
        "# IPD 同数据与候选预算复测结果",
        "",
        "仅复跑 IPD；MetaSPO 引用历史结果。不是总计算量匹配实验。",
        "",
        "|种子|任务|初始 U0 accuracy|最终 U0 accuracy|初始 macro-F1|最终 macro-F1|最终10条UP accuracy|最终10条UP macro-F1|全猜5星|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in [42, 43, 44]:
        out = ROOT / f"runs/matched_seed{seed}"
        r = json.loads((out / "result.json").read_text())
        assert (out / "selection_locked.json").exists()
        per = {}
        for task in TASKS:
            rows = json.loads((ROOT / f"datasets/amazon/{task}.json").read_text())[
                "test"
            ]
            random.Random(42).shuffle(rows)
            gold = [x["answer"] for x in rows[:500]]
            a = metrics(
                r["targets"]["initial_original_user"][task]["predictions"], gold
            )
            b = metrics(r["targets"]["final_original_user"][task]["predictions"], gold)
            details = r["targets"]["final_fixed_qwen_users"][task]["details"]
            assert len(details) == 10
            ds = [metrics(x["predictions"], gold) for x in details]
            c = {
                "accuracy": statistics.mean(x["accuracy"] for x in ds),
                "macro_f1": statistics.mean(x["macro_f1"] for x in ds),
            }
            majority = gold.count(5) / len(gold)
            per[task] = {
                "initial": a,
                "final": b,
                "fixed_prompts": c,
                "constant_5": majority,
            }
            lines.append(
                f"|{seed}|{task}|{100 * a['accuracy']:.2f}|{100 * b['accuracy']:.2f}|{100 * a['macro_f1']:.2f}|{100 * b['macro_f1']:.2f}|{100 * c['accuracy']:.2f}|{100 * c['macro_f1']:.2f}|{100 * majority:.2f}|"
            )
        trials = [
            json.loads(p.read_text()) for p in sorted((out / "trials").glob("*.json"))
        ]
        assert all(x["teacher_max_delta"] == 0 for x in trials)
        with (out / "candidate_trajectory.csv").open("w") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "candidate",
                    "source_selection_mean",
                    "beauty",
                    "game",
                    "baby",
                    "office",
                    "gradient_steps",
                ]
            )
            for x in trials:
                w.writerow(
                    [
                        x["name"],
                        x["selection"]["mean"],
                        *(
                            x["selection"]["tasks"][t]
                            for t in ["beauty", "game", "baby", "office"]
                        ),
                        len(x["trace"]),
                    ]
                )
        by_name = {x["name"]: x for x in trials}
        retained = 0
        for h in r["history"]:
            rn = h["round"]
            if h["inner_accepted"]:
                retained += len(by_name[f"r{rn}_inner"]["trace"])
            selected = Path(h["selected_adapter"]).name
            if selected.startswith(f"r{rn}_system"):
                retained += len(by_name[selected]["trace"])
        per["retained_gradient_steps"] = retained
        per["budget"] = r["budget"]
        per["budget"]["hf_source_selection_sequences"] = (1 + len(trials)) * 200
        per["budget"]["gradient_query_presentations"] = (
            sum(len(x["trace"]) for x in trials) * 16
        )
        per["budget"]["candidate_training_seconds"] = sum(x["seconds"] for x in trials)
        per["gradient_steps"] = sum(len(x["trace"]) for x in trials)
        per["final_source_selection"] = r["final_selection"]
        all_results[str(seed)] = per
    lines += [
        "",
        "## 三种子汇总",
        "",
        "|任务|Default固定10UP|历史MetaSPO均值|IPD固定10UP均值±样本标准差|IPD原始U0均值±样本标准差|",
        "|---|---:|---:|---:|---:|",
    ]
    for t in TASKS:
        a = [
            all_results[str(s)][t]["fixed_prompts"]["accuracy"] * 100
            for s in [42, 43, 44]
        ]
        b = [all_results[str(s)][t]["final"]["accuracy"] * 100 for s in [42, 43, 44]]
        ref = (2 * old[t]["qwenup_baseline"] + old[t]["qwenup_seed43"]) / 3
        lines.append(
            f"|{t}|{100 * old[t]['qwenup_baseline']:.2f}|{100 * ref:.2f}|{statistics.mean(a):.2f} ± {statistics.stdev(a):.2f}|{statistics.mean(b):.2f} ± {statistics.stdev(b):.2f}|"
        )
    lines += [
        "",
        "标准差反映三个训练种子的变化，不是测试样本置信区间。所有 source 选择都复用200条训练数据；没有额外验证标签。保持历史 source 子集会保留极短重复评论，详见各run交集审计。额外梯度计算、top1/top3差异及旧target已被观察等限制见README。",
    ]
    lines += [
        "",
        "## 相同10条 user prompt 的直接对比",
        "",
        "|任务|Default|MetaSPO seed43|IPD seed42|IPD seed43|IPD seed44|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    rows = []
    for t in TASKS:
        row = [
            old[t]["qwenup_baseline"],
            old[t]["qwenup_seed43"],
            *(
                all_results[str(k)][t]["fixed_prompts"]["accuracy"]
                for k in [42, 43, 44]
            ),
        ]
        rows.append(row)
        lines.append("|" + t + "|" + "|".join(f"{100 * v:.2f}%" for v in row) + "|")
    lines.append(
        "|平均|"
        + "|".join(
            f"{100 * statistics.mean(row[i] for row in rows):.2f}%" for i in range(5)
        )
        + "|"
    )
    fixed = statistics.mean(
        all_results[str(k)][t]["fixed_prompts"]["accuracy"]
        for k in [42, 43, 44]
        for t in TASKS
    )
    raw = statistics.mean(
        all_results[str(k)][t]["final"]["accuracy"] for k in [42, 43, 44] for t in TASKS
    )
    macro = statistics.mean(
        all_results[str(k)][t]["final"]["macro_f1"] for k in [42, 43, 44] for t in TASKS
    )
    lines += [
        "",
        f"固定10UP整体均值 {100 * fixed:.2f}%；原始U0整体均值 {100 * raw:.2f}%，平均macro-F1 {100 * macro:.2f}%。全猜五星基线为67.40%。应分别判断绝对任务表现与对prompt变化的稳定性。",
        "各轮接受轨迹及最终权重来源见 runs/matched_seed*/history.json 与 analysis/completion_audit.json。",
    ]
    (ROOT / "docs/RESULTS.md").write_text("\n".join(lines) + "\n")
    (ROOT / "analysis/results_summary.json").write_text(
        json.dumps(all_results, indent=2)
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
