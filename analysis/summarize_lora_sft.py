"""Paired, descriptive comparison. Never selects checkpoints using target scores."""

import csv
import json
import random
import statistics
from pathlib import Path

from summarize import metrics

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["electronics", "pet", "sports"]
SEEDS = [42, 43, 44]


def main():
    allrows = []
    details = {}
    budgets = {}
    for seed in SEEDS:
        ipd = json.loads((ROOT / f"runs/matched_seed{seed}/result.json").read_text())
        out = ROOT / f"runs/lora_sft_seed{seed}"
        sft = json.loads((out / "result.json").read_text())
        assert (out / "selection_locked.json").exists()
        assert json.loads((out / "data_manifest.json").read_text()) == json.loads(
            (ROOT / f"runs/matched_seed{seed}/data_manifest.json").read_text()
        )
        budgets[seed] = json.loads((out / "training_budget.json").read_text())
        details[seed] = {}
        for task in TASKS:
            rows = json.loads((ROOT / f"datasets/amazon/{task}.json").read_text())[
                "test"
            ]
            random.Random(42).shuffle(rows)
            gold = [x["answer"] for x in rows[:500]]
            variants = {
                "Default": (ipd["targets"]["initial_original_user"][task], None),
                "IPD": (
                    ipd["targets"]["final_original_user"][task],
                    ipd["targets"]["final_fixed_qwen_users"][task]["details"],
                ),
            }
            for control, label in [
                ("retained_steps", "SFT-retained-steps"),
                ("total_steps_source_selected", "SFT-total-steps"),
            ]:
                x = sft["controls"][control]
                variants[label] = (
                    x["original_user"][task],
                    x["fixed_users"][task]["details"],
                )
            details[seed][task] = {}
            for method, (original, fixed) in variants.items():
                m = metrics(original["predictions"], gold)
                m["paired_vs_ipd"] = {
                    "sft_or_base_correct_ipd_wrong": sum(
                        p == g and q != g
                        for p, q, g in zip(
                            original["predictions"],
                            variants["IPD"][0]["predictions"],
                            gold,
                        )
                    ),
                    "sft_or_base_wrong_ipd_correct": sum(
                        p != g and q == g
                        for p, q, g in zip(
                            original["predictions"],
                            variants["IPD"][0]["predictions"],
                            gold,
                        )
                    ),
                }
                details[seed][task][method] = {"original_user": m}
                allrows.append(
                    {
                        "seed": seed,
                        "task": task,
                        "method": method,
                        "input": "original_U0",
                        "accuracy": m["accuracy"],
                        "macro_f1": m["macro_f1"],
                        "invalid": m["invalid"],
                        "four_star_recall": m["per_class"][4]["recall"],
                    }
                )
                if fixed:
                    ms = [metrics(x["predictions"], gold) for x in fixed]
                    fm = {
                        k: statistics.mean(x[k] for x in ms)
                        for k in ["accuracy", "macro_f1", "invalid"]
                    }
                    fm["four_star_recall"] = statistics.mean(
                        x["per_class"][4]["recall"] for x in ms
                    )
                    details[seed][task][method]["fixed_users"] = fm
                    allrows.append(
                        {
                            "seed": seed,
                            "task": task,
                            "method": method,
                            "input": "fixed_10UP",
                            **fm,
                        }
                    )
    out = ROOT / "results/sft/Qwen3-0.6B/review_analysis/comparison"
    out.mkdir(exist_ok=True)
    with (out / "metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    (out / "details.json").write_text(
        json.dumps({"metrics": details, "budgets": budgets}, indent=2)
    )
    lines = [
        "# 标准 LoRA-SFT 与 IPD 的同数据对照",
        "",
        "两者均使用LoRA；比较的是监督目标与优化流程。没有重跑IPD或MetaSPO。实验设计见 [SFT_PROTOCOL.md](SFT_PROTOCOL.md)。",
        "",
        "## 原始 U0：三个种子分别对三个 target task 取平均",
        "",
        "|seed|方法|Accuracy|macro-F1|4星召回率|",
        "|---|---|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for method in ["Default", "IPD", "SFT-retained-steps", "SFT-total-steps"]:
            rs = [
                r
                for r in allrows
                if r["seed"] == seed
                and r["method"] == method
                and r["input"] == "original_U0"
            ]
            lines.append(
                f"|{seed}|{method}|{100 * statistics.mean(x['accuracy'] for x in rs):.2f}%|{100 * statistics.mean(x['macro_f1'] for x in rs):.2f}%|{100 * statistics.mean(x['four_star_recall'] for x in rs):.2f}%|"
            )
    lines += [
        "",
        "## 三种子平均与变化",
        "",
        "标准差先对每个seed的三个任务取平均，再计算三个seed的样本标准差。它不是测试样本置信区间。",
        "",
        "|输入|方法|Accuracy 均值 ± SD|macro-F1 均值 ± SD|",
        "|---|---|---:|---:|",
    ]
    aggregate = {}
    for inp in ["original_U0", "fixed_10UP"]:
        aggregate[inp] = {}
        for method in ["Default", "IPD", "SFT-retained-steps", "SFT-total-steps"]:
            vals = {k: [] for k in ["accuracy", "macro_f1"]}
            for seed in SEEDS:
                rs = [
                    r
                    for r in allrows
                    if r["seed"] == seed and r["method"] == method and r["input"] == inp
                ]
                if rs:
                    for k in vals:
                        vals[k].append(statistics.mean(r[k] for r in rs))
            if not vals["accuracy"]:
                continue
            aggregate[inp][method] = {
                k: {
                    "mean": statistics.mean(v),
                    "sd": statistics.stdev(v),
                    "seed_values": v,
                }
                for k, v in vals.items()
            }
            a, f = (
                aggregate[inp][method]["accuracy"],
                aggregate[inp][method]["macro_f1"],
            )
            lines.append(
                f"|{inp}|{method}|{100 * a['mean']:.2f} ± {100 * a['sd']:.2f}|{100 * f['mean']:.2f} ± {100 * f['sd']:.2f}|"
            )
    lines += [
        "",
        "## source选择与实际成本",
        "",
        "|seed|SFT保留步数端点|总步数网格分配|SFT总预算最终选择|总训练query次数|训练与source选择秒数|",
        "|---|---:|---|---|---:|---:|",
    ]
    for seed in SEEDS:
        r = json.loads((ROOT / f"runs/lora_sft_seed{seed}/result.json").read_text())
        b = budgets[seed]
        chosen = Path(r["lock"]["source_selected"]["selected_from"]).name
        lines.append(
            f"|{seed}|{r['config']['short_control_steps']}|{r['config']['arm_steps']}|{chosen}|{b['batch_query_presentations']}|{b['optimization_and_selection_seconds']:.1f}|"
        )
    lines += [
        "",
        "## 解释边界",
        "",
        "- 相同保留步数组固定低学习率5e-6和端点，不按target挑模型；总步数组预设三个学习率并仅按source选择。第一组checkpoint复用第二组轨迹，未重复训练。",
        "- 两者每seed都只使用相同200条source数据，额外验证数据为0。source选择复用训练集，会有过拟合风险。",
        "- 总更新数对齐不等于总FLOPs对齐。IPD还有8B搜索、冻结教师forward及学生rollout；SFT直接使用gold answer做交叉熵。",
        "- 固定10UP是同一批500条记录的10种输入，不是10倍独立样本。当前三个训练seed共享相同target集，不能把它们当成4500个独立测试样本。",
        "- 全猜五星的三个任务平均准确率为67.40%。必须同时看macro-F1与逐类召回，不能只看accuracy。",
        "- 本次没有依据SFT的target结果调参，但此前已观察过这些target；仅一个domain、三个seed，不给出普遍显著性结论。",
        "",
        "每个task、每个seed及逐条配对纠错数见 results/sft/Qwen3-0.6B/review_analysis/comparison/metrics.csv 和 details.json。",
    ]
    lines[4:4] = [
        "## 本轮结论",
        "",
        "当前结果不支持IPD整体优于标准LoRA-SFT。相同保留步数的低学习率对照中，IPD平均准确率与macro-F1略高；给SFT相同总更新数并在预设网格内按source选择后，SFT两种评测口径的平均准确率与macro-F1都更高。",
        "",
        "原始U0下，IPD为74.13% accuracy / 42.58% macro-F1，总更新预算SFT为75.11% / 52.76%；固定10UP下分别为65.05% / 28.52%和67.17% / 47.52%。只报告均值差，不将三个seed的结果当作统计显著性证明。",
        "",
        "此前相对Default的巨大准确率提升，大部分也能由普通监督训练复现。现有证据更符合领域适配与评分校准收益；多轮prompt优化的独特价值尚未建立。",
        "",
    ]
    (ROOT / "docs/SFT_COMPARISON.md").write_text("\n".join(lines) + "\n")
    (out / "aggregate.json").write_text(json.dumps(aggregate, indent=2))
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
