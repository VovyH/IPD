"""Rebuild results/<method>/<model>/<benchmark> from saved runs and imported metrics."""
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.benchmark_metrics import NAMES, TASKS, UNITS, as_table, read, save, scorecard

MODEL = "Qwen3-0.6B"
BENCHMARKS = [*TASKS, "global", "hotpotqa"]
METHODS = {"ipd": "IPD", "gepa": "GEPA", "sft": "LoRA-SFT",
           "metaspo": "MetaSPO", "default": "Default"}


def collect_ipd(bench):
    rows, sft_rows, extra, partial = [], [], {}, []
    for directory in sorted((ROOT/"results"/"ipd"/MODEL/bench/"runs").glob("seed[0-9]*")):
        seed = int(directory.name[4:])
        for variant, folder in [("四簇", directory), ("随机", directory/"random")]:
            file = folder/"result.json"
            if file.exists():
                data = read(file)
                rows.append(scorecard(bench, variant, seed, data["targets"], data.get("final_selection")))
        file = ROOT/"results"/"sft"/MODEL/bench/"runs"/directory.name/"result.json"
        if file.exists():
            for arm, targets in read(file)["controls"].items():
                sft_rows.append(scorecard(bench, arm, seed, targets))
        file = directory/"frozen_u0/result.json"
        if file.exists():
            extra.setdefault("frozen_u0", {})[seed] = {
                arm: dict(prompt=v["origin"][0], source=100*v["validation"],
                          domains={k: 100*x for k, x in v["domains"].items()})
                for arm, v in read(file).items()}
        if (directory/"evaluations.jsonl").exists() and not (directory/"result.json").exists():
            partial.append(seed)
    return rows, sft_rows, extra, partial


def render_page(method, bench, rows, extra, partial):
    page = [f"# {METHODS[method]} · {NAMES[bench]}", "",
            "[返回方法目录](../README.md) · [返回全部结果](../../../README.md)", "",
            "分数使用百分制。先对子任务等权平均，再对种子等权平均。Global 对五个领域等权平均。",
            "U₀ 使用默认用户提示；10UP 对固定十条用户提示取平均。源任务选择分数来自训练中的选择步骤。", ""]
    if rows:
        table = []
        for variant in dict.fromkeys(row["variant"] for row in rows):
            group = [row for row in rows if row["variant"] == variant]
            for row in group:
                source = row.get("source_selection")
                table.append([variant, row["seed"], f'{row["target"]["U0"]:.2f}',
                              f'{row["target"]["fixed_10UP"]:.2f}',
                              "—" if source is None else f"{source:.2f}"])
            table.append([variant, "平均",
                          *[f'{mean(row["target"][key] for row in group):.2f}'
                            for key in ("U0", "fixed_10UP")], "—"])
        page += as_table(["实验", "种子", "目标 U₀", "目标 10UP", "源任务选择"], table)
    else:
        status = ("已有种子 " + ", ".join(map(str, partial)) + " 的搜索记录，尚无最终测试分数。"
                  if partial else "当前归档未找到最终测试结果。")
        page.append(status)
    if bench == "global" and rows:
        group = [row for row in rows if row["variant"] == "四簇"]
        domain_rows = [[NAMES[d], *[f'{mean(row["domains"][d][k] for row in group):.2f}'
                       for k in ("U0", "fixed_10UP")]] for d in TASKS]
        domain_rows.append(["四领域平均（不含 CrossNER-AI）",
                            *[f'{mean(row["domains"][d][k] for row in group for d in TASKS if d != "crossner_ai"):.2f}'
                              for k in ("U0", "fixed_10UP")]])
        page += ["", "## Global 按领域汇总", "",
                 *as_table(["领域", "U₀", "10UP"], domain_rows)]
    if "frozen_u0" in extra:
        table = []
        for seed, arms in extra["frozen_u0"].items():
            for name, scores in arms.items():
                domains = scores["domains"]
                table.append([seed, name, scores["prompt"], f'{scores["source"]:.2f}',
                              f'{mean(v for k, v in domains.items() if k != "ner"):.2f}',
                              f'{mean(domains.values()):.2f}'])
        page += ["", "## 冻结原始 0.6B 的提示评估", "",
                 "固定 U₀，先按源验证题选提示，再评估目标任务。", "",
                 *as_table(["种子", "选择规则", "提示", "源验证", "目标四领域", "目标五领域"], table)]
    page += ["", "逐任务及逐领域分数见 [metrics.json](metrics.json)。"]
    if method == "sft":
        page += ["", "retained_steps 匹配最终保留参数路径的更新步数。total_steps_source_selected 匹配全部候选消耗的更新总数，并按源任务选择。",
                 "本组对照使用原版随机采样的 Review IPD 协议。历史跨方法比较、macro-F1 和预算记录见 [comparison/](comparison/)。"]
    return "\n".join(page) + "\n"


def main():
    collected = {}
    for bench in BENCHMARKS:
        rows, sft_rows, extra, partial = collect_ipd(bench)
        collected["ipd", bench] = (rows, extra, partial)
        if sft_rows:
            collected["sft", bench] = (sft_rows, {}, [])
    for method in ("gepa", "metaspo", "default"):
        for file in sorted((ROOT/"results"/method/MODEL).glob("*/source_metrics.json")):
            records = read(file)
            bench = file.parent.name
            rows = [dict(scorecard(bench, METHODS[method], item["seed"], item["targets"]),
                         source=item["source"]) for item in records]
            collected[method, bench] = (rows, {}, [])
    method_pages = {}
    for (method, bench), (rows, extra, partial) in collected.items():
        dest = ROOT/"results"/method/MODEL/bench
        save(dest/"metrics.json", json.dumps(dict(
            method=method, benchmark=bench, units="percent (counts are integers)",
            runs=rows, other_evaluations=extra, partial_seeds=partial),
            ensure_ascii=False, indent=2)+"\n")
        save(dest/"metrics.md", render_page(method, bench, rows, extra, partial))
        main_rows = [row for row in rows if method != "ipd" or row["variant"] == "四簇"]
        variants = list(dict.fromkeys(row["variant"] for row in main_rows)) or ["未完成"]
        for variant in variants:
            group = [row for row in main_rows if row["variant"] == variant]
            scores = ([f'{mean(row["target"][key] for row in group):.2f}' for key in ("U0", "fixed_10UP")]
                      if group else ["—", "—"])
            method_pages.setdefault(method, []).append([
                f"[{NAMES[bench]}]({bench}/metrics.md)",
                ", ".join(str(seed) for seed in sorted({row["seed"] for row in group})),
                *scores, variant])
    for method, name in METHODS.items():
        page = [f"# {name} · {MODEL}", "", "[返回全部方法](../../README.md)", ""]
        if method == "ipd":
            page += ["此处主表使用四簇 IPD，单领域各页另列随机采样对照。",
                     "Global 含五领域训练，冻结模型诊断在 Global 页单列。", ""]
        if method == "sft":
            page += ["两个预算条件分别报告，各自的均值见下表。", ""]
        page += as_table(["Benchmark", "完整种子", "U₀", "10UP", "实验条件"], method_pages.get(method, []))
        if method == "metaspo":
            page += ["", "[Global 三个种子的搜索记录与留出集分数](global/README.md) · [Review Analysis 三种子结果](review_analysis/README.md)"]
        if method in {"ipd", "metaspo", "gepa", "default"}:
            page += ["", "[Table 2 各子集的默认提示结果](table2.json)"]
        save(ROOT/"results"/method/MODEL/"README.md", "\n".join(page)+"\n")
if __name__ == "__main__":
    main()
