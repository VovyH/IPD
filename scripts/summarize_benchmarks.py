"""Build the IPD benchmark scorecards from runs/<benchmark>/seed*/result.json."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
TASKS = {
    "review_analysis": ("electronics", "pet", "sports"),
    "medical": ("dental", "anatomy", "surgery", "pediatrics"),
    "reasoning": ("object_counting", "reasoning_colored_objects", "epistemic"),
    "grounding": ("natural_questions", "web_qa"),
    "crossner_ai": ("ner_ai",),
}
NAMES = dict(review_analysis="Review Analysis", medical="Medical", reasoning="Reasoning",
             grounding="Grounding", crossner_ai="CrossNER-AI", global_="Global",
             ifbench="IFBench", livebench_math="LiveBench-Math", hotpotqa="HotpotQA")
NAMES["global"] = NAMES.pop("global_")
UNITS = dict.fromkeys(TASKS, "accuracy")
UNITS.update(grounding="normalized EM", crossner_ai="entity micro-F1")


def read(path):
    return json.loads(path.read_bytes())


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def scorecard(bench, variant, seed, targets, source=None):
    if "original_U0" in targets:
        u0, fixed, metric = targets["original_U0"], targets["fixed_10UP"], "accuracy"
    elif "final_original_user" in targets:
        u0, fixed, metric = targets["final_original_user"], targets["final_fixed_qwen_users"], "mean"
    else:
        u0, fixed, metric = targets["original_user"], targets["fixed_users"], "mean"
    domains = TASKS if bench == "global" else {bench: TASKS[bench]}
    expected = {t for tasks in domains.values() for t in tasks}
    if set(u0) != expected or set(fixed) != expected:
        raise ValueError(f"Unexpected targets in {bench}/{seed}/{variant}")
    tasks = {t: {"metric": UNITS[d], "U0": 100*u0[t]["accuracy"], "fixed_10UP": 100*fixed[t][metric]}
             for d,names in domains.items() for t in names}
    domain_scores = {d: {k: mean(tasks[t][k] for t in names) for k in ("U0","fixed_10UP")}
                     for d,names in domains.items()}
    overall = {k: mean(d[k] for d in domain_scores.values()) for k in ("U0","fixed_10UP")}
    row = dict(seed=seed, variant=variant, target=overall, domains=domain_scores, tasks=tasks)
    if source is not None:
        row["source_selection"] = 100*source["mean"]
    return row


def as_table(header, rows):
    return ["| "+" | ".join(header)+" |", "| "+" | ".join(["---"]*len(header))+" |",
            *["| "+" | ".join(map(str,r))+" |" for r in rows]]


def main():
    index = ["# IPD 实验结果", "",
             "主结果使用四簇选题、Qwen3-0.6B 学生。U₀ 使用默认用户提示，10UP 对固定十条用户提示取平均。表内分数乘以 100。", "",
             "逐题文件位于 `runs/<bench>/seed<seed>/result.json`。同一种子下的 `random/` 保存随机采样对照。原始文件位置和 SHA-256 见 [来源清单](sources.json)。", ""]
    entries = []
    for bench in [*TASKS, "global", "ifbench", "livebench_math", "hotpotqa"]:
        runs = ROOT/"runs"/bench
        dest = ROOT/"results"/bench
        rows, extra, partial = [], {}, []
        for directory in sorted(runs.glob("seed[0-9]*")):
            seed = int(directory.name[4:])
            for variant,folder in [("四簇",directory),("随机",directory/"random")]:
                f = folder/"result.json"
                if f.exists():
                    d = read(f)
                    rows.append(scorecard(bench,variant,seed,d["targets"],d.get("final_selection")))
            sft = directory/"lora_sft/result.json"
            if sft.exists():
                for arm, targets in read(sft)["controls"].items():
                    rows.append(scorecard(bench,"LoRA-SFT/"+arm,seed,targets))
            paper = directory/"paper_8b/result.json"
            if paper.exists():
                d = read(paper)
                extra.setdefault("paper_8b", {})[seed] = {
                    "micro_f1":100*d["micro_f1"], "precision":100*d["precision"], "recall":100*d["recall"],
                    **{k:d[k] for k in ("tp","fp","fn","invalid_count")}}
            frozen = directory/"frozen_u0/result.json"
            if frozen.exists():
                scores = {}
                for arm, v in read(frozen).items():
                    scores[arm] = dict(prompt=v["origin"][0], source=100*v["validation"],
                                       domains={k:100*x for k,x in v["domains"].items()})
                extra.setdefault("frozen_u0", {})[seed] = scores
            if (directory/"evaluations.jsonl").exists() and not (directory/"result.json").exists():
                partial.append(seed)
        title = NAMES[bench]
        page = [f"# {title}", "", "[返回实验总表](../README.md)", ""]
        if not rows:
            status = ("已有 seed "+", ".join(map(str,partial))+" 的搜索记录，尚无最终测试分数。" if partial
                      else "本次两台服务器的 IPD 归档中未找到该任务的最终测试结果。")
            page.append(status)
            entries.append([f"[{title}]({bench}/metrics.md)", "—", "—", "—", status])
        else:
            page += ["指标为百分制。同一领域内对子任务等权平均，再对种子等权平均。Global 主表对五个领域等权平均；去掉 CrossNER-AI 的四领域均值另列。"
                     if bench=="global" else f"目标指标为 {UNITS[bench]}，按子任务和种子分别等权平均，单位为百分制。", "",
                     "## 各种子与平均分", ""]
            table = []
            for variant in dict.fromkeys(r["variant"] for r in rows):
                group = [r for r in rows if r["variant"]==variant]
                for r in group:
                    table.append([variant,r["seed"],f'{r["target"]["U0"]:.2f}',f'{r["target"]["fixed_10UP"]:.2f}',
                                  f'{r["source_selection"]:.2f}' if "source_selection" in r else "—"])
                avg = [f'{mean(r["target"][k] for r in group):.2f}' for k in ("U0","fixed_10UP")]
                table.append([variant,"平均",*avg,f'{mean(r["source_selection"] for r in group):.2f}' if all("source_selection" in r for r in group) else "—"])
                if variant=="四簇":
                    entries.append([f"[{title}]({bench}/metrics.md)",", ".join(str(r["seed"]) for r in group),*avg,
                                    "五领域宏平均" if bench=="global" else UNITS[bench]])
            page += as_table(["实验","种子","目标 U₀","目标 10UP","源任务选择分数"], table)
            page += ["","逐任务及逐领域分数见 [metrics.json](metrics.json)。"]
        if bench=="global" and rows:
            page += ["","## Global 按领域汇总","","下表为四簇模型的三个种子均值。",""]
            g=[r for r in rows if r["variant"]=="四簇"]
            ds=lambda domain,k: mean(r["domains"][domain][k] for r in g)
            items=[[NAMES[d],*[f"{ds(d,k):.2f}" for k in ("U0","fixed_10UP")]] for d in TASKS]
            items.append(["四领域平均（不含 CrossNER-AI）",*[f"{mean(ds(d,k) for d in TASKS if d!='crossner_ai'):.2f}" for k in ("U0","fixed_10UP")]])
            page += as_table(["领域","U₀","10UP"],items)
        if "frozen_u0" in extra:
            page += ["","## 冻结原始 0.6B 的提示评估","","固定 U₀，先按源验证题选提示，再评估目标任务。",""]
            table=[]
            for seed, arms in extra["frozen_u0"].items():
                for name,s in arms.items():
                    d=s["domains"]
                    table.append([seed,name,s["prompt"],f'{s["source"]:.2f}',f'{mean(v for k,v in d.items() if k!="ner"):.2f}',f'{mean(d.values()):.2f}'])
            page+=as_table(["种子","选择规则","提示","源验证","目标四领域","目标五领域"],table)
        if "paper_8b" in extra:
            page+=["","## 早期 Qwen3-8B 实验","",*as_table(["种子","实体 micro-F1","Precision","Recall"],
                 [[s,*[f"{v[k]:.2f}" for k in ("micro_f1","precision","recall")]] for s,v in extra["paper_8b"].items()])]
        save(dest/"metrics.md","\n".join(page)+"\n")
        save(dest/"metrics.json",json.dumps(dict(benchmark=bench,units="percent (counts are integers)",runs=rows,
             other_evaluations=extra,partial_seeds=partial),ensure_ascii=False,indent=2)+"\n")
    index += as_table(["Benchmark","完整种子","四簇 U₀","四簇 10UP","指标或状态"],entries)
    index+=["","每个 benchmark 的指标页同时列出已有对照。Global 的冻结提示评估和 CrossNER-AI 的早期 8B 评估单列。","",
            "更新各表可在项目根目录执行 `python scripts/summarize_benchmarks.py`。"]
    save(ROOT/"results/README.md","\n".join(index)+"\n")


if __name__=="__main__":
    main()
