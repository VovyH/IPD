# 实验指标

选择方法后，再选择 benchmark。IPD 的逐题结果见 [runs/](../runs/README.md)；其他方法保存了从服务器结果提取的指标和来源哈希。

| 方法 | 入口 | 已归档的 benchmark 页面 |
| --- | --- | --- |
| IPD | [ipd/](ipd/README.md) | Review Analysis, Medical, Reasoning, Grounding, CrossNER-AI, Global, IFBench, LiveBench-Math, HotpotQA |
| GEPA | [gepa/](gepa/README.md) | Grounding, Medical, Reasoning, Review Analysis |
| LoRA-SFT | [sft/](sft/README.md) | Review Analysis |
| MetaSPO | [metaspo/](metaspo/README.md) | Grounding, Medical, Reasoning |
| Default | [default/](default/README.md) | Grounding, Medical, Reasoning |

IPD 使用四簇主结果；SFT 的两个预算条件基于原版 Review 协议。GEPA、MetaSPO、Default 的指标从已有最终测试结果提取。
这些页面记录各方法已有实验，比较时应同时核对页内的协议、模型和种子。
Review 的早期 MetaSPO 固定 10UP 结果另见 [历史结果](../docs/RESULTS.md)。

IPD 原文件的来源和 SHA-256 见 [sources.json](sources.json)。其他方法各 benchmark 的 source_metrics.json 保存其服务器来源和 SHA-256。
在项目根目录执行 `python scripts/summarize_benchmarks.py` 可重建指标页。
