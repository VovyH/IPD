# IPD 实验结果

主结果使用四簇选题、Qwen3-0.6B 学生。U₀ 使用默认用户提示，10UP 对固定十条用户提示取平均。表内分数乘以 100。

逐题文件位于 `runs/<bench>/seed<seed>/result.json`。同一种子下的 `random/` 保存随机采样对照。原始文件位置和 SHA-256 见 [来源清单](sources.json)。

| Benchmark | 完整种子 | 四簇 U₀ | 四簇 10UP | 指标或状态 |
| --- | --- | --- | --- | --- |
| [Review Analysis](review_analysis/metrics.md) | 42, 43, 44 | 74.71 | 65.22 | accuracy |
| [Medical](medical/metrics.md) | 42, 43, 44 | 31.78 | 32.59 | accuracy |
| [Reasoning](reasoning/metrics.md) | 42, 43, 44 | 44.86 | 43.45 | accuracy |
| [Grounding](grounding/metrics.md) | 42, 43, 44 | 13.53 | 13.69 | normalized EM |
| [CrossNER-AI](crossner_ai/metrics.md) | 42, 43, 44 | 0.00 | 0.08 | entity micro-F1 |
| [Global](global/metrics.md) | 42, 43, 44 | 31.67 | 29.89 | 五领域宏平均 |
| [IFBench](ifbench/metrics.md) | — | — | — | 已有 seed 42 的搜索记录，尚无最终测试分数。 |
| [LiveBench-Math](livebench_math/metrics.md) | — | — | — | 已有 seed 42 的搜索记录，尚无最终测试分数。 |
| [HotpotQA](hotpotqa/metrics.md) | — | — | — | 本次两台服务器的 IPD 归档中未找到该任务的最终测试结果。 |

每个 benchmark 的指标页同时列出已有对照。Global 的冻结提示评估和 CrossNER-AI 的早期 8B 评估单列。

更新各表可在项目根目录执行 `python scripts/summarize_benchmarks.py`。
