# LoRA-SFT · Review Analysis

[返回方法目录](../README.md) · [返回全部结果](../../../README.md)

分数使用百分制。先对子任务等权平均，再对种子等权平均。Global 对五个领域等权平均。
U₀ 使用默认用户提示；10UP 对固定十条用户提示取平均。源任务选择分数来自训练中的选择步骤。

| 实验 | 种子 | 目标 U₀ | 目标 10UP | 源任务选择 |
| --- | --- | --- | --- | --- |
| retained_steps | 42 | 72.33 | 67.33 | — |
| retained_steps | 43 | 73.40 | 67.13 | — |
| retained_steps | 44 | 74.27 | 63.15 | — |
| retained_steps | 平均 | 73.33 | 65.87 | — |
| total_steps_source_selected | 42 | 75.87 | 70.19 | — |
| total_steps_source_selected | 43 | 72.27 | 64.25 | — |
| total_steps_source_selected | 44 | 77.20 | 67.08 | — |
| total_steps_source_selected | 平均 | 75.11 | 67.17 | — |

逐任务及逐领域分数见 [metrics.json](metrics.json)。

retained_steps 匹配最终保留参数路径的更新步数。total_steps_source_selected 匹配全部候选消耗的更新总数，并按源任务选择。
本组对照使用原版随机采样的 Review IPD 协议。历史跨方法比较、macro-F1 和预算记录见 [comparison/](comparison/)。
