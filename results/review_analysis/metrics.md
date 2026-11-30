# Review Analysis

[返回实验总表](../README.md)

目标指标为 accuracy，按子任务和种子分别等权平均，单位为百分制。

## 各种子与平均分

| 实验 | 种子 | 目标 U₀ | 目标 10UP | 源任务选择分数 |
| --- | --- | --- | --- | --- |
| 四簇 | 42 | 74.93 | 66.19 | 72.00 |
| 四簇 | 43 | 75.13 | 65.41 | 73.50 |
| 四簇 | 44 | 74.07 | 64.07 | 73.00 |
| 四簇 | 平均 | 74.71 | 65.22 | 72.83 |
| 随机 | 42 | 74.53 | 65.90 | 72.50 |
| 随机 | 43 | 74.47 | 66.43 | 71.00 |
| 随机 | 44 | 73.40 | 62.81 | 73.00 |
| 随机 | 平均 | 74.13 | 65.05 | 72.17 |
| LoRA-SFT/retained_steps | 42 | 72.33 | 67.33 | — |
| LoRA-SFT/retained_steps | 43 | 73.40 | 67.13 | — |
| LoRA-SFT/retained_steps | 44 | 74.27 | 63.15 | — |
| LoRA-SFT/retained_steps | 平均 | 73.33 | 65.87 | — |
| LoRA-SFT/total_steps_source_selected | 42 | 75.87 | 70.19 | — |
| LoRA-SFT/total_steps_source_selected | 43 | 72.27 | 64.25 | — |
| LoRA-SFT/total_steps_source_selected | 44 | 77.20 | 67.08 | — |
| LoRA-SFT/total_steps_source_selected | 平均 | 75.11 | 67.17 | — |

逐任务及逐领域分数见 [metrics.json](metrics.json)。
