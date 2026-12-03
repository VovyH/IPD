# Domain GRPO · K 步，8 个 rollout

百度 03，wuyuhang_gpu0346，容器 GPU 0 / 1。四领域 × 三个种子，共 320 次更新、40,960 条训练回答。使用同种子的原始 Qwen3-0.6B student 和零增量 LoRA（rank 16），默认提示词、关闭 thinking。每领域沿用 IPD 的 200 条源样本，逐步复用监督 LoRA 对照的 16 道题，每题采样 8 次。温度 1；无需额外打分模型，答对为 1、其余为 0；Grounding 使用归一化 EM。组内奖励标准化，KL 系数 0.04，clip 0.2，AdamW lr 5e-6，每批只做一次更新。训练轨迹记录梯度范数、组内有区分度的题数、reward、token 数和耗时。

在每组训练的第 K 步固定 adapter，使用原目标测试集和默认模板贪心评测。K 为原 IPD 最终路径上的蒸馏步数，未计落选分支。

| 领域 | 种子 | K | GRPO 测试分（%） |
|---|---:|---:|---:|
| Review Analysis | 42 | 20 | 72.73 |
| Review Analysis | 43 | 20 | 74.20 |
| Review Analysis | 44 | 20 | 72.93 |
| Review Analysis | 三种子均值（SD） | — | 73.29（0.80） |
| Medical | 42 | 40 | 31.54 |
| Medical | 43 | 30 | 33.34 |
| Medical | 44 | 20 | 31.93 |
| Medical | 三种子均值（SD） | — | 32.27（0.95） |
| Reasoning | 42 | 20 | 45.75 |
| Reasoning | 43 | 10 | 45.58 |
| Reasoning | 44 | 20 | 46.00 |
| Reasoning | 三种子均值（SD） | — | 45.78（0.21） |
| Grounding | 42 | 40 | 14.90 |
| Grounding | 43 | 40 | 15.50 |
| Grounding | 44 | 40 | 15.30 |
| Grounding | 三种子均值（SD） | — | 15.23（0.31） |
