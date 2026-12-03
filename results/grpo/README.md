# GRPO 的实验结果

GRPO 在原始学生上训练 K 步，每题生成 8 条回答。每步 16 题，按任务各取 4 题。 K 表示同领域、同种子 IPD 最终保留路径的蒸馏更新次数。

模型为 Qwen3-0.6B。表中是三个种子（42、43、44）的目标测试分数均值与样本标准差，单位为百分比。领域内对子任务等权平均。

| 领域 | K（42 / 43 / 44） | GRPO |
|---|---:|---:|
| [Medical](Qwen3-0.6B/domain/medical/) | 40 / 30 / 20 | 32.27（0.95） |
| [Review Analysis](Qwen3-0.6B/domain/review_analysis/) | 20 / 20 / 20 | 73.29（0.80） |
| [Reasoning](Qwen3-0.6B/domain/reasoning/) | 20 / 10 / 20 | 45.78（0.21） |
| [Grounding](Qwen3-0.6B/domain/grounding/) | 40 / 40 / 40 | 15.23（0.31） |

每个种子的 `result.json` 保存各目标子任务的得分，`training_trace.json` 保存逐步更新统计。 `config.json` 保存 rollout 与训练参数。

Review seed 43 在第 14 步后从模型与优化器状态恢复。续跑的反向 microbatch 缩小，每步仍累计 128 条回答。逐步时间统计计入所有成功更新。

[训练与评估入口](../../experiments/paired_controls/README.md) · [提示词](../../prompts/grpo/)
