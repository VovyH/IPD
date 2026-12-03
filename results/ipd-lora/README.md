# IPD + LoRA 的实验结果

从已选中的 Domain IPD 权重继续监督训练 K 步，并用同一推理环境复评单独的 IPD。 K 表示同领域、同种子 IPD 最终保留路径的蒸馏更新次数。

模型为 Qwen3-0.6B。表中是三个种子（42、43、44）的目标测试分数均值与样本标准差，单位为百分比。领域内对子任务等权平均。

| 领域 | K（42 / 43 / 44） | IPD 复评 | IPD + LoRA (K) |
|---|---:|---:|---:|
| [Medical](Qwen3-0.6B/domain/medical/) | 40 / 30 / 20 | 31.75（1.65） | 31.84（1.42） |
| [Review Analysis](Qwen3-0.6B/domain/review_analysis/) | 20 / 20 / 20 | 74.71（0.57） | 73.87（0.97） |
| [Reasoning](Qwen3-0.6B/domain/reasoning/) | 20 / 10 / 20 | 44.89（1.20） | 45.31（1.06） |
| [Grounding](Qwen3-0.6B/domain/grounding/) | 40 / 40 / 40 | 13.53（1.27） | 17.37（0.93） |

每个种子的 `result.json` 保存各目标子任务的得分，`training_trace.json` 保存逐步更新统计。

[完整配对实验报告](Qwen3-0.6B/experiment-report.md) · [数据核对](Qwen3-0.6B/audit.json) · [训练损失曲线](Qwen3-0.6B/training-loss.png)

[训练与评估入口](../../experiments/paired_controls/README.md) · [提示词](../../prompts/ipd-lora/)
