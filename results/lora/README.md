# 直接监督 LoRA 的实验结果

直接监督 LoRA 从初始学生训练到 2K 步，在 K 和 2K 两个端点评估。 K 表示同领域、同种子 IPD 最终保留路径的蒸馏更新次数。

模型为 Qwen3-0.6B。表中是三个种子（42、43、44）的目标测试分数均值与样本标准差，单位为百分比。领域内对子任务等权平均。

| 领域 | K（42 / 43 / 44） | LoRA (K) | LoRA (2K) |
|---|---:|---:|---:|
| [Medical](Qwen3-0.6B/domain/medical/) | 40 / 30 / 20 | 32.58（1.29） | 31.47（0.57） |
| [Review Analysis](Qwen3-0.6B/domain/review_analysis/) | 20 / 20 / 20 | 71.87（0.35） | 75.13（1.03） |
| [Reasoning](Qwen3-0.6B/domain/reasoning/) | 20 / 10 / 20 | 45.17（0.17） | 46.92（0.88） |
| [Grounding](Qwen3-0.6B/domain/grounding/) | 40 / 40 / 40 | 16.83（0.21） | 17.47（1.10） |

每个种子的 `result.json` 保存各目标子任务的得分，`training_trace.json` 保存逐步更新统计。

每个种子的 `source_batches.json` 保存 2K 步的题目哈希，GRPO 与 IPD 后续监督训练共同使用前 K 步。

[训练与评估入口](../../experiments/paired_controls/README.md) · [提示词](../../prompts/lora/)
