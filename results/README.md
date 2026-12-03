# 实验结果

先选方法，再选学生或答题模型。每个模型目录内按领域、实验范围和种子查找结果。提示词正文集中在 [prompts/](../prompts/)。

| 方法 | Qwen3-0.6B | Qwen3.5-9B 自进化（seed 42） |
|---|---|---|
| IPD | [指标与运行记录](ipd/Qwen3-0.6B/) · [Table 2](ipd/Qwen3-0.6B/table2.json) | [Domain 与 Global](ipd/Qwen3.5-9B/self-evolution/) |
| MetaSPO | [指标与运行记录](metaspo/Qwen3-0.6B/) · [Table 2](metaspo/Qwen3-0.6B/table2.json) | [各任务进度与分数](metaspo/Qwen3.5-9B/self-evolution/) |
| GEPA | [指标与运行记录](gepa/Qwen3-0.6B/) · [Table 2](gepa/Qwen3-0.6B/table2.json) | [Domain](gepa/Qwen3.5-9B/self-evolution/) |
| Default | [指标](default/Qwen3-0.6B/) · [Table 2](default/Qwen3-0.6B/table2.json) | [默认提示词基线](default/Qwen3.5-9B/self-evolution/) |
| GRPO | [K 步、每题 8 次采样](grpo/) | |
| LoRA | [直接监督微调](lora/) · [IPD 后监督微调](ipd-lora/) | |
| 历史 LoRA-SFT | [Review 的随机选题协议](sft/Qwen3-0.6B/) | |

**读分数时先看口径。** Table 2 使用默认用户提示词，各种子先对 12 个目标子集等权平均，再计算三个种子的均值和样本标准差。历史 Global 指标页另含五领域等权平均和固定十条用户提示词的评估。9B 结果页逐项注明已完成的 seed 42 实验。

**原始记录。** 0.6B IPD 的运行文件位于各领域的 `runs/seed*/` 目录。原文件的服务器来源和 SHA-256 见[来源清单](sources.json)。[早期 8B 实验](ipd/Qwen3-8B/)单独归档。
