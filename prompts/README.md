# 实验提示词

查实际训练用的提示词，先选方法和模型，再选领域与种子。IPD 的记录列出每轮被选中的用户提示词和用于蒸馏的系统提示词。

| 方法 | 提示词入口 |
|---|---|
| IPD | [0.6B 三个种子](ipd/Qwen3-0.6B/) · [9B 自进化](ipd/Qwen3.5-9B/self-evolution/) |
| MetaSPO | [0.6B](metaspo/Qwen3-0.6B/) · [9B 自进化](metaspo/Qwen3.5-9B/self-evolution/) |
| GEPA | [0.6B](gepa/Qwen3-0.6B/) · [9B 自进化](gepa/Qwen3.5-9B/self-evolution/) |
| Default | [默认系统提示词](default/system.json) |
| 参数训练对照 | [GRPO](grpo/) · [直接 LoRA](lora/) · [IPD 后 LoRA](ipd-lora/) |

默认用户提示词（U₀）是各任务原始的提问模板。固定十条用户提示词（10UP）用于评估模型对提问方式的敏感性，多种方法共用[同一套测试模板](shared/fixed_10up/)。
