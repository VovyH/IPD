# 实验提示词（`prompts/`）

查实际训练用的提示词，先选方法，再选模型、领域与种子：

| 方法 | 提示词入口 | 说明 |
| :--- | :--- | :--- |
| **Fast-IPD** | [0.6B 三个种子 Playbook](fast_ipd/) | 经过开发集单调门控保留的增量共享规则与逐任务提示 |
| **原生 IPD** | [0.6B 三个种子](ipd/Qwen3-0.6B/) · [9B 自进化](ipd/Qwen3.5-9B/self-evolution/) | Global 与 Domain 每轮选中的用户提示词与系统提示词 |
| **MetaSPO** | [0.6B](metaspo/Qwen3-0.6B/) · [9B 自进化](metaspo/Qwen3.5-9B/self-evolution/) | 元提示优化演化出的提示词 |
| **GEPA** | [0.6B](gepa/Qwen3-0.6B/) · [9B 自进化](gepa/Qwen3.5-9B/self-evolution/) | 反思进化优化出的提示词 |
| **Default / GRPO** | [默认系统提示词](default/system.json) · [GRPO](grpo/) | GRPO 直接使用 Default 系统/用户提示词进行采样强化 |
| **LoRA 对照** | [直接 LoRA](lora/) · [IPD 后 LoRA](ipd-lora/) | 监督微调对照提示词 |

默认用户提示词（$U_0$）是各任务原始提问模板；固定十条用户提示词（10UP）见 [shared/fixed_10up/](shared/fixed_10up/)。
