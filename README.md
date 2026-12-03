# IPD · Iterative Prompt Distillation

IPD 让教师用优化后的提示词指导学生，再用默认提示词评估学生。每轮先为每个源任务选出一个用户提示词，再从相同权重分别蒸馏系统提示词候选，根据源任务得分决定保留哪组权重。

## 实验结果

结果按 **方法 → 学生或答题模型 → 实验** 存放。0.6B 主实验用 Qwen3-8B 生成候选提示词，学生和教师用 Qwen3-0.6B。9B 自进化实验中的提示词优化器、学生和教师均用 Qwen3.5-9B，关闭 thinking。

| 实验 | 结果 | 提示词或配置 |
|---|---|---|
| 0.6B 主实验，Domain 与 Global | [IPD](results/ipd/Qwen3-0.6B/) · [MetaSPO](results/metaspo/Qwen3-0.6B/) · [GEPA](results/gepa/Qwen3-0.6B/) · [Default](results/default/Qwen3-0.6B/) | [IPD 每轮的用户与系统提示词](prompts/ipd/Qwen3-0.6B/) |
| 0.6B 相同步数的训练对照 | [GRPO](results/grpo/) · [直接 LoRA](results/lora/) · [IPD 后再做 LoRA](results/ipd-lora/) | [训练参数与运行入口](experiments/paired_controls/) |
| 9B 自进化，seed 42 | [IPD](results/ipd/Qwen3.5-9B/self-evolution/) · [MetaSPO](results/metaspo/Qwen3.5-9B/self-evolution/) · [GEPA](results/gepa/Qwen3.5-9B/self-evolution/) · [Default](results/default/Qwen3.5-9B/self-evolution/) | [9B 代码与配置](experiments/self_evolution/) |
| 历史对照 | [8B 学生实验](results/ipd/Qwen3-8B/) · [早期 Review LoRA-SFT](results/sft/Qwen3-0.6B/) | [SFT 协议](docs/SFT_PROTOCOL.md) |

例如，要查 **0.6B Medical 的 IPD**，打开[三个种子的指标表](results/ipd/Qwen3-0.6B/medical/metrics.md)、[seed 42 完整结果](results/ipd/Qwen3-0.6B/medical/runs/seed42/result.json)或[该种子逐轮提示词](prompts/ipd/Qwen3-0.6B/medical/seed42.md)。要复核论文 Table 2，请使用各方法的 [Table 2 数据入口](results/README.md)。该表的 Avg. 对 12 个目标子集等权平均。

## 代码与复现

| 入口 | 用途 |
|---|---|
| [prompt_distill/](prompt_distill/) | 提示词搜索、教师和学生、蒸馏、评分与接受规则 |
| [experiments/](experiments/) | 四簇 Domain、Global、自进化和参数训练对照 |
| [prompts/](prompts/) | 各方法实际使用或学到的提示词、固定测试模板 |
| [results/](results/) | 各模型的分数、运行配置及已归档的训练轨迹 |
| [analysis/](analysis/) | 指标计算、训练预算、耗时及历史分析 |
| [训练指南](docs/training.md) · [方法说明](docs/METHOD.md) | 数据、运行命令、公式与选择规则 |

在仓库根目录运行以下命令，可用已归档的本地结果重建 0.6B 指标页。

```bash
python3 scripts/summarize_benchmarks.py
```

运行训练或推理时，请按对应实验说明配置模型目录。基础 Review 入口为 `train.py` 和 `infer.py`，通过 `PROMPT_DISTILL_MODEL_ROOT` 指定模型位置。仓库归档实验代码、提示词和结果，权重保存在实验服务器。第三方来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。
