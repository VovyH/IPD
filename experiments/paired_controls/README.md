# GRPO 与监督 LoRA 对照

在已有四簇 Domain IPD 实验的源样本和目标测试清单上，比较三种参数更新方法。源任务每领域 4 个、每任务 50 题，每步从每个任务各取 4 题。K 是对应领域和种子的 IPD 最终路径实际保留的蒸馏步数。

| 入口 | 初始化 | 更新与评估 | 已发布结果 |
|---|---|---|---|
| `train_grpo.py` | 原始学生的零增量 LoRA | K 步，每题生成 8 个回答，用任务正确性作奖励 | [GRPO](../../results/grpo/README.md) |
| `train_lora.py` | 同种子的零增量 LoRA | 对金答案做监督训练，分别评估 K 和 2K 步 | [直接 LoRA](../../results/lora/README.md) |
| `train_lora.py` | 同种子的最终 IPD adapter | 继续监督训练 K 步，另行评估未继续训练的 IPD | [IPD + LoRA](../../results/ipd-lora/README.md) |

上述方法在相同目标题目上使用[默认模板](../../prompts/grpo/default-prompts.json)，关闭 thinking 并执行贪心解码。Grounding 使用归一化精确匹配，其余使用准确率。用于训练的批次哈希保存在直接 LoRA 的模型目录下，GRPO 读取对应种子的前 K 步。

## 运行环境与输入

从仓库根目录运行。使用 [requirements.txt](../../requirements.txt) 和 [environment.json](../../environment.json) 中的 CUDA、PyTorch、vLLM 环境。设置基座权重路径、可写运行目录和四簇 IPD 原始批次目录。运行目录会产生 checkpoint 和逐题输出。

```bash
export QWEN_MODEL_PATH=/path/to/Qwen3-0.6B
export IPD_BATCH_ROOT=/path/to/ipd-cluster-batch-20261128
export CONTROL_OUTPUT_DIR=/path/to/output/paired-controls
export CUDA_VISIBLE_DEVICES=0
```

`IPD_BATCH_ROOT` 应包含 `benchmark/datasets/{medmcqa,bigbench,grounding}/` 和 `iterative-prompt-distillation/datasets/amazon/` 的任务 JSON。单域 IPD 的 `data_manifest.json`、`training_budget.json`、`adapters/{initial,final}/` 位于 `benchmark/runs/<domain>/ipd_seed<seed>/`。Review 使用 `iterative-prompt-distillation/runs/matched_seed<seed>/` 下的样本清单、适配器及 `history.json`、`trials/*.json`。权重由各自的训练运行提供。

## 命令

命令行沿用原始数据目录名。Medical 对应 `medmcqa`，Review Analysis 对应 `amazon`，Reasoning 对应 `bigbench`，Grounding 对应 `grounding`。

```bash
python experiments/paired_controls/train_grpo.py train medmcqa 42
python experiments/paired_controls/train_grpo.py eval medmcqa 42
for seed in 42 43 44; do
  python experiments/paired_controls/train_lora.py train medmcqa "$seed"
done
python experiments/paired_controls/train_lora.py eval medmcqa
```

GRPO 的训练和评估命令各处理一个种子。LoRA 的训练命令一次跑两个初始化条件，评估命令读取该领域三个种子的固定端点。需要查分时直接打开对应结果页即可。
