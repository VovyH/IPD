# Review Analysis 训练指南

## 运行与参数

在已配置 torch / transformers / peft / vLLM 的容器环境中运行；版本记录见 [environment.json](../environment.json) 和 [requirements.txt](../requirements.txt)。默认模型目录 `/workspace/projects/models/backbone`，可用 `PROMPT_DISTILL_MODEL_ROOT` 修改，其中需要 `Qwen3-0.6B`、`Qwen3-8B` 两个子目录。

```bash
python train.py \
  --out=runs/ipd_new_seed42 \
  --seed=42 \
  --user-error-examples=3 \
  --system-error-examples=2 \
  --user-candidates=3 \
  --system-candidates=9 \
  --distill-steps=10
```

| 参数 | 默认 | 精确定义 |
|---|---:|---|
| `--user-error-examples` | 3 | 每个 source task 为 U 搜索抽取的错题数。该任务全部 U 候选复用这份反馈。 |
| `--system-error-examples` | 2 | **每个 source task** 为 S 搜索抽取的错题数。四个任务合并最多 8 道，共同指导全部 S 候选。 |
| `--user-candidates` | 3 | 每个 task 新生成 3 个 U，另加 U₀，共 4 个候选；只选一个最优 U。 |
| `--system-candidates` | 9 | 全领域共尝试生成 9 个新 S，另加 S₀；去除无效和重复后最多 10 个。不是每个 task 生成 9 个。 |
| `--distill-steps` | 10 | **每个蒸馏块**的梯度更新次数，内层一次、外层每个 S 候选各一次；兼容旧名 `--steps`。 |
| `--batch-size` | 16 | 每次更新四个 task 各抽 4 道，生成 16 个新回答。必须能被 4 整除。 |
| `--rounds` | 3 | 完整内外循环的最大轮数。第二轮起未严格超过上一轮即停止。 |
| `--train-size` | 50 | 每个 source task 同时用于搜索、蒸馏采样与选择的题数，共 200 道。 |
| `--test-size` | 500 | 每个 target task 的测试题数。 |
| `--lr` | 5e-6 | 每个候选分支重新初始化的 AdamW 学习率。 |

错题不足时取全部现有错题，不补正确题、不重复采样。错题数允许设为 0，表示空错题反馈消融；候选数允许为 0，表示仅保留默认候选。步骤和轮数必须大于 0。

所有参数写入该次运行的 `config.json`。默认数值保持历史实现：U 错题 3、S 每任务错题 2、U 新候选 3、S 新候选 9、每块 10 步。仅更改错题数不会改变候选生成次数，但会改变优化器输入长度和搜索结果。蒸馏步数适用于内外层；默认每轮最多 `(1 + 10) × 10 = 110` 次梯度更新，重复/无效候选或同上下文零 KL 分支可能减少实际更新数。

批量运行三个种子，指定新目录前缀：

```bash
bash scripts/run_seeds.sh runs/ablation_feedback --system-error-examples=4 --distill-steps=20
```

脚本默认启用早停。固定三轮的历史协议需显式传 `--no-early-stop`。新实验必须使用新输出目录；`--resume` 仅用于同配置恢复，旧配置中缺失的错题参数按历史 3/2 解释。恢复逻辑沿用原来的轮边界恢复方式，不承诺中断在任意候选时与不中断运行逐 token 一致。不要修改历史结果目录来做新消融。

## 数据和一轮流程

数据在 `datasets/amazon/*.json`，任务是评论的 **1–5 星分类**。

| 划分 | 商品类目 | 默认规模与用途 |
|---|---|---|
| Source | Beauty、Game、Baby、Office | 每个 50 条，共 200 条；用于优化与选择，没有额外验证集。 |
| Target | Electronics、Pet、Sports | 每个 500 条，共 1500 条；权重锁定后评测。 |

1. 固定当前学生参数和 S₀，各 source task 用 U₀ 回答本任务 50 道题。从错题抽取最多 3 道，由 8B 分别“分析→改写”生成 3 个 U，连同 U₀ 在这 50 道题上选出本任务 U*。共得到四个 U*。
2. 用当前学生的冻结副本做教师，教师输入 S₀/U*，学生输入 S₀/U₀。每步四个任务各抽 4 道题，由学生生成新回答；教师在**同一条学生回答**的 token 前缀上提供分布，做反向 KL 更新。默认 10 步后用默认输入评估全部 source；严格涨分才接受参数，否则回滚。
3. 保留四个 U*，用此时学生在各任务的 S₀/U* 输出重新收集错题，每个任务最多 2 道。合并反馈，生成全领域共享的 9 个 S 候选，加入 S₀。
4. 每个 S 候选从**相同的内层结束参数**独立开始蒸馏。教师用候选 S/四个 U*，学生仍用 S₀/U₀，每个分支默认 10 步。按默认输入下 source 平均准确率接受严格最优的参数；平分不替换已有参数。
5. 从第二个完整轮次起，整轮分数没有严格超过上一轮就停止。最终参数写入 `adapters/final`，先保存 `selection_locked.json`，再进行 target 测试。

内层内化 U 指导，外层内化 S 与 U 的联合指导；8B 只负责写提示词，蒸馏教师是冻结的 0.6B。公式、全部符号和评分细节见 [完整方法说明](METHOD.md)。

## 辅助入口

以下命令从项目根目录执行。单种子 SFT 使用与对应 IPD 种子相同的数据。历史 SFT 三种子启动器会检查既有目录；新对照请显式指定输出目录。

```bash
python scripts/train_lora_sft.py --seed 42 --out runs/sft_repro_seed42
```

| 用途 | 路径 |
|---|---|
| 顺序训练三个 IPD 种子 | `scripts/run_seeds.sh` |
| 历史三种子 SFT 启动器 | `scripts/run_sft_seeds.sh` |
| 查看历史训练状态 | `python analysis/status.py` |
| 重建 IPD 与 SFT 汇总（会写入结果文件） | `analysis/summarize.py`、`analysis/summarize_lora_sft.py` |
| CPU 回归测试 | `python -m unittest discover -s tests -v` |
| SFT 对照与训练耗时 | [SFT 结果](SFT_COMPARISON.md)、[对照协议](SFT_PROTOCOL.md)、[耗时与 loss](../analysis/runtime_loss/RUNTIME_LOSS_COMPARISON.md) |
| 固定三轮与早停的关系 | [早停说明](EARLY_STOP_UPDATE.md) |
| 固定三轮版的方法快照 | [历史 PDF](method.pdf) |

训练读取 `datasets/amazon/`，固定十条用户提示的评测读取 `evaluation_prompts/`。LoRA-SFT 汇总保存在 `results/sft/Qwen3-0.6B/review_analysis/comparison/`。`analysis/provenance.json` 记录历史快照的哈希。返回 [项目首页](../README.md)。
