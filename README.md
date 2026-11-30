# IPD · Iterative Prompt Distillation

IPD 根据当前学生的错误搜索提示，再把优化提示的指导蒸馏进 Qwen3-0.6B 的 LoRA 权重。Qwen3-8B 负责生成候选提示；蒸馏教师是当前 0.6B 学生的冻结副本。学生更新后重新搜索，直到达到轮数上限或源任务分数停止提升。

默认部署输入为系统提示 S₀ 与任务原始用户模板 U₀。源任务参与提示搜索和训练，目标任务在权重选择锁定后评测。

## 先从这里进入

| 你想做什么 | 阅读入口 |
|---|---|
| 看 IPD、GEPA、SFT、MetaSPO、Default 的分数 | [results/README.md](results/README.md) |
| 查某个 benchmark、某个种子的完整结果和回答 | [runs/README.md](runs/README.md) |
| 理解一轮提示搜索与蒸馏 | [prompt_distill/README.md](prompt_distill/README.md) |
| 找 Medical、Reasoning、Grounding、CrossNER 和 Global 的代码 | [experiments/README.md](experiments/README.md) |
| 理解默认 U₀ 和固定十条用户提示的区别 | [evaluation_prompts/README.md](evaluation_prompts/README.md) |
| 核对 macro-F1、训练预算、早停和耗时 | [analysis/README.md](analysis/README.md) |
| 复现 Review Analysis 或查参数 | [训练指南](docs/training.md) |
| 看完整公式和接受规则 | [方法说明](docs/METHOD.md) |

## 仓库按用途组织

```text
train.py / infer.py             原版 Review Analysis 的训练和推理入口
prompt_distill/                 提示搜索、蒸馏、模型调用、评分
experiments/                   四簇版本与多领域实验
  single_domain/               Medical、Reasoning、Grounding
  transfer/                    CrossNER、Global、冻结模型诊断
  review_analysis/             四簇 Review
  shared/                      多领域共用训练器、数据与评估
  vendor/                      第三方任务实现和 GEPA
runs/<bench>/seed42/            单次运行的原始记录和完整结果
results/<method>/<bench>/       按方法整理的指标与汇总表
analysis/                      指标计算、预算和诊断
evaluation_prompts/            Review 目标任务的固定十条测试提示
datasets/amazon/               Review 的源任务与目标任务数据
scripts/                       批量启动、SFT 对照、指标重建入口
docs/                          方法、协议和历史结果说明
```

例如，Medical 四簇 IPD 种子 42 的完整结果在 `runs/medical/seed42/result.json`。三个种子的汇总表在 `results/ipd/medical/metrics.md`。GEPA 对应的指标页在 `results/gepa/medical/metrics.md`，SFT 的 Review 指标页在 `results/sft/review_analysis/metrics.md`。

## 运行记录与指标怎样关联

训练和评测产生完整运行文件。`analysis/benchmark_metrics.py` 统一分数单位和平均方式；`scripts/summarize_benchmarks.py` 负责组织方法、benchmark 和输出页面。

```text
runs/<bench>/seed42/result.json
                  ↓
analysis/benchmark_metrics.py
                  ↓
scripts/summarize_benchmarks.py
                  ↓
results/ipd/<bench>/metrics.json + metrics.md
```

SFT 的指标读取 `runs/review_analysis/seed42/lora_sft/result.json`。GEPA、MetaSPO、Default 使用 `results/<method>/<bench>/source_metrics.json` 中已从服务器最终结果提取的分数；每条记录包含服务器位置和原文件 SHA-256。更新所有指标页只需运行下面的命令，它使用 Python 标准库。

```bash
python3 scripts/summarize_benchmarks.py
```

分数按百分制显示。单领域先对子任务等权平均，再对种子等权平均。Global 主表对五个领域等权平均，同时报告去掉 CrossNER-AI 的四领域平均。不同预算条件和学生大小在各页单列。

## 训练与推理

先看保存的一个输入与输出示例。

```bash
cat examples/input.jsonl examples/predictions_smoke.jsonl
```

原版随机采样 Review 训练从根目录启动。下面使用固定三轮协议并写入一个新运行目录；去掉 `--no-early-stop` 使用当前默认早停规则。

```bash
python train.py --seed 42 --out runs/review_analysis/reproduction/seed42 --no-early-stop
```

使用已有 LoRA 推理时，将 `--adapter` 指向实际取得的权重目录。输入每行包含评论 `query` 和可选 `id`；输出包含星级 `rating`、解析状态 `valid` 和原始回答 `response`。

```bash
python infer.py --adapter /path/to/adapter --input examples/input.jsonl --output /path/to/predictions.jsonl
```

运行训练和推理需要 GPU、[依赖版本](environment.json)、基座模型，以及推理所需的 LoRA。用环境变量 `PROMPT_DISTILL_MODEL_ROOT` 指定包含 `Qwen3-0.6B/`、`Qwen3-8B/` 的模型目录。GitHub 归档保存代码与结果，权重在服务器保管。Review 数据已收录；其他领域数据的准备位置见 [多领域实验说明](experiments/README.md)。

本地工作目录为 `/Users/mac/code/追一科技/Iterative-Prompt Distillation`。39 和 baidu03 的历史来源路径保留在原始 JSON 及 [来源清单](results/sources.json) 中。旧运行名 `runs/matched_seed42` 指向 `runs/review_analysis/seed42/random/`，历史报告脚本通过该链接读取原版 Review 记录。

第三方来源和许可证范围见 [THIRD_PARTY.md](THIRD_PARTY.md)。
