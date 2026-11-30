# 固定十条用户提示是什么

本目录保存 Review 三个目标任务的测试模板，每个 JSON 是十条用户提示组成的列表。

| 文件 | 目标任务 |
|---|---|
| `up_for_unseen_gen_electronics.json` | Electronics |
| `up_for_unseen_gen_pet.json` | Pet |
| `up_for_unseen_gen_sports.json` | Sports |

每条模板含 `{question}` 占位符。评估时将真实题目填进去，分别对十条提示运行测试，再取平均。这对应指标表中的 `10UP`。

`U₀` 是任务原始用户模板。它由 `prompt_distill/constants.py` 定义，和 10UP 分开评测。训练时优化器还会搜索 U*，这些候选保存在运行目录的 `round_*_users.json` 中。

这三类文本的用途如下。

| 文本 | 用途 | 保存位置 |
|---|---|---|
| U₀ | 默认训练和推理输入 | `prompt_distill/constants.py` |
| U* 候选 | 搜索过程中用于教师指导 | `runs/review_analysis/seed*/random/round_*_users.json` |
| 固定 10UP | 测试提示变化下的表现 | 本目录 |

固定十条目标提示来自已有 MetaSPO 复现实验。它们用于最终测试，学生权重的选择依据源任务。其他领域的固定提示位于 `experiments/single_domain/evaluation_prompts/` 和 `experiments/transfer/evaluation_prompts/`。

[返回项目首页](../README.md)
