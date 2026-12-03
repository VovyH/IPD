# 四簇 Review Analysis

这里运行 Review 的四簇选题版本。与仓库根目录的原版随机选题相比，学生每次更新参数前会用当前学生的问题表征形成四簇，组批时覆盖每一簇。

`train.py` 进入本目录的 `prompt_distill/trainer.py`。它保留四簇版本的组批接入；`cluster_batches.py` 提取最后一个有效 token 的表征、执行聚类、构造训练批次。

提示改写、默认模板、评分、vLLM 调用和早停规则与原版实现一致，这些文件通过相对符号链接复用根目录 [prompt_distill/](../../prompt_distill/README.md)。`datasets/` 与 `evaluation_prompts/` 同样复用根目录的 Review 数据和测试模板。

在配置好的环境中执行 `python train.py --help` 查看训练参数。四簇主结果位于仓库根目录 `runs/review_analysis/seed42/result.json`，随机版位于其 `random/result.json`。指标见 [Review Analysis](../../results/ipd/Qwen3-0.6B/review_analysis/metrics.md)。

[返回实验目录](../README.md)
