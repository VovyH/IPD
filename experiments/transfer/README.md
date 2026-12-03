# CrossNER 与 Global 入口

`run_transfer.py` 在同一套训练框架上配置源任务与目标任务。`ner` 用四个实体领域训练，在 AI 领域测试。`global` 汇集 Review、Medical、Reasoning、Grounding、NER 的二十个源任务，评估十三个留出任务。

`run_transfer.py` 中的 `TransferData` 负责加载任务、排除源任务与目标任务的题目重合；`schedules` 负责各领域在一个训练块内的出题顺序。`experiment_protocol.py` 将这两类规则接到公共训练器。

在已经准备依赖、模型和数据后，运行以下预检。

```bash
python run_transfer.py global cluster 42 --preflight
```

训练命令的三个位置参数分别表示任务范围、采样方式、随机种子。

```bash
python run_transfer.py global cluster 42
python run_transfer.py ner random 42
```

实际训练会使用原代码中设置的输出目录并检查既有运行。`run_transfer_queue.py` 和 `compare_transfer_sampling.py` 保留该批次的执行顺序、运行位置及完成标记约定，适合核查原批次。

`frozen_global/` 存冻结原始 0.6B 的独立诊断代码。它比较不同系统提示，固定用户提示 U₀。其中 `evaluate.py` 运行评估，`export_results.py` 汇集结果，`summarize_scores.py` 输出分数，`paths.py` 定义该批次的工件目录。其完整已归档结果位于仓库根目录 `runs/global/seed42/frozen_u0/result.json` 等路径，指标页见 [Global](../../results/ipd/Qwen3-0.6B/global/metrics.md)。重新执行这些诊断脚本前需准备其原始逐候选验证工件。

`stages.py`、`stage_queue.py`、`paired_report.py` 是旧命令名的相对链接。新的阅读入口分别是 `run_transfer.py`、`run_transfer_queue.py`、`compare_transfer_sampling.py`。

[返回实验目录](../README.md)
