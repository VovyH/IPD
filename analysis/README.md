# analysis 负责哪些计算

本目录处理已经保存的结果。日常查看分数从 [results/](../results/README.md) 进入；核对指标算法、预算或训练轨迹时再读这里。

## 日常指标与历史报告

| 文件 | 输入与用途 | 输出 |
|---|---|---|
| `benchmark_metrics.py` | 将不同 result.json 的字段统一为逐任务、逐领域分数 | 返回给汇总脚本的数据 |
| `summarize.py` | 原版 Review 三个种子的逐题预测；计算 accuracy、macro-F1、逐类召回 | `docs/RESULTS.md`、`analysis/results_summary.json` 等历史报告 |
| `summarize_lora_sft.py` | 原版 Review 与 SFT 的相同数据、预算和逐题对照 | `results/sft/Qwen3-0.6B/review_analysis/comparison/`、`docs/SFT_COMPARISON.md` |
| `status.py` | 读取原版 Review 日志与候选分支，显示最近事件 | 终端 |
| `runtime_loss/collect.py` | 原服务器上的 IPD、MetaSPO 日志 | 耗时与损失的历史报告 |

`scripts/summarize_benchmarks.py` 负责按方法和 benchmark 安排输出；`benchmark_metrics.py` 负责分数转换。这样修改页面布局时可以保持评分代码独立。

## 可在本地重建的指标

```bash
python3 scripts/summarize_benchmarks.py
```

该命令读取已归档分数，生成 `results/<method>/<bench>/metrics.json`、`metrics.md` 和方法目录页。GEPA 等方法的 `source_metrics.json` 保留导入的服务器指标及源文件哈希。

历史报告脚本 `summarize.py`、`summarize_lora_sft.py` 会写回原版 Review 报告。`runtime_loss/collect.py` 沿用 39 的绝对目录约定，运行前需检查路径和所需日志。

## 其余 JSON 是什么

`completion_audit.json`、`data_budget_audit.json`、`sft_protocol_lock.json` 保存当时的实验预算和完成检查。`early_stop_replay.json` 记录历史轨迹按早停规则回放的结果。`provenance.json` 保存历史代码快照哈希，`historical_metaspo.json` 保存早期 MetaSPO 对照。

这些历史记录可追溯实验来源，其哈希对应各自记录时的文件版本。当前运行结果的来源校验见 [results/sources.json](../results/sources.json)。

[返回项目首页](../README.md)
