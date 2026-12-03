# 历史 Review 对照明细

这些文件来自原版随机采样 Review IPD 与 LoRA-SFT 的配对分析，保留 Default、IPD、SFT 的 accuracy、macro-F1、逐类召回和预算。

| 文件 | 内容 |
|---|---|
| `metrics.csv` | 方法、种子、任务和输入条件的指标 |
| `details.json` | 配对纠错、逐类指标和训练预算 |
| `aggregate.json` | 各方法、输入条件的种子均值和标准差 |
| `completion_audit.json` | 运行完成检查 |
| `summary_console.json` | 当时的终端汇总快照 |

新汇总入口在 [SFT Review 指标](../metrics.md)。本目录保留跨方法比较明细。重建历史分析使用 `python analysis/summarize_lora_sft.py`，会更新本目录及历史说明文档。

[返回 SFT 目录](../../README.md)
