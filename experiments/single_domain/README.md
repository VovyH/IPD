# 单领域实验入口

每次选择 Medical、Reasoning 或 Grounding 中的一个领域。每个领域有四个源任务；在源任务上搜索并蒸馏，锁定权重后评估留出的目标任务。

| 文件 | 用途 |
|---|---|
| `run.py` | 主命令，解析 domain、method、seed 和训练参数 |
| `experiment_protocol.py` | 本领域的数据目录、训练数据计数、四簇批次选择 |
| `common.py`、`trainers.py`、`writer_context.py` | 指向 shared 的相对链接 |
| `gepa_baseline.py` | GEPA 系统提示优化对照 |
| `entry.py` | MetaSPO 历史命令的适配与预测记录 |
| `worker.py` | 原批次的作业进程监测 |
| `report.py` | 原批次结果报告 |
| `tests.py` | 蒸馏、SFT 配对和进程失败处理的 CPU 测试 |
| `manifests/` | 对应种子的实际数据标识 |

在已配置依赖的环境中，先执行 `python run.py --help` 查参数。`domain` 对应 `medmcqa`、`bigbench`、`grounding`。`method` 支持 IPD、SFT、GEPA、默认模型等该批次的入口，具体选项以帮助输出为准。

运行前准备 `datasets/` 与模型，步骤见 [experiments 说明](../README.md)。已归档的分数见根目录 [results/](../../results/README.md)。

[返回实验目录](../README.md)
