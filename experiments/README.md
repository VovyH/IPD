# 多领域实验

本目录来自 baidu03 的四簇 IPD 实验代码。指标从仓库根目录的 [results/README.md](../results/README.md) 查看，逐种子完整结果从 `runs/<bench>/seed42/result.json` 查看。

| 实验 | 代码入口 |
|---|---|
| Medical、Reasoning、Grounding | `benchmark/run.py` |
| CrossNER-AI、Global | `followup/run_transfer.py` |
| 冻结原始 0.6B、固定 U₀ 的提示评估 | `followup/frozen_global/evaluate.py` |
| 四簇版 Review Analysis | `iterative-prompt-distillation/train.py` |
| 共用训练器和评估器 | `shared/` |

## 运行准备

代码沿用原容器的 Python/CUDA 依赖，精确版本见仓库根目录的 `environment.json`。以独立于仓库的目录存放 Qwen3-0.6B、Qwen3-8B，并通过环境变量 `PROMPT_DISTILL_MODEL_ROOT` 指定该目录。

多领域预处理数据保存在 baidu03 的 `/data/wuyuhang/projects/project-2/ipd-cluster-batch-20261128/followup/datasets/`，该目录包含指向既有数据的链接。将其实际内容复制到本目录的 `followup/datasets/`。单领域代码需在 `benchmark/datasets/` 配置相同的 medmcqa、bigbench 和 grounding 数据。选题清单保存在 `benchmark/manifests/` 和 `followup/manifests/`，供复现核对。

在配置好数据后，可执行下面的预检。它会核对原种子的数据清单。

```bash
cd experiments/followup
python run_transfer.py global cluster 42 --preflight
```

仓库归档仅供核查已完成结果。首次重训应指定新的输出目录。历史队列和比较脚本保留了原服务器的运行目录约定，其原位置记录见根目录 `results/sources.json`。

`vendor/reference/` 保留 MetaSPO 的任务处理与评分，`vendor/gepa/` 保留当时使用的 GEPA 源码。第三方来源见根目录 `THIRD_PARTY.md`。
