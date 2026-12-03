# experiments 怎样对应各个实验

这里保存四簇 IPD 和多领域适配代码。根目录的 `train.py` 运行原版随机采样 Review；本目录的 `review_analysis/train.py` 运行四簇 Review。两者使用各自的训练器，方便对照采样规则。

先按研究任务选入口，再读共用实现。

| 子目录 | 解决的具体工作 | 说明 |
|---|---|---|
| [single_domain/](single_domain/README.md) | 分别在 Medical、Reasoning、Grounding 上运行 | 每次训练一个领域 |
| [transfer/](transfer/README.md) | CrossNER 与 Global | Global 一起学习五领域源任务 |
| [review_analysis/](review_analysis/README.md) | Review 的四簇组批 | 与原版 Review 作采样对照 |
| [shared/](shared/README.md) | 多领域数据、评分、蒸馏 | 单领域与迁移实验复用 |
| `vendor/` | MetaSPO 任务实现与 GEPA 源码 | 来源见 [THIRD_PARTY.md](../THIRD_PARTY.md) |
| `scripts/` | 原批次调度与采样对比脚本 | 沿用该批次的运行目录约定 |

## 代码怎样连接

```text
single_domain/run.py       transfer/run_transfer.py
         ↓                           ↓
各自的 experiment_protocol.py（选择数据根目录、组批和计数规则）
         ↓                           ↓
              shared/trainers.py
                      ↓
    四簇 Review 的训练控制 + prompt_distill 基础模块
                      ↓
        runtime.py / prompt_writer.py / 评分
```

`single_domain/common.py` 和 `transfer/common.py` 都指向 `shared/common.py`。各自的 `experiment_protocol.py` 提供该实验需要的路径、批次选择及训练数据计数，因此公共训练器能保持一份实现。

## 在有数据和模型的环境里运行

模型目录用 `PROMPT_DISTILL_MODEL_ROOT` 指定，含 `Qwen3-0.6B/` 和 `Qwen3-8B/`。Python/CUDA 版本见 [environment.json](../environment.json)。

Review 的数据在仓库根目录 `datasets/amazon/`，由实验目录相对链接复用。多领域预处理数据在 baidu03 原目录 `/data/wuyuhang/projects/project-2/ipd-cluster-batch-20261128/followup/datasets/`。复制时需取得符号链接所指向的实际内容，并按以下位置放置。

```text
experiments/single_domain/datasets/{medmcqa,bigbench,grounding}/
experiments/transfer/datasets/{medmcqa,bigbench,grounding,amazon,ner}/
```

数据准备好后，先执行只核对数据和评分的预检。

```bash
cd experiments/transfer
python run_transfer.py global cluster 42 --preflight
```

`manifests/` 记录原实验各任务使用的题目哈希。预检会对照它检查数据口径。各实验入口的输出仍遵循原批次的运行约定；新运行应使用新目录，已有汇总从仓库根目录 [results/](../results/README.md) 查看。

`sampling-comparison.json`、`paired_scores.json` 是原批次的逐项对照记录。旧调度和对照脚本还需要服务器上的原始训练目录，调用前先检查脚本的输入路径。

[返回项目首页](../README.md)

## 自进化和参数训练对照

- [Qwen3.5-9B 自进化](self_evolution/README.md)
- [相同步数的 GRPO、直接 LoRA 和 IPD 后再做 LoRA](paired_controls/README.md)
