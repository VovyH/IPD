# experiments 目录说明

本目录包含 IPD 多领域、跨任务迁移、9B 自进化以及 GRPO / LoRA 对照实验的脚本。**日常复现与横向对比推荐直接从仓库根目录使用统一入口 `python3 run.py`**（见 [项目首页](../README.md)）。

## 子目录与去重说明

| 子目录 | 负责的实验 | 代码复用情况 |
|---|---|---|
| [review_analysis/](review_analysis/README.md) | Review Analysis 四簇组批 | 已移除重复的 `prompt_distill/` 副本，`train.py` 直接复用根目录 `prompt_distill`（默认 `--sampling cluster`） |
| [single_domain/](single_domain/README.md) | Medical / Reasoning / Grounding 0.6B 四方法对照 | `common.py`、`trainers.py`、`writer_context.py` 均通过软链接共用 `shared/` |
| [transfer/](transfer/README.md) | CrossNER-AI 与 Global 跨任务迁移（含冻结基座评估 `frozen_global/`） | 同上，通过软链接共用 `shared/`；`frozen_global_u0_20261130/` 软链接复用 `frozen_global/` |
| [shared/](shared/README.md) | 多领域数据加载、评分与蒸馏公共实现 | `single_domain` 与 `transfer` 唯一代码源 |
| [paired_controls/](paired_controls/README.md) | 同更新步数的 GRPO、直接 LoRA 与 IPD+LoRA 对照 | 独立参数训练对照算法 |
| [self_evolution/](self_evolution/README.md) | Qwen3.5-9B 单模型三角色自进化（B50 双卡并发） | 9B 专用推理与并发搜索实现 |
| `vendor/` | MetaSPO 任务实现与 GEPA 源码 | 来源见 [THIRD_PARTY.md](../THIRD_PARTY.md) |
| `scripts/` | 历史批次调度与采样对比脚本 | 沿用原批次目录约定 |

## 数据与模型准备

* 模型目录通过环境变量 `PROMPT_DISTILL_MODEL_ROOT=/data/wuyuhang/projects/models/backbone` 指定。
* Review 数据集已内置于仓库根目录 `../datasets/amazon/`。
* 多领域预检示例：

```bash
python3 ../run.py transfer --domain global --sampling cluster --seed 42 --preflight
```

[返回项目首页](../README.md)
