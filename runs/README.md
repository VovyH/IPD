# 历史运行路径

新的结果入口是 [results/](../results/README.md)，按方法和模型查找。此处的领域目录为兼容链接，历史脚本仍可通过原路径读取同一份结果。

先选 benchmark，再选随机种子。`seed42`、`seed43`、`seed44` 是三次使用不同随机初始化和采样的重复实验。相同种子下的不同子目录表示实验条件。

以 Medical 种子 42 为例。

```text
runs/medical/seed42/
├── result.json          四簇 IPD 的完整测试结果
└── random/
    └── result.json      随机选题 IPD 对照
```

先打开 [Medical 指标表](../results/ipd/Qwen3-0.6B/medical/metrics.md) 看三个种子的表现，再查 [seed42/result.json](medical/seed42/result.json) 中的模型回答。一个 `result.json` 可能有数十 MiB，因为它记录逐题回答、解析结果和错题。

## 各 benchmark 的含义

| 目录 | 训练与测试内容 | 目标指标 |
|---|---|---|
| `review_analysis/` | 源商品类目训练，目标商品类目做 1–5 星分类 | accuracy |
| `medical/` | 源医学科目训练，留出医学科目测试 | accuracy |
| `reasoning/` | 源推理任务训练，留出推理任务测试 | accuracy |
| `grounding/` | 源问答数据训练，留出问答数据测试 | 归一化完全匹配 EM |
| `crossner_ai/` | 源实体领域训练，AI 领域测试 | 实体 micro-F1 |
| `global/` | 聚合五领域的源任务训练，评估留出的目标任务 | 按领域等权平均 |
| `ifbench/`、`livebench_math/` | 早期提示搜索记录 | 当前只有 seed42 的搜索记录 |

HotpotQA 独立实验的指标页记录“未找到最终测试结果”；Grounding 的源任务中使用过 HotpotQA。这两处有各自的任务定义。

## 同一种子里的实验条件

| 路径 | 怎样理解 |
|---|---|
| `result.json` | 四簇版 IPD 主结果，每次参数更新尽量覆盖四类问题 |
| `random/result.json` | 随机选题版 IPD 对照 |
| Review 的 `lora_sft/result.json` | LoRA-SFT 对照，含两个训练预算条件，指标在 `results/sft/` |
| Global 的 `frozen_u0/result.json` | 原始 0.6B 固定权重，换系统提示的诊断 |
| CrossNER 的 `paper_8b/result.json` | 早期使用 8B 学生的单独实验 |

四簇和随机两组主实验使用 0.6B 学生，8B 提示优化器负责写提示。`paper_8b/` 对应不同的学生大小，在指标页单列。

## result.json 中的常见字段

Medical 等任务的 `targets.original_U0` 是默认用户提示下的逐任务测试结果。`targets.fixed_10UP` 是固定十条用户提示下的结果和平均分。每个任务内的 `accuracy` 存 0–1 分数，`responses` 存原始文本，`predictions` 存解析后的答案，`correct` 标记每题是否正确，`wrong` 存错题反馈。

Review 的早期文件使用字段名 `final_original_user` 和 `final_fixed_qwen_users`，分别对应 U₀ 和 10UP。`initial_original_user` 保存训练前默认模型的结果。NER 文件的 `accuracy` 字段按其 `metric` 实际存实体 micro-F1。

`initial_selection`、`final_selection` 来自源任务，描述训练中的选择分数。`history` 记录各轮接受了哪些权重。`retained_steps` 计算最终参数路径上的训练步数，`total_steps` 计入尝试后被拒绝的分支。

## 哪些运行有更多中间文件

原版 Review 的随机选题与 SFT 记录还保存了配置、数据清单、候选提示和训练轨迹。其他领域在这次归档中主要收录最终结果；详细中间文件的服务器位置见 [sources.json](../results/sources.json)。

| 文件 | 用途 |
|---|---|
| `config.json` | 模型、种子、学习率、候选数和训练步数 |
| `data_manifest.json` | 实际数据标识，核对任务和数据划分 |
| `round_1_users.json`、`round_1_systems.json` | 第 1 轮候选用户提示和系统提示 |
| `trials/*.json` | 每个候选分支的源任务分数与接受情况 |
| `history.json` | 整轮训练与选择轨迹 |
| `selection_locked.json` | 测试前锁定的选择结果 |
| `result.json` | 最终测试结果与完整模型回答 |

根目录的 `matched_seed42`、`lora_sft_seed42` 等符号链接供旧报告脚本访问，分别指向 Review 的 `random/`、`lora_sft/`。新读者从 benchmark 目录进入即可。

[查看按方法整理的指标](../results/README.md)
