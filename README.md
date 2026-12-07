# IPD · Iterative Prompt Distillation & Fast-IPD

本仓库包含两个完全解耦的核心训练入口：
1. **原生 IPD（`train_ipd.py` / `run.py` / `prompt_distill/`）**：多轮双层提示词搜索 + 试蒸馏筛选，精度上限高。
2. **Fast-IPD（`experiments/paired_controls/train_fast_ipd.py`，即 Gated ACE-IPD）**：单轨流式提示词演化 + 开发集单调门控（Monotonic Playbook Gate）+ 双向验证蒸馏（$G \le 2$），在保持零额外推理开销的前提下，将训练耗时压缩至 **GRPO ($G=8$) 的一半**、原生 IPD 的 **1/14**。

---

## 一、 文档导航（`docs/`）

- [docs/method.md](docs/method.md) · [docs/METHOD.md](docs/METHOD.md)：Fast-IPD 与原生 IPD 的方法介绍及完整数学公式
- [docs/results.md](docs/results.md)：0.6B（`seed 42 / 43 / 44` 与均值）及 `Qwen3.5-9B` 自进化完整结果
- [docs/datasets.md](docs/datasets.md)：4 领域 16 源任务 / 12 目标任务数据说明
- [docs/experiment_configs.md](docs/experiment_configs.md)：实验配置、步数 $K$ 与采样预算协议
- [docs/analysis.md](docs/analysis.md)：速度与涨点原因、二阶泰勒展开梯度分析与科研图表
- [docs/lora_comparison.md](docs/lora_comparison.md)：与直接监督 LoRA（$K$ 与 $2K$ 步）对比
- [docs/operations_guide.md](docs/operations_guide.md)：项目实验操作规范（单卡串行、零静默重试、步数统一与隧道配置）

---

## 二、 如何运行

### 1. Fast-IPD（推荐，支持本地 8B / 自进化 / 闭源 API 优化器）

```bash
pip install -r requirements.txt

# 1) 默认本地 8B 优化器 + 0.6B 学生（支持 amazon / medmcqa / bigbench / grounding）
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/paired_controls/train_fast_ipd.py medmcqa --seeds 42 43 44

# 2) 自进化模式（优化器填模型本身，自动复用冻结基座权重，零额外显存）
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/paired_controls/train_fast_ipd.py medmcqa --seeds 42 \
  --student-model /path/to/model --optimizer-model /path/to/model

# 3) 闭源 / API 前沿模型作为提示词优化器（GPT-4o / Claude / DeepSeek / Gemini 等 OpenAI 兼容接口）
CUDA_VISIBLE_DEVICES=0 python3 -u experiments/paired_controls/train_fast_ipd.py medmcqa --seeds 42 \
  --steps 20 --api-model gpt-4o --api-base https://api.openai.com/v1 --api-key $OPENAI_API_KEY
```

> [!IMPORTANT]
> **关于训练步数（`--steps`）必须统一的说明**：
> - `train_fast_ipd.py` / `train_fast_ipd_4b.py` 默认使用**所有领域、所有随机种子统一的固定步数**（默认 `--steps 20`，可通过 `--steps K` 显式指定），不再继承原生 IPD（`train_ipd.py`）因门控回档而各 seed 不同的 `retained_steps`。
> - **为什么 `step` 数必须统一**：每个源子任务训练集固定为 50 题、每步每子任务采样 4 题，`--steps` 直接决定了**训练集的覆盖率、遍历轮数（epochs）与梯度更新预算**——例如 `13` 步刚好遍历 1 轮（52 次样本访问），默认 `20` 步约为 `1.6` 轮（既完整覆盖全集又避免小样本跨任务过拟合），`30–40` 步约 `2.4–3.2` 轮。若不同 seed 使用不同步数，会导致各 seed 的数据曝光量与更新步数不对等、引入额外方差。
> - 仅在需要严格复现历史原生 IPD 同预算对照表（paired control）时，才显式传入 `--paired-budget`。

### 2. 原生 IPD（`train_ipd.py` 与统一调度入口 `run.py`）

```bash
export PROMPT_DISTILL_MODEL_ROOT=/data/wuyuhang/projects/models/backbone

# Review Analysis 原生 IPD（v1，train_ipd.py 与 train.py 等价）
python3 train_ipd.py --sampling cluster --seed 42 --out runs/review_cluster_s42

# 或通过统一 CLI run.py 调度各实验目录：
python3 run.py domain --domain medmcqa --method ipd --seed 42          # 单领域
python3 run.py transfer --domain global --sampling cluster --seed 42   # 跨任务迁移
python3 run.py paired --method grpo --mode train --domain amazon --seed 42  # GRPO 对照
python3 run.py self-evolution --method ipd --domain global             # 9B 自进化
python3 run.py summarize                                               # 汇总结果
```

---

## 三、 项目目录结构

| 目录 / 文件 | 用途 |
| :--- | :--- |
| `train_ipd.py` / `train.py` / `infer.py` | 原生 IPD（v1）训练与推理入口 |
| `run.py` | 统一调度 CLI（路由至 `experiments/` 下各实验脚本） |
| `requirements.txt` | 核心依赖清单（`torch`, `transformers`, `peft`, `vLLM`） |
| [prompt_distill/](prompt_distill/) | 原生 IPD 核心模块 |
| [experiments/](experiments/README.md) | `paired_controls/`（含 `train_fast_ipd.py`、`train_grpo.py`、`train_lora.py`）、`self_evolution/`（9B 自进化）、`in_domain/`、`cross_task/` |
| [docs/](docs/README.md) | 方法、数据、配置、结果、LoRA 对比与泰勒梯度分析文档及图表 |
| [examples/](examples/README.md) | Fast-IPD 与原生 IPD 在 `0.6B` 上的运行示例与推理样例 |
| [prompts/](prompts/README.md) | `fast_ipd/`、`ipd/`（Global & Domain）、`default/`、`grpo/`、`gepa/`、`metaspo/` 演化提示词 |
| [results/](results/README.md) | 各方法指标表与逐题 `result.json` |
| [datasets/](datasets/README.md) | Review Analysis 数据集文件 |
| [scripts/](scripts/README.md) · [tests/](tests/README.md) | 汇总脚本与 19 项 CPU 单元测试（`python3 -m unittest discover -s tests -v`） |

第三方来源见 [THIRD_PARTY.md](THIRD_PARTY.md)。

---

## 四、 核心实验结果（目标默认提示 `U₀`）

详细逐种子结果文件归档于 [results/fast_ipd/](results/fast_ipd/)。

### 1. Qwen3-0.6B（3-Seed 均值：`s42 / s43 / s44`）

| 方法 | `medmcqa` | `amazon` | `bigbench` | **Avg** | **Time** *(3 领域总训练)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GEPA** | `32.30%` | `71.20%` | `41.05%` | `48.18%` | `117.62m` |
| **MetaSPO** | **`32.91%`** | `43.31%` | `42.39%` | `39.54%` | `79.76m` |
| **GRPO ($G=8$)** | `32.27%` | `73.29%` | `45.78%` | `50.45%` | `18.13m` |
| **Fast-IPD (Qwen3-8B)** | `32.69%` | `69.18%` | `46.14%` | `49.34%` | `10.47m` |
| **Fast-IPD (DeepSeek-v4-flash)** | `32.40%` | **`74.13%`** | `45.69%` | **`50.74%`** | **`8.47m`** |
| **Fast-IPD (GPT-6.1-sol)** | `31.45%` | `72.78%` | **`46.30%`** | `50.18%` | `9.43m` |

### 2. Qwen3-0.6B（`Seed 42 + Seed 44` 均值）

| 方法 | `medmcqa` | `amazon` | `bigbench` | **Avg** | **Time** *(3 领域总训练)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GEPA** | `32.40%` | `72.30%` | `40.92%` | `48.54%` | `116.81m` |
| **MetaSPO** | `32.76%` | `36.47%` | `41.80%` | `37.01%` | `~79.76m` |
| **GRPO ($G=8$)** | `31.74%` | `72.83%` | `45.88%` | `50.15%` | `~18.13m` |
| **Fast-IPD (Qwen3-8B)** | `32.51%` | `72.20%` | `46.13%` | `50.28%` | `11.40m` |
| **Fast-IPD (DeepSeek-v4-flash)** | **`32.97%`** | **`73.97%`** | `45.54%` | **`50.83%`** | **`9.58m`** |
| **Fast-IPD (GPT-6.1-sol)** | `31.45%` | `73.20%` | **`46.29%`** | `50.32%` | `10.35m` |

### 3. Qwen3.5-4B（`train_fast_ipd_4b.py`，阶段性已完成结果）

| 方法 | `medmcqa` | `amazon` | `bigbench` | `grounding` |
| :--- | :---: | :---: | :---: | :---: |
| **Default (`Qwen3.5-4B`)** | `50.60%` | `39.27%` | **`91.58%`** | `21.00%` |
| **Fast-IPD (DeepSeek-v4-flash)** | `59.28%` *(s42)* · `58.76%` *(s43)* | **`74.78%`** *(3-seed)* | `90.92%` *(s42)* | **`23.23%`** *(3-seed)* |
| **Fast-IPD (GPT-6.1-sol medium)** | — | **`74.84%`** *(3-seed)* | — | `23.10%` *(s42)* |

### 4. CrossNER 跨子域实体抽取与消融实验（`ai` & `conll2003` Micro-F1）

演化提示词保存于 [prompts/fast_ipd/crossner/](prompts/fast_ipd/crossner/)，实验记录归档于 [results/fast_ipd/](results/fast_ipd/)。

- **Qwen3-0.6B（3-Seed 均值，`--steps 20`）**：`Default 18.79%` → `Fast-IPD (Qwen3-8B, F1>=0.5) 22.37%`（`+3.58%`，`5.00m/seed`）→ **`Fast-IPD (DeepSeek-v4-flash, F1>=0.5) 23.65%`**（**`+4.86%`**，`4.72m/seed`）。
- **Qwen3.5-4B + DeepSeek-v4-flash 消融（`seed 42`，`Default = 45.74%`）**：
  - 步数消融（`shots=2`）：`step=20` **`50.19%`**（`+4.45%`） / `step=40` `44.04%` / `step=60` **`56.03%`**（**`+10.29%`**，`ai: 30.64% → 47.27%`）
  - 示例数消融（`step=20`）：`shots=2` **`50.19%`** / `shots=4` `41.40%` / `shots=8` `48.98%`

### 5. Fast-IPD + SFT vs 直接 SFT 对比（`Qwen3-0.6B`, `seed 42`, 20 步同批次 SFT）

对比脚本见 [run_sft20_paired.py](experiments/paired_controls/run_sft20_paired.py)，结果归档于 [results/fast_ipd/fast-ipd-qwen8b-sft20-0.6b/](results/fast_ipd/fast-ipd-qwen8b-sft20-0.6b/)：

| 方法 (`seed 42`) | `medmcqa` | `amazon` | `bigbench` | **Avg** | 平均训练 Loss (`amazon / bigbench / medmcqa`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Direct SFT20** *(从零直接 20 步 SFT)* | `30.34%` | `74.13%` | `44.92%` | `49.80%` | `0.1484 / 0.5157 / 0.4844` |
| **Fast-IPD + SFT20** *(Fast-IPD 初始化后 20 步 SFT)* | **`31.25%`** | **`75.40%`** | **`45.67%`** | **`50.77%`** | **`0.0883 / 0.4436 / 0.4591`** |
