# 数据集说明（`datasets.md`）

实验覆盖 **4 个核心领域**（共 16 个源任务、12 个未见目标测试任务），所有方法均使用完全一致的源/目标划分与随机种子（`42 / 43 / 44`）。

| 领域 | 源任务（训练 / 开发，每任务 50 题） | 目标任务（Held-out 测试集） | 评测指标 | 输出长度上限 |
| :--- | :--- | :--- | :--- | :---: |
| **Medical** (`medmcqa`) | `ob_gyn`, `medicine`, `pharmacology`, `pathology` | `dental` (500), `anatomy` (234), `surgery` (369), `pediatrics` (234) | Exact Option Accuracy | `512` |
| **Review Analysis** (`amazon`) | `beauty`, `game`, `baby`, `office` | `electronics` (500), `pet` (500), `sports` (500) | Exact Rating Accuracy | `64` |
| **Reasoning** (`bigbench`) | `logic_grid_puzzle`, `tracking_shuffled_objects`, `logical_deduction`, `temporal_sequences` | `object_counting` (200), `reasoning_colored_objects` (400), `epistemic` (400) | Exact Match Accuracy | `512` |
| **Grounding** (`grounding`) | `squad`, `hotpot_qa`, `trivia_qa`, `drop` | `natural_questions` (500), `web_qa` (500) | Normalized EM | `512` |

- **开发集（Dev Set）**：Fast-IPD 从每个领域 4 个源任务各取前 4 题，组成固定 16 题均衡开发集，用于单调 Playbook 门控与 Teacher 权重锁。
- **跨任务迁移（Global）**：合并上述源任务与目标任务，另加 `ner`（`crossner_ai`）等 13 个目标任务统一评测。
- **测试协议**：所有权重优化方法（原生 IPD、Fast-IPD、GRPO、LoRA）在目标测试集上**仅使用原始默认提示词 $(S_0, U_0)$** 进行 zero-shot greedy 评测，零额外上下文开销。
