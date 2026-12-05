# `Qwen3-0.6B` 示例：Fast-IPD vs. 原生 IPD

## 1. Fast-IPD（Gated ACE-IPD）真实运行示例（`amazon seed 42`, Step 1）

1. **演化出的 Playbook（存放在 `prompts/fast_ipd/Qwen3-0.6B/amazon/seed42_playbook.json`）**：
   - **共享规则（`rules`）**：
     - `Reward positive sentiment with higher scores for clear, specific praise.`
     - `Penalize negative sentiment with lower scores for vague, general complaints.`
   - **任务提示（`task_hints`）**：
     - `beauty`: `Focus on product performance and user satisfaction in skincare reviews.`
     - `game`: `Highlight gameplay experience and personal preference in gaming reviews.`
2. **Teacher 组装的输入**：
   - `System`: `S0 + Guidelines + Task-specific rule (beauty)`
   - `User`: `1-2 条已答对示例 + 原始题干 U0`
3. **Student 蒸馏与日志（`step 1`）**：
   - Student 仅看 `(S0, U0)` 采样 16 题，答对 6 题（`student_reward = 37.5%`），答错 10 题；
   - Teacher 重做这 10 题，成功纠错 **4 题**（`verified_teacher_fixes = 4`）；
   - 在这 4 题上执行 `FKL (0.0638) + 0.25 * RKL (0.1018) + 0.04 * Anchor KL`，单步耗时 **`3.01 秒`**；
   - 20 步结束后丢弃 Playbook，Student 仅凭 `(S0, U0)` 在未见测试集达到 `72.00%`（`seed 44` 综合最优：`medmcqa 33.11%`、`bigbench 46.42%`、`amazon 72.40%`）。

---

## 2. 原生 IPD（v1）真实演化示例（`medmcqa seed 42`）

1. **两步法重写整段提示词（存放在 `prompts/ipd/Qwen3-0.6B/`）**：
   - 每轮由 8B 先输出 `<Analysis>` 诊断错因，再完整重写 `<improved_system_prompt>`（只看分析不看原题）和各任务 `<improved_instruction_prompt>`；
   - 外层对 10 个系统提示词候选各自执行完整试蒸馏，根据默认 `(S0, U0)` 源任务得分择优保留；
   - `seed 42` 上 `medmcqa` 达到 `33.71%`（3-seed 均值 `31.78%`），优化总耗时 `~50.2 分钟`（Fast-IPD 仅需 `3.34 分钟`）。
