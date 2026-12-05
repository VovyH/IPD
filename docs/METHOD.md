# Fast-IPD（Gated ACE-IPD）方法介绍与数学公式

## 1. 核心动机

- **原生 IPD** 通过“双层提示词搜索 + 多路外层试蒸馏”取得了优异的知识与推理精度，但外层每轮需跑多条分支试蒸馏，训练耗时极长（0.6B 四领域累计约 293 分钟）。
- **GRPO ($G=8$)** 端到端吃 0/1 奖励且稳健，但每题必须采样 8 条轨迹（128 rollouts/step），且仅提供 1-bit 轨迹级标量信号，算力开销大。
- **Fast-IPD（Gated ACE-IPD）** 将 **ACE 增量 Playbook 演化 + 开发集单调门控 + 双向验证在线蒸馏（$G \le 2$）** 结合成单轨流式闭环：推理阶段**完全丢弃 Playbook 与示例**，仅凭默认提示词 $S_0$ 零开销部署，同时在 Medical 与 Reasoning 上超越 GRPO 且速度提升 **1.5×–2.1×**。

---

## 2. 符号定义

- $p_\theta(y \mid S_0, x)$：可训练学生模型（`Qwen3-0.6B` + LoRA 参数 $\theta$），训练与部署均只看默认系统提示词 $S_0$ 与原始用户模板 $U_0(j, x)$。
- $p_{\phi_t}(y \mid P_t, x)$：冻结教师模型（同架构 LoRA 快照 $\phi_t$），携带第 $t$ 步演化后的 Playbook $P_t$。
- $p_{\text{base}}(y \mid S_0, x)$：冻结初始基座模型（关闭 LoRA 适配器）。
- $P_t = (\mathcal{R}_t,\, \mathcal{H}_t,\, \mathcal{E}_t)$：第 $t$ 步的 Playbook 状态：
  - $\mathcal{R}_t$：跨任务共享规则集（$|\mathcal{R}_t| \le 6$）；
  - $\mathcal{H}_t$：逐任务提示字典 $\mathcal{H}_t[j]$；
  - $\mathcal{E}_t$：FIFO 已解决示例池（每任务最多保留 2 条最新答对样本）。
- $\mathcal{D}_{\text{dev}}$：固定 16 题均衡开发集（4 个源任务各取前 4 题）。

---

## 3. 完整流程与数学公式

### Step 0：热启动与开发集构建
学生模型 $p_{\theta_0}$ 在第 0 批训练题上以默认 $(S_0, U_0)$ 做 greedy 推理：答对的样本存入 $\mathcal{E}_0$，答错的按子任务记入错题本。

### Step 1：Teacher 组装提示词（$\oplus$ 表示文本拼接）
对任务 $j$ 的输入 $x$，教师策略 $q_t(y \mid x) \triangleq p_{\phi_t}(y \mid S_{\text{tea}}(P_t, j),\, U_{\text{tea}}(P_t, j, x))$ 所见输入为：

$$S_{\text{tea}}(P_t, j) = S_0 \;\oplus\; \text{Bullets}(\mathcal{R}_t) \;\oplus\; \mathcal{H}_t[j], \qquad U_{\text{tea}}(P_t, j, x) = \text{FewShot}(\mathcal{E}_t[j]) \;\oplus\; U_0(j, x)$$

### Step 2：Teacher 权重单调锁 + 开发集 Playbook 门控（每 10 步或低修正率触发）
1. **Teacher 权重单调锁**：用当前学生（默认 $S_0$）测 $\mathcal{D}_{\text{dev}}$ 真实 greedy 准确率，只有不低于历史最优时才同步权重：
   $$\phi_{t+1} = \begin{cases} \theta_t, & \text{if } \text{Acc}_{\text{stu}}(\theta_t, \mathcal{D}_{\text{dev}}) \ge \text{Acc}_{\text{best}} \\ \phi_t, & \text{otherwise} \end{cases}$$

2. **ACE 增量演化与单调 Playbook Gate**：8B 优化器从各任务均衡抽取最多 2 条错题打包生成 JSON delta（`add_rules`、`prune_ids`、`task_hints`），得到候选 $P' = \text{ApplyDelta}(P_t, \Delta P_t)$。用冻结教师 $\phi_{t+1}$ 在 $\mathcal{D}_{\text{dev}}$ 上对比新旧版本：
   $$P_{t+1} = \begin{cases} P', & \text{if } \text{Acc}_{\text{tea}}(\phi_{t+1}, P', \mathcal{D}_{\text{dev}}) \ge \text{Acc}_{\text{tea}}(\phi_{t+1}, P_t, \mathcal{D}_{\text{dev}}) \\ P_t, & \text{otherwise} \end{cases}$$

### Step 3：在线采样与双边验证过滤（$G \le 2$）
对当前 batch $\mathcal{B}_t$（16 题）：
1. **Student 采样（$G=1$）**：$y_{\text{stu}} \sim p_{\theta_t}(\cdot \mid S_0, x)$，错题集为 $\mathcal{W}_t = \{x \in \mathcal{B}_t : r(x, y_{\text{stu}}) = 0\}$。
2. **Teacher 纠错（仅对 $\mathcal{W}_t$）**：$y_{\text{tea}} = \arg\max_y q_{t+1}(y \mid P_{t+1}, x)$。
3. **有效蒸馏集合**：
   $$\mathcal{V}_t = \big\{(x, y_{\text{stu}}, y_{\text{tea}}) : x \in \mathcal{W}_t,\; r_{\text{stu}}(x)=0,\; r_{\text{tea}}(x)=1\big\}$$
   同时更新规则 `helpful / harmful` 计数，若 `harmful > helpful + 3` 自动剪枝。

### Step 4：双向验证蒸馏 + 基座锚定正则
记平均 token 级全词表 KL 散度为 $\overline{D}_{\text{KL}}(A \,\|\, B;\, \text{prefix}, y)$。当 $|\mathcal{V}_t| > 0$ 时，优化以下三项联合损失（$\lambda_{\text{RKL}} = 0.25$，$\beta_{\text{anc}} = 0.04$）：

$$\mathcal{L}(\theta) = \underbrace{\frac{1}{|\mathcal{V}_t|}\sum_{\mathcal{V}_t} \overline{D}_{\text{KL}}\!\big(q_{t+1}(\cdot \mid P_{t+1}, x) \,\|\, p_\theta(\cdot \mid S_0, x);\; y_{\text{tea}}\big)}_{\text{正向 Forward KL（权重 }1.0\text{，拉向正确分布）}} \;+\; \underbrace{\frac{\lambda_{\text{RKL}}}{|\mathcal{V}_t|}\sum_{\mathcal{V}_t} \overline{D}_{\text{KL}}\!\big(p_\theta(\cdot \mid S_0, x) \,\|\, q_{t+1}(\cdot \mid P_{t+1}, x);\; y_{\text{stu}}\big)}_{\text{负向 Reverse KL（权重 }0.25\text{，推离错误轨迹）}} \;+\; \underbrace{\frac{\beta_{\text{anc}}}{|\mathcal{A}_t|}\sum_{x \in \mathcal{A}_t} \overline{D}_{\text{KL}}\!\big(p_\theta(\cdot \mid S_0, x) \,\|\, p_{\text{base}}(\cdot \mid S_0, x);\; y_{\text{stu}}\big)}_{\text{基座锚定 KL（权重 }0.04\text{，防止遗忘）}}$$

梯度裁剪与更新（$\eta = 5\times 10^{-6}$）：

$$\theta_{t+1} = \theta_t - \eta \cdot \text{ClipNorm}\big(\nabla_\theta \mathcal{L}(\theta_t),\, 1.0\big)$$

### Step 5：零开销部署
训练结束后丢弃 $P_T$ 与 $\phi_T$，测试时直接运行 $p_{\theta_T}(y \mid S_0, U_0(j, x))$。
