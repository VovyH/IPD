# 机理分析：为什么 Fast-IPD 更快、什么时候赢/输 GRPO（含泰勒展开推导）

![Pareto Efficiency Frontier](figures/fig1_pareto_efficiency.png)

## 1. 为什么 Fast-IPD 比原生 IPD 快 14×、比 GRPO 快 2.1×？

1. **相比原生 IPD（`~249.8m → 18.14m`，快 ~13.8×）**：
   原生 IPD 每轮要为 10 个系统提示词候选**分别执行一遍完整的试蒸馏**（总更新步数达 `220–330` 步）；Fast-IPD 改为**单轨流式演化**：每 10 步由 8B 生成增量 Playbook Delta，用 16 题开发集做一次轻量 greedy 门控即可放行，砍掉了 ~90% 的冗余试蒸馏开销。
2. **相比 GRPO ($G=8$)（`37.64m → 18.14m`，快 2.08×）**：
   GRPO 每批 16 题必须采样 8 条轨迹（**`128` rollouts/step**）；Fast-IPD 仅需学生采样 1 条 + 仅对错题由教师补采 1 条（**平均 `24–29` rollouts/step**，**采样预算直接节省 `4.4×–5.3×`**）。

![Mechanism & Sampling Efficiency](figures/fig2_mechanism_efficiency.png)

---

## 2. 二阶泰勒展开视角：第一项式（方向增益）vs. 第二项式（曲率代价）

把策略目标函数 $\mathcal{J}(\theta)$ 在当前参数 $\theta$ 处做二阶泰勒展开（结合 Fisher 信息矩阵 $F_\theta$ 度量单步 KL 曲率）：

$$\mathcal{J}(\theta + \eta\hat{g}) - \mathcal{J}(\theta) \;\approx\; \underbrace{\eta\,\big\langle \nabla_\theta \mathcal{J}(\theta),\; \hat{g} \big\rangle}_{\text{第一项式 } T_1\text{：一阶方向增益}} \;-\; \underbrace{\frac{1}{2}\,\eta^2\,\hat{g}^\top F_\theta \hat{g}}_{\text{第二项式 } T_2\text{：二阶曲率/漂移代价 }\approx D_{\text{KL}}(p_{\theta+\Delta\theta}\|p_\theta)}$$

其中：
- $T_1$ 决定“油门往正确方向推了多少”；
- $T_2 \le \frac{1}{2}\eta^2 \lambda_{\max}(F_\theta)\|\hat{g}\|_2^2$ 衡量分布剧烈变化带来的遗忘/崩坏风险；
- **只有 $T_1 > T_2$ 时模型才净涨点**。

### 为什么不同方法在不同任务上表现分化？

1. **Medical（4 选 1）与 Reasoning（逻辑推理）：Fast-IPD 稳赢 GRPO**
   - 在 `medmcqa` 等选择题上，GRPO 即使瞎猜也有 `25%` 蒙对率，$G=8$ 时大量“推理瞎编但蒙对选项”的组产生含噪 1-bit 梯度；
   - Fast-IPD 虽然只取 `(Student 错, Teacher 对)` 的样本（有效纠错率 ~14–15%），但每个样本提供**逐 token 全词表 KL 分布**，方向纯度远高于 1-bit 标量，且受 `clip_grad_norm_(1.0)` 与锚定 KL（`0.04`）保护，在 **Medical (`32.69% > 32.27%`)** 和 **Reasoning (`46.14% > 45.78%`)** 上双赢 GRPO。

2. **Grounding（长上下文开放抽取）：GRPO 稳赢所有流式 IPD**
   - 开放式实体抽取几乎无法靠蒙答对，GRPO 只要 8 次采样里命中 1 次就是高质量真信号（`mixed_groups/16 = 35.2%`）；
   - 而 `0.6B` 教师加了提示词也很难凭空看懂超长上下文里的生僻实体，纠错率仅 **`4.0%`**（每步不足 1 题）。极少数长轨迹上的 Off-Policy FKL 带来剧烈梯度抖动（未裁剪 `grad_norm` 均值 `15.1`），出现 $T_2 > T_1$，导致无法超越靠真实 reward 试错的 GRPO。

![1st-Order and 2nd-Order Signals](figures/first_second_order_signals.png)
