# IPD 方法说明：公式、符号与完整流程

核对日期：2026-11-27。以下数值描述默认配置；可调参数与最新启动命令见 [README](../README.md)。已有 PDF 保留重构前的方法快照，CLI 以 README 为准。


## IPD：让优化提示词的收益留在参数里

本文以 39 服务器当前实现为准，核对日期为 2026-11-27。对话里曾称 IPO；代码正式使用 IPD（Iterative Prompt Distillation）。这里只说明现有实验方法，不把尚未实现的设想混入流程。

> 核心问题：一段 prompt 能让模型答得更好，但部署时能否拿掉它，仍保留收益？我们的做法是：搜索指导 → 用指导构造冻结教师 → 在学生自己的回答轨迹上蒸馏 → 拿掉指导选模型。

| 角色 | 实际模型 | 输入与职责 |
|---|---|---|
| 提示词优化器 O | Qwen3-8B，冻结 | 读取 source 错题、标签和旧 prompt，产出新 prompt；不提供蒸馏 logits。 |
| 教师 T | 当前 Qwen3-0.6B 的冻结副本 | 接收优化后的 prompt；对学生已生成的 token 前缀计算分布。 |
| 学生 M | Qwen3-0.6B + 可训练 LoRA | 始终接收 S0/U0；通过反向 KL 更新 LoRA。 |

### 一轮完整过程

① 固定当前模型，每个 source task 搜索 U*。② 用 S0/U* 做教师指导，联合蒸馏一次；默认输入下 source 涨分才接受。③ 固定这些 U*，从多个 source task 的错题生成共享 system 候选。④ 每个 system 候选独立蒸馏，保留默认输入下最好的模型。⑤ 判断整轮是否涨分；满足早停即锁定权重，最后评测 target。

### 到底内化了什么？

内层让学生学习 task user prompt 引起的条件分布变化；外层让学生学习“候选 system + 各 task U*”的联合指导。它们共同写入同一套 LoRA。不是把 prompt 文本逐字存进去，也没有单独的 system 参数区或 user 参数区。外层包含继续学习 U* 的作用，不能把全部收益归因于 system。

推理只需要基座、最终 LoRA 和原始 S0/U0。无需 8B、教师模型或搜索出来的 U*/S*。


## 符号约定：先把对象分开

| 符号 | 含义 |
|---|---|
| j，J | source task 编号；本实验 J = 4。 |
| D_j = {(q_i,a_i)} | 第 j 个 source 数据集；q 是评论问题，a 是真实星级标签。 |
| q；a；y | q 为输入；a∈{1,…,5} 是 gold；y=(y₁,…,y_L) 是学生生成的 token 序列，二者不能混用。 |
| S0；U0；U_j* | 固定默认 system；固定默认 user 模板；当前轮第 j 个 task 选出的 user 模板。 |
| S^(k)；U* | 第 k 个 system 候选；U* 表示四个 task 模板的集合。 |
| C(S,U;q) | 把 q 填入 U，再以 system/user 角色调用模型 chat template 得到的 token 上下文。 |
| B_j(q) | 默认学生上下文 C(S0,U0;q)。本实验所有 task 用同一个 U0，j 仅用于标记任务。 |
| H_j(q) | 教师上下文 C(S,U_j*;q)，S 随内层/外层候选变化。 |
| θ_base；φ | 冻结的 0.6B 基座；可训练 LoRA 参数。p_φ 省略固定的 θ_base。 |
| φ0；φ^r；φ̄ | 零影响的初始 LoRA；第 r 轮结束保留的 LoRA；一次蒸馏开始时的冻结教师快照。 |
| t；L；词表；b | 答案 token 位置；轨迹长度；词表；一个 batch 的样本数。 |
| A_j；V(φ) | 带指定 prompt 的 task 准确率；默认输入下 source 宏平均准确率。词表在公式中写作花体 V。 |
| D(φ;S,U*) | 从 φ 出发，按指定教师上下文进行一个 10 步蒸馏块的算子。 |

> 你之前问的 B_j 不是优化出来的 U_j*。B_j 是完整默认输入上下文，包含 S0、U0 和当前问题 q；它是学生训练与部署时共同使用的输入。

为避免“样本”和“任务”混淆：每个 task 是商品类目；同一个 task 下有多条评论。一个 domain 则包含多个商品类目。


## 数据与输入：哪些可见，哪些只评测

| 用途 | 任务与数量 | 实际使用 |
|---|---|---|
| Source | Beauty / Game / Baby / Office<br>各 50 条，共 200 条 / seed | 同一批数据用于错题反馈、prompt 筛选、蒸馏抽样、模型选择与早停。 |
| Target | Electronics / Pet / Sports<br>各 500 条，共 1,500 条 | 锁定权重后评测；不反馈给 writer，不反向传播，不用于接受候选或停止。 |

每个本地类目 JSON 含 train/test 各 2,000 条记录。本实验 source 从 train 以训练 seed 打乱后取 50 条；target 从 test 固定 seed42 打乱后取 500 条。训练种子 42/43/44 共用同一 target 集。不是额外加入 200 条验证数据：self.val[task] 与 self.train[task] 是同一批。

### 训练记录与默认模板

```text
{"question": "title: ...\ntext: ...", "answer": 5, ...}

S0 = "You are a helpful assistant."
U0 = "Predict the customer's rating from 1 to 5."
     + "<Question>{question}</Question>\n"
     + "At the end present your answer in <answer> and </answer>."
```

这里的换行拼接为了阅读；代码中的第一句与 <Question> 直接相接。输入使用 system/user 消息角色，add_generation_prompt=True，enable_thinking=False；不是随意把三段裸文本连接起来。sentiment 等额外字段不用于当前训练。

### 标签到底在哪里起作用？

gold a 用于判断错题、给 8B 提供纠错信息、筛选 prompt 和筛选权重。蒸馏 loss 不直接计算 gold 答案交叉熵。因此这是“有标签反馈的提示词搜索 + 分布蒸馏”，不能表述为无需训练数据或无需标签。

> 严格泛化边界：seed42 有一条 game source 评论与 target 文本哈希重合；代码仅审计、未排除。seed43/44 的 source-target 哈希审计为空。目标类目未参与优化，但当前实验不能宣称所有 seed 均完全无文本重合。


## 内层：先找 user 指导，再试着内化

### A. 固定权重，为每个 task 选 U_j*

当前模型是上一轮保留的 φ^(r−1)。在每个 task 的 50 条 source 上，用 S0/U0 作答，从错题中随机取最多 3 条。给 8B 的案例包括 system、填入问题的 user、原回答、预测值和真实标签。每个新候选经历一次分析调用和一次改写调用。

$$
U_j^*=\underset{U\in\{U_0,U_j^{(1)},U_j^{(2)},U_j^{(3)}\}}{\mathrm{argmax}}\ A_j(\phi^{r-1};S_0,U)
$$

式 1：每个 task 只根据自己的 source 准确率挑 user prompt。

三个候选均从 U0 和同一批错题独立生成，不是 U0→U1→U2 的逐次改写链。候选必须包含 {question} 且解析格式有效；无效候选记为 −1。默认 U0 也参与比较，并列保留更早候选。此阶段不更新模型权重。

### B. 四个 task 联合蒸馏一次

$$
\widetilde\phi_{\rm in}=\mathcal{D}(\phi^{r-1};S_0,\{U_j^*\}_{j=1}^{4})
$$

式 2：冻结教师等于块开始时的学生；教师用 S0/U*，学生用 S0/U0。

一次蒸馏块为 10 个梯度步。每步从四个 task 各抽 4 条，共 16 条；四类数据一起更新同一套 LoRA，而不是每个 task 独立得到一个模型。具体 KL 公式见下一页。

$$
\phi_{\rm in}=\underset{\phi\in\{\phi^{r-1},\widetilde\phi_{\rm in}\}}{\mathrm{argmax}}\ V(\phi)
$$

式 3：接受对象是蒸馏后的权重，不是单看优化 prompt 的分数。

用默认 S0/U0 在全部 200 条 source 上评测候选；严格涨分才接受，否则恢复上一轮权重。并列保留原模型。内层回滚后，刚搜索到的 U* 仍保留，供本轮外层使用。

> 两个分数含义不同：式 1 测“带新 prompt 直接作答”；式 3 测“拿掉新 prompt 后，更新后的模型是否更好”。这正是本实现试图优化的可内化收益。


## 蒸馏公式：学生自己生成，教师提供分布

固定一个候选 (S,U*) 和块起点 φ̄。教师参数在整个 10 步块中不变；学生从同一 φ̄ 初始化，每步变成 φ_s。针对当前 batch 的每条问题，先由学生使用默认输入生成一条轨迹：

$$
y\sim p_{\phi_s}(\cdot\mid B_j(q)),\qquad B_j(q)=C(S_0,U_0;q)
$$

式 4：on-policy 采样；temperature=1，最多生成 64 个 token。

在同一条已采样轨迹的每个位置 t，学生和教师都读到相同的 y_<t，但前面的任务指导不同：

$$
P_t(v)=p_{\phi_s}(v\mid B_j(q),y_{<t})
$$

式 5a：学生的下一 token 分布。

$$
Q_t(v)=p_{\bar\phi}(v\mid C(S,U_j^*;q),y_{<t})
$$

式 5b：冻结教师的下一 token 分布；教师不单独生成答案。

$$
\widehat{\mathcal{L}}_{\rm IPD}=\frac{1}{b}\sum_{i=1}^{b}\frac{1}{L_i}\sum_{t=1}^{L_i}\sum_{v\in\mathcal{V}}P_{i,t}(v)\log\frac{P_{i,t}(v)}{Q_{i,t}(v)}
$$

式 6：batch 平均、样本内 token 平均的反向 KL：KL(学生 || 教师)。

每个位置对完整词表求和，不只是提高已生成那个 token 的概率；仅对答案位置算 loss，prompt token 不参与。不同长度答案先各自取平均，再对 batch 平均，避免长答案天然占更大权重。

### 一个具体例子

学生在默认输入下生成 <answer>4</answer>。教师读到优化指导和相同前缀，在预测星级的位置可能更偏向 5。loss 让学生的整个词表分布靠近教师。这里的 4 来自学生采样，不是 gold；教师可能也会错，最后要靠默认输入下的 source 评分筛掉无收益更新。

> 此 loss 不含答案 gold CE，也没有额外的通用能力惩罚或计算成本惩罚。学习率、步数、LoRA rank 等是优化配置，不是另加的多项损失系数。


## 梯度与参数：到底更新了哪里

### 固定基座，只更新 LoRA

$$
W_{\rm eff}=W_{\rm base}+\frac{\alpha}{r_L}BA,\qquad r_L=16,\quad\alpha=32
$$

式 7：A/B 是低秩矩阵；r_L 是 LoRA rank，与轮次 r 区分。

LoRA 覆盖 q_proj、k_proj、v_proj、o_proj、gate_proj、up_proj、down_proj。基座不更新；dropout=0，bias=none。教师拷贝块开始时的 LoRA 并 requires_grad=False；每个块结束断言教师参数变化量为 0。

### 每个梯度步的实际执行

```text
1. 将当前学生 LoRA 同步给 vLLM，生成当前 batch 的 y。
2. 对每条 y：
   teacher_logp = log_softmax(teacher(H_j(q), y_<t))  # no_grad
   student_logp = log_softmax(student(B_j(q), y_<t))
   kl = mean_t(sum_vocab(exp(student_logp) *
                        (student_logp - teacher_logp)))
   backward(kl / batch_size)
3. clip_grad_norm_(LoRA, 1.0)
4. AdamW.step()
```

微批为单条样本，累计 16 条的梯度后更新一次。AdamW 学习率 5×10⁻⁶，weight_decay=0，每个候选重新建立优化器，不继承上一候选的动量。训练前向 BF16，logits 转 FP32 后计算 log-softmax 和 KL。model.eval() 不关闭自动求导；这里 dropout 本来就为 0。

### “on-policy”的精确定义

每一步都用当前学生重新采样，因此轨迹来自当前策略；但 token ID 被当作固定数据，不对离散采样过程反传。式 6 是采样轨迹上的可微 KL 代理目标，代码没有 REINFORCE 项。不能把它声称为对“轨迹分布也依赖参数”的完整期望目标做无偏全梯度。

> 特殊情况：若教师仍用 S0/U0，且块起点师生权重相同，理论 KL 为 0。代码直接跳过更新，避免数值残差被 Adam 放大。若 S=S0 但 U*≠U0，则不是零 KL，仍会训练。


## 外层：选择最值得内化的 system 指导

### C. 固定各 task 的 U*，生成共享 system 候选

在内层接受或回滚后的 φ_in 上，用 S0/U_j* 重新收集错题。每个 source task 最多取 2 条，合并最多 8 条错题，再让 8B 独立生成 9 次 system 候选。每次仍是“分析 + 改写”两次调用。候选列表加入 S0；无效项或完全重复项不进入蒸馏列表。令 K 为有效且去重后的新候选数，K≤9，连同 S0 至多 10 个候选。

外层看到的是同一个 source domain 下四个 task 的错误反馈，不是 Electronics/Pet/Sports 的错误。外层阶段不重新搜索 U*，也不训练 8B。

$$
\widetilde\phi_k=\mathcal{D}(\phi_{\rm in};S^{(k)},\{U_j^*\}_{j=1}^{4})
$$

式 8：每个候选都从同一个 φ_in 出发，而不是接着上一候选继续训练。

对每个 k：学生恢复 φ_in，教师恢复并冻结同一 φ_in；新建 AdamW；训练 10 步；用默认输入算 V。所有 system 候选使用相同的 batch 抽样种子和逐步生成种子，尽量控制候选比较中的随机差异。不同权重仍可能生成不同轨迹。

$$
\phi^r=\underset{\phi\in\{\phi_{\rm in},\widetilde\phi_0,\ldots,\widetilde\phi_K\}}{\mathrm{argmax}}\ V(\phi)
$$

式 9：保留内层模型作兜底，只有严格更高的候选才替换它。

### 默认 system 候选为什么必须保留？

S0 候选仍可在优化的 U* 下继续蒸馏 10 步，它帮助判断收益是否只是“多训练一次 user 指导”。不训练的 φ_in 也同时保留，所以候选整体退步不会覆盖已经获得的好权重。

> 这不是纯粹的“system prompt 文本优化”：最终比较的是各 prompt 经短程蒸馏后得到的模型。外层权重既可能继承内层收益，也可能获得新的 system/user 联合收益。

每一轮重新以默认 S0/U0 作为文本搜索起点；跨轮累计的是被接受的权重，不是把上一轮选出的长 prompt 持续拼接进输入。


## 如何选模型，什么时候停止

$$
V(\phi)=\frac{1}{4}\sum_{j=1}^{4}\frac{1}{50}\sum_{(q,a)\in D_j}\mathbf{1}[\operatorname{parse}(\operatorname{Greedy}(p_\phi(\cdot\mid B_j(q))))=a]
$$

式 10：默认输入下四个 source task 的平均准确率；每类权重相同。

validate() 使用独立 FP16 validator，加载当前学生 LoRA，固定每批 25 条，贪心解码最多 64 token。这样减少动态 batch 改变选模结果的问题。prompt 筛选则使用 vLLM，所以不要把两种后端的分数混为完全同一项测量。

$$
\mathrm{stop}\ \Longleftrightarrow\ r\geq2\ \mathrm{and}\ V(\phi^r)\leq V(\phi^{r-1})+10^{-12}
$$

式 11：从第二个完整轮次开始，若没有严格提升，就不再进入下一轮。

比较发生在内层和全部外层候选完成之后。第一轮即使未涨分，也会允许第二轮；内层涨分、外层无新增收益仍可构成整轮涨分。最多 3 轮；10⁻¹² 只是浮点比较容差，不是需调参的业务阈值。target 不参与早停。

| seed | 第 1 轮 | 第 2 轮 | 保留权重 | 保留步数 |
|---|---|---|---|---|
| 42 | 72.50% | 72.50% | r1_system3 | 20 |
| 43 | 71.00% | 71.00% | r1_system7 | 20 |
| 44 | 73.00% | 73.00% | r1_inner | 10 |

这些是 source 选模分数，不是 target 泛化成绩。旧实验实际跑满 3 轮；按新规则回放，三个 seed 均应在第 2 轮停止。已核对第二轮保留权重与原 final 文件逐字节一致，因此直接复用已有模型和评测，无需重训。

### 历史成本不能被改写

保留步数只计算最终参数路径：seed42/43 为内层 10 步 + 一个外层 10 步，seed44 只有内层 10 步。被拒绝候选也消耗计算。历史三轮总更新分别 310/290/330；按新规则到第二轮为 220/200/220。差额只是未来可避免成本，不是过去已经节省的成本。

当前 train.py 和 scripts/run_seeds.sh 均默认启用早停。历史 matched_seed* 结果按固定三轮生成；复现固定轮数需显式传 --no-early-stop，并使用新的输出目录。


## 推理流程与严格输入输出

$$
\widehat a=\operatorname{parse}(\operatorname{Greedy}(p_{\phi^*}(\cdot\mid C(S_0,U_0;q))))
$$

式 12：基座 + 最终 LoRA + 默认模板，输出星级。

### 对外接口：JSONL

```text
输入（每行一个对象）：
{"id":"review-001","query":"title: Great\ntext: Works well."}

输出结构示例（星级仅为示意，不是该例实测结果）：
{"id":"review-001","rating":5,"valid":true,
 "response":"<answer>5</answer>"}
```

输入只允许 query 和可选 id；query 必须是非空字符串。不接收 label、优化 prompt 或 task 名称，不根据目标类目选择某个 U*。输出 id 原样回传，未提供则为 null。

解析取最后一组 <answer>...</answer> 中的第一个整数。只有 1 到 5 为有效星级；无标签、无数字或越界时，推理接口返回 rating=null、valid=false，并保留完整 response 供排查。这是当前解析实现，并不是强制 JSON 解码。

### 固定的生成约束

enable_thinking=False；temperature=0；max_tokens=64；上下文上限 16,384 token，输入加 64 超限即报错。推理按 32 条一批，默认 seed42。输出文件若已存在则拒绝覆盖。

```text
# 在 39 的 wuyuhang_gpu6 容器内
cd /workspace/projects/project-2/iterative-prompt-distillation
python infer.py \
  --adapter runs/matched_seed42/adapters/final \
  --input examples/input.jsonl \
  --output output/new_predictions.jsonl
```

上面输入文件名仅为命令示例，实际应指向自己的合法 JSONL。adapter 必须是含 adapter_config.json 的 PEFT 目录；加载基座 Qwen3-0.6B 后挂载该 LoRA。保留其基座版本和 tokenizer，才能复现输入处理。

> 训练完成后可移除的是“搜索得到的增强提示词”和教师/优化器服务；默认任务说明 U0 与 system S0 仍然存在。因此应称“无需携带优化 prompt”，不能称“完全无 prompt”。


## 用真实 seed42 把流程串起来

| 阶段 | 输入或操作 | 输出 / 结果 |
|---|---|---|
| 初始化 | 原始 0.6B + 零影响 LoRA；S0/U0 | source 36.50% |
| user 搜索 | 4 task × 3 新候选；固定当前模型 | 每个 task 得到一个 U* |
| 内层蒸馏 | 教师 S0/U*；学生 S0/U0；10 步 | source 69.00%，接受 |
| 外层候选 | 从同一内层权重分别蒸馏 10 步 | S0 候选 71.50%；system3 为 72.50% |
| 整轮选择 | 比较内层模型与所有外层模型 | 保留 r1_system3，共 20 步路径 |
| 第二轮 | 重新搜索和蒸馏；source 无更高分 | 仍为 72.50%，新规则停止 |
| target 评测 | 锁定 final；默认 S0/U0 | 三 target 平均 accuracy 74.53% |

72.50% 与 74.53% 来自不同数据集合，不能把二者之差理解为继续迭代提升。72.50% 使用已反复参与优化的 200 条 source，74.53% 使用三个 target task 的 1,500 条测试记录。

| 配置 | 本次取值 |
|---|---|
| 训练 / 初始化 seed | 42、43、44 |
| 每候选蒸馏 | 10 步；batch16；每 task4 条；microbatch1 |
| 优化器 / LoRA | AdamW，lr=5e-6，clip=1；rank16，alpha32 |
| prompt 候选数量 | 每 task3 个新 user；每轮9次 system 提案，另加默认 |
| writer 调用数 | 每轮 2×(4×3+9)=42 次；新规则两轮84次 |
| 回答 / writer 最大生成长度 | 回答64 token；writer1024 token |
| 模型保存 | initial、各 inner/system 候选、final；最终交付 final LoRA |

> 相同保留步数 SFT：seed42/43/44 分别训练 20/20/10 步，使用同一批 200 条标签数据。它匹配最终权重上的训练步数，不匹配 IPD 搜索候选、8B 调用、teacher forward 和 rollout 的总成本。


## 现在的结果支持什么，不支持什么

下表为三个 seed 各自先平均三个 target task，再平均 seed。固定 10UP 是对同一批 target 评论换 10 个预存 user prompt 后评分，不是每题投票，也不是多出 10 倍独立测试样本。所有 system 仍为 S0。

| 输入 | 方法 | Accuracy | macro-F1 |
|---|---|---|---|
| 原始 U0 | Default | 36.44% | 25.95% |
| 原始 U0 | IPD | 74.13% | 42.58% |
| 原始 U0 | SFT：同保留步数 | 73.33% | 37.95% |
| 固定 10UP | IPD | 65.05% | 28.52% |
| 固定 10UP | SFT：同保留步数 | 65.87% | 26.77% |

相同保留步数下，原始 U0 的 IPD accuracy 高 0.80 个百分点；换固定 10UP 后低 0.82 个百分点。SFT 同样使用 LoRA，区别在于它以 gold 答案 CE 训练，IPD 使用教师条件分布的反向 KL。不能把比较命名为“IPD 对 LoRA”，因为双方都有 LoRA。

### 已完成的补充对照

历史相同总更新预算 SFT 在预设学习率网格内仅按 source 选模：原始 U0 accuracy 75.11%、macro-F1 52.76%；固定 10UP 为 67.17% / 47.52%。这组优于 IPD。它对应原三轮预算，与新早停预算不同；作为历史补充保留，不冒充新预算实验。

### 解释时必须保留的边界

① source 训练和选模复用同一批 200 条，source 涨分可能包含过拟合；没有独立验证集。② 类别不平衡：全猜五星已有 67.40% accuracy，应结合 macro-F1、逐类召回，而非只报总准确率。③ 三个 seed 都在第一轮得到最终模型，尚未证明多轮额外收益。

④ 增强 prompt 换成其他模板后，收益会下降，说明仍有提示词敏感性。⑤ 只有一个 domain，且存在前述单条文本重合与已观察过 target 的历史；不能据此证明通用能力提升或统计显著性。⑥ 没有单独隔离 system 内化、user 内化、额外更新和标注信息各自的贡献。

> 当前可支持的描述：在 Amazon 类目迁移试验中，用少量 source 标签引导 prompt 搜索，并将其条件分布蒸馏进 LoRA，可提高默认输入下的准确率。相对普通 SFT 的独特优势尚未确立。


## 代码索引与实验复现边界

服务器：39.155.179.5。项目根目录：

```text
/data/wuyuhang/projects/project-2/iterative-prompt-distillation
容器内：
/workspace/projects/project-2/iterative-prompt-distillation
```

| 代码 / 记录 | 本文对应内容 |
|---|---|
| prompt_distill/constants.py | S0/U0、source 与 target 名称 |
| trainer.py / __init__ | 数据抽样、零 LoRA、冻结教师与 validator |
| prompt_writer.py / PromptSearch.search_users | 式 1；user 候选生成与筛选 |
| trainer.py / distill | 式 2、4-8；轨迹、反向 KL、LoRA 更新 |
| prompt_writer.py / PromptSearch.search_systems；trainer.py / run | 式 3、8-9；候选独立恢复与接受逻辑 |
| trainer.py / validate | 式 10；默认输入 source 评分 |
| stopping.py / early_stop_decision | 式 11；从第二轮开始的严格提升检查 |
| runtime.py、prompt_writer.py | chat template、解码配置、分析与改写调用 |
| infer.py、scoring.py | 式 12；JSONL、星级解析与输出约束 |
| history.json、trials/*.json | 每轮选择、候选分数、KL 与梯度日志 |
| data_manifest.json、overlap_exclusions.json | 每条样本哈希；后者名字虽叫 exclusions，实际只记录重合 |
| ../analysis/early_stop_replay.json、SFT_COMPARISON.md | 新规则回放的权重一致性证明；完整 SFT 对照 |

### 复现时区分三个层次

方法层：本文说明当前代码的训练与推理语义。实验层：已有结果来自历史固定三轮运行，新规则通过回放确认可复用。结论层：只使用已有指标，不把此次文档重写当成新训练或新评测。

MetaSPO 提供提示词优化器模板和任务组织基础；本项目加入了参数蒸馏与移除增强 prompt 后的选模。本文不是 MetaSPO 原论文的逐项复述，也不是对某个 OPCD 实现的逐项一致性声明。

来源定位：MetaSPO 仓库 https://github.com/Dozi01/MetaSPO；本说明的权威依据是上述本地代码和已保存实验记录。analysis/provenance.json 中的 method_code_manifest.json 条目保存了本说明原核对快照的 SHA-256；它是历史记录，不代表重构后的文件哈希。
