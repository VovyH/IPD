# Review Analysis：设置、耗时与 loss 核对

日期：2026-11-27。仅从既有日志统计，未重训、未重跑评测。服务器 39.155.179.5；IPD 在对话中也称 IPO。双方 IPD 与 SFT 都使用 LoRA。

## Domain 与 Global

论文第 4.1 节和表 1 将 Domain（一个领域内多任务学习共享 system prompt）与 Global（跨领域共享一个 system prompt）分开。两者都是 MetaSPO，并非 Domain 不算元学习。本项目目前只有 Review Analysis：Beauty/Game/Baby/Office 为 source，Electronics/Pet/Sports 为 target。现有 MetaSPO 是 Domain 版；IPD 是这个领域的共享 LoRA，没有训练 Global system prompt 或 Global adapter。

论文：https://arxiv.org/html/2505.09666v1#S4.T1

## 优化流程耗时

单位 mm:ss。均不计模型加载和 target 最终评测。MetaSPO train() 的原始计时额外含末尾 source task test 诊断。IPD 两轮、SFT 短程均是历史日志的已执行前缀，不是新运行的独立端到端计时。

| seed | MetaSPO 3轮 | IPD 新规则2轮 | SFT 同保留步数 | IPD 历史3轮 | SFT 历史总预算 |
|---|---|---|---|---|---|
| 42 | 17:49 | 24:32 | 00:57 | 35:15 | 13:52 |
| 43 | 20:01 | 24:32 | 00:58 | 36:38 | 13:16 |
| 44 | 20:15 | 24:10 | 00:30 | 37:30 | 13:14 |
| 均值 | 19:22 | 24:25 | 00:48 | 36:28 | 13:28 |

SFT 同保留步数为 20/20/10；IPD 两轮实际执行所有候选更新为 220/200/220，历史三轮为 310/290/330。SFT 历史总预算为 310/290/330，含三学习率搜索与 source 选模，不是单一学习率连续训练。

MetaSPO 含最终 source test 诊断；根据最后一次 50 条 source 训练评测结束的时间戳，诊断尾段约 25/27/25 秒。扣除后，纯搜索近似为 17:24/19:34/19:50，均值 18:56。日志精度为秒，不夸大为精密性能基准。

上述时间包含各方法必要的 source 评测与保存。IPD 还包括 8B 搜索、学生 rollout、教师前向与梯度更新。不能只取最后保留的 10/20 步时间当成 IPD 总训练成本。

## 初始化与最终评测的单独开销

| seed | IPD 初始化 | IPD 最终评测尾段 | SFT 初始化 | SFT 两个模型评测 |
|---|---|---|---|---|
| 42 | 01:19 | 02:04 | 00:38 | 03:52 |
| 43 | 01:22 | 02:05 | 00:40 | 03:42 |
| 44 | 01:24 | 02:20 | 00:38 | 03:48 |

IPD 尾段包括 final 保存、Default+原始U0、IPD+原始U0、IPD+固定10UP；SFT 尾段包括短程/总预算两个模型各自原始U0和固定10UP，工作量不同，不应用这个尾段排名推理速度。共享 target user prompts 的生成不计入优化耗时。MetaSPO seed42/44 选择相同默认 system，复用了同一 target 评测，不虚构第三次独立测试用时。

## Loss：定义与实际轨迹

- MetaSPO 不进行梯度更新，没有 CE/KL 训练 loss。为绘图定义错误率代理 1−meta_score，meta_score 平均四个 source task 的保留 user prompts 准确率（初始化每 task 1 个，后续 top3）。它不是各 task 最佳 user 的 top1 平均，也不是梯度 loss。
- IPD 为学生到冻结教师的反向 KL，按答案 token 平均；教师输入优化 prompt，学生输入 S0/U0；每个候选教师、上下文与优化器重置。
- SFT 为 gold 答案及 EOS 的交叉熵，prompt 部分不计 loss。
- 首末值是不同 minibatch 上“更新前”的训练 loss，不是同一固定验证集上的 loss。不得据此判断谁的准确率更好，或把不同 IPD 块拼成一个固定目标。

| seed | 轨迹 | 首值 | 末值 | 含义 |
|---|---|---|---|---|
| 42 | MetaSPO：错误率代理 | 63.50% | 34.50% | 3轮 / top3跨task平均 |
| 42 | IPD：r1_inner | 0.1372 | 0.1538 | KL / 10步块 |
| 42 | IPD：r1_system3 | 0.0702 | 0.0571 | KL / 10步块 |
| 42 | SFT：同保留步数 | 0.2127 | 0.0969 | CE / 20步 |
| 43 | MetaSPO：错误率代理 | 64.00% | 38.17% | 3轮 / top3跨task平均 |
| 43 | IPD：r1_inner | 0.4435 | 0.2268 | KL / 10步块 |
| 43 | IPD：r1_system7 | 2.6417 | 2.6311 | KL / 10步块 |
| 43 | SFT：同保留步数 | 0.1978 | 0.0707 | CE / 20步 |
| 44 | MetaSPO：错误率代理 | 56.00% | 30.17% | 3轮 / top3跨task平均 |
| 44 | IPD：r1_inner | 0.5418 | 0.3935 | KL / 10步块 |
| 44 | SFT：同保留步数 | 0.2549 | 0.1070 | CE / 10步 |

seed42 内层 KL 首末略升，seed43 被接受的外层 KL 仍约 2.63；均不等于训练无效。采样轨迹/样本不断变化、目标随块变化，选模依据是 source accuracy，而不是 KL 最小值。当前日志不是固定轨迹 KL 评测，也没有计算三种方法在同一批题上的共同 gold NLL。

![不同目标的实际曲线](loss_comparison.png)

![耗时对比](runtime_comparison.png)

## 可复核文件

统计明细及日志 SHA-256：statistics.json。所有 IPD trial 轨迹、SFT 三学习率轨迹也保留在该文件；图仅展示最终权重路径对应的 IPD 块和同保留步数 SFT。

MetaSPO：project-2/MetaSPO/logs/paper_qwen3_amazon_seed{42,43,44}_console.log 与 logs/metaspo/.../bilevel_nodes_0.json。

IPD：project-2/iterative-prompt-distillation/runs/matched_seed{42,43,44}.log 与对应 trials/*.json。

SFT：同项目 runs/lora_sft_seed{42,43,44}.log、training_budget.json、training_trace.json。
