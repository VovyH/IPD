# Qwen3.5-9B 自优化实验（2026-12-01）

沿用已有 seed 42 配置。执行顺序为 IPD Global → IPD Domain → MetaSPO Global → MetaSPO Domain。IPD 学习率为 `5e-5`。三种角色从 `/workspace/projects/models/backbone/Qwen3.5-9B` 初始化，关闭 thinking。结果与非自进化实验分目录保存。

工作目录为 `/data/wuyuhang/projects/project-2/selfopt-qwen35-9b-s42-20261201`。容器为 baidu03 的 `wuyuhang_gpu0346`。首次检查后，容器 GPU 2（物理 4）被另一作业占用。先在 GPU 3（物理 6，UUID GPU-c1008ada-7986-371a-f517-b20af97c1c12）验证实际 9B 生成与反向传播。

- 2026-12-01 17:54:11 北京时间　启动 ipd-global，容器 PID 2952，日志 `logs/ipd-global.log`。
- 2026-12-01 17:54:12 北京时间　队列停止：ipd-global 退出码 1。详见 /data/wuyuhang/projects/project-2/selfopt-qwen35-9b-s42-20261201/logs/ipd-global.log
- 队列入口已改名为 `run_sequence.py`，解决与 Python 标准库同名的导入冲突；首次退出发生在载入数据和模型之前。
- 2026-12-01 17:54:37 北京时间　启动 ipd-global，容器 PID 2981，日志 `logs/ipd-global.log`。
- 2026-12-01 17:56:59 北京时间　ipd-global 开始源任务验证，已完成 ob_gyn，得分 0.5400。

## 实验细节

| 阶段 | 运行目录（相对工作目录） | 任务与评估 |
|---|---|---|
| IPD Global | `runs/ipd-global` | 20 个源任务各 50 条，跨医疗、推理、Grounding、评论和 CrossNER 共享模型。13 个留出任务，论文 Table 2 的均分只取前四域的 12 项，CrossNER 单列。 |
| IPD Domain | `runs/ipd-{medmcqa,review,bigbench,grounding}` | 四个独立模型各自从原始 9B 开始，每域 4 个源任务，各 50 条。 |
| MetaSPO Global | `runs/metaspo-global` | 原始 9B 同时承担答题和提示词优化；在源任务选择 system prompt，然后用默认 user prompt 评估相同的留出样本。 |
| MetaSPO Domain | `runs/metaspo-{medmcqa,review,bigbench,grounding}` | 四个域独立搜索和评估，每个域从默认提示词开始。 |

IPD 的 student 使用 BF16 基座和 LoRA（r=16、alpha=32、dropout=0），仅更新 LoRA。每个蒸馏块开始时从 student 复制适配器给 teacher 并冻结，在相同生成轨迹上计算 reverse KL。提示词优化器使用当时已选中的 student 权重。训练与验证均用 Transformers；生成关闭 thinking。单卡上验证直接使用 student 的当前适配器，验证阶段关闭梯度。旧实验的生成后端和验证精度与本轮有差异，跨配置比较时应记录这一点。

IPD 沿用每任务 4 簇采样；batch=16，每个候选最多 10 个 AdamW 步，lr=5e-5，梯度范数上限 1。最多 3 轮，每个源任务尝试 3 个 user 候选，共享 system 尝试 9 个候选。按源任务平均分选择，目标集只在选择锁定后使用。Review 沿用原独立入口的 64-token 答题预算和固定 3 轮，其他 IPD 答题预算 512 tokens 并启用原早停规则。优化提示词预算均为 1024 tokens。评估保存默认 U₀ 与固定 10 条 user prompt 结果，MetaSPO 报告默认 U₀。MetaSPO 为提示搜索，3 轮、3 user / 9 system 候选、user top-k=3。

样本核验见 `logs/manifest-check.log`。Global 样本清单 SHA-256 为 `bb98a0254ce23e047089c90e8629893a3a2cbfda074bc6f12881bcf1f17290a0`。独立 GPU 自检见 `logs/smoke.log`。主实验入口为 `ipd.py`、`metaspo.py`；队列入口为 `run_sequence.py`，按阶段串行运行。各作业在成功写出 `result.json` 后才开始下一项，异常退出会写入本记录并停在该项。

## 后续进度

- 启动核验通过。9B 生成、反向传播和零 LoRA 输出一致性检查通过。两种方法的 Global 及四个 Domain 均已核对源数据与留出集，详见 `logs/manifest-check.log`、`logs/meta-check.log`。正式 Global IPD 已写出首项源任务验证记录。
- 2026-12-01 18:09:47 北京时间　ipd-global initial　`{"source_mean": 0.5986109454062696}`
- 2026-12-01 18:09:47 北京时间　ipd-global round_start　`{"round": 1, "source_mean": 0.5986109454062696}`
- 2026-12-01 18:21 北京时间　性能观测：Global IPD 首次源验证 1,000 条共 13 分 41 秒，源任务宏平均 59.86%。首轮 user 候选已完成 5/60。GPU 3 连续采样 31 秒，显存 44,004/81,920 MiB，GPU 利用率 43%–71%，均值 61%。按现有单卡串行配置粗估，本轮 user 搜索尚需约 2 小时，Global IPD 全部约 1–2.5 天，整队列约 4–8 天。首个 9B 蒸馏块及末端评估均尚无实测耗时。
- 2026-12-01 18:39:21 CST　实测 ob_gyn 的 50 条源题：25 题串行用时 53.07 秒（54%），50 题单批用时 27.09 秒（56%，10 条解析答案改变）。并行执行原有两个 25 题批次用时 36.83 秒，全部 50 条输出与原配置逐字一致。采用两个独立推理进程共享同一份 CUDA 权重；随机 rollout 和训练 batch=16 维持原配置。详见实验目录 tuning-20261201。
- 2026-12-01 18:39:53 CST　在第 13 个候选完成后保存交接。初始适配器、源基线、候选文本、评分、错误示例与 writer 调用序号已核验。
- 2026-12-01 18:39:54 北京时间　队列停止：ipd-global 退出码 -15。详见 /data/wuyuhang/projects/project-2/selfopt-qwen35-9b-s42-20261201/logs/ipd-global.log
- 2026-12-01 18:39:54 北京时间　启动 ipd-global，容器 PID 3458，日志 `logs/ipd-global.log`。
- 2026-12-01 18:41:03 北京时间　ipd-global round_start　`{"round": 1, "source_mean": 0.5986109454062696}`
- 2026-12-01T18:43:43+0800　并行版已续跑。逐项校验原有 13 个候选文本与评分，新完成到 15/60。正式并行生成阶段每秒采样一次，共 46 个样本，GPU 3 利用率均值 99.0%，范围 99%–100%。队列 PID 3456，Global IPD PID 3458，并行推理 PID 3537。训练 batch=16、lr=5e-5。
- 2026-12-01 18:47 北京时间　Global IPD 首轮 user 候选已完成 17/60。并行版 18:41:03 至 18:46:53 新完成 4 个，平均约 88 秒/个；照此速度，约 19:50 进入首个蒸馏块。仅按当前单卡串行队列估算，Global 全部约还需 1–2 天，全队列约 4–8 天；9B 蒸馏块及最终评估用时尚待实测。
- 已开启独立 50 题批量实验，工作目录为 selfopt-qwen35-9b-s42-b50-20261201。GPU 2 已启动 Global 源任务基线的第一部分。旧 25 题实验保留在原目录，正式 B50 结果将由新口径重新生成。
- 2026-12-01 18:52:02 北京时间　队列停止：ipd-global 退出码 -15。详见 /data/wuyuhang/projects/project-2/selfopt-qwen35-9b-s42-20261201/logs/ipd-global.log

## 正式双卡 50 题方案（2026-12-01）

工作目录为 `/data/wuyuhang/projects/project-2/selfopt-qwen35-9b-s42-b50-20261201`，日志保存在 `logs/`，结果保存在 `runs/`。本轮使用容器 GPU 2（物理 4）与 GPU 3（物理 6）。25 题配置的候选、适配器和历史日志保存在旧目录中，双卡实验从同一 9B 基座重新计算基线、错误反馈、候选与留出分数。

| 顺序 | 实验 | 分工 |
|---|---|---|
| 1 | Global IPD | 两卡分摊源任务、提示词候选、外层候选蒸馏和留出集评估。外层候选共用块初始权重与 4 簇样本计划，按原候选顺序决胜。 |
| 2 | Domain IPD | Medical、Review、Reasoning、Grounding 各自独立，每卡一次运行一个域。 |
| 3 | Global MetaSPO | 两卡分摊成批的贪心答题评估。 |
| 4 | Domain MetaSPO | 两卡并行跑四域。 |
| 5 | Domain GEPA | 按本次确认，GEPA 覆盖相同四域，两卡并行。 |

三种方法使用 `runtime9.py` 中相同的贪心生成、原始任务顺序、非 thinking 模板、BF16 Qwen3.5-9B、seed 42 与配对样本清单。每 50 条划一组，末组按实际数量；若组内补齐后的输入超过 16,384 tokens，按相同规则对半拆分，保留全部题目。Global 及三个非评论独立域的答题预算为 512 tokens，独立 Review 为 64；提示优化模型的生成预算均为 1024。横向比较使用选择锁定后的默认 U₀；Global 的 CrossNER 单列。IPD 和 GEPA 的额外 10UP 保存为独立指标。

IPD 蒸馏 batch=16、lr=5e-5、LoRA r=16 / alpha=32。三条独立 user 候选成组生成分析和改写；基于 seed 42 和固定任务序号为生成组设置种子。MetaSPO 沿用 3 轮、3 user / 9 system、top-k=3；GEPA 沿用每域 18,200 次样本评估上限与 126 次反思上限。每种方法的搜索成本与公共评估指标分别记录。

- 2026-12-01 18:58:23 北京时间　B50　启动 ipd-global，容器卡 [3, 2]，PID 4065，日志 logs/ipd-global.log。
- 2026-12-01 18:59:14 北京时间　B50　ipd-global initial　{"source_mean": 0.602573995310634}
- 2026-12-01 18:59:14 北京时间　B50　ipd-global round_start　{"round": 1, "source_mean": 0.602573995310634}
- 2026-12-01 19:02:27 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "medicine", "candidate": 2, "score": -1}
- 2026-12-01 19:03:40 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "ob_gyn", "candidate": 2, "score": -1}
- 2026-12-01 19:03:41 北京时间　B50　ipd-global 退出码 -15，检查日志
- B50 双卡搜索已切换为每卡两个独立推理进程，共享同卡学生权重。初始清单与 20 项 B50 基线复用；完整候选文件已保留并将从任务级记录恢复：['medicine', 'ob_gyn']。新队列 PID 4220。
- 2026-12-01 19:03:41 北京时间　B50　启动 ipd-global，容器卡 [3, 2]，PID 4223，日志 logs/ipd-global.log。
- 2026-12-01 19:04:31 北京时间　B50　ipd-global initial　{"source_mean": 0.602573995310634}
- 2026-12-01 19:04:32 北京时间　B50　ipd-global round_start　{"round": 1, "source_mean": 0.602573995310634}
- 基线与公平性核验：Global 的 20 个任务、1,000 条源题与此前 seed 42 清单吻合，初始源宏平均 60.2574%。默认提示词下 8/20 个源任务整批 50 题，其他长输入任务按共享预算拆批。逐任务形状见 bootstrap_batch_shapes.json，五组清单 SHA-256、全部 14 项作业与公共推理代码 SHA-256 见 fairness_audit.json。
- 2026-12-01 19:07:36 北京时间　Global IPD 四个推理进程已进入第一轮搜索（主进程 4223、队列 4220）。连续采样 41 次：GPU 2 平均 99.0%，GPU 3 平均 99.0%；各卡峰值显存 41187、39513 MiB。
- 2026-12-01 19:11:01 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "pathology", "candidate": 2, "score": -1}
- 2026-12-01 19:11:13 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "pharmacology", "candidate": 2, "score": 0.86}
- 2026-12-01 19:13:20 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "tracking_shuffled_objects", "candidate": 2, "score": 0.16}
- 2026-12-01 19:13:29 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "logic_grid_puzzle", "candidate": 2, "score": 0.1}
- 2026-12-01 19:14:50 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "squad", "candidate": 2, "score": 0.82}
- 2026-12-01 19:15:20 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "logical_deduction", "candidate": 2, "score": -1}
- 2026-12-01 19:15:59 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "hotpot_qa", "candidate": 2, "score": 0.78}
- 2026-12-01 19:17:16 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "drop", "candidate": 2, "score": -1}
- 2026-12-01 19:17:23 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "trivia_qa", "candidate": 2, "score": 0.5}
- 2026-12-01 19:20:16 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "temporal_sequences", "candidate": 2, "score": 0.02}
- 2026-12-01 19:23:28 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "office", "candidate": 2, "score": 0.62}
- 2026-12-01 19:23:33 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "beauty", "candidate": 2, "score": 0.62}
- 2026-12-01 19:23:34 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "game", "candidate": 2, "score": 0.64}
- 2026-12-01 19:26:05 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "baby", "candidate": 2, "score": 0.3}
- 2026-12-01 19:26:51 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "ner_science", "candidate": 2, "score": 0.2978723404255319}
- 2026-12-01 19:27:19 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "ner_politics", "candidate": 2, "score": -1}
- 2026-12-01 19:27:55 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "ner_music", "candidate": 2, "score": 0.31864406779661014}
- 2026-12-01 19:29:07 北京时间　B50　ipd-global user_candidate　{"round": 1, "task": "ner_literature", "candidate": 2, "score": 0.34192037470725994}
- 2026-12-01 19:29:10 北京时间　B50　ipd-global 退出码 1，检查日志
- 19:29 北京时间，第一轮 60 个提示词候选评分完成后，控制器因缺少默认系统提示词 S0 的导入而退出。已修正导入，逐一核对 20 份任务文件和总表，使用已有结果继续 r1_inner 蒸馏。
- 2026-12-01 19:30:34 北京时间　B50　启动 ipd-global，容器卡 [3, 2]，PID 4506，日志 logs/ipd-global.log。
- 2026-12-01 19:31:25 北京时间　B50　ipd-global initial　{"source_mean": 0.602573995310634}
- 2026-12-01 19:31:25 北京时间　B50　ipd-global round_start　{"round": 1, "source_mean": 0.602573995310634}
- 2026-12-01 19:32:49 北京时间　B50　ipd-global distill_step　{"candidate": "r1_inner", "step": 0, "kl": 0.2614761562690546}
- 2026-12-01 19:33:36 北京时间　四卡队列　metaspo-review 在容器 GPU [1] 启动，PID 4588。
- 2026-12-01 19:33:36 北京时间　四卡队列　ipd-medmcqa 在容器 GPU [0] 启动，PID 4589。
- 2026-12-01 19:34:05 北京时间　四卡队列　metaspo-review meta_start {}
- 2026-12-01 19:34:05 北京时间　四卡队列　metaspo-review 退出码 1，保留部分结果和 logs/metaspo-review.log；该卡继续下一项独立作业。
- 2026-12-01 19:34:05 北京时间　四卡队列　gepa-review 在容器 GPU [1] 启动，PID 4637。
- 2026-12-01 19:36:02 北京时间　四卡队列　ipd-medmcqa initial {'source_mean': 0.725}
- 2026-12-01 19:36:02 北京时间　四卡队列　ipd-medmcqa round_start {'round': 1, 'source_mean': 0.725}
- 2026-12-01 19:38:28 北京时间　B50　ipd-global distill_step　{"candidate": "r1_inner", "step": 9, "kl": 0.041773509547056165}
- 2026-12-01 19:39:06 北京时间　四卡队列　已接管 Global IPD 日志，原训练进程 4506 继续运行。GPU 3 负责内层更新，GPU 2/3 共同做源验证和外层候选；GPU 0/1 并行运行独立 Domain。共 14 项，GEPA 仅四个 Domain。
- 2026-12-01 19:39:49 北京时间　四卡队列　metaspo-review 在容器 GPU [1] 启动，PID 4871。
- 2026-12-01 19:40:18 北京时间　四卡队列　metaspo-review meta_start {}
- 2026-12-01 19:41:31 北京时间　四卡队列　容器 11:40:37–11:40:53（北京时间 19:40），每 2 秒采样，共 9 次。容器 GPU 0/1/2/3 平均利用率分别为 99%/99%/55%/40%，末次显存分别为 54821/50978/44504/50640 MiB。0 跑 IPD MedMCQA，1 同时跑 GEPA Review（已评估 13 批、累计 488 次样本打分）和修复本地模型加载的 MetaSPO Review（已核实 beauty 的首批 50 条预测）；2、3 跑 Global IPD（已恢复 20 个任务的 60 个新候选，第一轮内层 10 步完成，正在验证）。IPD 学习率 5e-5，三角色基座均为 Qwen3.5-9B，seed 42，每个源任务 50 题。比较共用配对数据清单与评估程序。四卡按独立实验和候选并发运行。当前四个实验在跑，其余十项由队列接续。
- 2026-12-01 19:45:55 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 928, 'score': 0.0}
- 2026-12-01 19:46:30 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_inner"}
- 2026-12-01 19:46:30 北京时间　四卡队列　ipd-global inner_selection {"round": 1, "accepted": false}
- 2026-12-01 19:52:03 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_inner', 'source_mean': 0.74}
- 2026-12-01 19:56:03 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 1280, 'score': 0.875}
- 2026-12-01 19:57:00 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system1", "step": 0, "kl": 0.33437866787517123}
- 2026-12-01 19:57:00 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system0", "step": 0, "kl": 0.2607357264496386}
- 2026-12-01 20:04:23 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system0', 'source_mean': 0.74}
- 2026-12-01 20:04:41 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system1", "step": 9, "kl": 0.11659770715050399}
- 2026-12-01 20:05:07 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system0", "step": 9, "kl": 0.062798337869026}
- 2026-12-01 20:06:44 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 1440, 'score': 0.875}
- 2026-12-01 20:11:21 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system1', 'source_mean': 0.76}
- 2026-12-01 20:17:36 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 1600, 'score': 0.75}
- 2026-12-01 20:18:21 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system1"}
- 2026-12-01 20:18:47 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system2', 'source_mean': 0.775}
- 2026-12-01 20:18:55 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system0"}
- 2026-12-01 20:19:54 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system2", "step": 0, "kl": 0.3282947613806755}
- 2026-12-01 20:19:55 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system3", "step": 0, "kl": 0.49293356062844396}
- 2026-12-01 20:26:15 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system3', 'source_mean': 0.72}
- 2026-12-01 20:27:46 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system2", "step": 9, "kl": 0.11285537923686206}
- 2026-12-01 20:28:31 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system3", "step": 9, "kl": 0.09951089526293799}
- 2026-12-01 20:31:00 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 2144, 'score': 0.555}
- 2026-12-01 20:33:42 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system4', 'source_mean': 0.78}
- 2026-12-01 20:40:45 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system5', 'source_mean': 0.83}
- 2026-12-01 20:40:52 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system2"}
- 2026-12-01 20:41:07 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 2304, 'score': 1.0}
- 2026-12-01 20:43:02 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system3"}
- 2026-12-01 20:44:02 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system5", "step": 0, "kl": 0.3487281241104938}
- 2026-12-01 20:44:03 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system4", "step": 0, "kl": 0.39233108749613166}
- 2026-12-01 20:48:13 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system6', 'source_mean': 0.735}
- 2026-12-01 20:50:53 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 2464, 'score': 0.75}
- 2026-12-01 20:51:49 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system5", "step": 9, "kl": 0.09719535510521382}
- 2026-12-01 20:51:53 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system4", "step": 9, "kl": 0.13434252189472318}
- 2026-12-01 20:55:46 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system7', 'source_mean': 0.7}
- 2026-12-01 21:00:18 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 2624, 'score': 0.75}
- 2026-12-01 21:03:19 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system8', 'source_mean': 0.735}
- 2026-12-01 21:05:13 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system4"}
- 2026-12-01 21:05:36 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system5"}
- 2026-12-01 21:06:36 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system6", "step": 0, "kl": 0.37072986530529306}
- 2026-12-01 21:06:36 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system7", "step": 0, "kl": 0.3822186898905784}
- 2026-12-01 21:10:48 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r1_system9', 'source_mean': 0.6000000000000001}
- 2026-12-01 21:10:48 北京时间　四卡队列　ipd-medmcqa round_done {'round': 1, 'source_mean': 0.83}
- 2026-12-01 21:10:48 北京时间　四卡队列　ipd-medmcqa round_start {'round': 2, 'source_mean': 0.83}
- 2026-12-01 21:11:08 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 2784, 'score': 0.0}
- 2026-12-01 21:14:16 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system7", "step": 9, "kl": 0.1091910790419206}
- 2026-12-01 21:14:18 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system6", "step": 9, "kl": 0.13900569279212505}
- 2026-12-01 21:22:07 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 2944, 'score': 0.875}
- 2026-12-01 21:26:54 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system6"}
- 2026-12-01 21:27:21 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system7"}
- 2026-12-01 21:28:20 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system9", "step": 0, "kl": 0.3356587812304497}
- 2026-12-01 21:28:21 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system8", "step": 0, "kl": 0.3615416135653504}
- 2026-12-01 21:29:07 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_inner', 'source_mean': 0.805}
- 2026-12-01 21:32:14 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 3104, 'score': 0.75}
- 2026-12-01 21:36:02 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system9", "step": 9, "kl": 0.1221404941752553}
- 2026-12-01 21:36:03 北京时间　四卡队列　ipd-global distill_step {"candidate": "r1_system8", "step": 9, "kl": 0.13496366632170975}
- 2026-12-01 21:41:01 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system0', 'source_mean': 0.845}
- 2026-12-01 21:43:07 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 3264, 'score': 0.625}
- 2026-12-01 21:48:19 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system1', 'source_mean': 0.8049999999999999}
- 2026-12-01 21:48:54 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system9"}
- 2026-12-01 21:50:14 北京时间　四卡队列　ipd-global candidate_done {"name": "r1_system8"}
- 2026-12-01 21:50:15 北京时间　四卡队列　ipd-global round_done {"round": 1}
- 2026-12-01 21:50:15 北京时间　四卡队列　ipd-global round_start {"round": 2}
- 2026-12-01 21:52:58 北京时间　四卡队列　gepa-review source_eval {'metric_calls': 3424, 'score': 0.625}
- 2026-12-01 21:55:39 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system2', 'source_mean': 0.825}
- 2026-12-01 22:02:41 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system3', 'source_mean': 0.805}
- 2026-12-01 22:09:47 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system4', 'source_mean': 0.8049999999999999}
- 2026-12-01 22:17:11 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system5', 'source_mean': 0.835}
- 2026-12-01 22:20:38 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_inner", "step": 0, "kl": 0.03211366757750511}
- 2026-12-01 22:24:45 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system6', 'source_mean': 0.59}
- 2026-12-01 22:25:50 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_inner", "step": 9, "kl": 0.005558824406762142}
- 2026-12-01 22:28:02 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system7', 'source_mean': 0.75}
- 2026-12-01 22:31:52 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system8', 'source_mean': 0.8}
- 2026-12-01 22:32:40 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_inner"}
- 2026-12-01 22:32:40 北京时间　四卡队列　ipd-global inner_selection {"round": 2, "accepted": false}
- 2026-12-01 22:37:43 北京时间　四卡队列　gepa-review target {'task': 'electronics', 'original_U0': 0.84}
- 2026-12-01 22:39:15 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r2_system9', 'source_mean': 0.82}
- 2026-12-01 22:39:15 北京时间　四卡队列　ipd-medmcqa round_done {'round': 2, 'source_mean': 0.845}
- 2026-12-01 22:39:15 北京时间　四卡队列　ipd-medmcqa round_start {'round': 3, 'source_mean': 0.845}
- 2026-12-01 22:41:13 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system0", "step": 0, "kl": 0.03234163671731949}
- 2026-12-01 22:41:14 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system1", "step": 0, "kl": 0.07882105279713869}
- 2026-12-01 22:49:09 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system0", "step": 9, "kl": 0.020666087591962423}
- 2026-12-01 22:49:15 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system1", "step": 9, "kl": 0.11253067932557315}
- 2026-12-01 22:57:05 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_inner', 'source_mean': 0.83}
- 2026-12-01 22:59:35 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system1"}
- 2026-12-01 23:00:45 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system0"}
- 2026-12-01 23:01:33 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system2", "step": 0, "kl": 0.10278673830907792}
- 2026-12-01 23:01:34 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system3", "step": 0, "kl": 0.11100298748351634}
- 2026-12-01 23:06:13 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system0', 'source_mean': 0.76}
- 2026-12-01 23:06:57 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system3", "step": 9, "kl": 0.03992453092359938}
- 2026-12-01 23:07:26 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system2", "step": 9, "kl": 0.038197666173800826}
- 2026-12-01 23:08:35 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system1', 'source_mean': 0.75}
- 2026-12-01 23:09:56 北京时间　四卡队列　metaspo-review meta_selected {}
- 2026-12-01 23:10:15 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system3"}
- 2026-12-01 23:10:42 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system2"}
- 2026-12-01 23:10:59 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system2', 'source_mean': 0.76}
- 2026-12-01 23:11:30 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system4", "step": 0, "kl": 0.10653287498280406}
- 2026-12-01 23:11:31 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system5", "step": 0, "kl": 0.08940187143161893}
- 2026-12-01 23:13:04 北京时间　四卡队列　metaspo-review target {'task': 'electronics', 'original_U0': 0.814}
- 2026-12-01 23:13:27 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system3', 'source_mean': 0.75}
- 2026-12-01 23:14:42 北京时间　四卡队列　gepa-review target {'task': 'pet', 'original_U0': 0.804}
- 2026-12-01 23:15:54 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system4', 'source_mean': 0.75}
- 2026-12-01 23:16:07 北京时间　四卡队列　metaspo-review target {'task': 'pet', 'original_U0': 0.774}
- 2026-12-01 23:16:32 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system4", "step": 9, "kl": 0.06678096863470273}
- 2026-12-01 23:16:49 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system5", "step": 9, "kl": 0.05155179966823198}
- 2026-12-01 23:18:21 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system5', 'source_mean': 0.765}
- 2026-12-01 23:19:03 北京时间　四卡队列　metaspo-review target {'task': 'sports', 'original_U0': 0.78}
- 2026-12-01 23:19:05 北京时间　四卡队列　metaspo-review 已完成，结果 runs/metaspo-review/result.json。
- 2026-12-01 23:19:51 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system4"}
- 2026-12-01 23:20:05 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system5"}
- 2026-12-01 23:20:27 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system6', 'source_mean': 0.76}
- 2026-12-01 23:20:52 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system7", "step": 0, "kl": 0.11748068337328732}
- 2026-12-01 23:20:52 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system6", "step": 0, "kl": 0.10241489997133613}
- 2026-12-01 23:22:40 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system7', 'source_mean': 0.76}
- 2026-12-01 23:24:55 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system8', 'source_mean': 0.775}
- 2026-12-01 23:26:09 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system6", "step": 9, "kl": 0.050003624382952694}
- 2026-12-01 23:26:18 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system7", "step": 9, "kl": 0.033298596885288134}
- 2026-12-01 23:27:11 北京时间　四卡队列　ipd-medmcqa candidate_done {'name': 'r3_system9', 'source_mean': 0.745}
- 2026-12-01 23:27:11 北京时间　四卡队列　ipd-medmcqa round_done {'round': 3, 'source_mean': 0.845}
- 2026-12-01 23:29:19 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system6"}
- 2026-12-01 23:29:45 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system7"}
- 2026-12-01 23:30:35 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system9", "step": 0, "kl": 0.09554403822403401}
- 2026-12-01 23:30:35 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system8", "step": 0, "kl": 0.09543821355327964}
- 2026-12-01 23:36:12 北京时间　四卡队列　gepa-review target {'task': 'sports', 'original_U0': 0.79}
- 2026-12-01 23:36:12 北京时间　四卡队列　gepa-review complete {}
- 2026-12-01 23:36:14 北京时间　四卡队列　gepa-review 已完成，结果 runs/gepa-review/result.json。
- 2026-12-01 23:36:14 北京时间　四卡队列　ipd-review 在容器 GPU [1] 启动，PID 5088。
- 2026-12-01 23:36:56 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system8", "step": 9, "kl": 0.05212503294751514}
- 2026-12-01 23:37:30 北京时间　四卡队列　ipd-global distill_step {"candidate": "r2_system9", "step": 9, "kl": 0.033315588312689215}
- 2026-12-01 23:37:39 北京时间　四卡队列　ipd-review initial {'source_mean': 0.295}
- 2026-12-01 23:37:39 北京时间　四卡队列　ipd-review round_start {'round': 1, 'source_mean': 0.295}
- 2026-12-01 23:40:23 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system8"}
- 2026-12-01 23:40:41 北京时间　四卡队列　ipd-global candidate_done {"name": "r2_system9"}
- 2026-12-01 23:40:41 北京时间　四卡队列　ipd-global round_done {"round": 2}
- 2026-12-01 23:40:41 北京时间　四卡队列　ipd-global early_stop {}
- 2026-12-01 23:46:10 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_inner', 'source_mean': 0.33}
- 2026-12-01 23:52:11 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system0', 'source_mean': 0.31}
- 2026-12-01 23:53:54 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system1', 'source_mean': 0.69}
- 2026-12-01 23:56:19 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system2', 'source_mean': 0.17}
- 2026-12-01 23:58:45 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system3', 'source_mean': 0.1}
- 2026-12-02 00:01:16 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system4', 'source_mean': 0.155}
- 2026-12-02 00:03:41 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system5', 'source_mean': 0.525}
- 2026-12-02 00:05:31 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system6', 'source_mean': 0.62}
- 2026-12-02 00:07:59 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system7', 'source_mean': 0.15}
- 2026-12-02 00:10:22 北京时间　四卡队列　ipd-review candidate_done {'name': 'r1_system8', 'source_mean': 0.165}
- 2026-12-02 00:10:22 北京时间　四卡队列　ipd-review round_done {'round': 1, 'source_mean': 0.69}
- 2026-12-02 00:10:22 北京时间　四卡队列　ipd-review round_start {'round': 2, 'source_mean': 0.69}
- 2026-12-02 00:17:36 北京时间　四卡队列　ipd-global target {"task": "dental", "original_U0": 0.54}
- 2026-12-02 00:19:55 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system1', 'source_mean': 0.525}
- 2026-12-02 00:20:15 北京时间　四卡队列　ipd-medmcqa target {'task': 'dental', 'original_U0': 0.56}
- 2026-12-02 00:21:14 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system2', 'source_mean': 0.475}
- 2026-12-02 00:22:35 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system3', 'source_mean': 0.65}
- 2026-12-02 00:23:54 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system4', 'source_mean': 0.5650000000000001}
- 2026-12-02 00:25:13 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system5', 'source_mean': 0.42000000000000004}
- 2026-12-02 00:26:30 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system6', 'source_mean': 0.45}
- 2026-12-02 00:27:49 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system7', 'source_mean': 0.58}
- 2026-12-02 00:29:07 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system8', 'source_mean': 0.525}
- 2026-12-02 00:30:30 北京时间　四卡队列　ipd-review candidate_done {'name': 'r2_system9', 'source_mean': 0.495}
- 2026-12-02 00:30:30 北京时间　四卡队列　ipd-review round_done {'round': 2, 'source_mean': 0.69}
- 2026-12-02 00:30:30 北京时间　四卡队列　ipd-review round_start {'round': 3, 'source_mean': 0.69}
- 2026-12-02 00:37:35 北京时间　四卡队列　ipd-global target {"task": "anatomy", "original_U0": 0.7222222222222222}
- 2026-12-02 00:39:51 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system1', 'source_mean': 0.425}
- 2026-12-02 00:41:16 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system2', 'source_mean': 0.55}
- 2026-12-02 00:42:38 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system3', 'source_mean': 0.45499999999999996}
- 2026-12-02 00:44:07 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system4', 'source_mean': 0.51}
- 2026-12-02 00:45:29 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system5', 'source_mean': 0.65}
- 2026-12-02 00:46:42 北京时间　四卡队列　ipd-medmcqa target {'task': 'anatomy', 'original_U0': 0.7564102564102564}
- 2026-12-02 00:46:52 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system6', 'source_mean': 0.615}
- 2026-12-02 00:48:15 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system7', 'source_mean': 0.565}
- 2026-12-02 00:49:38 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system8', 'source_mean': 0.6699999999999999}
- 2026-12-02 00:51:07 北京时间　四卡队列　ipd-review candidate_done {'name': 'r3_system9', 'source_mean': 0.53}
- 2026-12-02 00:51:07 北京时间　四卡队列　ipd-review round_done {'round': 3, 'source_mean': 0.69}
- 2026-12-02 00:52:25 北京时间　四卡队列　ipd-review target {'task': 'electronics'}
- 2026-12-02 00:53:41 北京时间　四卡队列　ipd-review target {'task': 'pet'}
- 2026-12-02 00:54:53 北京时间　四卡队列　ipd-review target {'task': 'sports'}
- 2026-12-02 00:55:29 北京时间　四卡队列　ipd-review target {'task': 'electronics'}
- 2026-12-02 00:56:04 北京时间　四卡队列　ipd-review target {'task': 'pet'}
- 2026-12-02 00:56:35 北京时间　四卡队列　ipd-review target {'task': 'sports'}
- 2026-12-02 01:07:11 北京时间　四卡队列　ipd-global target {"task": "surgery", "original_U0": 0.6449864498644986}
- 2026-12-02 01:16:43 北京时间　四卡队列　ipd-review complete {}
- 2026-12-02 01:16:48 北京时间　四卡队列　ipd-review 已完成，结果 runs/ipd-review/result.json。
- 2026-12-02 01:16:48 北京时间　四卡队列　ipd-bigbench 在容器 GPU [1] 启动，PID 5208。
- 2026-12-02 01:20:36 北京时间　四卡队列　ipd-bigbench initial {'source_mean': 0.525}
- 2026-12-02 01:20:36 北京时间　四卡队列　ipd-bigbench round_start {'round': 1, 'source_mean': 0.525}
- 2026-12-02 01:27:22 北京时间　四卡队列　ipd-global target {"task": "pediatrics", "original_U0": 0.6581196581196581}
- 2026-12-02 01:29:06 北京时间　四卡队列　ipd-medmcqa target {'task': 'surgery', 'original_U0': 0.6504065040650406}
- 2026-12-02 01:35:48 北京时间　四卡队列　ipd-global target {"task": "object_counting", "original_U0": 0.965}
- 2026-12-02 01:52:26 北京时间　四卡队列　ipd-global target {"task": "reasoning_colored_objects", "original_U0": 0.985}
- 2026-12-02 01:54:43 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system1', 'source_mean': 0.065}
- 2026-12-02 01:55:56 北京时间　四卡队列　ipd-medmcqa target {'task': 'pediatrics', 'original_U0': 0.7521367521367521}
- 2026-12-02 01:55:56 北京时间　四卡队列　ipd-medmcqa complete {}
- 2026-12-02 01:56:02 北京时间　四卡队列　ipd-medmcqa 已完成，结果 runs/ipd-medmcqa/result.json。
- 2026-12-02 01:56:02 北京时间　四卡队列　ipd-grounding 在容器 GPU [0] 启动，PID 5314。
- 2026-12-02 01:57:26 北京时间　四卡队列　ipd-grounding initial {'source_mean': 0.7}
- 2026-12-02 01:57:26 北京时间　四卡队列　ipd-grounding round_start {'round': 1, 'source_mean': 0.7}
- 2026-12-02 02:03:45 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system2', 'source_mean': 0.115}
- 2026-12-02 02:05:53 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_inner', 'source_mean': 0.715}
- 2026-12-02 02:12:45 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system3', 'source_mean': 0.055}
- 2026-12-02 02:13:18 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system0', 'source_mean': 0.73}
- 2026-12-02 02:13:45 北京时间　四卡队列　ipd-global target {"task": "epistemic", "original_U0": 0.8725}
- 2026-12-02 02:15:25 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system1', 'source_mean': 0.73}
- 2026-12-02 02:17:34 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system2', 'source_mean': 0.695}
- 2026-12-02 02:19:43 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system3', 'source_mean': 0.705}
- 2026-12-02 02:21:43 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system4', 'source_mean': 0.025}
- 2026-12-02 02:21:52 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system4', 'source_mean': 0.72}
- 2026-12-02 02:24:01 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system5', 'source_mean': 0.75}
- 2026-12-02 02:26:10 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system6', 'source_mean': 0.72}
- 2026-12-02 02:27:57 北京时间　四卡队列　ipd-global target {"task": "natural_questions", "original_U0": 0.242}
- 2026-12-02 02:28:17 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system7', 'source_mean': 0.72}
- 2026-12-02 02:30:23 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system8', 'source_mean': 0.725}
- 2026-12-02 02:30:40 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system5', 'source_mean': 0.13}
- 2026-12-02 02:32:33 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r1_system9', 'source_mean': 0.74}
- 2026-12-02 02:32:33 北京时间　四卡队列　ipd-grounding round_done {'round': 1, 'source_mean': 0.75}
- 2026-12-02 02:32:33 北京时间　四卡队列　ipd-grounding round_start {'round': 2, 'source_mean': 0.75}
- 2026-12-02 02:39:38 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system6', 'source_mean': 0.02}
- 2026-12-02 02:40:05 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_inner', 'source_mean': 0.77}
- 2026-12-02 02:42:57 北京时间　四卡队列　ipd-global target {"task": "web_qa", "original_U0": 0.168}
- 2026-12-02 02:47:08 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system0', 'source_mean': 0.76}
- 2026-12-02 02:48:38 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system7', 'source_mean': 0.08}
- 2026-12-02 02:49:25 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system1', 'source_mean': 0.63}
- 2026-12-02 02:51:37 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system2', 'source_mean': 0.64}
- 2026-12-02 02:53:50 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system3', 'source_mean': 0.64}
- 2026-12-02 02:55:59 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system4', 'source_mean': 0.685}
- 2026-12-02 02:57:35 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system8', 'source_mean': 0.245}
- 2026-12-02 02:58:11 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system5', 'source_mean': 0.75}
- 2026-12-02 03:00:27 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system6', 'source_mean': 0.71}
- 2026-12-02 03:02:39 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system7', 'source_mean': 0.655}
- 2026-12-02 03:04:52 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system8', 'source_mean': 0.735}
- 2026-12-02 03:06:35 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r1_system9', 'source_mean': 0.005}
- 2026-12-02 03:06:35 北京时间　四卡队列　ipd-bigbench round_done {'round': 1, 'source_mean': 0.525}
- 2026-12-02 03:06:35 北京时间　四卡队列　ipd-bigbench round_start {'round': 2, 'source_mean': 0.525}
- 2026-12-02 03:07:06 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r2_system9', 'source_mean': 0.635}
- 2026-12-02 03:07:06 北京时间　四卡队列　ipd-grounding round_done {'round': 2, 'source_mean': 0.77}
- 2026-12-02 03:07:06 北京时间　四卡队列　ipd-grounding round_start {'round': 3, 'source_mean': 0.77}
- 2026-12-02 03:20:51 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system1', 'source_mean': 0.7}
- 2026-12-02 03:23:02 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system2', 'source_mean': 0.74}
- 2026-12-02 03:24:49 北京时间　四卡队列　ipd-global target {"task": "electronics", "original_U0": 0.818}
- 2026-12-02 03:25:12 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system3', 'source_mean': 0.72}
- 2026-12-02 03:27:18 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system4', 'source_mean': 0.755}
- 2026-12-02 03:29:25 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system5', 'source_mean': 0.7}
- 2026-12-02 03:31:38 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system6', 'source_mean': 0.6900000000000001}
- 2026-12-02 03:33:53 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system7', 'source_mean': 0.715}
- 2026-12-02 03:36:03 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system8', 'source_mean': 0.76}
- 2026-12-02 03:38:11 北京时间　四卡队列　ipd-grounding candidate_done {'name': 'r3_system9', 'source_mean': 0.725}
- 2026-12-02 03:38:11 北京时间　四卡队列　ipd-grounding round_done {'round': 3, 'source_mean': 0.77}
- 2026-12-02 03:44:08 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system1', 'source_mean': 0.10500000000000001}
- 2026-12-02 03:53:03 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system2', 'source_mean': 0.33499999999999996}
- 2026-12-02 03:53:04 北京时间　四卡队列　ipd-grounding target {'task': 'natural_questions', 'original_U0': 0.298}
- 2026-12-02 04:02:00 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system3', 'source_mean': 0.20500000000000002}
- 2026-12-02 04:02:49 北京时间　四卡队列　ipd-global target {"task": "pet", "original_U0": 0.766}
- 2026-12-02 04:10:36 北京时间　四卡队列　ipd-grounding target {'task': 'web_qa', 'original_U0': 0.23}
- 2026-12-02 04:10:37 北京时间　四卡队列　ipd-grounding complete {}
- 2026-12-02 04:10:42 北京时间　四卡队列　ipd-grounding 已完成，结果 runs/ipd-grounding/result.json。
- 2026-12-02 04:10:43 北京时间　四卡队列　metaspo-medmcqa 在容器 GPU [0] 启动，PID 5447。
- 2026-12-02 04:10:56 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system4', 'source_mean': 0.095}
- 2026-12-02 04:11:12 北京时间　四卡队列　metaspo-medmcqa meta_start {}
- 2026-12-02 04:19:53 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system5', 'source_mean': 0.075}
- 2026-12-02 04:28:50 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system6', 'source_mean': 0.075}
- 2026-12-02 04:37:48 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system7', 'source_mean': 0.08}
- 2026-12-02 04:46:05 北京时间　四卡队列　ipd-global target {"task": "sports", "original_U0": 0.752}
- 2026-12-02 04:46:46 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system8', 'source_mean': 0.055}
- 2026-12-02 04:55:43 北京时间　四卡队列　ipd-bigbench candidate_done {'name': 'r2_system9', 'source_mean': 0.195}
- 2026-12-02 04:55:43 北京时间　四卡队列　ipd-bigbench round_done {'round': 2, 'source_mean': 0.525}
- 2026-12-02 05:08:14 北京时间　四卡队列　ipd-global target {"task": "ner_ai", "original_U0": 0.2380438691118303}
- 2026-12-02 05:08:15 北京时间　四卡队列　ipd-global complete {}
- 2026-12-02 05:08:22 北京时间　四卡队列　Global IPD 已写出最终结果。
- 2026-12-02 05:08:23 北京时间　四卡队列　metaspo-global 在容器 GPU [3, 2] 启动，PID 5490。
- 2026-12-02 05:08:35 北京时间　四卡队列　ipd-bigbench target {'task': 'object_counting', 'original_U0': 0.98}
- 2026-12-02 05:09:06 北京时间　四卡队列　metaspo-global meta_start {}
- 2026-12-02 05:37:37 北京时间　四卡队列　ipd-bigbench target {'task': 'reasoning_colored_objects', 'original_U0': 0.99}
- 2026-12-02 06:19:33 北京时间　四卡队列　ipd-bigbench target {'task': 'epistemic', 'original_U0': 0.7925}
- 2026-12-02 06:19:33 北京时间　四卡队列　ipd-bigbench complete {}
- 2026-12-02 06:19:38 北京时间　四卡队列　ipd-bigbench 已完成，结果 runs/ipd-bigbench/result.json。
- 2026-12-02 06:19:39 北京时间　四卡队列　gepa-medmcqa 在容器 GPU [1] 启动，PID 5531。
- 2026-12-02 06:42:44 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 544, 'score': 1.0}
- 2026-12-02 07:26:21 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 1472, 'score': 0.0}
- 2026-12-02 08:10:32 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 2400, 'score': 0.48}
- 2026-12-02 08:34:22 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 2752, 'score': 0.75}
- 2026-12-02 09:18:27 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 3680, 'score': 0.5}
- 2026-12-02 09:42:44 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 4032, 'score': 0.625}
- 2026-12-02 09:58:11 北京时间　四卡队列　状态复核：14 项中 7 项已写出最终结果，3 项在运行，4 项排队（MetaSPO 与 GEPA 各自的 BigBench、Grounding）。metaspo-medmcqa 第 2 轮，已评完外层候选 7；gepa-medmcqa 已完成 55/126 次反思，累计 4296 次样本评分；metaspo-global 第 1 轮，已评完外层候选 4。容器 GPU 0 跑 MetaSPO MedMCQA，1 跑 GEPA MedMCQA，2/3 跑 Global MetaSPO。
- 2026-12-02 09:58:11 北京时间　四卡队列　默认用户提示词 U₀ 下的留出任务宏平均（%，seed 42；Global 的 12 项按任务等权，CrossNER 单列）：gepa-review 81.13，ipd-bigbench 92.08，ipd-global 67.78，ipd-grounding 26.40，ipd-medmcqa 67.97，ipd-review 72.13，metaspo-review 78.93。Global IPD 源任务均分从 60.26% 升至 63.52%；BigBench IPD 最终保留 0 个蒸馏更新步。
- 2026-12-02 10:05:35 北京时间　四卡队列　Review 分差复核（seed 42，默认 U₀）：Global 和 Domain 留出的三组各 500 条题目哈希及顺序相同，Review 源样本重合 198/200。Global 蒸馏轨迹和答题上限 512 tokens，独立 Review 两者均为 64。留出集 Global 答对 1168/1500，Domain 答对 1082/1500；净差 86 题中的 71 题来自真实五星评论（895 对 824，合计 1011 条）。独立域初始模型有效评分 451/1500，最终 1500/1500；最终源选择分第一轮达到 69%，后两轮均保留 r1_system1。仅作诊断，用同一 tokenizer 重新编码 Global 已保存的输出，取前 64 tokens 并用原 Amazon 解析器计分：可解析 940/1500，答对 813/1500。该项是离线截断重算，正式成绩沿用原始运行。本次同时改变训练范围和长度预算，单个种子无法独立归因。
- 2026-12-02 10:13:30 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 4576, 'score': 0.25}
- 2026-12-02 10:25:44 北京时间　四卡队列　工期估算（北京时间 12 月 2 日 10:25，非最终实测）：7/14 项已有结果，3 项运行、4 项排队。Global MetaSPO 05:08 启动，3 轮中的第 1 轮正在评第 5 个外层候选，前 4 个候选相邻完成时间约 44–50 分钟。MedMCQA MetaSPO 已进第 3 轮；MedMCQA GEPA 已完成约 63/126 次反思，随后有留出评估。按当前四卡排程与吞吐，整组预计还需约 24–36 小时（12 月 3 日 10:00–22:00 前后）；候选有效数、生成长度及末轮测试是主要不确定项。
- 2026-12-02 10:57:28 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 5504, 'score': 0.875}
- 2026-12-02 11:34:22 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 6240, 'score': 0.5}
- 2026-12-02 12:18:36 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 7168, 'score': 0.875}
- 2026-12-02 12:37:51 北京时间　四卡队列　状态复核：7/14 项完成（全部 5 项 IPD、Review 的 MetaSPO 和 GEPA），3 项运行、4 项排队。Global MetaSPO 第 1 轮已评完第 6 个外层候选；MedMCQA MetaSPO 第 3 轮已评完第 7 个外层候选；MedMCQA GEPA 已完成 91/126 次反思、7464 次样本打分。两项 MedMCQA 对照均在搜索，尚未写出留出成绩。
- 2026-12-02 12:49:44 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 7712, 'score': 0.875}
- 2026-12-02 13:27:41 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 8448, 'score': 0.64}
- 2026-12-02 14:04:22 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 9184, 'score': 0.625}
- 2026-12-02 14:21:51 北京时间　四卡队列　gepa-medmcqa source_eval {'metric_calls': 9344, 'score': 0.5}
- 2026-12-02 14:24:37 北京时间　四卡队列　metaspo-medmcqa meta_selected {}
- 2026-12-02 14:32:30 北京时间　四卡队列　metaspo-medmcqa target {'task': 'dental', 'original_U0': 0.54}
- 2026-12-02 14:36:36 北京时间　四卡队列　metaspo-medmcqa target {'task': 'anatomy', 'original_U0': 0.7350427350427351}
- 2026-12-02 14:41:26 北京时间　四卡队列　metaspo-medmcqa target {'task': 'surgery', 'original_U0': 0.6829268292682927}
- 2026-12-02 14:45:36 北京时间　四卡队列　metaspo-medmcqa target {'task': 'pediatrics', 'original_U0': 0.7435897435897436}
- 2026-12-02 14:45:38 北京时间　四卡队列　metaspo-medmcqa 已完成，结果 runs/metaspo-medmcqa/result.json。
- 2026-12-02 14:45:39 北京时间　四卡队列　metaspo-bigbench 在容器 GPU [0] 启动，PID 7469。
- 2026-12-02 14:46:08 北京时间　四卡队列　metaspo-bigbench meta_start {}
- 2026-12-02 16:07:24 北京时间　四卡队列　进度复核：14 项中 8 项完成、3 项运行、3 项排队。MedMCQA 的 MetaSPO 于 14:45 完成，默认 U₀ 的四个留出任务宏均分为 67.54%，同设置 IPD 为 67.97%（按未舍入分数高 0.43 个百分点）。MedMCQA GEPA 于 14:39 锁定提示，完成 126 次反思和 9632 次源样本打分，正在进行留出评估，最终分数尚待 result.json。Global MetaSPO 已进入第 2 轮；BigBench MetaSPO 第 1 轮已评完前两个外层候选。队列剩下 GEPA BigBench、MetaSPO Grounding、GEPA Grounding。
- 2026-12-02 17:27:00 北京时间　四卡队列　截至 17:26，8/14 个最终结果已写出，3 项运行，3 项排队。GEPA MedMCQA 已于 14:39 锁定提示并进入默认 U₀ 和固定 10 条提示的留出评估，最终结果未写出，GPU 1 有计算负载。Global MetaSPO 已进入第 2 轮；BigBench MetaSPO 第 1 轮已评完 5 个外层候选。
- 2026-12-02 17:33:21 北京时间　四卡队列　Default review 留出 U₀ 宏平均 28.27%（3 个计入主表的任务），已保存 runs/default-review/result.json。
- 2026-12-02 17:33:21 北京时间　四卡队列　Default bigbench 留出 U₀ 宏平均 92.08%（3 个计入主表的任务），已保存 runs/default-bigbench/result.json。
- 2026-12-02 17:34:15 北京时间　四卡队列　补充 9B Default 列（seed 42、冻结原始 Qwen3.5-9B、禁用 LoRA、S₀ + 各任务原始 U₀、greedy、thinking 关闭、B50）。核对留出题顺序、标签及原始提示后，Review 64-token 用 IPD 禁用适配器的初始逐题预测重评分；BigBench 的初始/最终适配器 SHA-256 相同、全部 LoRA B 矩阵为零、保留步数 0，复核逐题预测。两项分数分别 28.27% 和 92.08%。GPU 2/3 并行补跑另外 10 个 512-token 留出任务，共 4267 题；跨范围相同输入共享一次预测，Global 的三个 Review 目标按 512 tokens 单独跑，CrossNER 单列。分批断点和清单存 default-u0/，5 项范围分别输出 runs/default-*/result.json，与 14 项优化实验单独计数。
- 2026-12-02 17:42:17 北京时间　四卡队列　Default medmcqa 留出 U₀ 宏平均 56.49%（4 个计入主表的任务），已保存 runs/default-medmcqa/result.json。
- 2026-12-02 17:45:11 北京时间　四卡队列　Default grounding 留出 U₀ 宏平均 22.00%（2 个计入主表的任务），已保存 runs/default-grounding/result.json。
- 2026-12-02 17:56:28 北京时间　四卡队列　Default global 留出 U₀ 宏平均 65.40%（12 个计入主表的任务），已保存 runs/default-global/result.json。
- 2026-12-02 18:06:02 北京时间　四卡队列　gepa-medmcqa target {'task': 'dental', 'original_U0': 0.482}
- 2026-12-02 19:54:52 北京时间　四卡队列　gepa-medmcqa target {'task': 'anatomy', 'original_U0': 0.6623931623931624}
- 2026-12-02 20:48:46 北京时间　四卡队列　结果复核：五项 Default 留出基线均已完成（Global 65.40%、MedMCQA 56.49%、Review 28.27%、BigBench 92.08%、Grounding 22.00%）。14 项优化实验完成 8 项，3 项运行，3 项排队。GEPA MedMCQA 已写出 dental 48.20%、anatomy 66.24%（2/4），域均分待定；MetaSPO Global 第 2 轮已评完 3 个外层候选，MetaSPO BigBench 第 2 轮已评完 1 个。
- 2026-12-02 22:34:55 北京时间　四卡队列　gepa-medmcqa target {'task': 'surgery', 'original_U0': 0.5474254742547425}
- 2026-12-03 00:18:34 北京时间　四卡队列　gepa-medmcqa target {'task': 'pediatrics', 'original_U0': 0.4658119658119658}
- 2026-12-03 00:18:34 北京时间　四卡队列　gepa-medmcqa complete {}
- 2026-12-03 00:18:37 北京时间　四卡队列　gepa-medmcqa 已完成，结果 runs/gepa-medmcqa/result.json。
- 2026-12-03 00:18:38 北京时间　四卡队列　gepa-bigbench 在容器 GPU [1] 启动，PID 10619。
- 2026-12-03 00:38:11 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 352, 'score': 0.375}
- 2026-12-03 00:55:19 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 512, 'score': 0.5}
- 2026-12-03 01:11:51 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 672, 'score': 0.375}
- 2026-12-03 01:29:12 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 832, 'score': 0.625}
- 2026-12-03 01:46:06 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 992, 'score': 0.625}
- 2026-12-03 02:03:20 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 1152, 'score': 0.375}
- 2026-12-03 02:20:22 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 1312, 'score': 0.625}
- 2026-12-03 02:37:17 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 1472, 'score': 0.25}
- 2026-12-03 02:54:13 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 1632, 'score': 0.5}
- 2026-12-03 03:11:33 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 1792, 'score': 0.375}
- 2026-12-03 03:28:44 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 1952, 'score': 0.5}
- 2026-12-03 03:46:01 北京时间　四卡队列　gepa-bigbench source_eval {'metric_calls': 2112, 'score': 0.5}
- 2026-12-03 04:10:41 北京时间　四卡队列　gepa-bigbench target {'task': 'object_counting', 'original_U0': 0.98}
- 2026-12-03 04:39:44 北京时间　四卡队列　gepa-bigbench target {'task': 'reasoning_colored_objects', 'original_U0': 0.99}
- 2026-12-03 05:21:50 北京时间　四卡队列　gepa-bigbench target {'task': 'epistemic', 'original_U0': 0.7925}
- 2026-12-03 05:21:51 北京时间　四卡队列　gepa-bigbench complete {}
- 2026-12-03 05:21:53 北京时间　四卡队列　gepa-bigbench 已完成，结果 runs/gepa-bigbench/result.json。
- 2026-12-03 05:21:54 北京时间　四卡队列　metaspo-grounding 在容器 GPU [1] 启动，PID 10740。
- 2026-12-03 05:22:32 北京时间　四卡队列　metaspo-grounding meta_start {}
- 2026-12-03 06:47:23 北京时间　四卡队列　metaspo-bigbench meta_selected {}
- 2026-12-03 06:51:07 北京时间　四卡队列　metaspo-bigbench target {'task': 'object_counting', 'original_U0': 0.92}
- 2026-12-03 06:56:08 北京时间　四卡队列　metaspo-bigbench target {'task': 'reasoning_colored_objects', 'original_U0': 0.985}
- 2026-12-03 07:01:32 北京时间　四卡队列　metaspo-bigbench target {'task': 'epistemic', 'original_U0': 0.86}
- 2026-12-03 07:01:34 北京时间　四卡队列　metaspo-bigbench 已完成，结果 runs/metaspo-bigbench/result.json。
- 2026-12-03 07:01:36 北京时间　四卡队列　gepa-grounding 在容器 GPU [0] 启动，PID 10802。
- 2026-12-03 07:13:06 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 928, 'score': 0.69}
- 2026-12-03 07:24:04 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 1664, 'score': 0.695}
- 2026-12-03 07:35:28 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 2208, 'score': 0.625}
- 2026-12-03 07:44:53 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 2368, 'score': 1.0}
- 2026-12-03 07:55:06 北京时间　四卡队列　metaspo-grounding meta_selected {}
- 2026-12-03 07:57:19 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 3296, 'score': 0.625}
- 2026-12-03 07:57:51 北京时间　四卡队列　metaspo-grounding target {'task': 'natural_questions', 'original_U0': 0.25}
- 2026-12-03 08:00:33 北京时间　四卡队列　metaspo-grounding target {'task': 'web_qa', 'original_U0': 0.19}
- 2026-12-03 08:00:35 北京时间　四卡队列　metaspo-grounding 已完成，结果 runs/metaspo-grounding/result.json。
- 2026-12-03 08:10:08 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 4224, 'score': 0.68}
- 2026-12-03 08:20:00 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 4384, 'score': 0.5}
- 2026-12-03 08:30:04 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 4736, 'score': 0.645}
- 2026-12-03 08:42:49 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 5664, 'score': 0.625}
- 2026-12-03 08:51:14 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 5824, 'score': 0.75}
- 2026-12-03 09:03:39 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 6560, 'score': 0.75}
- 2026-12-03 09:15:06 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 7296, 'score': 0.665}
- 2026-12-03 09:25:31 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 7840, 'score': 1.0}
- 2026-12-03 09:35:25 北京时间　四卡队列　gepa-grounding source_eval {'metric_calls': 8192, 'score': 0.75}
- 2026-12-03 09:45:06 北京时间　四卡队列　复核 9B seed 42 默认 U₀ 留出成绩：14 项优化实验中 12 项完成，2 项在运行，5 个 Default 基线齐全。MedMCQA GEPA 53.94%，BigBench MetaSPO 92.17%、GEPA 92.08%，Grounding MetaSPO 22.00%。Global MetaSPO 已完成 3 轮搜索，尚无最终目标成绩；Grounding GEPA 完成 126 次反思，已锁定提示，进入留出评估。
- 2026-12-03 10:31:44 北京时间　四卡队列　gepa-grounding target {'task': 'natural_questions', 'original_U0': 0.264}
- 2026-12-03 11:21:26 北京时间　四卡队列　gepa-grounding target {'task': 'web_qa', 'original_U0': 0.168}
- 2026-12-03 11:21:26 北京时间　四卡队列　gepa-grounding complete {}
- 2026-12-03 11:21:29 北京时间　四卡队列　gepa-grounding 已完成，结果 runs/gepa-grounding/result.json。
- 2026-12-03 11:29:04 北京时间　四卡队列　metaspo-global meta_selected {}
- 2026-12-03 11:29:36 北京时间　四卡队列　metaspo-global target {'task': 'dental', 'original_U0': 0.548}
- 2026-12-03 11:29:52 北京时间　四卡队列　metaspo-global target {'task': 'anatomy', 'original_U0': 0.6239316239316239}
- 2026-12-03 11:30:56 北京时间　四卡队列　metaspo-global target {'task': 'surgery', 'original_U0': 0.6151761517615176}
- 2026-12-03 11:31:13 北京时间　四卡队列　metaspo-global target {'task': 'pediatrics', 'original_U0': 0.6965811965811965}
- 2026-12-03 11:31:54 北京时间　四卡队列　metaspo-global target {'task': 'object_counting', 'original_U0': 0.61}
- 2026-12-03 11:32:49 北京时间　四卡队列　metaspo-global target {'task': 'reasoning_colored_objects', 'original_U0': 0.795}
- 2026-12-03 11:33:26 北京时间　四卡队列　metaspo-global target {'task': 'epistemic', 'original_U0': 0.73}
- 2026-12-03 11:35:24 北京时间　四卡队列　metaspo-global target {'task': 'natural_questions', 'original_U0': 0.274}
- 2026-12-03 11:37:52 北京时间　四卡队列　metaspo-global target {'task': 'web_qa', 'original_U0': 0.206}
- 2026-12-03 11:38:32 北京时间　四卡队列　metaspo-global target {'task': 'electronics', 'original_U0': 0.806}
- 2026-12-03 11:39:12 北京时间　四卡队列　metaspo-global target {'task': 'pet', 'original_U0': 0.762}
- 2026-12-03 11:39:51 北京时间　四卡队列　metaspo-global target {'task': 'sports', 'original_U0': 0.786}
- 2026-12-03 11:42:10 北京时间　四卡队列　metaspo-global target {'task': 'ner_ai', 'original_U0': 0.20630157539384847}
- 2026-12-03 11:42:13 北京时间　四卡队列　metaspo-global 已完成，结果 runs/metaspo-global/result.json。

## Qwen3.5-9B 自进化最终结果（seed 42，2026-12-03）

14/14 项优化实验与 5/5 项 Default 基线均已写出最终 result.json。默认用户提示 U₀；Global 对 12 个目标任务等权平均，CrossNER-AI 的实体 micro-F1 单列。四个 Domain 行分别取各自独立实验。

| 训练范围 | Default | IPD | MetaSPO | GEPA |
|---|---:|---:|---:|---:|
| Global | 65.40% | 67.78% | 62.11% | — |
| MedMCQA | 56.49% | 67.97% | 67.54% | 53.94% |
| Review | 28.27% | 72.13% | 78.93% | 81.13% |
| BigBench | 92.08% | 92.08% | 92.17% | 92.08% |
| Grounding | 22.00% | 26.40% | 22.00% | 21.60% |

Global 的 CrossNER-AI 单项：default 28.08%，ipd 23.80%，metaspo 20.63%。
