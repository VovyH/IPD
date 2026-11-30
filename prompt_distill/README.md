# prompt_distill 怎样工作

此目录实现原版 Review Analysis 的 IPD。Review 将评论分成 1–5 星。Beauty、Game、Baby、Office 是源任务，Electronics、Pet、Sports 是最终测试的目标任务。

根目录 `train.py` 调用 `trainer.main()` 解析参数，再构造 `Experiment` 运行训练。`infer.py` 只加载模型与 LoRA，使用默认提示生成预测。

## 一轮训练的调用关系

1. `trainer.py` 用当前学生和默认输入测源任务，收集错误。
2. `prompt_writer.py` 把错题交给 8B 优化器，使用 `meta_prompts.py` 的分析和改写模板，生成每个任务的用户提示候选 U。源任务上选出各自的 U*。
3. `trainer.py` 冻结当前学生副本作为教师，用教师的 S₀/U* 指导默认 S₀/U₀ 下的学生，做反向 KL 蒸馏。只接受源任务分数严格提高的更新。
4. 优化器结合错误搜索共享系统提示 S。每个候选从相同内层结束权重开始蒸馏，再按源任务分数选择权重。
5. `stopping.py` 判断整轮是否继续。完成后锁定最终选择，再运行目标测试。

`runtime.py` 提供 vLLM 推理和 LoRA 切换，供训练、推理及其他实验复用。PyTorch 教师与学生的梯度计算在 `trainer.py` 内执行。8B 优化器负责写提示，冻结 0.6B 教师负责提供蒸馏分布。

## 文件职责

| 文件 | 负责的内容 |
|---|---|
| `trainer.py` | 数据读取、学生和教师状态、蒸馏损失、候选接受与回滚、完整轮次 |
| `prompt_writer.py` | 错误反馈、候选生成、提示候选筛选 |
| `meta_prompts.py` | 给 8B 的分析和改写模板 |
| `runtime.py` | vLLM 模型加载、批量生成、LoRA 切换 |
| `constants.py` | 默认 S₀/U₀、任务名、基座模型位置 |
| `scoring.py` | 从回答解析星级 |
| `stopping.py` | 整轮早停判断和分数合法性检查 |

修改提示改写方式时看 `prompt_writer.py` 与 `meta_prompts.py`；修改蒸馏方式时看 `trainer.py`；修改输出解析时看 `scoring.py`。

四簇 Review 入口在 [experiments/review_analysis/](../experiments/review_analysis/README.md)。它有独立的四簇组批与训练控制文件，完全相同的基础模块通过相对符号链接复用此目录。Medical 与 Global 的共用训练器在 [experiments/shared/](../experiments/shared/README.md)。

[返回项目首页](../README.md)
