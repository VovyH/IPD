# 多领域共用实现

单领域实验和 CrossNER、Global 共用本目录。实验入口配置任务范围，`experiment_protocol.py` 指定组批和路径，公共实现负责执行训练。

| 文件 | 职责 |
|---|---|
| `common.py` | 数据封装、默认生成预算、评分、U₀/10UP 测试 |
| `trainers.py` | 多领域的蒸馏、参数选择与配对 LoRA-SFT |
| `writer_context.py` | 处理提示优化器输入的上下文预算 |

`trainers.py` 的 `DomainExperiment` 继承四簇 Review 的训练控制流程，在多领域任务上替换数据、评分和批次规则。`PairedSFT` 读取保留路径并执行相同步数、批次的监督对照。

单领域与迁移目录中的同名文件是指向这里的相对链接。`common.py` 从当前入口的 `experiment_protocol.py` 获取根目录和目标模板位置；`trainers.py` 从同一协议模块获取批次和样本计数。

任务本身的输出解析、准确率与 NER 实体计数来自 `vendor/reference/src/tasks/`。模型生成和 LoRA 操作复用 `prompt_distill/runtime.py`。

[返回实验目录](../README.md)
