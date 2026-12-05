# 文档目录（`docs/`）

本目录汇总了 **IPD** 与 **Fast-IPD（Gated ACE-IPD）** 的方法推导、数据集说明、实验配置、结果对比与机理分析：

| 文档 | 内容说明 |
| :--- | :--- |
| [method.md](method.md) | **Fast-IPD（Gated ACE-IPD）** 方法介绍、完整流程与数学公式 |
| [METHOD.md](METHOD.md) | **原生 IPD（v1）** 方法原理与双层提示词搜索说明 |
| [results.md](results.md) | **0.6B（seed 42/43/44 与均值）+ Qwen3.5-9B 自进化** 完整对比结果与耗时 |
| [datasets.md](datasets.md) | 4 个领域（Medical / Review / Reasoning / Grounding）数据源、切分与指标说明 |
| [experiment_configs.md](experiment_configs.md) | 各方法超参数、更新步数 $K$、采样预算与公平配对协议 |
| [analysis.md](analysis.md) | 速度与涨点原因、二阶泰勒展开梯度分析、适用边界与科研图表 |
| [lora_comparison.md](lora_comparison.md) | Fast-IPD / 原生 IPD 与直接监督 LoRA（$K$ 与 $2K$ 步）对比 |
| [training.md](training.md) · [SFT_PROTOCOL.md](SFT_PROTOCOL.md) | 训练指南与 SFT 对照协议 |
