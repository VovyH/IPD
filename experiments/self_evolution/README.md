# Qwen3.5-9B 自进化实验

这组实验用同一个 Qwen3.5-9B 完成答题、提出提示词和蒸馏，关闭 thinking，使用 seed 42。IPD 每一块开始时冻结教师副本，用选中的学生生成提示词并更新学生的 LoRA。GEPA、MetaSPO 和 Default 也使用 Qwen3.5-9B。

| 方法 | 运行入口 | 已归档结果 |
| --- | --- | --- |
| IPD | [train_ipd.py](train_ipd.py) | [Domain 与 Global](../../results/ipd/Qwen3.5-9B/self-evolution/) |
| GEPA | [train_gepa.py](train_gepa.py) | [四个领域](../../results/gepa/Qwen3.5-9B/self-evolution/) |
| MetaSPO | [train_metaspo.py](train_metaspo.py) | [Domain 与 Global](../../results/metaspo/Qwen3.5-9B/self-evolution/) |
| Default | [evaluate_default.py](evaluate_default.py) | [冻结模型](../../results/default/Qwen3.5-9B/self-evolution/) |

## 运行

在有 CUDA 的 Linux 环境中，从仓库根目录执行。原运行环境使用 PyTorch 2.13.0+cu130、Transformers 5.17.0、PEFT 0.18.0 和 vLLM 0.31.0。数据与采样依赖 NumPy 和 scikit-learn。任务定义沿用 [transfer](../transfer/)；其依赖会导入 vLLM。9B 的实际生成与蒸馏使用 Transformers。请准备本地模型，并将原任务 JSON 放到或链接到 `experiments/transfer/datasets/`，保留 `medmcqa`、`bigbench`、`grounding`、`amazon`、`ner` 子目录。代码按运行记录中的哈希核对样本和顺序。

```bash
cd experiments/self_evolution
export IPD_SELF_MODEL=/path/to/Qwen3.5-9B
export IPD_SELF_WORK=/path/to/new-experiment
python train_gepa.py medmcqa --check
python train_ipd.py medmcqa
```

领域参数为 `medmcqa`（Medical）、`review`（Review Analysis）、`bigbench`（Reasoning）、`grounding`（Grounding）。每个领域任务可使用一张可见 GPU。将最后一条命令的脚本名换成 `train_gepa.py` 或 `train_metaspo.py` 可运行同领域的提示词优化。Default 分两步执行：`python evaluate_default.py prepare` 准备测试清单，`python evaluate_default.py work` 对尚未评估的子集做贪心推理。若已有可验证的原始预测，则沿用对应测试记录。

Global IPD 先依次运行 `python prepare_global.py 0` 与 `python prepare_global.py 1`，生成其二十个源任务的初始评分，再在有两张可见 GPU 的进程中运行 `python train_ipd.py global`。Global MetaSPO 的入口为 `python train_metaspo.py global`，同样使用两张可见 GPU。

训练输出写入 `$IPD_SELF_WORK/runs/`，包括后续训练所需的权重。已发布的分数、配置和候选提示词分别在仓库的 `results/` 和 `prompts/` 下。已归档的指标带有原始结果文件的 SHA-256。

## 代码来源

本目录整理自百度 03 上 `selfopt-qwen35-9b-s42-b50-20261201` 批次。原入口依次为 `ipd.py`、`gepa_job.py`、`metaspo.py` 和 `default_eval.py`。仓库版复用现有任务加载、评价指标与第三方基线，模型和输出目录可以通过上面的环境变量设置。训练轮次、候选筛选与推理参数分别见 [round_controller.py](round_controller.py)、[search_workers.py](search_workers.py) 与 [evaluation_protocol.py](evaluation_protocol.py)。
