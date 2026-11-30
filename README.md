# IPD 入门

IPD（Iterative Prompt Distillation）先为当前学生搜索提示，再把提示带来的收益蒸馏到 Qwen3-0.6B 的 LoRA 权重。8B 模型负责写候选提示。推理时，0.6B 加载最终权重，用默认系统提示 S₀ 和默认用户模板 U₀ 回答。

## 本地与 GitHub 归档

本地工作目录为 `/Users/mac/code/追一科技/Iterative-Prompt Distillation`。首次阅读先看 [各 benchmark 指标](results/README.md)，再按 `runs/<bench>/seed42/result.json` 查看完整结果。种子包括 42、43、44；各文件的服务器来源与 SHA-256 见 [来源清单](results/sources.json)。

本仓库保存代码、运行记录、逐题预测和指标。模型权重由服务器保管，训练或推理前设置 `PROMPT_DISTILL_MODEL_ROOT`，并取得相应 adapter。Review Analysis 的数据和固定用户提示在仓库内；其他领域的预处理数据需按 [实验说明](experiments/README.md) 配置。历史运行文件中的服务器路径作为来源记录保留。

## 按 benchmark 查看结果

先打开 [IPD 各 benchmark 指标总表](results/README.md)。每个 benchmark 的 `results/<bench>/metrics.md` 列出各种子和平均分，`metrics.json` 保留逐任务指标。以下以 Medical 为例。

```text
runs/medical/seed42/result.json          四簇 IPD 的完整运行结果
runs/medical/seed42/random/result.json   同一种子的随机采样对照
results/medical/metrics.md              三个种子的指标表
```

两台服务器采用相同布局。主结果对应四簇版；Review 的旧版训练、推理示例使用 `runs/review_analysis/seed42/random/` 中的权重。Global 的冻结提示评估放在各自种子的 `frozen_u0/` 下。CrossNER-AI 的早期 8B 实验放在 `paper_8b/` 下。

| 你想做什么 | 从这里开始 |
|---|---|
| 看 Review Analysis 的三个种子和默认分数 | [结果表](docs/RESULTS.md)。原始 U₀ 和固定十条用户提示分开报告。 |
| 用训练好的模型给一条评论打分 | 按下方「试一条评论」运行 `infer.py`。 |
| 复现 Review Analysis 或读训练流程 | 从 `train.py` 启动。参数、采样和接受规则见 [训练指南](docs/training.md)，公式见 [方法说明](docs/METHOD.md)。 |
| 查四簇实验、跨任务 Global 或冻结模型的提示评估 | 从 [多领域实验代码](experiments/README.md) 和 [指标总表](results/README.md) 进入。[多领域实验代码](experiments/README.md) |

## 进入项目

在对应宿主机上执行一条命令。39 使用 `docker exec -it wuyuhang_gpu6 bash`，baidu03 使用 `docker exec -it wuyuhang_gpu0346 bash`。进入容器后，两台的命令相同。

```bash
cd /workspace/projects/project-2/iterative-prompt-distillation
export PATH="/opt/venv/bin:$PATH"
cat docs/RESULTS.md
```

本目录的 Review Analysis 是 1–5 星分类。Beauty、Game、Baby、Office 用于搜索和蒸馏；Electronics、Pet、Sports 用于最终测试。`runs/review_analysis/seed42/random/` 是这组原始 IPD 实验的种子 42。`adapters/final/` 存最终权重，`result.json` 存逐任务结果，`history.json` 记录各轮保留了哪个候选。43 和 44 的目录结构相同。

## 试一条评论

先运行下面这条命令，可直接对照样例输入与已经保存的输出，无需 GPU。

```bash
cat examples/input.jsonl examples/predictions_smoke.jsonl
```

要实际生成预测，在有可用 GPU 的容器里运行下方命令。输入每行是一条含 `query` 的 JSON，可带 `id`。输出的 `rating` 是预测星级，`valid` 表示星级是否解析成功。

```bash
prediction_dir=$(mktemp -d)
python infer.py --adapter runs/review_analysis/seed42/random/adapters/final \
  --input examples/input.jsonl --output "$prediction_dir/predictions.jsonl"
cat "$prediction_dir/predictions.jsonl"
```

## 开始训练

`python train.py --help` 可查看全部参数。下面的命令用种子 42 复现历史的固定三轮协议。选择新的输出目录，训练需要一张有足够显存的 GPU，以及 `/workspace/projects/models/backbone/` 下的 Qwen3-0.6B 和 Qwen3-8B。去掉 `--no-early-stop` 即使用当前默认的早停协议。

```bash
python train.py --seed 42 --out runs/review_repro_seed42 --no-early-stop
```

批量运行与 LoRA-SFT 对照入口见 [训练指南](docs/training.md)。读实现可先看 [提示词搜索](prompt_distill/prompt_writer.py)，再看 [蒸馏与权重选择](prompt_distill/trainer.py)。
