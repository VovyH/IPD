# IPD · Qwen3.5-9B · seed 42

Self-evolution experiment with thinking disabled. The table reports the mean held-out score under the original user prompt, in percent.
Domain rows average the target subsets in that domain. Global averages the 12 Table 2 targets; the individual CrossNER score is also available in the JSON when evaluated.

| Run | Mean (%) | Status |
| --- | ---: | --- |
| [Medical](medical/seed42/metrics.json) | 67.97 | Complete |
| [Review Analysis](review_analysis/seed42/metrics.json) | 72.13 | Complete |
| [Reasoning](reasoning/seed42/metrics.json) | 92.08 | Complete |
| [Grounding](grounding/seed42/metrics.json) | 26.40 | Complete |
| [Global](global/seed42/metrics.json) | 67.78 | Complete |

[Prompt texts and selections](../../../../prompts/ipd/Qwen3.5-9B/self-evolution/). Each run stores its configuration in `config.json` and its scores or status in `metrics.json`.
A completed summary includes the SHA-256 of the server’s full result and preserves any additional prompt conditions with per-target scores. All percentages in `table2_percent` are on the 0–100 scale; raw target scores are on the 0–1 scale.

The source directory is `/data/wuyuhang/projects/project-2/selfopt-qwen35-9b-s42-b50-20261201` in the Baidu 03 experiment container. Resolve `source.source_run` and `source.entry_point` in each metric file relative to that directory.

The student, teacher and prompt writer all use Qwen3.5-9B. Round files give the user prompts used for inner distillation, candidate systems in trial index order, validation scores, and the adapter retained at the end of the round. A retained adapter may come from an earlier round.

每个已完成的运行目录另附 `result.json.gz`，解压后为服务器原始测试结果，其 SHA-256 见同目录 `metrics.json` 的 `source.sha256`。
