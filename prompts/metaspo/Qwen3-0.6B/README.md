# MetaSPO · Qwen3-0.6B 提示词

每个 JSON 的 `system_prompt` 是该种子最终用于测试的系统提示词。

Domain 文件中的 `search.nodes` 保存搜索树，各节点包括系统提示词、任务指令和源任务得分。Global 的三个种子均保留默认系统提示词。

| 范围 | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Medical | [42](medical/seed42.json) | [43](medical/seed43.json) | [44](medical/seed44.json) |
| Review Analysis | [42](review_analysis/seed42.json) | [43](review_analysis/seed43.json) | [44](review_analysis/seed44.json) |
| Reasoning | [42](reasoning/seed42.json) | [43](reasoning/seed43.json) | [44](reasoning/seed44.json) |
| Grounding | [42](grounding/seed42.json) | [43](grounding/seed43.json) | [44](grounding/seed44.json) |
| Global | [42](global/seed42.json) | [43](global/seed43.json) | [44](global/seed44.json) |

[Global 种子 42 的逐轮候选原文](global/seed42-rounds.md) · [三个种子的逐轮候选与得分](../../../results/metaspo/Qwen3-0.6B/global/archive.json)

[对应的测试结果](../../../results/metaspo/Qwen3-0.6B/README.md)
