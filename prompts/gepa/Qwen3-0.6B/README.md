# GEPA · Qwen3-0.6B 提示词

每个 JSON 的 `system_prompt` 是该种子最终用于测试的系统提示词。

Domain 文件中的 `search.candidates` 保存候选系统提示词，`best_idx` 给出选中的下标。

| 范围 | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| Medical | [42](medical/seed42.json) | [43](medical/seed43.json) | [44](medical/seed44.json) |
| Review Analysis | [42](review_analysis/seed42.json) | [43](review_analysis/seed43.json) | [44](review_analysis/seed44.json) |
| Reasoning | [42](reasoning/seed42.json) | [43](reasoning/seed43.json) | [44](reasoning/seed44.json) |
| Grounding | [42](grounding/seed42.json) | [43](grounding/seed43.json) | [44](grounding/seed44.json) |

[对应的测试结果](../../../results/gepa/Qwen3-0.6B/README.md)
