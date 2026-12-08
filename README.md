<div align="center">

# IPD: Iterative-Prompt Distillation for Online Domain Adaptation

[![arXiv](https://img.shields.io/badge/arXiv-2612.10844-b31b1b.svg)](https://arxiv.org/abs/2612.10844)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Yuhang Wu**  
*Zhuiyi Technology Co., Ltd.*

</div>

---

## Overview

Adapting a general-purpose language model to a specialized vertical domain under tight compute budgets typically forces a trade-off between two paradigms:
- **Black-box Prompt Optimization** (e.g., MetaSPO, GEPA) keeps model weights frozen and searches over natural-language instructions, inflating inference token overhead and leaving domain conventions external to the parameters.
- **Output-side Online RL** (e.g., GRPO) updates weights from outcome rewards, but holds the prompt fixed and requires expensive multi-sample rollouts ($G=8$ per query).

**Iterative-Prompt Distillation (IPD)** introduces **input-side online learning** as a lightweight pre-fine-tuning adaptation stage. IPD co-evolves a compact structured guidance state $P_t = (\mathcal{R}_t, \mathcal{H}_t, \mathcal{E}_t)$ (shared rules, per-task hints, and two solved examples per task) alongside a frozen teacher snapshot $\phi_t$, validates both on a small dev set, and selectively invokes the guided teacher **only on student mistakes** ($G \le 2$ rollouts/query). Verified corrections are distilled into a LoRA adapter via a three-term KL objective (Forward KL + Reverse KL + Base Anchor KL). At deployment, all guidance is discarded, leaving the adapted student under the default prompt with **zero inference token overhead**.

<div align="center">
  <img src="docs/figures/ipd-method.png" width="95%" alt="IPD Overview"/>
</div>

---

## Main Results (Qwen3-0.6B)

Across 10 held-out targets spanning **Medical QA**, **Review Analysis**, and **Reasoning**, IPD with DeepSeek-v4-flash lifts default-prompt accuracy from **37.17%** to **49.30%** in **9.0 minutes** total, outperforming MetaSPO, GEPA, and step-matched GRPO while running **2.01× faster** than GRPO.

| Method | Type | Med. Ana. | Med. Ped. | Med. Den. | Med. Sur. | Rev. Elec. | Rev. Pet | Rev. Sprt. | Reas. Cnt. | Reas. Col. | Reas. Epi. | **Avg.** | **Time** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Default | Black-box | 36.75 | 28.21 | 31.60 | 29.27 | 41.00 | 36.00 | 32.40 | 32.00 | 48.50 | 56.00 | 37.17 | -- |
| MetaSPO | Black-box | 37.61 | **29.91** | 36.00 | 29.27 | 62.40 | 52.20 | 56.40 | **39.00** | 45.50 | 46.25 | 43.45 | ~79.8m |
| GEPA | Black-box | **41.03** | 28.21 | **36.00** | 28.18 | **80.40** | **68.80** | **73.80** | 34.50 | **46.50** | 43.75 | **48.12** | ~117.6m |
| GRPO ($G=8$) | White-box | 37.18 | 26.50 | 33.20 | 29.27 | 75.80 | 68.80 | 73.60 | 32.00 | 48.25 | **57.00** | 48.16 | 18.1m |
| **IPD (Qwen3-8B)** | White-box | 36.75 | 27.35 | 34.00 | 29.54 | 75.60 | 68.00 | 72.40 | **33.00** | **48.50** | 56.00 | 48.11 | 12.2m |
| **IPD (DeepSeek)** | White-box | **37.61** | **28.63** | **37.20** | **30.08** | **77.40** | **70.80** | **74.80** | 32.50 | 47.75 | 56.25 | **49.30** | **9.0m** |

---

## Quick Start

### 1. Environment Setup
```bash
pip install torch transformers peft vllm
```

### 2. Run IPD
Using a local prompt optimizer (e.g., `Qwen3-8B`) on `Qwen3-0.6B`:
```bash
python -u experiments/paired_controls/train_fast_ipd.py amazon --seeds 42 --steps 20
```

Using an API prompt optimizer (e.g., DeepSeek):
```bash
python -u experiments/paired_controls/train_fast_ipd.py amazon \
  --seeds 42 --steps 20 \
  --api-model deepseek-chat \
  --api-base https://api.deepseek.com/v1 \
  --api-key $OPENAI_API_KEY
```

Supported domains: `amazon` (Review Analysis), `medmcqa` (Medical QA), `bigbench` (Reasoning), `crossner` (Entity Extraction).

---

## Citation

If you find this work helpful, please cite our paper:

```bibtex
@misc{wu2026ipditerativepromptdistillationonline,
      title={IPD: Iterative-Prompt Distillation for Online Domain Adaptation}, 
      author={Yuhang Wu},
      year={2026},
      eprint={2612.10844},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.10844}, 
}
```
