# 项目实验操作指南（Operations Guide）

本文件记录当前 IPD / Fast-IPD 项目的硬性操作规范，所有后续实验与脚本执行均须严格遵守。

---

## 1. 算力与并发规范（硬性红线）

- **严格单卡串行执行**：**每次只允许在 1 张 GPU 上运行 1 个实验任务**，必须等当前任务彻底结束后再启动下一个，**严禁未经用户明确许可同时起多卡或多任务并发**。
- **选卡原则**：启动前先执行 `nvidia-smi`，挑选当前空闲显存最充足的 **1 张卡**，避免与他人共享显存引发 OOM 或挤占公共算力。
- **中断与清理**：任务完成或被中断后，必须立即确认容器内训练进程已完全退出（`pgrep -f train_fast_ipd`），同时清理本地代理与 SSH 隧道进程，不留僵尸进程与残留显存占用。
- **零重试 / 异常即停并告警**：实验过程中只要出现 API 请求失败或任何需要重试的异常（如 `[API Optimizer] attempt ... failed`），**立即中断相关实验、释放 GPU 并向用户告警**，严禁静默多次重试空耗时间与算力（代码中默认 `max_retries=1`，首次失败直接终止）。

---

## 2. 实验口径与目录保护

- **默认采样策略**：主方法统一使用**均匀采样**（默认关闭 `--hard-replay`）；`--hard-replay` 与 `--steps` 仅作为可选消融开关，不在主实验默认开启。
- **保护原始基线**：严禁修改或删除原始 IPD 代码与结果目录（`prompt_distill/`、`results/`、`runs/ipd-*`）。
- **断点续跑与落盘**：所有新实验结果统一保存至 `runs/<exp_name>/<domain>/seed<S>/result.json`。脚本内置断点跳过逻辑，同一命令重跑会自动跳过已有 `result.json` 的 seed。
- **磁盘管理**：废弃的消融目录或中间临时权重（`live_stu/`、`live_tea/`、`*.safetensors`）在确认不再需要后及时清理，保留最终结果 `*.json` 与日志。

---

## 3. 模型与运行环境对照

| 学生模型 | 训练脚本 | Python 解释器 | 备注 |
| :--- | :--- | :--- | :--- |
| `Qwen3-0.6B` | `experiments/paired_controls/train_fast_ipd.py` | `/opt/venv/bin/python` | vLLM + PEFT，显存紧张时可调 `FASTIPD_VLLM_UTIL=0.15` |
| `Qwen3.5-4B` | `experiments/paired_controls/train_fast_ipd_4b.py` | `/usr/bin/python3` | `transformers 5.17` 共享底座双 LoRA，支持 `--eval-default` 测默认基线 |

### 单卡串行运行示例（每次只跑一条）

```bash
# 1. Qwen3.5-4B Default 基线（单卡单 domain）
CUDA_VISIBLE_DEVICES=0 /usr/bin/python3 -u \
  /data/wuyuhang/projects/project-2/IPD/experiments/paired_controls/train_fast_ipd_4b.py \
  medmcqa --eval-default \
  --out-dir /data/wuyuhang/projects/project-2/IPD/runs/fast-ipd-4b-default

# 2. Qwen3.5-4B + DeepSeek-v4-flash（单卡单 domain，3 seeds 串行）
CUDA_VISIBLE_DEVICES=0 /usr/bin/python3 -u \
  /data/wuyuhang/projects/project-2/IPD/experiments/paired_controls/train_fast_ipd_4b.py \
  medmcqa --seeds 42 43 44 \
  --api-model codex/deepseek-v4-flash \
  --api-base http://172.17.0.1:18088/v1 \
  --api-key <API_KEY> \
  --out-dir /data/wuyuhang/projects/project-2/IPD/runs/fast-ipd-api-deepseek-4b
```

---

## 4. API 代理与 SSH 隧道规范

使用闭源 API 优化器（如 `codex/deepseek-v4-flash`、`gpt-6.1-sol`）时，遵循以下链路配置，避免 SSL 断连或静默超时：

1. **Mac 本地代理**：必须使用系统 `/usr/bin/python3` 启动（避免 conda 环境的 `SSLEOFError`），`urlopen` 超时设为 `300s`，响应头显式设置 `Content-Length` 与 `Connection: close`。
2. **SSH 反向隧道**：必须开启心跳保活参数 `-o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes`。
3. **`baidu03` 宿主机桥接**：`socket.create_connection(..., timeout=10)` 建连成功后，**必须立即调用 `u.settimeout(None)` 和 `c.settimeout(None)`**，防止慢思考模型超过 10 秒被转发层静默断开。
4. **实验结束清理**：所有串行实验结束后，立即关闭本地代理、SSH 反向隧道与宿主机桥接进程。
