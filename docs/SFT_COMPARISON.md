# 标准 LoRA-SFT 与 IPD 的同数据对照

两者均使用LoRA；比较的是监督目标与优化流程。没有重跑IPD或MetaSPO。实验设计见 [SFT_PROTOCOL.md](SFT_PROTOCOL.md)。

## 本轮结论

当前结果不支持IPD整体优于标准LoRA-SFT。相同保留步数的低学习率对照中，IPD平均准确率与macro-F1略高；给SFT相同总更新数并在预设网格内按source选择后，SFT两种评测口径的平均准确率与macro-F1都更高。

原始U0下，IPD为74.13% accuracy / 42.58% macro-F1，总更新预算SFT为75.11% / 52.76%；固定10UP下分别为65.05% / 28.52%和67.17% / 47.52%。只报告均值差，不将三个seed的结果当作统计显著性证明。

此前相对Default的巨大准确率提升，大部分也能由普通监督训练复现。现有证据更符合领域适配与评分校准收益；多轮prompt优化的独特价值尚未建立。

## 原始 U0：三个种子分别对三个 target task 取平均

|seed|方法|Accuracy|macro-F1|4星召回率|
|---|---|---:|---:|---:|
|42|Default|36.47%|25.95%|55.92%|
|42|IPD|74.53%|41.49%|7.27%|
|42|SFT-retained-steps|72.33%|33.46%|5.86%|
|42|SFT-total-steps|75.87%|51.21%|53.15%|
|43|Default|36.47%|25.95%|55.92%|
|43|IPD|74.47%|41.06%|8.17%|
|43|SFT-retained-steps|73.40%|36.52%|6.75%|
|43|SFT-total-steps|72.27%|52.36%|46.76%|
|44|Default|36.40%|25.93%|55.92%|
|44|IPD|73.40%|45.20%|25.36%|
|44|SFT-retained-steps|74.27%|43.87%|34.54%|
|44|SFT-total-steps|77.20%|54.72%|45.89%|

## 三种子平均与变化

标准差先对每个seed的三个任务取平均，再计算三个seed的样本标准差。它不是测试样本置信区间。

|输入|方法|Accuracy 均值 ± SD|macro-F1 均值 ± SD|
|---|---|---:|---:|
|original_U0|Default|36.44 ± 0.04|25.95 ± 0.01|
|original_U0|IPD|74.13 ± 0.64|42.58 ± 2.28|
|original_U0|SFT-retained-steps|73.33 ± 0.97|37.95 ± 5.35|
|original_U0|SFT-total-steps|75.11 ± 2.55|52.76 ± 1.79|
|fixed_10UP|IPD|65.05 ± 1.96|28.52 ± 0.52|
|fixed_10UP|SFT-retained-steps|65.87 ± 2.36|26.77 ± 1.04|
|fixed_10UP|SFT-total-steps|67.17 ± 2.97|47.52 ± 1.29|

## source选择与实际成本

|seed|SFT保留步数端点|总步数网格分配|SFT总预算最终选择|总训练query次数|训练与source选择秒数|
|---|---:|---|---|---:|---:|
|42|20|[110, 100, 100]|lr2_step100|4960|832.1|
|43|20|[100, 100, 90]|lr2_step060|4640|796.4|
|44|10|[110, 110, 110]|lr2_step080|5280|794.2|

## 解释边界

- 相同保留步数组固定低学习率5e-6和端点，不按target挑模型；总步数组预设三个学习率并仅按source选择。第一组checkpoint复用第二组轨迹，未重复训练。
- 两者每seed都只使用相同200条source数据，额外验证数据为0。source选择复用训练集，会有过拟合风险。
- 总更新数对齐不等于总FLOPs对齐。IPD还有8B搜索、冻结教师forward及学生rollout；SFT直接使用gold answer做交叉熵。
- 固定10UP是同一批500条记录的10种输入，不是10倍独立样本。当前三个训练seed共享相同target集，不能把它们当成4500个独立测试样本。
- 全猜五星的三个任务平均准确率为67.40%。必须同时看macro-F1与逐类召回，不能只看accuracy。
- 本次没有依据SFT的target结果调参，但此前已观察过这些target；仅一个domain、三个seed，不给出普遍显著性结论。

每个task、每个seed及逐条配对纠错数见 results/sft/Qwen3-0.6B/review_analysis/comparison/metrics.csv 和 details.json。
