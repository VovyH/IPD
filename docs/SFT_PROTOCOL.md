# LoRA-SFT 对照：预先固定的实验协议

> 当前规则（2026-11-27）：第二个完整轮次起，source 分数未严格超过上一轮即停止。主对照采用相同保留步数 20/20/10；已有模型和评测结果不变，无需重训。详见 [EARLY_STOP_UPDATE.md](EARLY_STOP_UPDATE.md)。下文固定三轮及总预算为历史实验记录。

目的：比较标准答案监督与提示词指导的KL内化。两种方法都使用LoRA；本文沿用已完成方法名IPD，不把LoRA误称为另一种参数结构。

## 固定条件

Qwen3-0.6B，相同seed42/43/44的原始LoRA初始化（直接加载已保存的initial adapter）；r16/alpha32/dropout0，七个注意力与MLP投影模块；BF16训练，AdamW、weight decay0、clip1、batch16、microbatch1，固定学习率，无warmup。S0/U0、chat模板、关闭thinking、数据文件及样本顺序与IPD一致。直接核对每个seed完整data_manifest，确保source200条、target每任务500条完全相同。沿用已存在的source-target短文本重复，不额外修改划分。

SFT输入固定S0+U0+query，目标序列为`<answer>正确整数</answer>`加EOS。仅在答案和EOS位置计算交叉熵，prompt位置不计算loss。先对每条目标序列的token求平均，再对16条求平均。不加载8B、没有提示词搜索、没有KL教师。每步每个source task均采样4条。

## 两个对照

1. **相同保留步数 SFT**：学习率5e-6，seed42/43/44分别使用第20/20/10步，不按target或source重新选择这个端点。前10步批次使用seed+100；需要20步时，第11步重置批次RNG为seed+1000，使前20步的query序列匹配IPD最终接受的第一轮inner+outer路径。SFT保持连续AdamW状态，IPD阶段间重建AdamW；这项算法差异明确保留。
2. **相同总梯度更新数 SFT**：总更新数分别为310/290/330，等于IPD搜索期间全部实际梯度更新（含被拒绝候选）。预先固定学习率网格[5e-6,2e-5,1e-4]，各学习率都从相同初始adapter独立出发。预算按10步块分配：seed42为[110,100,100]；seed43为[100,100,90]；seed44为[110,110,110]。每10步评估一次source平均准确率，严格提高才更新最佳记录；初始无训练模型也参与比较，并列保留更早候选。三个学习率使用相同批次序列。没有以target成绩追加学习率或训练步数。

第一组直接控制少量更新；第二组让SFT使用IPD消耗的全部更新预算，并允许合理的source侧学习率选择，避免只用可能不适合SFT的低学习率给出弱基线。第一组checkpoint包含在第二组最低学习率轨迹中，不重复训练。

## 选择与评测

与现有IPD一致，source选择仍复用200条训练数据，没有独立验证集。这会有选择过拟合，是共同限制；不得写成held-out validation。HF FP16、固定batch25的source评分实现直接复用。checkpoint选择次数（含初始）为32/30/34，不超过IPD的34次。

两组checkpoint均在target评分前写入selection_locked.json。每组都在三个target上测试原始U0和同一组10条历史user prompt；后者历史上由target训练示例构造。使用相同FP16 vLLM、贪心生成、64 token和评分解析规则。保存每条预测，报告accuracy、macro-F1、逐类召回、非法输出、五星常数基线及三个seed的变化。IPD和MetaSPO只读取历史已完成结果，不重新训练。

这不是严格总FLOPs或wall-clock匹配：IPD另有8B搜索、冻结教师forward及学生rollout；SFT只有teacher-forced CE。这是相同数据、相同结构、相同保留步数/总更新步数的两个对照。SFT直接消费标准答案，IPD标签用于提示词搜索与选择，监督形式本来就是比较对象。

此前已看过target成绩；学习率网格和预算在本次SFT目标测试之前写定，但这仍是已有测试集上的后续实验，不是新盲测。仅三种子、一个domain，不据此宣称普遍统计优势。

## 产物

../scripts/train_lora_sft.py；runs/lora_sft_seed{42,43,44}/ 包含config、data_manifest、batch_manifest、source_history、training_trace、training_budget、selection_locked、result及adapters。source_selected final与retained_steps端点都保留。
