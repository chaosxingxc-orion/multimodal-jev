# JEV-222 · 同尺寸类别采样表征对照

以 [221](221-online-class-mean-0p6b.md) 为直接对照。同一基座、LoRA R128、清洗后的 109,494 条 SLURP TRAIN、种子、DP24、各桶 micro 160、G=32、四轮各 29 步、损失与评测均沿用 221。更换的是统计采样器；模型的成员概率仍由原决策位置和原判决头输出。

第 t 次更新使用上次已提交的全局中心，按 221 的余弦温度 0.1、均匀混合 0.1 无放回抽 K=3 个异类；无历史中心时均匀采样。完成原 16 配对训练和 Adam 更新后，用新权重仅重读本宏批每条锚点的真规约＋真录音（无梯度）。令 $V_i$ 为第 $i$ 个完整正配对中所有非 padding 的位置，包括文本 token 和有效语音投影帧。对标签 $c$ 的 $N_c$ 个观测，分两层求均值：

$$v_i=\frac{1}{|V_i|}\sum_{j\in V_i}H_{ij},\qquad \mu_c=\frac{1}{N_c}\sum_{i:y_i=c}v_i.$$

每个样本在类中心占一票。若样本中有 $T_i$ 个文本位置和 $F_i$ 个语音位置，分别取均值得到 $t_i,s_i$，则同一计算也可写成 $v_i=(T_i t_i+F_i s_i)/(T_i+F_i)$。固定文本和语音各占一半是另一种加权法；直接拼接全类所有帧再平均则会使长录音占更多票。DP24 对本步类向量和 S 与真实条数 n 做 SUM；对 n>0 的类按下式提交：

$$\mu'_c=\mu_c+\frac{S_c-n_c\mu_c}{N_c+n_c},\quad N'_c=N_c+n_c.$$

不重算历史批次，不逐步全扫候选。每轮保存中心、计数、规约顺序和 Adam；采样状态绑定算法版本。221 使用更新前的单个决策位，222 使用更新后的完整正配对有效位置均值；实验检验这套统计器的整体效果，不能将结果只归因于池化。

复用[对照判据](221-222-online-mean-comparison.md#对照预算和验收)：固定 TRAIN 面板离线全扫比较同轮三强召回，报告相对 221 和均匀采样的差值；单列更新后统计前向的整步吞吐成本。E4 为主端点，E1–E3 为曲线；SLURP、MINDS、SIB-FLEURS 各报同人口 Choice、Select、Brier，同轮配对比较。未经独立评分不宣称收益。

[训练设计](../configs/experiments/jev-222-post-update-mean-hidden-v1.json) · [四点评测](../configs/portable/operations/jev-222-post-update-mean-hidden-v1-evaluation.json) · [221 完成后自动接续 222、223](../configs/portable/operations/jev-222-223-train-evaluate-series-v2.json)
