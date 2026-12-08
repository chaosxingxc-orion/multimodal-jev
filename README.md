# multimodal-jev

**Jev 研究两个相连的问题：给定业务方定义的语义规约，语音模型能否选对；选出答案后，应用能否判断何时值得直接采用？** 模型直接听音频，为每条候选规约输出一个成员分数。Harness 是使用这些分数的应用层，负责选择、接收或转交。

以银行服务为例：“我的卡不能支付，想恢复使用”和“我想阻止这张卡继续支付”都提到支付。区分卡故障和冻结请求，关键是**恢复还是阻止交易**。业务方可以在[语义规约](wiki/reports/semantic-specification.md)中写清这条边界；如果只是希望不确定时转人工，则只需改 Harness 的接收策略。工程配置中的 `card` 是一条规约的载体。

## 当前方案：用语义规约判决，用局部对比和偏序奖励训练

JEV-218 从 Qwen3-ASR-0.6B 基模型开始，在一个训练阶段同时学习 **Choice**（哪条规约最匹配）和 **Select**（这条规约本身是否接受这段录音）。模型把规约 $A$ 和录音 $a$ 联合编码，用所有规约共享的线性读出得到 $z(A,a)=w^\top h_{\rm marker}(A,a)+b$。Choice 按 $z$ 排序，Select 使用独立成员分数 $\sigma(z)$。候选之间的相对胜出概率不能替代这个成员分数：即使所有规约都不合适，也总有一条排第一。

| 算法改进 | 一次训练实际做什么 | 解决的问题 |
| --- | --- | --- |
| 沿录音和规约两个方向选难例 | 用当前模型在 67 张错规约中提名 Top‑3；固定录音换规约、固定规约换录音，只对 4 正、12 负的业务配对回传。两个方向各做局部 InfoNCE | 既学会排除“同一录音的错误解释”，也学会拒绝“看似符合这条规约的异类录音” |
| 单独训练音文对应 | 以锚点录音找自己的 TRAIN 转写，和 3 条异类录音、3 条独立抽取的异类文本做七选一。用最后有效位置的向量做原始点积，两项 InfoNCE 都取温度 0.25 | 给共享主干直接的语义对齐信号；推理仍只需规约和音频。能否改善迁移由跨任务测试验证 |
| 用概率约束和偏序奖励分配信用 | 成员 BCE 和单侧正例一致性约束接收分数；在 48 个正负比较上要求概率差至少 0.30。Plackett–Luce 策略奖励所有正例排在负例之前，并给局部排对的组部分信用 | 不强迫同组正例争第一，也不把接近正确的排序当作全错；可以精确计算期望奖励，无需采样排列或额外评论家 |

七项损失在同一宏批直接相加。训练使用清理后的 109,550 条 SLURP TRAIN 录音；参考转写仅供辅助监督。四个 epoch 各保存一个 checkpoint，分别在 SLURP、MINDS 和 SIB-FLEURS 上评测；本协议不重新拟合 Harness 阈值。算法设计和已验证的历史收益分开报告。

[七项损失、采样与梯度推导](wiki/reports/anchor-partial-order.md) · [正式训练配置](configs/experiments/jev-218-transcript-alignment-v3-formal.json) · [24 卡分桶证据](experiments/results/jev-218-transcript-alignment-v3-buckets.json)

## 这套方法有什么用

- **更换规约即可适配业务。** 固定模型，用目标 TRAIN 归纳的成员与邻类判据替换旧描述，MINDS 的 3,270 条留出录音净多判对 **480 条**，macro-F1 提高 **13.78 个百分点**。[固定权重配对验证](wiki/reports/JEV-212-HOLDOUT.md)
- **同一模型可以迁移到另一种判决任务。** 在 SLURP 意图上训练的一个两阶段端点，按新规约做英语话题分类得到 **75.86% macro-F1**（320 条），做词义判决得到 **89.80% 准确率**（历史 98 题）。[跨任务验证](wiki/reports/JEV-211.md#末点评测恢复与结果)
- **分数能为 Harness 节省转交。** 在已审核的源域离线工作点，两阶段模型相对自身 Stage1 起点，在 12,991 条录音上**少转交 233 条**，误接从 1,738 条变为 1,737 条。[同起点路由验证](wiki/reports/JEV-206.md)

以上收益属于各自的历史端点。[历史两阶段配方](wiki/reports/two-stage-business-credit.md)保留作研究参照。218 音文对齐版是否带来额外收益，要在相同规约、测试人口和训练预算下比较，并分别报告 Choice 和 Select。

## 工程与复现

训练、评分和评测共用固定镜像与配置契约。工程按内容身份复用声学特征，按有效长度组批，按样本块分发评测并接续断点。经过逐概率对齐的 0.6B MINDS 评分路径在两个登记端点均达到原生 **1.8 倍以上吞吐**。[性能验收](wiki/reports/JEV-209-inference-latency.md)

JEV-218 的[逐样本 TEST 报告](experiments/results/218-test-reports/README.md)提供每个 checkpoint 的完整规约概率、参考标注和规约版本，可用于复算与错误分析。

[训练样本与标签冲突经验库](wiki/reports/train-sample-label-conflicts.md)记录源 TRAIN 的冲突判定、隔离规则、采样池复核与 SLURP 复算案例。

从[复现与扩展指南](experiments/reproduce-and-extend.md)核对结果、复算原始预测或登记新任务。实验统一使用 [run_experiment.py](run_experiment.py) 驱动。[GitHub Wiki](https://github.com/chaosxingxc-orion/multimodal-jev/wiki) · [Wiki 源文档](wiki/README.md) · [实验配置](experiments/README.md) · [工程规约](AGENTS.md)
