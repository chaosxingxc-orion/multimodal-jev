# multimodal-jev

**Jev 研究两个相连的问题：给定业务方定义的语义规约，语音模型能否选对；选出答案后，应用能否判断何时值得直接采用？** 模型直接听音频，为每条候选规约输出一个成员分数。Harness 是使用这些分数的应用层，负责选择、接收或转交。

以银行服务为例：“我的卡不能支付，想恢复使用”和“我想阻止这张卡继续支付”都提到支付。区分卡故障和冻结请求，关键是**恢复还是阻止交易**。业务方可以在[语义规约](wiki/reports/semantic-specification.md)中写清这条边界；如果只是希望不确定时转人工，则只需改 Harness 的接收策略。工程配置中的 `card` 是一条规约的载体。

## 当前训练方案：单阶段学习成员概率与组间排序

JEV-218 从 Qwen3-ASR-0.6B 的零步策略开始，在完整准入的 SLURP TRAIN 上训练四轮。模型直接消费语义规约和语音，输出独立成员概率 $p=\sigma(z)$。**Choice** 比较同一录音在候选规约上的分数；**Select** 还关心这个分数是否足以接收。给所有 logits 加同一常数不会改变排序，却会改变接收结果，因此两类目标在同一步联合优化。

对每条锚点录音，当前模型在 68 类菜单的 67 张错规约中选出得分最高的三张。训练保留 **16 个规约–语音配对**：真规约配锚点及三条同类录音得到 4 正；锚点配三张错规约得到 3 负；真规约配这三个错类各三条录音得到 9 负。使用裸规约，四轮均不加入模板编辑或反事实奖励。

监督项用双向 logit InfoNCE 区分换规约和换录音，用成员 BCE 与正例单侧一致性约束分数，并对每一对正负要求 $p_+-p_-\ge 0.30$。组排序只要求四个正例占据前四位，组内顺序自由。以 $q$ 表示 Plackett–Luce 策略满足整个偏序的概率，集合监督最小化 $-\log q$；策略项最大化整组成功与逐对排对各占一半的精确期望奖励。部署只需成员分数和源 TRAIN 冻结的 Harness 阈值。

[六项损失、梯度方向与信用分配推导](wiki/reports/anchor-partial-order.md) · [218 四轮协议](experiments/218-no-cf-four-epochs.md) · [正式配置](configs/experiments/jev-218-no-cf-base-4ep-formal.json)

## 这套方法有什么用

- **更换规约即可适配业务。** 固定模型，用目标 TRAIN 归纳的成员与邻类判据替换旧描述，MINDS 的 3,270 条留出录音净多判对 **480 条**，macro-F1 提高 **13.78 个百分点**。[固定权重配对验证](wiki/reports/JEV-212-HOLDOUT.md)
- **同一模型可以迁移到另一种判决任务。** 在 SLURP 意图上训练的一个两阶段端点，按新规约做英语话题分类得到 **75.86% macro-F1**（320 条），做词义判决得到 **89.80% 准确率**（历史 98 题）。[跨任务验证](wiki/reports/JEV-211.md#末点评测恢复与结果)
- **分数能为 Harness 节省转交。** 在已审核的源域离线工作点，两阶段模型相对自身 Stage1 起点，在 12,991 条录音上**少转交 233 条**，误接从 1,738 条变为 1,737 条。[同起点路由验证](wiki/reports/JEV-206.md)

以上收益属于各自的历史端点。[历史两阶段配方](wiki/reports/two-stage-business-credit.md)保留作研究参照。218 锁定的是训练方法；其四轮收益须与[同初始化、同配方的一轮端点](experiments/results/jev-217-no-cf-balanced-review.md)在相同规约和测试人口上比较，分别报告 Choice、Select 和接收风险。

## 工程与复现

训练、评分和评测共用固定镜像与配置契约。工程按内容身份复用声学特征，按有效长度组批，按样本块分发评测并接续断点。经过逐概率对齐的 0.6B MINDS 评分路径在两个登记端点均达到原生 **1.8 倍以上吞吐**。[性能验收](wiki/reports/JEV-209-inference-latency.md)

从[复现与扩展指南](experiments/reproduce-and-extend.md)核对结果、复算原始预测或登记新任务。实验统一使用 [run_experiment.py](run_experiment.py) 驱动。[GitHub Wiki](https://github.com/chaosxingxc-orion/multimodal-jev/wiki) · [Wiki 源文档](wiki/README.md) · [实验配置](experiments/README.md) · [工程规约](AGENTS.md)
