# multimodal-jev

**Jev 研究两个相连的问题：给定业务方定义的语义规约，语音模型能否选对；选出答案后，应用能否判断何时值得直接采用？** 模型直接听音频，为每条候选规约输出一个成员分数。Harness 是使用这些分数的应用层，负责选择、接收或转交。

以银行服务为例：“我的卡不能支付，想恢复使用”和“我想阻止这张卡继续支付”都提到支付。区分卡故障和冻结请求，关键是**恢复还是阻止交易**。业务方可以在[语义规约](wiki/reports/semantic-specification.md)中写清这条边界；如果只是希望不确定时转人工，则只需改 Harness 的接收策略。工程配置中的 `card` 是一条规约的载体。

## 当前工程与算法基线：JEV-222 / JEV-223

**0.6B / LoRA R128 使用 222，1.7B / R384 使用 223。** 两档模型从各自基模型开始，使用同一套单阶段训练算法。给定一段录音和一条语义规约，模型输出一个成员分数；Choice 比较候选的分数，Harness 可用独立分数决定是否接收。后续实验默认与同尺寸、同轮端点比较。

训练不再为每条录音扫描 67 张错规约。每次参数更新后，用真规约与锚点录音全部有效位置的平均表征更新类中心，供后续抽取 3 个负类。固定录音换规约、固定规约换录音，每个锚点只构造 **4 正、12 负**。局部对比、成员监督和音文对齐学习配对分数；偏序策略奖励四个正例整体排在负例之前，并对部分排对给予信用。48 个正负比较复用这 16 个分数，训练概率间隔为 **0.1**。

| 基线（预登记 E4） | SLURP · 12,991 条 | MINDS · 3,270 条 | SIB-FLEURS · 320 条 |
| --- | ---: | ---: | ---: |
| [222 · 0.6B](wiki/reports/JEV-222-post-update-mean-hidden.md) Choice macro-F1 | 82.45% | 81.17% | 71.53% |
| [223 · 1.7B](wiki/reports/JEV-223-post-update-mean-hidden.md) Choice macro-F1 | 85.99% | 82.61% | 76.22% |

相对同尺寸全扫对照 220，223 的正式训练步时缩短 **36.6%**，SIB 的 E4 macro-F1 提高 **12.56 个百分点**；MINDS 上真规约领先最强错规约至少 0.1 的比例却从 **49.63% 降至 35.78%**。排序收益不能当作可直接接收的概率保证。

**排序目标对源域 Select 有直接的业务收益。** 在 SLURP 的 12,991 条 TEST 录音上，先用各模型自己的 TRAIN 阈值覆盖 90% 或 95% 的真规约，再要求 TEST 中只有真规约通过。保留两项排序目标的 222，相比同时移除它们的 224，仅真规约通过率分别由 **65.98% 升至 74.61%**、由 **52.14% 升至 67.62%**。这是两个排序项合计的同任务对照。MINDS 和 SIB-FLEURS 未参与奖励训练，经各自 TRAIN 校准后，迁移结果一升一降。[逐库覆盖率、误收率与证据](wiki/reports/JEV-224-select.md)

**最终保留类中心采样和 0.1 概率间隔。** 把训练间隔扩大到 0.3 后，两档模型的 MINDS E4 macro-F1 都下降（[0.6B](wiki/reports/JEV-225-margin03.md)、[1.7B](wiki/reports/JEV-226-margin03.md)）。在 0.6B 上，[逐轮负标签库方案](wiki/reports/JEV-227-epoch-bank-results.md)相对 222 的 E4 Choice Top-1 在 SLURP 提高 0.55 个百分点，但在 MINDS、SIB-FLEURS 分别下降 3.52、7.19 个百分点。这项对照同时改了负例配比，不能单独归因于建库，也不能外推到 1.7B。

[算法、分桶配置、评测入口与适用边界](wiki/reports/class-mean-baseline.md) · [实验台账](wiki/experiment-ledger.md)

## 这套方法有什么用

- **更换规约即可适配业务。** 固定模型，用目标 TRAIN 归纳的成员与邻类判据替换旧描述，MINDS 的 3,270 条留出录音净多判对 **480 条**，macro-F1 提高 **13.78 个百分点**。[固定权重配对验证](wiki/reports/JEV-212-HOLDOUT.md)
- **同一模型可以迁移到另一种判决任务。** 在 SLURP 意图上训练的一个两阶段端点，按新规约做英语话题分类得到 **75.86% macro-F1**（320 条），做词义判决得到 **89.80% 准确率**（历史 98 题）。[跨任务验证](wiki/reports/JEV-211.md#末点评测恢复与结果)
- **分数能为 Harness 节省转交。** 在已审核的源域离线工作点，两阶段模型相对自身 Stage1 起点，在 12,991 条录音上**少转交 233 条**，误接从 1,738 条变为 1,737 条。[同起点路由验证](wiki/reports/JEV-206.md)

以上收益属于各自的历史端点。[历史两阶段配方](wiki/reports/two-stage-business-credit.md)保留作研究参照。222/223 原始 Choice 评测未拟合 Harness 接收阈值，不将历史路由收益归于当前端点。

## 工程与复现

训练、评分和评测共用固定镜像与配置契约。工程按内容身份复用声学特征，按有效长度组批，按样本块分发评测并接续断点。经过逐概率对齐的 0.6B MINDS 评分路径在两个登记端点均达到原生 **1.8 倍以上吞吐**。[性能验收](wiki/reports/JEV-209-inference-latency.md)

JEV-218 的[逐样本 TEST 报告](experiments/results/218-test-reports/README.md)提供每个 checkpoint 的完整规约概率、参考标注和规约版本，可用于复算与错误分析。

[训练样本与标签冲突经验库](wiki/reports/train-sample-label-conflicts.md)记录源 TRAIN 的冲突判定、隔离规则、采样池复核与 SLURP 复算案例。

从[复现与扩展指南](experiments/reproduce-and-extend.md)核对结果、复算原始预测或登记新任务。实验统一使用 [run_experiment.py](run_experiment.py) 驱动。[GitHub Wiki](https://github.com/chaosxingxc-orion/multimodal-jev/wiki) · [Wiki 源文档](wiki/README.md) · [实验配置](experiments/README.md) · [工程规约](AGENTS.md)
