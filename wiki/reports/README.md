# 研究结论与证据

当前训练配方见[222/223 工程与算法基线](class-mean-baseline.md)，两档的训练与 TEST 证据分别见 [222](JEV-222-post-update-mean-hidden.md) 和 [223](JEV-223-post-update-mean-hidden.md)。历史两阶段方法及其证据见[算法公式](two-stage-business-credit.md)与[研究综述](research-synthesis.md)。下表按可复用的结论索引独立报告，具体实验的策略、执行提交和评分收据从[实验台账](../experiment-ledger.md)定位。

[222 / 224：P90、P95 校准后的 Select 对照](JEV-224-select.md)区分了源域排序目标的合计贡献与迁移表现。

[227 对 222：逐轮建库与负例配比](JEV-227-epoch-bank-results.md)报告四轮 Choice Top-1，并区分源域和迁移面板。

| 研究结论 | 证据入口 |
| --- | --- |
| 同一模型在相同 SLURP 录音上的准确率受逐题候选影响，跨模型比较须固定菜单。 | [菜单回放、共同数据集与开源模型评测方案](external-jev-comparison.md) |
| 成员判据与邻类分界可以写成语义规约，在固定模型上改善新业务判决。 | [SLURP 68 类规约库](SLURP-68-source-cards.md) · [MINDS 留出验证](JEV-212-HOLDOUT.md) |
| 排序、成员概率、接收阈值作用不同。共享单调校准可以改变概率刻度，但不能纠正排错。 | [概率接口与训练机制](knowledge-cards-probability-and-rl.md) · [校准与目标的数学诊断](JEV-210-stage2-decision.md) |
| 同一两阶段端点从意图识别迁移到了话题分类和词义判决。 | [逐任务分母与结果](JEV-211.md#末点评测恢复与结果) |
| 源域离线工作点上，强化学习提高接收覆盖率，正确 Top-1 被转交的比例下降。 | [Harness 路由结果](JEV-206.md) |
| 固定规约换录音能测到 Top-1 以外的误差。区分性、真卡绝对值和等价对尾部须一起验收。 | [端点概率诊断](JEV-213-select-postmortem.md) · [全量配对统计](JEV-214-paired-comparison.json) · [同句异人：真规约与竞争规约分别复算](JEV-214-equivalent-pair-audit.md) |
| 样本标签冲突须在构造训练采样池前审计，难例资格和模型误收方向分别核对。 | [训练样本与标签冲突经验库](train-sample-label-conflicts.md) |
| 固定精度参照后，声学复用与形状组批能提高评分吞吐；适用范围依赖模型和评测面板。 | [已锁定的推理配置与验收](JEV-209-inference-latency.md) · [评测工程经验](../../docs/collaboration/evaluation-performance-review.md) |

完整实验包按[五步规约](../experiment-package.md)交付。端点报告保留分母、数据知识来源、策略身份和不确定性；启动收据或有限窗口只支持工程判断。
