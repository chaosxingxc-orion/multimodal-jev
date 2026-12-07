# Jev 研究 Wiki

Jev 用同一个语音模型为一段录音满足各条[语义规约](reports/semantic-specification.md)的程度打分。当前锁定的 218 训练方案从基模型单阶段联合优化：业务分支以 4 正、12 负学习判决分数、逐对概率间隔与组间偏序；音文分支让录音在七个候选中找回自身转写。局部 softmax 用于训练，Harness 读取独立成员分数。四轮端点的效果以独立评测为准。这里按研究问题保存结论；实验配置、机器参数和日常运行状态由各自的入口维护。

| 要回答的问题 | 阅读入口 |
| --- | --- |
| 两种 logit 怎样计算？怎样利用难例、语音对齐和偏序奖励？ | [218 采样、七项目标与推导](reports/anchor-partial-order.md) · [正式配置](../configs/experiments/jev-218-transcript-alignment-v3-formal.json) |
| 历史两阶段方案验证了哪些能力？ | [研究目标、算法与结论](reports/research-synthesis.md) |
| 改变候选的语义规约，能否改善判决？ | [SLURP 规约库](reports/SLURP-68-source-cards.md) · [MINDS 固定权重换规约](reports/JEV-212-HOLDOUT.md) |
| 在意图之外，语音判决还迁移到了哪些任务？ | [话题分类与多义词判决](reports/JEV-211.md#末点评测恢复与结果) |
| 强化学习能否帮助 Harness 少转交正确结果？ | [已测接收与转交收益](reports/JEV-206.md) |
| 选对意图后，分数是否也稳定？ | [Choice 与 Select 的端点结论](reports/JEV-214-results.md) |
| 如何复核一个数字，或用同一工程研究新任务？ | [复现与扩展指南](../experiments/reproduce-and-extend.md) · [配置契约](../experiments/pipelines/README.md) |

[实验台账](experiment-ledger.md)承担登记与派发；[报告索引](reports/README.md)定位可引用证据。[五步实验包](experiment-package.md)和[报告模板](TEMPLATE.md)规定如何交付。历史口径见[早期实验总结](archive/2026-11-17-experiment-results.md)与[已退役研究线索引](archive/retired-worktrees-2026-12-01.md)。
