# Jev 研究 Wiki

Jev 用同一个语音模型为一段录音满足各条[语义规约](reports/semantic-specification.md)的程度打分。当前两阶段方案用对比学习建立 Choice 与成员分数，再用完整菜单与条款编辑的分项信用联合优化 Choice 和 Select。这里按研究问题保存结论；实验配置、机器参数和日常运行状态由各自的入口维护。

| 要回答的问题 | 阅读入口 |
| --- | --- |
| 当前两阶段怎样采样、计算损失和分配信用？ | [锁定配方及数学公式](reports/two-stage-business-credit.md) |
| 方法的创新在哪里，哪些能力已得到验证？ | [研究目标、算法与结论](reports/research-synthesis.md) |
| 改变候选的语义规约，能否改善判决？ | [SLURP 规约库](reports/SLURP-68-source-cards.md) · [MINDS 固定权重换规约](reports/JEV-212-HOLDOUT.md) |
| 在意图之外，语音判决还迁移到了哪些任务？ | [话题分类与多义词判决](reports/JEV-211.md#末点评测恢复与结果) |
| 强化学习能否帮助 Harness 少转交正确结果？ | [已测接收与转交收益](reports/JEV-206.md) |
| 选对意图后，分数是否也稳定？ | [Choice 与 Select 的端点结论](reports/JEV-214-results.md) |
| 如何复核一个数字，或用同一工程研究新任务？ | [复现与扩展指南](../experiments/reproduce-and-extend.md) · [配置契约](../experiments/pipelines/README.md) |

[实验台账](experiment-ledger.md)承担登记与派发；[报告索引](reports/README.md)定位可引用证据。[五步实验包](experiment-package.md)和[报告模板](TEMPLATE.md)规定如何交付。历史口径见[早期实验总结](archive/2026-11-17-experiment-results.md)与[已退役研究线索引](archive/retired-worktrees-2026-12-01.md)。
