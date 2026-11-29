# JEV-212-CARDS：同一知识卡下的 211 / 212 Stage1 对照

**选型：JEV-212（逐录音 Top-5 负采样）。** 按预登记规则只比较 SLURP clean selection 的 Top-1 macro-F1。新卡下 212 相对 211 为 +1.58 个百分点，95% 分组配对区间 -0.18 至 +3.36。区间跨零，本次选择只是工程默认。

| 同一新卡、同一人口 | 录音 | 211 F1 / 准确率 | 212 F1 / 准确率 | 212 − 211 F1（pp，95% 区间） | 错转对 / 对转错 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SLURP clean selection | 9,226 | 74.37% / 76.70% | 75.95% / 78.68% | +1.58 [-0.18 至 +3.36] | 885 / 702 |
| SLURP clean TEST | 12,991 | 73.22% / 75.92% | 73.62% / 77.29% | +0.39 [-1.11 至 +1.93] | 1,316 / 1,138 |
| MINDS 项目留出 TEST | 3,270 | 76.45% / 76.61% | 73.69% / 74.65% | -2.76 [-5.06 至 -0.70] | 270 / 334 |

官方完整 SLURP TEST 的 13,078 条包含 clean 12,991 条与隔离的额外 87 条；211 和 212 的准确率分别为 75.62%、76.98%，仅作官方口径诊断。两群体不相加。

| 同一权重换卡：旧 → 新 | 211 F1 | 211 Δ（pp；错转对 / 对转错） | 212 F1 | 212 Δ（pp；错转对 / 对转错） |
| --- | ---: | ---: | ---: | ---: |
| SLURP clean selection | 82.91% → 74.37% | -8.54；228 / 1,079 | 87.03% → 75.95% | -11.08；202 / 994 |
| SLURP clean TEST | 81.74% → 73.22% | -8.52；359 / 1,603 | 84.35% → 73.62% | -10.74；293 / 1,505 |
| MINDS 项目留出 TEST | 56.42% → 76.45% | +20.03；763 / 194 | 52.98% → 73.69% | +20.70；750 / 151 |

| 新卡原始概率 | 211 最高 / 真类 / 最强错类 | 212 最高 / 真类 / 最强错类 | 211 / 212 候选 Brier（越低越好） |
| --- | ---: | ---: | ---: |
| SLURP clean TEST | 62.38% / 59.86% / 49.83% | 65.22% / 63.42% / 47.77% | 0.02602 / 0.06248 |
| MINDS 项目留出 TEST | 57.27% / 55.78% / 48.32% | 70.97% / 69.25% / 56.61% | 0.13721 / 0.18720 |

**锁定范围。** SLURP 全 68 类制作卡库（109,610 条准入 TRAIN），正式源任务只投影 60 类，单张知识卡加一条音频输出独立成员概率。全库 68 类都有成员定义，62 类有 114 条有向边界；正式菜单内为 54 类、98 条。无充分双侧证据时只给成员定义和已登记的歧义提示。MINDS 用 4,898 条 TRAIN 归纳 14 张业务卡，3,270 条项目 TEST 仅作报告。

对源域现行服务基线，旧 212 的选择集为 87.03%，本次新卡胜者为 75.95%。保留旧 212 源域服务组合；新 68 卡库及其 60 类投影作为冻结研究口径，不据测试集改卡。

训练不在本次修改范围。下一轮 Stage1 采用上述选择的采样路线，沿用 0.6B r128、三项 InfoNCE 和 0.30 原始概率间隔；Stage2 设计沿用已审核 A 路线：仅源 TRAIN 校准难度，80:20 难例与简单回放。此次只评两个已训练的 Stage1；没有验证用新卡重新训练的效果，也没有新卡下的 Stage2 结果。两端点的步数、训练轨迹不同，模型间差异不单独归因于负采样。

SLURP 正式 TEST 有 5,760/13,078 条与 TRAIN 不同录音但规范化措辞相同；MINDS 使用目标 TRAIN 文本，不能称为零样本。区间以协议分组、同一随机种子做 2,000 次配对 bootstrap，不是多训练种子置信区间。

211 / 212 各自从首容器启动至末容器结束为 39.3 / 34.8 分钟（含 CPU 准备、评分与收集容器；不含之后的本地配对），181 八卡、每卡四进程。212 的 MINDS 已审核结果原样复用。

[68 类卡库](../../configs/tasks/slurp/train-derived-68-cards-v1.json) · [正式 60 类菜单](../../configs/tasks/slurp/native-clean-60-menu.json) · [预登记协议](../../experiments/stage1-card-comparison-211-212.md) · [配对指标、收据与区间](JEV-212-CARDS-paired.json)

**能否说明新卡提升区分性？** 逐录音比较固定的两组错卡：卡内对比段主动提及真类、同条录音的其他错卡。按录音等权统计（包含原先预测正确的录音）。两组的涨幅差是描述性指标，不是随机实验。

| 数据集 | 适用录音 | 211：提及 / 其他错卡 Δp | 212：提及 / 其他错卡 Δp |
| --- | ---: | ---: | ---: |
| SLURP clean TEST | 10,751 | +20.91 / +0.84 pp | +14.59 / +1.04 pp |
| MINDS 留出 | 2,778 | +7.97 / +2.93 pp | +5.06 / +2.48 pp |

其他迁移指标沿用原生卡的历史预测：SIB-FLEURS 320 条，211 / 212 macro-F1 70.30% / 71.11%，差异区间跨零；MMSU 项目同一 39 题留出，准确率 31/39、36/39。两项均未在本轮重新推理。

[逐录音错误与卡面上下文解读](JEV-212-CARDS-context.md) · [可机读的基线与输入身份](../../configs/experiments/stage1-card-baseline-v1.json) · [全部 68 张卡](SLURP-68-source-cards.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `b46b5ae86869d1dc254dc393b086f73e808c5f15`，台账行 SHA-256 `fd4c54b44f1805aa5d42d7c03143ba103eb0c07899729377efc3f2e80a5c100f`，协议 SHA-256 `bf42ef2f26ece0af4bac4869cc31735c5fb9b9009d7aa9c655a73ffce2e6546d`。
执行提交 `b46b5ae86869d1dc254dc393b086f73e808c5f15`，配置 SHA-256 `1b041488132e8b5e5b4ae320c6f49d13e94e9dcfdf46674cfa4c585647ab3705`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | freeze-source-cards | audited | reused | `train-derived-68-cards-v1.json` SHA-256 `5b411add483331d976c501fabb3d661a8a04c339a1077074be80c9a869e45899` |
| train | reuse-stage1-211 | audited | reused | `receipt.json` SHA-256 `e3b19bdbe17c49cd16a757895e3fe71ab068f6566930e85aed06c62fde43d846` |
| train | reuse-stage1-212 | audited | reused | `receipt.json` SHA-256 `3b2cb37bdc00e279016ff7251d54441dfd322b47bf03df2b8c49d56df5edad8e` |
| evaluate | evaluate-stage1-211 | audited | executed | `score-collected.json` SHA-256 `674b79f3b413820f6bfc1fdfd1fc65a002fcc9f781cef7751f74299b1ee290c5`；`terminal.json` SHA-256 `5d7e7862ce75250b6f2c13901d5bdacc7352a92c4db3868670a02c9afd78c5e5` |
| evaluate | evaluate-stage1-212 | audited | executed | `score-collected.json` SHA-256 `48ef3772a84f2823ed1e40ec770e385a5bf07039aec91f22d07730e34e92ac0a`；`terminal.json` SHA-256 `5d7e7862ce75250b6f2c13901d5bdacc7352a92c4db3868670a02c9afd78c5e5`；`score-collected.json` SHA-256 `674b79f3b413820f6bfc1fdfd1fc65a002fcc9f781cef7751f74299b1ee290c5`；`score-collected.json` SHA-256 `f153bb4776996207ae21bb62cff8af1d4a0a4b75aa39fbb84f5857e0506b3846` |

### SLURP_clean_SELECTION60

SLURP_clean_SELECTION60。配对人口 9,226。

| 策略 | 指标 |
| --- | --- |
| 212 Stage1 | Top-1 准确率 78.68%、Top-1 macro-F1 75.95%、平均最高概率 65.42%、Brier 6.22% |
| 211 Stage1 | Top-1 准确率 76.70%、Top-1 macro-F1 74.37%、平均最高概率 62.41%、Brier 2.64% |

相对 211 Stage1，Top-1 准确率 +1.98 个百分点、Top-1 macro-F1 +1.58 个百分点、平均最高概率 +3.00 个百分点、Brier +3.58 个百分点。

相对主对照，SLURP_clean_SELECTION60的 Top-1 macro-F1 上升。

### SLURP_clean_TEST60

SLURP_clean_TEST60。配对人口 12,991。

| 策略 | 指标 |
| --- | --- |
| 212 Stage1 | Top-1 准确率 77.29%、Top-1 macro-F1 73.62%、平均最高概率 65.22%、Brier 6.25% |
| 211 Stage1 | Top-1 准确率 75.92%、Top-1 macro-F1 73.22%、平均最高概率 62.38%、Brier 2.60% |

相对 211 Stage1，Top-1 准确率 +1.37 个百分点、Top-1 macro-F1 +0.39 个百分点、平均最高概率 +2.83 个百分点、Brier +3.65 个百分点。

相对主对照，SLURP_clean_TEST60的 Top-1 macro-F1 上升。

### SLURP_official_TEST60

SLURP_official_TEST60。配对人口 13,078。

| 策略 | 指标 |
| --- | --- |
| 212 Stage1 | Top-1 准确率 76.98% |
| 211 Stage1 | Top-1 准确率 75.62% |

相对 211 Stage1，Top-1 准确率 +1.36 个百分点。

相对主对照，SLURP_official_TEST60的 Top-1 准确率 上升。

### MINDS_native14

MINDS_native14。配对人口 3,270。

| 策略 | 指标 |
| --- | --- |
| 212 Stage1 | Top-1 准确率 74.65%、Top-1 macro-F1 73.69%、平均最高概率 70.97%、Brier 18.72% |
| 211 Stage1 | Top-1 准确率 76.61%、Top-1 macro-F1 76.45%、平均最高概率 57.27%、Brier 13.72% |

相对 211 Stage1，Top-1 准确率 -1.96 个百分点、Top-1 macro-F1 -2.76 个百分点、平均最高概率 +13.70 个百分点、Brier +5.00 个百分点。

相对主对照，MINDS_native14的 Top-1 macro-F1 下降。
<!-- experiment-package:end -->
