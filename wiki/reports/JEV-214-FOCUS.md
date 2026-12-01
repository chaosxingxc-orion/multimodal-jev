# JEV-214-FOCUS

[实验台账](../experiment-ledger.md)

<!-- paired-screen:begin -->
## 单折探索结论

进入三折验证：无。
确认人口为源 TRAIN 1,024 条；Stage1 答对 993 条，接收 972 条，其中误接 24 条。各臂沿用同一人口与接收名额。

| 对照 → 候选 | 误接（对照 → 候选） | 全菜单答对（对照 → 候选） | 候选相对 Stage1 修回 / 新错 | 三折 |
| --- | ---: | ---: | ---: | --- |
| positive → select | 23 → 22 | 994 → 994 | 1 / 0 | 未入围 |
| select_equiv → all_three | 24 → 24 | 993 → 993 | 0 / 0 | 未入围 |

固定接收名额时，先在对照名单上替换答案，再按候选置信度更换名单。两步少错的条数之和等于端到端少错数。正数表示少错，负数表示新增错误。

| 候选 | 比较对象 | 换答案少错 | 换名单少错 | 总计少错 | 各换入换出 |
| --- | --- | ---: | ---: | ---: | ---: |
| select | positive | +0 | +1 | +1 | 1 |
| select | baseline | +1 | +1 | +2 | 7 |
| all_three | select_equiv | +0 | +0 | +0 | 2 |
| all_three | baseline | +0 | +0 | +0 | 6 |

以下比较均为候选减组内对照。误接按各分层自己的相同接收名额计算，分层名额的名单可能与全体联合排序不同。真规约 Brier 越低越好；真收、难负误收用冻结的成员阈值计算。

| 候选 | 人口 | 误接（对照 → 候选） | 真规约 Brier 变化 | 真收变化 | 最强错规约误收变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| select | 全体 | 23 → 22 | +0.00000 | +0 | -4 |
| select | 真人 | 6 → 6 | +0.00000 | +0 | -3 |
| select | 合成 | 18 → 18 | +0.00001 | +0 | -1 |
| all_three | 全体 | 24 → 24 | +0.00000 | +0 | -9 |
| all_three | 真人 | 5 → 5 | +0.00000 | +0 | -7 |
| all_three | 合成 | 19 → 19 | +0.00000 | +0 | -2 |

这里只判断是否值得复验。源 TRAIN 的榜单变化不证明跨任务收益，也不能把全菜单答对数的变化全部归因于反事实奖励。

审核结果 SHA-256：24a03f1e4de7ba15e73c5c10585339c1f09339f5a2c0143ed08fd6060eca0288。
<!-- paired-screen:end -->

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `8a18b51a00847ba862ce815f0c42cf0e490dcc65`，台账行 SHA-256 `84655386d1231361bdc17a578350efb9363bf0e427f2aeeba97855331800c4bb`，协议 SHA-256 `bbfef9d8c8757b734f25ce5ee67b242bb81dda1e1e9d0b41ff098f999851188d`。
执行提交 `8a18b51a00847ba862ce815f0c42cf0e490dcc65`，配置 SHA-256 `374ec5c204e4efc03564edfcd2fa1644f3154226114c2c8ab38c4ff93146e3a6`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | prepare | audited | executed | `prepare.json` SHA-256 `275586cff114d2d508dafe2853e2d467136bbec01a4413e88782d8952b7615a3` |
| train | npu | audited | executed | `npu.json` SHA-256 `498ebc4462a29ea79f6708acabc796c7389e09aab6984d7766d564ebe3f30dc3` |
| evaluate | audit | audited | executed | `audit.json` SHA-256 `24a03f1e4de7ba15e73c5c10585339c1f09339f5a2c0143ed08fd6060eca0288` |

### source-train-confirm

源 TRAIN 单折探索，仅作三折验证候选筛选。配对人口 1,024。

| 策略 | 指标 |
| --- | --- |
| positive | 接收正确率 97.63%、Top-1 97.07% |
| select | 接收正确率 97.74%、Top-1 97.07% |
| select_equiv | 接收正确率 97.53%、Top-1 96.97% |
| all_three | 接收正确率 97.53%、Top-1 96.97% |
| baseline | 接收正确率 97.53%、Top-1 96.97% |

相对 select，接收正确率 -0.10 个百分点、Top-1 +0.00 个百分点。

相对 select_equiv，接收正确率 +0.10 个百分点、Top-1 +0.10 个百分点。

相对 all_three，接收正确率 +0.10 个百分点、Top-1 +0.10 个百分点。

相对 baseline，接收正确率 +0.10 个百分点、Top-1 +0.10 个百分点。

相对主对照，源 TRAIN 单折探索，仅作三折验证候选筛选的 接收正确率 下降。
<!-- experiment-package:end -->
