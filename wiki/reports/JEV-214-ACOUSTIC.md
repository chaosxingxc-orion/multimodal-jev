# JEV-214-ACOUSTIC

[实验台账](../experiment-ledger.md)

<!-- paired-screen:begin -->
## 单折探索结论

历史 Stage1：1024 条中答对 993 条；固定接收 972 条，误接 24 条。下表均与同一历史预测逐条比较。

| 方案 | 误接 | 少误接 | 全菜单答对 | 修回 / 新错 | 真规约 Brier 变化 | 同规约等价正对概率差变化 | 三折 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| rows | 23 | +1 | 993 | 0 / 0 | -0.01216 | -0.01288 | 未入围 |
| cross | 23 | +1 | 994 | 1 / 0 | -0.01217 | -0.01289 | 未入围 |
| rows_guard | 24 | +0 | 993 | 0 / 0 | -0.00555 | -0.00271 | 未入围 |
| cross_guard | 23 | +1 | 993 | 0 / 0 | -0.00554 | -0.00275 | 未入围 |
| rows_equiv | 22 | +2 | 994 | 1 / 0 | -0.01213 | -0.01285 | 入围 |
| cross_equiv | 23 | +1 | 993 | 0 / 0 | -0.01211 | -0.01285 | 未入围 |
| rows_guard_equiv | 24 | +0 | 993 | 0 / 0 | -0.00608 | -0.00290 | 未入围 |
| cross_guard_equiv | 24 | +0 | 993 | 0 / 0 | -0.00631 | -0.00305 | 未入围 |

进入三折验证：rows_equiv。单折仅筛选，不证明跨任务收益。

| 方案 | 高置信且分离的真规约 | 高置信错答 / 高置信总数 | 原强错规约越线 | 四个方向同时满足间隔 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 689 | 7 / 730 | 37 | 755 |
| rows | 308 | 31 / 1024 | 663 | 380 |
| cross | 308 | 30 / 1024 | 668 | 379 |
| rows_guard | 572 | 9 / 849 | 93 | 494 |
| cross_guard | 584 | 9 / 849 | 93 | 508 |
| rows_equiv | 340 | 30 / 1024 | 615 | 392 |
| cross_equiv | 360 | 31 / 1024 | 594 | 400 |
| rows_guard_equiv | 578 | 13 / 870 | 98 | 497 |
| cross_guard_equiv | 579 | 14 / 886 | 99 | 499 |

同时达到单折业务与概率判据：无。

审核结果 SHA-256：5f43410eebb9ff08275c686ce0105e160bd378724d4a7b2aab94801e8464fbdc。
<!-- paired-screen:end -->

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `7a82afd802385412a9df3aad9ab7a127dd830d04`，台账行 SHA-256 `9e54f9753c7bbf325c6f650ca12f4ee7e877ccd8f8c14cee815d5540f47d16e7`，协议 SHA-256 `fd1ef557736ed49527afa6fcab23050dd2ac9a524bf2ef15cd9b0bf2db14709f`。
执行提交 `7a82afd802385412a9df3aad9ab7a127dd830d04`，配置 SHA-256 `5e7f321fe9f70064fd698361fb27875e5c4a0cb2f82a7a9b38c8cb307937929d`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | prepare | audited | executed | `prepare.json` SHA-256 `663633f2b76e424c6e23448087a68cca94aa63523f7fa7acf1a2ec3bf733cf13` |
| train | npu | audited | executed | `npu.json` SHA-256 `a3f7d5409eb8218532fbf6b86cc363df66884edeb5821d9f095039e53876a43d` |
| evaluate | audit | audited | executed | `audit.json` SHA-256 `5f43410eebb9ff08275c686ce0105e160bd378724d4a7b2aab94801e8464fbdc` |

### source-train-confirm

源 TRAIN 单折探索，仅作三折验证候选筛选。配对人口 1,024。

| 策略 | 指标 |
| --- | --- |
| cross_guard_equiv | 接收正确率 97.53%、Top-1 96.97% |
| baseline | 接收正确率 97.53%、Top-1 96.97% |
| rows | 接收正确率 97.63%、Top-1 96.97% |
| cross | 接收正确率 97.63%、Top-1 97.07% |
| rows_guard | 接收正确率 97.53%、Top-1 96.97% |
| cross_guard | 接收正确率 97.63%、Top-1 96.97% |
| rows_equiv | 接收正确率 97.74%、Top-1 97.07% |
| cross_equiv | 接收正确率 97.63%、Top-1 96.97% |
| rows_guard_equiv | 接收正确率 97.53%、Top-1 96.97% |

相对 baseline，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 rows，接收正确率 -0.10 个百分点、Top-1 +0.00 个百分点。

相对 cross，接收正确率 -0.10 个百分点、Top-1 -0.10 个百分点。

相对 rows_guard，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 cross_guard，接收正确率 -0.10 个百分点、Top-1 +0.00 个百分点。

相对 rows_equiv，接收正确率 -0.21 个百分点、Top-1 -0.10 个百分点。

相对 cross_equiv，接收正确率 -0.10 个百分点、Top-1 +0.00 个百分点。

相对 rows_guard_equiv，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对主对照，源 TRAIN 单折探索，仅作三折验证候选筛选的 接收正确率 持平。
<!-- experiment-package:end -->
