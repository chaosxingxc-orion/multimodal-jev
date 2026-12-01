# JEV-214-SHARED

[实验台账](../experiment-ledger.md)

<!-- paired-screen:begin -->
## 单折探索结论

历史 Stage1：1024 条中答对 993 条；固定接收 972 条，误接 24 条。下表均与同一历史预测逐条比较。

| 方案 | 误接 | 少误接 | 全菜单答对 | 修回 / 新错 | 真规约 Brier 变化 | 同规约等价正对概率差变化 | 三折 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| positive | 23 | +1 | 994 | 1 / 0 | -0.01218 | -0.01286 | 未入围 |
| select | 22 | +2 | 994 | 1 / 0 | -0.01218 | -0.01286 | 入围 |
| margin | 23 | +1 | 994 | 1 / 0 | -0.01217 | -0.01283 | 未入围 |
| margin_select | 23 | +1 | 994 | 1 / 0 | -0.01218 | -0.01284 | 未入围 |
| equiv | 23 | +1 | 994 | 1 / 0 | -0.01216 | -0.01285 | 未入围 |
| equiv_margin | 23 | +1 | 994 | 1 / 0 | -0.01216 | -0.01283 | 未入围 |
| select_equiv | 24 | +0 | 993 | 0 / 0 | -0.01216 | -0.01284 | 未入围 |
| all_three | 24 | +0 | 993 | 0 / 0 | -0.01216 | -0.01282 | 未入围 |

进入三折验证：select。单折仅筛选，不证明跨任务收益。

审核结果 SHA-256：3ad85b78bdf2fc7993071acce2faa6e61111807144a9d92619c9f5b1e8a64b0e。
<!-- paired-screen:end -->

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `492cf31af9b308da4c8c4b5f805d393bc21158d4`，台账行 SHA-256 `6b1bd8de6b06d1f861b97991c0aa32383a4808268e432f131c4d3c868b1e6607`，协议 SHA-256 `61e2f4edc7abaa97dbc53efc2e01f11634d4c42e7fcaa4c31b85ca1f9e4a5e07`。
执行提交 `492cf31af9b308da4c8c4b5f805d393bc21158d4`，配置 SHA-256 `e6a67fced95fcd2a29a59832181bed8272839c113d02254c9610e85a39bb61bf`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | prepare | audited | executed | `prepare.json` SHA-256 `f969067289814f065768afb5ea87e1e749e193813278dbe3819f1fda77310ed8` |
| train | npu | audited | executed | `npu.json` SHA-256 `a4ef668159448ff294d835935909a6f74098ea443c6ff7cff3043c5389037d76` |
| evaluate | audit | audited | executed | `audit.json` SHA-256 `3ad85b78bdf2fc7993071acce2faa6e61111807144a9d92619c9f5b1e8a64b0e` |

### source-train-confirm

源 TRAIN 单折探索，仅作三折验证候选筛选。配对人口 1,024。

| 策略 | 指标 |
| --- | --- |
| positive | 接收正确率 97.63%、Top-1 97.07% |
| select | 接收正确率 97.74%、Top-1 97.07% |
| margin | 接收正确率 97.63%、Top-1 97.07% |
| margin_select | 接收正确率 97.63%、Top-1 97.07% |
| equiv | 接收正确率 97.63%、Top-1 97.07% |
| equiv_margin | 接收正确率 97.63%、Top-1 97.07% |
| select_equiv | 接收正确率 97.53%、Top-1 96.97% |
| all_three | 接收正确率 97.53%、Top-1 96.97% |
| baseline | 接收正确率 97.53%、Top-1 96.97% |

相对 select，接收正确率 -0.10 个百分点、Top-1 +0.00 个百分点。

相对 margin，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 margin_select，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 equiv，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 equiv_margin，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 select_equiv，接收正确率 +0.10 个百分点、Top-1 +0.10 个百分点。

相对 all_three，接收正确率 +0.10 个百分点、Top-1 +0.10 个百分点。

相对 baseline，接收正确率 +0.10 个百分点、Top-1 +0.10 个百分点。

相对主对照，源 TRAIN 单折探索，仅作三折验证候选筛选的 接收正确率 下降。
<!-- experiment-package:end -->
