# JEV-214-CONFIRM

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `5d2ee6d21c93ce8beda1645d288717b93c794212`，台账行 SHA-256 `87cec7cd228d8247e2b3b62103ae45cf66d24cb85587889c6457b92baca527aa`，协议 SHA-256 `e4bbf241666f0fd9f78d05def2f3c811c14d2cedc69cdfb7826f5a81c385a9b2`。
执行提交 `5d2ee6d21c93ce8beda1645d288717b93c794212`，配置 SHA-256 `114dcb46b32d49a5be669b087690754fd580c57c6a8bb580d3dc56956f42af81`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | prepare | audited | executed | `prepare.json` SHA-256 `c689f2287c30ad09b0f42f20f3c98578cf36a99b762363047811e3f7de533404` |
| train | npu | audited | executed | `npu.json` SHA-256 `15f55269455734d803893e3eb7d609cb24d283d362b4dc899bd96a000fb318de` |
| evaluate | audit | audited | executed | `audit.json` SHA-256 `911a39adc46b41223048ea59555b9c87cb28f901930cba0a6c9f5b5ba4f4adc5` |

### reserved-source-confirm

源 TRAIN 三个独立训练折，统一封存确认人口。配对人口 1,018。

| 策略 | 指标 |
| --- | --- |
| select | 接收正确率 98.04%、Top-1 97.41% |
| positive | 接收正确率 97.97%、Top-1 97.35% |
| baseline | 接收正确率 98.14%、Top-1 97.45% |

相对 positive，接收正确率 +0.07 个百分点、Top-1 +0.07 个百分点。

相对 baseline，接收正确率 -0.10 个百分点、Top-1 -0.03 个百分点。

相对主对照，源 TRAIN 三个独立训练折，统一封存确认人口的 接收正确率 上升。
<!-- experiment-package:end -->
