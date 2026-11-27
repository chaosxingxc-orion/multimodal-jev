# JEV-210-DECISION

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `b357b64f5289e7fd7d75c78a6dd75fcbe8a0cc1c`，台账行 SHA-256 `b402d9097308858949ff5a0eb75343d925eeaa326ffff525893955376bef524a`，协议 SHA-256 `43db6459149c2bbc6c9dd74b40ef6637e0dda8bcbb821db66f326d7662f44b64`。
本次配置 SHA-256 `d069289de9b4d102fc6f96e75a68531eef9308251625a00073579c5e4622e702`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | compile-decision-target | audited | reused | `MANIFEST.json` SHA-256 `07fc7496fae56054c3090d5c924d9b14b2125ac8b056d6b98f2d133abb8c8765`；`decision-audit.json` SHA-256 `ebc20fc79329a26fd19f52d363e8cb9632bdf357c72f31b57d74f6f10b5df220` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `33e5eadaa600cee2f1bf81384335fac5e002ec0d37baab67578e6279429571b4` |
| train | freeze-fused-stage2 | audited | executed | `operations-local.json` SHA-256 `8ccc2a6927b81f029db6c0a4e38ad1f92c5769b054a7711d05d4ced6a1e8a33d` |
| train | train-fused-tpo | outside_requested_scope | — |  |
| evaluate | evaluate-stage1-and-fused-stage2 | outside_requested_scope | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
