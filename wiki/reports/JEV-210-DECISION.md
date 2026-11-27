# JEV-210-DECISION

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `5f777cfca14795a7b25b86fe20f1b7945ad3cad3`，台账行 SHA-256 `a2edbd7e6337faecc9128ed902b9d242485a6b5f6449a0e86e6c8ca1b3b5e2b0`，协议 SHA-256 `6047819c44bfe4849fdfc6a78541f53e5a977d09dc36cb8f390dab1cba73b9b0`。
本次配置 SHA-256 `4f4574afe92d1ef87ebe5c4031ea0443cc28994b8a40f6de50a01f4c1ad59921`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | build-coverage-view | audited | reused | `MANIFEST.json` SHA-256 `c8248e410929651b5a1f2ed6fdbc7e64fb48c77383b23a9fbbacd3f283cbcc4e` |
| data | compile-decision-target | audited | reused | `MANIFEST.json` SHA-256 `b722155198cfe37dff65b0100ca5c0e22409f2b3b0cf5ff4f0461be502e5ea1b`；`decision-audit.json` SHA-256 `91a49feb0c2c58caa77b5141fe4dc8370c86b07cb320676e7976e6a7dbef04eb` |
| train | bind-fused-stage2-parent | failed | — | See bind-fused-stage2-parent.log |
| train | freeze-fused-stage2 | waiting_for_dependency | — |  |
| train | finite-coverage-admission | waiting_for_dependency | — |  |
| train | train-fused-tpo | outside_requested_scope | — |  |
| evaluate | evaluate-stage1-and-fused-stage2 | outside_requested_scope | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
