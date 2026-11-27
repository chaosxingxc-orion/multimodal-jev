# JEV-210-DECISION

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `2e990afb150660da6aa9deaa95087236aad3bd1d`，台账行 SHA-256 `a9f83bf05e0009d858ac5c88daf15b0c25942abedf20b71a9572d29e018ad1d9`，协议 SHA-256 `23133d574ba5b1ca9b8dac3e07d6c7ed0ea39055ccac5d7947cca053a7d2fc99`。
本次配置 SHA-256 `96501b61df6b25a2a9f9e6bc7112c139ad2ed87b66b446fec90e44ec5245cf5c`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | build-coverage-view | audited | reused | `MANIFEST.json` SHA-256 `c8248e410929651b5a1f2ed6fdbc7e64fb48c77383b23a9fbbacd3f283cbcc4e` |
| data | compile-decision-target | audited | reused | `MANIFEST.json` SHA-256 `b722155198cfe37dff65b0100ca5c0e22409f2b3b0cf5ff4f0461be502e5ea1b`；`decision-audit.json` SHA-256 `91a49feb0c2c58caa77b5141fe4dc8370c86b07cb320676e7976e6a7dbef04eb` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `60d89a98ebed85efe77dd6cec94dcd5e2f0fb2fe0303ae578c3b0bd64a0c2b8a` |
| train | freeze-fused-stage2 | audited | executed | `operations-local.json` SHA-256 `714301c316a51a5ff0dfbced562bdcbd3bb1f9ee2df1bd006c0934a626b77b0b` |
| train | finite-coverage-admission | failed | — | Evidence field differs: finite-collected.json ['passed'] |
| train | train-fused-tpo | outside_requested_scope | — |  |
| evaluate | evaluate-stage1-and-fused-stage2 | outside_requested_scope | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
