# JEV-210-DECISION

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `67e5c4728d227b4f1137bce94835951e013b271e`，台账行 SHA-256 `a19688976508d8cb910a6afc936922f911eb99ca3791cdcd5e5ed16734be29b8`，协议 SHA-256 `d2c5d37a4f5ccdbaa8431c9c11749b73efe522aa8b434963cec477b09ff694c1`。
本次配置 SHA-256 `0bdffa22ca7c9292fb6d59e3184dcb23046ada3f45e55d433744c2c9ab93bdf5`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | build-coverage-view | audited | reused | `MANIFEST.json` SHA-256 `c8248e410929651b5a1f2ed6fdbc7e64fb48c77383b23a9fbbacd3f283cbcc4e` |
| data | compile-decision-target | audited | reused | `MANIFEST.json` SHA-256 `6e78fda9d92bdd45c11d1a8b314b85a1f759f852fa4bf7b4d2b4dd7bac2b90a0`；`decision-audit.json` SHA-256 `647756a4f6bc8b5972475dbca2769b74c8949f3cadb9bd78f3945871f37f370b` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `60d89a98ebed85efe77dd6cec94dcd5e2f0fb2fe0303ae578c3b0bd64a0c2b8a` |
| train | freeze-fused-stage2 | audited | executed | `operations-local.json` SHA-256 `cc2819f109cf0c850f53d2ffc12b2fc9b23ee419c0439d7ad816b6bdecd0488c` |
| train | finite-coverage-admission | failed | — | Evidence field differs: finite-collected.json ['passed'] |
| train | train-fused-tpo | outside_requested_scope | — |  |
| evaluate | evaluate-stage1-and-fused-stage2 | outside_requested_scope | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
