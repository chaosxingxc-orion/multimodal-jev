# JEV-210-DECISION

[实验台账](../experiment-ledger.md)

**最终审核：停止，不派发整轮。** 来源隔离的 334 条中修复 7/66 个原错排，新增 2 个错误，原第三及以后 0/25 翻正；更新人口也没有通过。181 已释放。[多轮对抗分析、原因与下一步](JEV-210-decision-adversarial-review.md) · [不可变分片独立复算](JEV-210-independent-NPU.json)。下面的 in_progress 为驱动器在获取负收据时的历史状态。

追加 CPU 分析：[按官方标注文本隔离的 330 条、双向错排和同卡目标](JEV-210-source-evidence.md)。不重启已停窗口。 [两步现象、整个人口与证据边界](JEV-210-stage2-update-mechanism.md)。

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `90160e4e34ca9132414efca86f83eeb729e3a5b3`，台账行 SHA-256 `5e68a2fb57d66175cc26b077320408a75c5329ea057711d9184108957feff975`，协议 SHA-256 `6047819c44bfe4849fdfc6a78541f53e5a977d09dc36cb8f390dab1cba73b9b0`。
本次配置 SHA-256 `959bcad5c2bffc0ae868992abd1abb59fa52c77204e89f3d9fb5a0165cf39c70`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | build-coverage-view | audited | reused | `MANIFEST.json` SHA-256 `c8248e410929651b5a1f2ed6fdbc7e64fb48c77383b23a9fbbacd3f283cbcc4e` |
| data | compile-decision-target | audited | reused | `MANIFEST.json` SHA-256 `b722155198cfe37dff65b0100ca5c0e22409f2b3b0cf5ff4f0461be502e5ea1b`；`decision-audit.json` SHA-256 `91a49feb0c2c58caa77b5141fe4dc8370c86b07cb320676e7976e6a7dbef04eb` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `60d89a98ebed85efe77dd6cec94dcd5e2f0fb2fe0303ae578c3b0bd64a0c2b8a` |
| train | freeze-fused-stage2 | audited | executed | `operations-local.json` SHA-256 `3351bb0a33878f94c0ae0670ceff06407960c30d70cab8631611afdadf26b4bb` |
| train | finite-coverage-admission | failed | — | Evidence field differs: finite-collected.json ['passed'] |
| train | train-fused-tpo | outside_requested_scope | — |  |
| evaluate | evaluate-stage1-and-fused-stage2 | outside_requested_scope | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
