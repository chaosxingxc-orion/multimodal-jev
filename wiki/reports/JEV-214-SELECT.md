# JEV-214 的 Select-only 分支

第一次派发通过两次有限验收，正式第 1 步 41 锚点、KL 0.004664148。第 2 步从长桶切到 192 锚点的桶，rank 2 报设备内存不足（申请 119,537,664 字节），随后 Cumprod 超时。旧包独立结束。修订包保留相同的全局宏批、完整视图和优化目标，仅降低前反向微批，有限验收覆盖同一切桶顺序。

[训练协议](../../experiments/stage2-select-mirror-214.md) · [原 214 结果](JEV-214-results.md)。保留原实验，不重新训练 Stage1 或生成参考。正式结果须由分支的独立收据确认。

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `5fe755eaec21a9de1a24c2d80ddc3590176ec10a`，台账行 SHA-256 `23586b82b0ef9a19756a341d742984dcfcd3be398949f77cc50c6bb7f8b1bd67`，协议 SHA-256 `f487afca4c101c7194ec955348390393d8596ae04896aad3a54e75b0ebc2023c`。
执行提交 `5fe755eaec21a9de1a24c2d80ddc3590176ec10a`，配置 SHA-256 `38896a373c6765d2851428921a16fb7fc04d4e3d460e34fe560732ebf23684d9`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | validate-macro-select-and-reuse-214 | audited | executed | `macro-probes.json` SHA-256 `c6dbbaafb9942def73e83b614afffba6489eede0d7ad487a9e2b58f6da00a246`；`MANIFEST.json` SHA-256 `12862812c5d3276b545fadcc39bd8e28b6d3b6d1cda659a85d7dd8513c3090dc` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `e4bd40674e8d653ff172808839195b579da748b011e8658ae6bbf7d914644bcd` |
| train | freeze-fused-stage2 | audited | executed | `operations-local.json` SHA-256 `7df3275d1ffdef9ea962069744924750cd35027d6c77008d7b5431bf85712031` |
| train | train-fused-tpo | failed | — | See train-fused-tpo.log |
| evaluate | evaluate-mixed-endpoint | waiting_for_dependency | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
