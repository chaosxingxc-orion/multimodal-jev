# JEV-214 的 Select-only 分支

第一次派发通过两次有限验收，正式第 1 步 41 锚点、KL 0.004664148。第 2 步从长桶切到 192 锚点的桶，rank 2 报设备内存不足（申请 119,537,664 字节），随后 Cumprod 超时。旧包独立结束。修订包保留相同的全局宏批、完整视图和优化目标，仅降低前反向微批，有限验收覆盖同一切桶顺序。

[训练协议](../../experiments/stage2-select-mirror-214.md) · [原 214 结果](JEV-214-results.md)。保留原实验，不重新训练 Stage1 或生成参考。正式结果须由分支的独立收据确认。

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `184ea3ed7a9865ac810649d17b38e5d396f1c47a`，台账行 SHA-256 `fdc3294d0a649a838f9556305e49d7d51bb46f99bef39f2073194129d8bf2ead`，协议 SHA-256 `5baacf9216932976416e5a5007097f865ae7e4970eab81dc8e0d6cc90abf1b37`。
执行提交 `184ea3ed7a9865ac810649d17b38e5d396f1c47a`，配置 SHA-256 `4d11365f5787a71af9dbc07dbf7ed82963d61d35ab4bc359d68eee53e7422b39`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | reuse-audited-select-view | audited | reused | `macro-probes.json` SHA-256 `c6dbbaafb9942def73e83b614afffba6489eede0d7ad487a9e2b58f6da00a246`；`MANIFEST.json` SHA-256 `12862812c5d3276b545fadcc39bd8e28b6d3b6d1cda659a85d7dd8513c3090dc` |
| train | bind-fused-stage2-parent | failed | — | See bind-fused-stage2-parent.log |
| train | freeze-fused-stage2 | waiting_for_dependency | — |  |
| train | train-fused-tpo | waiting_for_dependency | — |  |
| evaluate | evaluate-mixed-endpoint | waiting_for_dependency | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
