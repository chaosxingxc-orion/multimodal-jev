# JEV-214-REPLAY

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `5bfbbc9dce06936e31b0c4c9cf48a7f0c5aa57ff`，台账行 SHA-256 `90942f59c948cf1aec36ab0fa644b5e62d012851f7c26a5e177a6fd93897f9b2`，协议 SHA-256 `860cf14ff9d06f2a6a0285c52b245e6d3f337f9e72b85fcf29231e5bda67e31e`。
执行提交 `5bfbbc9dce06936e31b0c4c9cf48a7f0c5aa57ff`，配置 SHA-256 `f12bb3aac98230daba36bc2068070dd1d13551995edfafe2ae6e8916cfb73acb`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | prepare | audited | executed | `prepare.json` SHA-256 `663633f2b76e424c6e23448087a68cca94aa63523f7fa7acf1a2ec3bf733cf13` |
| train | npu | audited | executed | `npu.json` SHA-256 `76582fd616df2c4e190406bfbf69636299d8da9d4cc3349a695b019242452e38` |
| evaluate | audit | audited | executed | `audit.json` SHA-256 `b981da764b46eff91b58ad974d31e3b7c9e3d103c8f2a54a9c4faaf39632331f` |

### source-train-confirm

源 TRAIN 单折探索，仅作三折验证候选筛选。配对人口 1,024。

| 策略 | 指标 |
| --- | --- |
| member_cf | 接收正确率 97.53%、Top-1 96.97% |
| member | 接收正确率 97.53%、Top-1 96.97% |
| baseline | 接收正确率 97.53%、Top-1 96.97% |

相对 member，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对 baseline，接收正确率 +0.00 个百分点、Top-1 +0.00 个百分点。

相对主对照，源 TRAIN 单折探索，仅作三折验证候选筛选的 接收正确率 持平。
<!-- experiment-package:end -->
