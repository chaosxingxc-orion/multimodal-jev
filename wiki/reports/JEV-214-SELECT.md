# JEV-214 的 Select-only 分支

从同一个 214 Stage1 末点派生，复用 8:2 难例与回放、全 TRAIN 分数和固定卡语音配对。原 214 Stage2 保留作对照。本分支已在 181 的同一次八卡正式训练中取得前三步有效更新；以下是训练启动证据，独立评测尚无结论。[训练协议](../../experiments/stage2-select-mirror-214.md) · [原 214 结果](JEV-214-results.md) · [前期三轮 NPU 探测](JEV-214-select-guard-probe.md)

## 每次更新如何分配信用

一半名义信用来自完整候选菜单的成员正确性（Brier），另一半来自同卡语音配对。配对部分按等价真卡、等价负卡、跨界判别分为 70%、15%、15%；等价对仅向判得较差的一端分配配对信用，跨界两端各按自己的成员真值。每个格子从当前全局宏批计数；分母至少为 4，空格不分配，也不把余额转移给其他格子。各项对同一概率的作用先合并为单个停止梯度目标，通过 Bernoulli KL 更新；没有额外的 Choice 排序 loss，也不根据单批的遗忘率切换 reward。参数为 β=1，单次目标 logit 位移上限为 1。

三种配比在真实 TRAIN 的 92 个宏批、11,660 个锚点上逐批重放。选定方案按微批拆分前后，宏批 loss 最大绝对差为 1.86×10⁻⁹，梯度通过一致性检查；实际最大单边名义质量为 8.75%。这是选择统计口径和工程配比的依据，不能据此判定三种方案的泛化效果。8:2 视图也不能作为线上概率分布或工作阈值的估计。

## 正式更新

执行提交 `f28a161`，容器 `a2ad2817ff10c2921f738ca907324b17c99e94e0ad4d50d23cc137370f622195`。两卡数值对齐和两次 DP8 有限更新独立审核通过后，正式容器重新从同一 Stage1 末点起跑。下表均为该**正式**容器的全局更新，loss 是质量加权的镜像 KL。

| 步 | 真实锚点 | 等价真 / 等价负 / 跨界监督项 | loss | 梯度范数 | 更新耗时 |
|---:|---:|---:|---:|---:|---:|
| 1 | 41 | 7 / 7 / 0 | 0.0046641481 | 0.203617 | 38.8 秒 |
| 2 | 192 | 95 / 82 / 8 | 0.0091056460 | 0.248143 | 157.6 秒 |
| 3 | 128 | 47 / 41 / 0 | 0.0032972325 | 0.213082 | 108.2 秒 |

监督项按知识卡计，第 2 步的 8 个跨界监督项来自 4 个跨界替换对。三步的配对构成不同，loss 无须逐步下降，也不能由此推出 Choice 或 Select 已改善。统一入口在 92 步训练完成并独立收集后接续 SLURP selection、TEST 和 MINDS；按留出配对的同卡概率差、跨界区分性以及 Top-1 macro-F1 与原端点比较。

证据目录：`jev-card-stage2-214-select-mirror-v0.0.2/actor/ops/`。正式 `first-three.json` SHA-256 为 `fa64c8c5a6dc408fb3b1d55d50eef695f2a3210c2e93916ae9a44371b293a721`；`finite-collected.json` 为 `b9f884ed96968752579fb755bf820be788e2d037efde89d4d0c1f1015c07a1d3`。两者绑定同一视图与优化计划，正式收据另绑定容器。

## 前序失败及修复

v1 在正式第 2 步切至 192 锚点桶时，rank 2 申请 119,537,664 字节设备内存失败，随后 Cumprod 超时；该运行只有一步。v2 保持 92 个宏批的样本、顺序及桶配置，仅将每卡前反向微批上限收紧至 1。有限验收改为正式的首两步顺序，并修复了直接复用视图时绑定脚本未创建新输出目录的问题。v2 在有限验收与正式训练中均跨过了 v1 失败的位置。

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `f28a161fc7126c874a4c8e120e4ee8420a346545`，台账行 SHA-256 `588a9f7efc742a57fb95359380af7ce7a74b99ab6132795f68a89dfa658caf44`，协议 SHA-256 `5baacf9216932976416e5a5007097f865ae7e4970eab81dc8e0d6cc90abf1b37`。
执行提交 `f28a161fc7126c874a4c8e120e4ee8420a346545`，配置 SHA-256 `f41d12cb6c26643e6a16ba0db1397a91a9af965f528616c3f5f6518cb1414063`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | reuse-audited-select-view | audited | reused | `macro-probes.json` SHA-256 `c6dbbaafb9942def73e83b614afffba6489eede0d7ad487a9e2b58f6da00a246`；`MANIFEST.json` SHA-256 `12862812c5d3276b545fadcc39bd8e28b6d3b6d1cda659a85d7dd8513c3090dc` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `e4bd40674e8d653ff172808839195b579da748b011e8658ae6bbf7d914644bcd` |
| train | freeze-fused-stage2 | audited | executed | `operations-local.json` SHA-256 `9b0145c7d1ed58c99a4551909433516bc603160c133a966f9871524d46edd6d9` |
| train | train-fused-tpo | failed | — | See train-fused-tpo.log |
| evaluate | evaluate-mixed-endpoint | waiting_for_dependency | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
