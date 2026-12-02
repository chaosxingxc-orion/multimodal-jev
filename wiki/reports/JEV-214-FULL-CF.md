# JEV-214-FULL-CF

[实验台账](../experiment-ledger.md)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `dc6c3cc7185351495bd20b09f95e3bfb95038f10`，台账行 SHA-256 `dbc07ff7876cadd40469ca8ef1605fd8949e750013f02a5bb2bcdafd166ed4b5`，协议 SHA-256 `7310b4da85d296d9d62b104e8822a4c5d0444a509f0ade1f851f2243d5c44997`。
执行提交 `dc6c3cc7185351495bd20b09f95e3bfb95038f10`，配置 SHA-256 `84cdda856907b6783dd57c2d14a029fddc3af47631bd8042d63f803f0c3fdc4e`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | prepare | audited | executed | `prepare.json` SHA-256 `88ab1cb719ab74f60323efc372520ab1c059f4f1f372392acbe01b953e9e9648` |
| train | train | failed | — | See train.log |
| evaluate | audit | waiting_for_dependency | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->

## 正式启动验收

2026-12-02 北京时间 10:23:09、10:24:09、10:25:18，181 正式容器 b76f78d7bf4e 的前 3 次 DP8 全局更新 loss 依次为 0.0037847799248993397、0.07918208837509155、−0.018755029886960983；对应 KL 为 0.00010002811177400872、0.00006711795867886394、0.00014869093138258904。第三步后核对容器仍在运行。训练覆盖完整 Stage2 视图的 11,660 条锚点，共计划 1,458 步。此处仅验收启动，不代表末点训练、评测或研究收益。

12 月 2 日 13:32（北京时间），为切换至分桶版停止该容器，训练步骤返回非零。新版从登记的 Stage1 末点启动。[分桶版运行报告](JEV-214-FULL-CF-BUCKETS.md)
