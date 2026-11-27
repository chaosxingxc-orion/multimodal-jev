# JEV-210-CAL

[实验台账](../experiment-ledger.md)

新候选：复用旧 B 起点和完整挖掘表，使用[共享成员概率目标](../../experiments/stage2-membership-objective.md)。[CPU 目标审核](JEV-210-B-membership-targets.json)与历史正式评测分开，旧 B 成绩不计入此候选。 旧包台账、运行收据及留出评测保存在提交 `636ced1` 的同名报告。


## 评测效率基线

181 同一镜像、同一检查点、同一批 3,000 条音频，两组各四张卡。样本覆盖 SLURP clean TEST
（1,183 条）、SLURP clean selection（800 条）、MINDS（736 条）、SIB-FLEURS（160 条）、
MMSU（66 条）及官方 SLURP TEST 补集（55 条）。两组各输出 133,968 个候选概率，
与审核后的归档逐候选比较，差异均为 0。

| 每卡评分进程 | 评分墙钟 | 含容器启动墙钟 | AI Core 平均 | HBM 平均 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1145.3 秒 | 1184.2 秒 | 19.80% | 22.30% |
| 6 | 307.4 秒 | 353.3 秒 | 86.16% | 78.31% |

锁定每卡 6 个进程：同样本评分吞吐 **3.73 倍**，计入容器启动 **3.35 倍**。
固定样本倍率与正式评测的全量墙钟分开报告；旧版不再补跑全量。正式评测沿用冻结源 TRAIN
校准，复用审核通过的 Stage1 预测，对 CAL Stage2 的完整留出集评分。

收据：`jev-card-eval-210-concurrency-screen-v0.0.4/ops/screen-audit.json`，
SHA-256 `4956ede3e5d79b40aa11adcbbf5dce513396d824b5fd06ee9c53167555e57557`。

## 与 209、210 正式评测的耗时对比

三轮均在 181 使用八卡，Stage2 末点各重新评分同一批封存留出输入（30,890 条独立音频）。本轮
CAL 末点为 step 217，初始化取自 JEV-210 Stage1 step 1362。检查点不同；同检查点的并发收益见上节。

| 实测范围 | JEV-209 | JEV-210 | JEV-210-CAL | CAL 对 209 / 210 的速度倍数 |
| --- | ---: | ---: | ---: | ---: |
| Stage2 全部留出评分（30,890 条） | 1:56:37 | 1:34:48 | 0:23:50 | 4.89× / 3.98× |
| 其中 SLURP clean TEST（12,991 条） | 1:41:51 | 1:31:03 | 0:22:12 | 4.59× / 4.10× |
| 整轮容器运行窗口 | 4:00:03 | 5:41:35 | 0:31:04 | 工作范围不同 |

评分窗口从对应任务的首个输入到最后一块提交；数据集在同一队列交错执行，行间耗时不能相加。
整轮容器窗口从首个容器启动到最终评分容器退出。CAL 从封包到收集、评分与审核完成的完整墙钟
为 **31:24**。209、210 重新评分两个端点，210 另含源 TRAIN 阈值拟合；CAL 复用已审核的
Stage1 预测和冻结校准。整轮节省包含上述复用收益。

CAL 正式八卡 AI Core 平均 **89.70%**，HBM 平均 **86.40%**，评分吞吐 **1,017.31 候选/秒**。
复用 969 个 Stage1 块，重算 969 个 Stage2 块并产出 1,455,224 个概率；全量覆盖审核通过，另与归档
同检查点的 93 块共 141,760 个概率逐项比较，差异为 0。

计时证据根：181 `/srv/multimodal-jev-xingchao/operations/next-simple-r64-dp8-v1/`。
209 对应 `jev-card-eval-209-v0.0.8/`、210 对应 `jev-card-eval-210-stratified-v0.0.2/`，
使用各自的评分进程收据与 Docker 启停记录。CAL 对应 `jev-card-tpo-calibrated-replay-v0.0.2-eval-v0.0.5/`，
正式核验见 `formal-throughput-audit.json`（SHA-256
`ff35097745763d521c4579a75ef56c87b74fb63671e8880b803c3bf4dc3f21e1`）。

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **in_progress**。领取提交 `47ab00b7a5c5e720e01a4efeecb70c887d0d23fb`，台账行 SHA-256 `0004fa31a7aa63f6c492142757c9b6b4a686bb9bfffc7ff8f8a9291faa474df8`，协议 SHA-256 `d815259df458a675b8988139b57920d8f92f9e02d62646eb8b49e5996ce93432`。
本次配置 SHA-256 `8400726bdee15335077ec9ce7ee988025e8fdef97d6e4b0e9a2720830741693d`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | compile-membership-target | audited | reused | `MANIFEST.json` SHA-256 `813c24e64a682939fbcc416c4c2fff88686f598977712122be6b3887308ffa34` |
| train | bind-fused-stage2-parent | audited | executed | `parent.json` SHA-256 `b1ff96e75e8be42c3b4844f74640c738029146ac0f5cb8bfd95c93000a127dc7` |
| train | freeze-fused-stage2 | failed | — | See freeze-fused-stage2.log |
| train | finite-membership-admission | waiting_for_dependency | — |  |
| train | train-fused-tpo | outside_requested_scope | — |  |
| evaluate | evaluate-stage1-and-fused-stage2 | outside_requested_scope | — |  |

尚有预登记项目待审核，研究结论待完整证据。
<!-- experiment-package:end -->
