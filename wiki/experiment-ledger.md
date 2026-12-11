# Jev 实验台账

本页登记协议、运行与证据。新实验默认按尺寸与[222 / 223 工程与算法基线](reports/class-mean-baseline.md)同轮比较；历史对照和冻结判据保留。研究方法、跨任务迁移及 Harness 收益见[研究综述](reports/research-synthesis.md)；模型输入中的旧称「知识卡」对应[语义规约](reports/semantic-specification.md)。已登记行按原始身份引用。

## 编号和状态

- 讨论中的候选方案沿用当前研究 ID；只有用户明确决定另立实验时才分配新 ID。
- **实验 ID** 跟随研究问题和预登记协议，例如 `JEV-201`。封包修复、重新派发、
  断点续跑及同一协议的评测都追加到同一个 ID；增加对照臂用臂名区分。改变主要
  假设、目标、训练人口、起点或比较预算时，登记新实验。历史显示名保留，不追改冻结产物。
- **包版本** 继续使用 `v0.0.N`（开发态）或 `v0.0.rcN`（锁定基线），总是与
  运行家族一起写。历史上两条队列可使用同一数字；只写“198”之类的数字不足以标识产物。
  **运行句柄** 再区分具体窗口、容器、续跑和评测。历史回填按首个有效候选保留熟悉的
  数字称呼：199–201 记入 `JEV-201`，202–204 记入 `JEV-204`，后续封包继续沿用实验 ID。
- **分别登记训练、评测、研究结论。** 训练可记录拟定、CPU 就绪、有限验收、正式运行、
  退出待审核、已审、失败或停止；评测另记未派发、运行、待审、已审或结果缺失。
  当前运行须按带时间的现场核验；退出码 0 只说明进程结束。终态和独立收据齐备后，
  再填完成量、成本和结果。结论可为通过、未通过或证据不足。

## 实验队列

[SLURP v5 全标签与语音、语义多样性](../datasets/SLURP-DIVERSITY.md)。Train 的 10,872 句覆盖 60 种意图、55 种槽位。官方 Test 的 978 句覆盖 59／53，另有 3 句官方 Devel 填补覆盖清单。保持 148 段主测试同题比较，新增按原句、说话人、麦克风及训练已见／未见模板的评分。此项为数据与工程核查。[逐类分母](../datasets/SLURP-DIVERSITY-COUNTS.md)

[SLURP v4 扩充意图和槽位](../datasets/SLURP-COVERAGE.md)。业务训练 2,503 段、语义辅助训练 5,585 段，合计 60 种意图和 53 种槽位。主测试 148 段沿用 v3 原文件。新增业务测试 95 段、语义辅助 551 段，分别报告。已核查覆盖上界和分区隔离；可用的错误意图候选仍少于正例覆盖。[逐类分母](../datasets/SLURP-COVERAGE-COUNTS.md)

[SLURP 同句候选的并行判决与拒绝](../datasets/SLURP-GROUNDED-FRAMES.md)保留 1,451／32／148 段训练、开发、测试录音。每句最多 10 个有同句词项证据的负例，三个分区分别得到 2,793／65／253 个。锁定测试中，107 段可以成对评测菜单仍有正确方案时的采纳，以及因漏供而无正确项时的全拒。判决奖励和完整交付分开，按条件列实际分母。此项登记数据和评分协议，尚无模型实验结果。

[历史 SLURP 固定菜单并行判决](../datasets/SLURP-PARALLEL-FRAMES.md)每句固定 1 个正确完整方案、10 个不同错误方案，训练与测试覆盖相同 17 个意图。

[历史 SLURP 逐步判决链](../datasets/SLURP-DECISION-CHAIN.md)从官方分区的既有发言重新构造 11,808／256／1,184 条训练、开发和测试链。每问校验一个给定意图或槽值对，末步同时核验完整解释与先前采纳的供给。四条正链、四条负链共用每句原声，奖励与评分器已实现，本次只核验数据和协议。STOP 受 Meta 独立数据协议约束，本链包仅使用 SLURP。

[SLURP 并行供给与组合 Select](../datasets/PARALLEL-SELECT.md)已锁定 1,476／32／148 条训练来源、开发、测试发言。测试固定面板含 216 个真元素错配候选。一次提案与分步执行可用同一 harness 计分，尚无模型指标。

[串行 Choice 决策链强化学习](../datasets/MULTISTEP.md)以 teacher forcing 配合策略 rollout 和终局奖励。[SpokenFC 同源训练与主测试](../datasets/SPOKENFC-CHAIN.md)锁定 3 段 Train-ID、9 段 Test-OOD 英语语音，每句有 2 项业务动作。分别支持 9、27 条受控回放。主指标以发言为单位，要求该句所有回放都正确。VoiceAgentBench 保留为外部试评，本次仅核验数据与评分规则。

[多步动作试评](../datasets/ACTION-ONLY.md)移除知识与状态查询。旧 26 条并行题含 22 段 SLURP 和 4 段 VoiceAgentBench；删去查询后旧规模集中可直接保留的多步路径为零。当前另取 4 条 VoiceAgentBench 官方录音投影出加购与结账的依赖，回执是受控回放。

[单步统一评测](../datasets/SINGLE-STEP-TASK.md)锁定候选成员概率、0.5 接收阈值和菜单顺序平局规则。全量 124,534 题评 Select，原生 Choice 88,588 题同题评 Top-1 与精确集合。两个分母分列，外部 Choice 各自复评。本次仅验收数据及评分工程。

[Spoken JEV 连续决策规模版](../datasets/CONTINUOUS-SCALE.md)在 17,915 条原声请求、7,999 个规范化文本键上冻结两种状态，随后构建 20,877 条隔离训练。按录音、文本和策略分别报告，已用确定性概率回放全部参考路径。[单步投稿包](../datasets/SINGLE-STEP-PACKAGE.md)单列 124,534 条单步测试及复建步骤。

Spoken JEV Decision 已完成[十轮协议审查](../datasets/REVIEW.md)。三级配对分数与完整菜单全对率恒等，四级有 35,269／44,834 条子真集为空。[决策图 v1](../datasets/DECISION-GRAPHS.md)区分共享证据回放、互斥父路由与分支内并行，按题核验阶段宽度和激活条件。后续协议以菜单独立观测、固定父节点人口和稀疏标签的概率／动作对照验收。此项为数据集协议评审，无模型运行安排。

[v3 连续决策](../datasets/CONTINUOUS-V3.md)先冻结中英测试 168 条，再由官方训练源构建 605 条。测试含 STOP 34、SLURP 47 和 FDB 三条可追溯条件分支。按两个世界的整条路径评分，参数由 harness 提供。当前只有数据和评分器验收。[v2](../datasets/CONTINUOUS.md)保留原有 7 条车况敏感请求、6 条询价对照及 124,534 条原生平铺测试。

[v1 冻结分组](../datasets/TRACKS.md)含 79,700 条单步测试与 44,834 条 STOP 条件子菜单测试。[原协议](../datasets/DAG-PROTOCOL.md)提供 67,493 条结构路由训练监督，按旧口径复算。

[对比论文端点与既有先例](../datasets/RELATED-WORK.md)核实了句级实体类型判定、流式读出和依赖路由的区别。实体集合按新增同题适配端点报告。DAG 的平铺对照在预测反馈前开放全部 95 个父类限定子规约，与门控在同一人口、同一终局下比较，另列访问预算。本轮仅修订协议表述。

从此表选一条待开工的实验，按[五步实验包规约](experiment-package.md)执行。优先级数字
越小越先；先完成已开工实验的后续阶段。选中一行用于准备，须由现有发布入口确认依赖、
设备和派发范围。队列状态是规划记录，现场运行以对应句柄和收据为准。

| 实验 ID | 优先级 | 状态 | 协议 | 下一步 |
| --- | ---: | --- | --- | --- |
| JEV-205 | 40 | complete | [194 固定目标的排序修正](../experiments/tpo-ranking-repair-205.md) | 五组评测已审核；源域 selection 未达标，保留 194。[执行报告](reports/JEV-205.md) |
| JEV-206 | 41 | complete | [逐类概率、双向对比奖励与 harness 阈值](../experiments/tpo-choice-coverage-206.md) | 五组评测已审核；排序较 201 改善，MINDS 阈值迁移未证实。[执行报告](reports/JEV-206.md) |
| JEV-207 | 42 | complete | [新构造的源域音频对与 actor 成对排序](../experiments/tpo-actor-pair-margin-207.md) | 五个面板已审核；源域选模未达标，保留 206。[执行报告](reports/JEV-207.md) |
| JEV-208 | 43 | complete | [Stage1 错例覆盖与当前概率间隔](../experiments/tpo-probability-gap-208.md) | 全部登记步骤已审核。[执行报告](reports/JEV-208.md)、[三点验证](reports/JEV-208-curve.md)、[尺寸与知识卡复核](reports/JEV-208-card-review.md) |
| JEV-209 | 44 | complete | [0.6B r128 知识卡与融合 TPO](../experiments/stage1-cards-tpo-209.md) | 模型实验已审核。MINDS 推理锁定 `.25` 为 `v0.0.rc25`：20 块/端点、两轮各端点 17,920 个概率零差异；Stage1/Stage2 评分吞吐为原生的 1.825 / 1.805 倍，以各轮原生归一化后较上一版提高 49.6% / 48.2%。181 八卡已释放。[执行报告](reports/JEV-209.md) · [推理报告](reports/JEV-209-inference-latency.md) |
| JEV-210 | 45 | in_progress | [0.6B r128 双向 InfoNCE Stage1](../experiments/stage1-cards-tpo-210.md) | Stage2 已在 181 正式训练，六卡两步验收及前三个正式 loss 已核验；等待完整训练与配对评测。[执行报告](reports/JEV-210.md) |
| JEV-211 | 48 | in_progress | [Stage1 三项 InfoNCE → Stage2 A 分层 TPO](../experiments/stage1-speech-alignment-211.md) | 两端点评分已审核；原六进程并发验收失败。[执行报告](reports/JEV-211.md) |
| JEV-212 | 49 | complete | [逐录音 Top‑5 Stage1 → 分层 TPO Stage2 A](../experiments/stage1-instance-negatives-212.md) | 11 月 29 日 04:52（北京时间）完成全部登记步骤及审核。Stage2 A 的 Top-1 macro-F1：SLURP clean TEST 85.70%，MINDS 52.38%。[执行报告](reports/JEV-212.md) |
| JEV-212-MINDS | 49 | complete | [212 Stage1：MINDS 任务知识卡复评](../experiments/stage1-minds-card-evaluation-212.md) | 全部登记步骤已审核。[执行报告](reports/JEV-212-MINDS.md) |
| JEV-212-HOLDOUT | 49 | complete | [212 Stage1：TRAIN 归纳知识卡后留出评测](../experiments/stage1-minds-holdout-212.md) | 全部登记步骤已审核。[执行报告](reports/JEV-212-HOLDOUT.md) |
| JEV-212-CARDS | 49 | complete | [211 / 212 的 68 张 SLURP 知识卡对照](../experiments/stage1-card-comparison-211-212.md) | 新卡同口径选 JEV-212；SLURP clean TEST / MINDS 留出 macro-F1：211 73.22% / 76.45%，212 73.62% / 73.69%。[配对报告](reports/JEV-212-CARDS.md) |
| JEV-213 | 50 | complete | [新卡 EMA Stage1 与固定卡语音替换 Stage2](../experiments/stage2-fixed-card-select-213.md) | 正式 85 步及末评已审核，181 租约已释放。SLURP clean TEST macro-F1 85.00%（+3.51 点），MINDS 75.02%（−2.60 点）；跨界错向减少，真卡等价分差扩大。[执行报告](reports/JEV-213.md) |
| JEV-214 | 51 | stopped | [真实错排与正确边保护](../experiments/214-active-edge-lora.md) | 第一折已收齐；按探索节奏主动停止其余折，八个容器已退出。 |
| JEV-214-ROUTING | 51 | complete | [四条业务奖励路径的单折探索](../experiments/214-four-paths.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-ROUTING.md) |
| JEV-214-POSITIVE | 51 | stopped | [三个业务奖励与真规约监督](../experiments/214-positive-three-rewards.md) | 八臂协议已收窄，保留的四臂由 JEV-214-FOCUS 归集。 |
| JEV-214-FOCUS | 51 | complete | [两条 Stage2 路径](../experiments/214-positive-focus.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-FOCUS.md) |
| JEV-214-SHARED | 51 | complete | [八个单卡方案共享历史 Stage1 对照](../experiments/214-positive-shared.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-SHARED.md) |
| JEV-214-TRANSFER | 51 | complete | [八组冻结权重的跨库与跨任务观察](../experiments/214-probe-transfer.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-TRANSFER.md) |
| JEV-214-CONFIRM | 51 | complete | [Select 的三折独立复验](../experiments/214-confirm-select.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-CONFIRM.md) |
| JEV-214-ACOUSTIC | 51 | complete | [以音频反事实分离高置信业务规约](../experiments/214-acoustic-rule.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-ACOUSTIC.md) |
| JEV-214-FULL-CF | 51 | stopped | [214 正式 Stage2 全视图反事实 Select](../experiments/214-full-cf.md) | 已按新版派发要求停止，后续由分桶版接续。[执行报告](reports/JEV-214-FULL-CF.md) |
| JEV-214-FULL-CF-BUCKETS | 51 | stopped | [214 同视图分桶与反事实稀疏采样](../experiments/214-full-cf-buckets.md) | 按指令切换至分项信用候选，旧训练已停；未完成端点评测。[执行报告](reports/JEV-214-FULL-CF-BUCKETS.md) |
| JEV-214-FULL-CF-CREDIT | 51 | complete | [214 分项业务信用与条款配对](../experiments/214-full-cf-credit.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-FULL-CF-CREDIT.md) |
| JEV-214-EDITED | 51 | in_progress | [反事实新规约的正例 Select](../experiments/214-edited-select.md) | train failed。[执行报告](reports/JEV-214-EDITED.md) |
| JEV-214-BOUNDARY | 51 | complete | [全量点名边界与正例不变性](../experiments/214-named-boundary.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-BOUNDARY.md) |
| JEV-214-DYNAMIC | 51 | complete | [动态 EMA 采样下的 Choice 与 Select](../experiments/214-dynamic-menu.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-DYNAMIC.md) |
| JEV-214-REPLAY | 51 | complete | [代表性回放与业务反事实信用](../experiments/214-replay-member.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-REPLAY.md) |
| JEV-214-ACOUSTIC-TRANSFER | 51 | complete | [反事实入围端点的四卡外域评测](../experiments/214-acoustic-transfer.md) | 全部登记步骤已审核。[执行报告](reports/JEV-214-ACOUSTIC-TRANSFER.md) |
| JEV-215 | 52 | stopped | [1.7B 扩展同卡正语音概率一致性](../experiments/stage1-select-scale-215.md) | Stage1 容器已退出，181 八卡和调度租约均已释放。最后共同更新 4,547；保留整轮检查点 4,297 和同配置恢复点 4,480。[执行报告](reports/JEV-215.md#stage1-暂停与效率诊断) |
| JEV-214-SELECT | 53 | complete | [214 Stage2 Select-only 分支](../experiments/stage2-select-mirror-214.md) | 92/92 步及双端点评测已审核。SLURP clean TEST macro-F1 82.30% → 83.15%，MINDS 76.74% → 75.38%；源域异人同句真规约分差 P90 10.98 → 9.85 个点。[执行报告](reports/JEV-214-SELECT.md) |
| JEV-216 | 54 | complete | [全菜单难负卡与双侧执行阈值](../experiments/216-stage2-contract-margin.md) | 全部登记步骤已审核。[执行报告](reports/JEV-216.md) |
| JEV-217 | 55 | registered | [基模型单阶段卡音联合训练](../experiments/217-single-stage-cartesian.md) | [16 点 PL 偏序期望奖励候选](../experiments/217-expected-partial-order.md)：Select 联合监督绝对概率与同卡一致性；排序采用策略期望奖励。旧冻结包与候选分开；训练与效果以独立收据为准。 |
| JEV-219 | 56 | complete | [0.6B transcript 均值与归一化 InfoNCE](../experiments/219-transcript-mean-normalized-0p6b.md) | 0.6B / R128，DP24；各桶 micro 160、G=32、概率 margin 0.1；正式训练 116/116 步完成；四个 checkpoint 已完成三个 TEST 面板独立评分，间隔达标线 0.1。[训练曲线与评测接续](reports/JEV-219-g32.md)。[219/220：下一版 TRAIN 剔除 56 条；间隔、正例参照与混淆方向对照](../experiments/219-220-margin-eligibility-review.md) |
| JEV-220 | 57 | complete | [1.7B transcript 均值与归一化 InfoNCE](../experiments/220-transcript-mean-normalized-1p7b.md) | DP24 训练 116/116 步；四个 checkpoint 均已独立完成 3 个 TEST 面板（每点 16,581 条），24 卡、每卡 6 副本；1.7B 的精度与容量修复已通过正式评测。[训练、同轮 219 对照和逐点评分](reports/JEV-220-g32.md)。 |
| JEV-221 | 58 | complete | [0.6B 类在线均值采样](../experiments/221-online-class-mean-0p6b.md) | 正式训练 116/116 步通过，四轮均为零候选重扫；E1–E4 的评测已汇总，四份指标与对应 checkpoint、哈希均已核对。[与 219 四点评测对照](reports/JEV-221-online-mean.md)：E4 Choice macro-F1 差值（SLURP / MINDS / SIB）为 −1.46 / +8.84 / +4.37 个百分点；三个面板的 0.1 间隔达标率均降低。 |
| JEV-222 | 59 | complete | [0.6B 更新后 mean hidden](../experiments/222-post-update-mean-hidden-0p6b.md) | 116 步及四点评分收据已核验。[与 221 配对报告](reports/JEV-222-post-update-mean-hidden.md)：E4 Choice macro-F1 在 SLURP / MINDS / SIB 分别变化 +0.10 / −1.78 / −1.07 个百分点；未达到替代条件，固定 TRAIN 三强召回仍待验证。 |
| JEV-223 | 60 | complete | [1.7B 更新后 mean hidden](../experiments/223-post-update-mean-hidden-1p7b.md) | 116 步及四轮三面板评分已核验。[与 220、222 配对复算](reports/JEV-223-post-update-mean-hidden.md)：E4 相对 220 的 SLURP / MINDS / SIB Choice macro-F1 为 −0.90 / +1.13 / +12.56 个百分点；训练步时缩短 36.6%，概率质量未满足全面替代判据。固定 TRAIN 三强召回待验证。 |
| JEV-224 | 61 | 完成；Select 已复核 | [通信修复 v3](../experiments/224-225-supervised-v3.md) | 116 步及四点评测已核验。相对 222，E4 MINDS / SIB / SLURP Choice macro-F1 为 +2.78 / +5.07 / −1.75 个百分点，未达全面简化判据。先 224 后 222 E4，24 卡；SIB TRAIN 经参考推理打分。[Select 结果](reports/JEV-224-select.md)；[TRAIN 覆盖校准](../experiments/224-select-coverage.md)；[配对分析](reports/JEV-224-supervised-only.md) |
| JEV-225 | 62 | 四点评测完成；Select 待校准 | [0.6B 完整目标 margin 0.3](../experiments/225-226-margin03.md) | [与 222 的同轮结果](reports/JEV-225-margin03.md)：SLURP 的 E4 间隔 ≥0.3 比例下降 9.05 个百分点，待核验 P90/P95；[最强错卡提名回放与扩容判据](../experiments/rival-sampling-scale-proposal.md)；[旧纯监督 225](../experiments/224-225-supervised-v3.md) 保持暂停。 |
| JEV-226 | 63 | 四点评测及 E4 Select 完成 | [1.7B 完整目标 margin 0.3](../experiments/225-226-margin03.md) | [与 223 配对结果](reports/JEV-226-margin03.md)：SLURP P95 有局部收益，MINDS 和 SIB 的 Choice 及 Select 均下降。 |
| JEV-227 | 64 | 四轮训练、标注及 TEST 评测已完成 | [采样协议](../experiments/227-epoch-negative-bank-m01.md) · [四轮结果](reports/JEV-227-epoch-bank-results.md) | E4 对 222 的 Choice Top-1：SLURP +0.55、MINDS −3.52、SIB −7.19 个百分点；保留 222 为跨任务基线，后续单独对照负标签提名方式。 |
| JEV-210-CAL | 46 | complete | [210 Stage2 冻结校准与 8:2 回放](../experiments/stage2-calibrated-replay.md) | 全部登记步骤已审核。[执行报告](reports/JEV-210-CAL.md) |
| JEV-201 | 10 | complete | [联合 TPO 协议](../experiments/tpo-joint-comparison.md) | 全部登记步骤已审核。[执行报告](reports/JEV-201.md) |
| JEV-204 | 20 | in_progress | [全量单阶段 TPO 协议](../experiments/tpo-joint-comparison.md) | 训练和原生三点评测已审核；待补配对诊断、跨任务面板及全链路成本。[执行报告](reports/JEV-204.md) |
| JEV-R64-S2 | 25 | complete | [Stage2 selection 补评](../experiments/r64-stage2-selection.md) | 全部登记步骤已审核。[执行报告](reports/JEV-R64-S2.md) |

状态使用 `planned`、`in_progress`、`blocked`、`complete`、`failed` 或 `stopped`；
`planned` 专用于协议、依赖与预算已登记、可准备且尚未开工的行。领取时保存对应台账提交、行和冻结协议。

214 后续 Stage2 候选的优化目标与验收，见[训练梯度审查](reports/JEV-214-FULL-CF-BUCKETS.md#stage2-梯度审查与下一版验收)。

## 已登记的实验

| 实验 ID | 研究问题与预算 | 训练 / 评测状态 | 已知结果与决定 |
| --- | --- | --- | --- |
| JEV-R64-S1 | 0.6B r64，40,513 条 clean TRAIN、160 步；作为同轮 Stage2/TPO 的起点 | 正式端点及源域、迁移评测已审 | SLURP TEST / MINDS Noul macro-F1 为 80.97% / 71.64%；保留作为配对起点 |
| JEV-R64-S2 | 两阶段 r64 对照，分层难例加回放，正式 68 步 | 训练、SLURP TEST、MINDS 及 selection step 0/68 已审 | 80.43% / 66.05%；比 Stage1 分别低 0.53 / 5.59 个百分点（原始值计算），selection macro-F1 为 82.78%（−0.27 点）。[详细报告](reports/JEV-R64-S2.md) |
| JEV-194 | 34 步 TPO 投影与 34 步 direct；同起点、同数据及日程，只关闭投影项作为对照 | 两臂训练和完整留出评测已审；193 有限窗口失败，194 完成 | TPO 为 81.66% / 71.82%，direct 为 79.14% / 68.14%；投影在该种子有效，源域概率损失仍略升，采样贡献未隔离。[详细报告](reports/JEV-194.md) |
| JEV-195 | 改为独立 Bernoulli 的固定奖励投影；同起点、34 步 | 训练及 Noul 评测已审 | 81.39% / 70.42%；SLURP 的 NLL 比 194 低，但 MINDS macro-F1 低 1.40 点，不能视作全面提升 |
| JEV-196 | 交替训练 Noul、封闭 Choice 与 5 项开放 Choice；34 步 | 训练及留出评测已审 | Noul 81.04% / 72.08%；5 项开放面板的整体正确率恰等于 gold 缺席率，不能用零误接证明会选标签 |
| JEV-197 | 变长 Choice 统一支持 NONE，固定 reference；34 步 | 训练及完整原生面板评测已审 | Noul 81.32% / 71.94%；完整 Choice 的误拒为 99.87% / 100%，因此保留为 Noul 对照 |
| JEV-198 | 相对 197 逐步用上一次提交的 actor 刷新先验，保持冻结奖励位移和 34 步预算 | **34/34，训练和 SLURP TEST、MINDS 评测均已审** | Choice 误拒下降；Noul 和 Choice 候选内排序退化。保留为动态参考的反例和 201 的 Choice 对照。[详细报告](reports/JEV-198.md) |
| JEV-201 | 从 0.6B Stage1 step 160 接续、6,248 条 TRAIN × 2 轮、34 步；用配对 Noul/Choice、动态竞争者与固定长期锚共同训练 | **34/34，末点评测及变长 Choice 已审**。199/200 未进入正式训练 | SLURP 和 MINDS 的 Noul macro-F1 为 80.33% / 69.74%。变长 Choice 虽改善候选排序，但因误拒增加，整体准确率下降 13.12 / 17.15 点。SIB-FLEURS 为 73.46%，提升区间跨零；MMSU 准确率 47.96%。[报告](reports/JEV-201.md) |
| JEV-204 | 取消独立 Stage1；从 Qwen3-ASR-0.6B 加新初始化的任务参数起步，一套目标跑全量 clean TRAIN，40,513 条 × 2 轮，212 步 | 首次运行在第 4 步停止；正式重启 **212/212 步**和 SLURP / MINDS 的 step 0、106、212 已审 | 逐类概率末点 macro-F1 为 74.75% / 73.40%。相对 201，源域 −5.58 点、MINDS +3.66 点；第二轮 MINDS 排序退化，全候选 Choice 误拒增加。不替换现有对照。[报告](reports/JEV-204.md) |
| JEV-205 | 从 194 的 Stage1 起点接续，复用其训练人口、批次与固定参考，只修正固定排序目标 | **34/34 步**与五组评测均审核通过 | SLURP selection macro-F1 −0.59 个百分点，未达标；TEST +0.16、MINDS −0.15，未证实迁移收益。[报告](reports/JEV-205.md) |
| JEV-206 | 与 201 同起点、同训练录音、34 步；只输出逐类 sigmoid，用音频↔标签双向对比和 Brier 效用构造 TPO 目标 | **34/34 步**与五组评测已审；源 TRAIN 校准 21,244 条、59/60 类 | SLURP TEST / MINDS 为 81.58% / 71.89%，比 201 高 1.25 / 2.16 点；较共同 Stage1 的配对区间跨零。候选级 Brier 改善，MINDS 冻结阈值的覆盖与接受错误仍有取舍。[报告](reports/JEV-206.md) |
| JEV-207 | 从共同 Stage1 起点验证新训练集 + actor 排序项；按新视图定步数，206 为历史对照 | 2,750 条、62 对；16 步训练及五个面板已审核，八卡评测用时 22 分 54 秒 | 选模 macro-F1 80.10%（−3.08 点），未晋级。SLURP TEST 79.11%（−2.47 点），MINDS 73.46%（+1.56 点），SIB-FLEURS 持平，MMSU 少答对 11 题。[报告](reports/JEV-207.md) |
| JEV-208 | 从共同 Stage1 接续，覆盖全部准入 TRAIN 录音，以 TPO 和当前最强错类的概率间隔训练两轮 | 19,269 条，102 步与五面板已审 | 源域 selection +1.03 点但区间跨零；MINDS −0.17 点，话题 −4.57 点。保留 206。[错例分析](reports/JEV-208-errors.md) [报告](reports/JEV-208.md) |
| JEV-209 | 0.6B r128 知识卡 Stage1 全量两轮，单份分层视图，一轮双向 TPO 加按样本启用的动态间隔 | 混合版已冻结 109,610 条、68 类，真人端点五面板已归档 | [真人版归档](archive/JEV-209-real-only/report.md)；混合版单列完整官方 TEST 与五面板。[报告](reports/JEV-209.md) |
| JEV-210 | 0.6B r128，双向 InfoNCE（选定 1＋1＋3＋3；历史 1＋3＋5＋5） | Stage1 终点和全 TRAIN 打分已审核；Stage2 正式前三步已核验，完整训练与配对评测待完成 | [执行报告](reports/JEV-210.md) |

未逐号回填更早的工程包。旧实验以[归档](archive/)和既有研究文档为准；FSC 数字留在
历史收据里，当前主参考为 SLURP 与 MINDS。仅比较相同封存人口、候选和指标；
此表保留跨实验的读数，因果结论只用相应登记的配对对照。

## 198、199 和 200

198 vs 197 的数据人口、成对指标、成本和迁移限制见 [JEV-198 报告](reports/JEV-198.md)。
SLURP 和 MINDS 的 Noul macro-F1 均下降；完整 Choice 的误拒下降，但候选内准确率也下降。
199 和 200 是 201 的工程版本，均未进入正式训练，没有评测分数。

| 运行家族与包 | 最后到达阶段 | 证据与处理 |
| --- | --- | --- |
| `tpo-stage2-contrast-v1/v0.0.193` | 有限窗口失败 | `ops-193/finite-wait.json`、`terminal.json`；同一研究问题在 194 重封后完成 |
| `tpo-joint-top1/v0.0.199` | 固定参考失败，无正式训练、无对应评测 | `ops-199/anchor.log` 记录 `KeyError: 'contract'`；终态非零 |
| `tpo-joint-top1/v0.0.200` | 固定参考失败，无正式训练、无对应评测 | `ops-200/anchor.log` 记录字符串参数没有 `read_bytes`；终态非零 |
| `tpo-joint-top1/v0.0.201` | 固定参考、两步有限验收与正式训练均已审核通过 | `ops-201/{anchor-collected,finite-collected,tpo-collected,terminal}.json`；按实际容器与更新收据核对 |
| `tpo-single-stage-full/v0.0.202` / `203` / `204` | 202 已有旧包；203 的看护加载配置失败；204 参考已审，正式训练保留四步收据后停止 | `package-202/`、`custody-203/driver.log`；`ops-204/{finite-collected,anchor-collected,tpo-inspect,tpo-wait}.json` |

## 后续实验怎样调整

JEV-214 的[业务奖励后续方案](../experiments/214-business-routing-credit.md)已生成 480 个源 TRAIN 单元与 CPU 信用验证；外域错例只用于研究设计，扩展集尚未用于 NPU 拟合。

1. **短对照先回答一个问题。** 194 的同起点、同数据、等预算开关对照可归因；195–197
   同时变更多个目标或输入，只能评价组合。201 也是组合验证。先按原协议评第 34 步：
   Noul 以 197 为主对照，Choice 以 198 为主对照，同时列另一端点。若 201 未守住，
   用独立 clean TRAIN 诊断区分新负例与概率漂移，再分别改动态竞争项或长期锚。
   TEST 和迁移数据不用于改权重、采样、阈值或选 checkpoint。
2. **把“愿意选”和“选得对”各自验收。** 保留 SLURP、MINDS 的同音频对照，分别报
   两种接口的 Top-1；加入 gold 缺席的变长候选面板，分别报误拒、误接和候选内正确率。
   NLL/Brier、正负项及最强错类间隔用于诊断。只有独立话题任务 SIB-FLEURS 的预登记
   结果支持时才报告跨任务改善；MINDS 只说明跨数据集迁移。
3. **扩人口时，把成本和效果一起对齐。** 204 的 212 步从未训练任务的起点跑全量；
   与 201 的 34 步对比的是两条路线。比较时把旧路线 Stage1、全量 TRAIN 打分、
   后段训练和对应评测的卡时都计入，分开列参考生成、正式训练、评测与审核。
   用 step 0、轮末、终点和实际曝光报告曲线。预登记协议明确等预算后，
   才能用单因素对照回答“去掉阶段边界”的独立作用。单种子结果有价值，复现后再扩大。
4. **登记按事件更新。** 用[模板](TEMPLATE.md)预登记；有限验收失败、正式端点收集、
   评测独立审核或停止时更新台账，并随仓库同步。工程修复另封包、沿用实验 ID；
   版本、分母、时点、成本及结果只从已核验证据读，避免人工重复统计。

## 完整报告

[报告目录](reports/README.md)保留每次实验的协议、复用记录、训练与评测证据、指标与成本，
尤其是每个跨数据集目标的结果和结论。正式结果、部分结果和缺失证据分别标注；
实验上线或晋级结论与包执行状态分开记录。

## 证据定位

以下路径相对于调度机的 `next-simple-r64-dp8-v1` 运行证据根，由本地宏解析。
引用是供复核的索引；完整预测、日志、权重和本地宏留在 Git 外。

| 核查项 | 收据 | SHA-256 |
| --- | --- | --- |
| 194 TPO / direct / Stage1 的留出比较 | `tpo-stage2-contrast-v1/comparison-194.json` | `b795e2f344fd0f96f0c922b3aaca718a898c674c96b38e40e940cb1cf4a7e896` |
| 195 独立评分 | `tpo-stage2-reward-projection-v1/eval-195-ops/score-collected.json` | `fc7290f4194f77ad7f108c6d460d734317a86137ca6d57fa6616c5e40a4f57df` |
| 196 独立评分 | `tpo-choices-v1/eval-ops/score-collected.json` | `dabb52375bff1c6635a8b94f37ab716cf865109386b0bbd4e0a9ec950a9702aa` |
| 196/197 完整面板的独立评分 | `tpo-variable-choice-v2/eval-ops-full-native/score-collected.json` | `1a5703bd9b9d6fc55c3db41067565b1b7d8a3a0938ab02466e6b07da06f2cabc` |
| 198 正式训练收据 | `tpo-variable-choice-v2/ops-198/tpo-collected.json` | `c104140c5ccece0704b57959f28686549ff80747106a275719110070bb777cc0` |
| 197/198 完整面板的独立评分 | `tpo-variable-choice-v2/eval-ops-full-native-198/score-collected.json` | `52ee4f19d4d2c47c715661bd7ad183f95ebdfed7799e4a7362802408bd70b618` |
| 201 冻结执行计划 | `tpo-joint-top1/package-201/entry/joint.json` | `03705498230f7ac1b3a237b9f8c6fe4af695d98923ce27cc378537243e33b457` |
| 204 CPU 封包训练目标清单 | `tpo-single-stage-full/package-204/entry/targets/MANIFEST.json` | `9090d4c9db13c297a4228fc8f482a16afca32d380c9a9805a070e976dff3e95a` |
| 201 第 34 步独立训练审核 | `tpo-joint-top1/ops-201/tpo-collected.json` | `1ed0ad04dbc6c8a74f479443213d044207bdc0c36785fea7e4544ad8fd80ef48` |
| 204 两步固定参考审核 | `tpo-single-stage-full/ops-204/finite-anchor-collected.json` | `dfbea688139215591ad81972d349f3fa8583a7882013b7a5ef5eb92119efc659` |
| 204 两步有限训练审核 | `tpo-single-stage-full/ops-204/finite-collected.json` | `b43c728eb13f3aa74f4b67a50bacb472ce6945d919d809f3e3eabb8b22bcf5b4` |


## JEV-218：基础模型四轮训练

音文对齐版从 0.6B 基模型训练四轮，七项目标直接求和，两种局部 InfoNCE 温度均为 0.25。24 卡分桶与正式启动已验收；四个 checkpoint 分别评 SLURP、MINDS、SIB-FLEURS，本版不拟合 Harness 阈值。待验证：在相同采样人口、规约和训练预算下对照音文辅助项开关，分别报告真转写胜过最强负文本与最强负录音的比例，以及独立 TEST 上的 Choice 和 Select。[当前算法](reports/anchor-partial-order.md) · [正式配置](../configs/experiments/jev-218-transcript-alignment-v3-formal.json) · [启动验收](../experiments/results/jev-218-transcript-alignment-v3-first-three.json)。
