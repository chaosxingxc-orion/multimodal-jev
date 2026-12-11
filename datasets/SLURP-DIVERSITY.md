# SLURP v5 全标签、语音与语义多样性

v5 全部采用 SLURP 官方原句、官方意图与实体跨度以及 Zenodo 已发布的语音引用。Train 有 10,872 句，覆盖真人分区原标中全部 60 种意图、55 种槽位。官方 Test 的原标共 59 种意图、53 种槽位，本包覆盖其中每一种。另用三句官方 Devel 逐项登记 Test 原本缺少的类别。原先用于同题横向比较的 148 段主测试仍以原文件提供。[115 个类别的逐类统计](SLURP-DIVERSITY-COUNTS.md) · [并行判决与拒绝的定义](SLURP-GROUNDED-FRAMES.md)

| 官方分区 | 不同原句 | 音频引用 | 真人说话人 | 意图／槽位 | 去槽值模板 | 意图与槽类型组合 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 10,872 | 32,258 | 120 | 60／55 | 10,054 | 977 |
| Devel | 687 | 1,411 | 23 | 59／53 | 671 | 254 |
| Test | 978 | 2,146 | 29 | 59／53 | 960 | 303 |

业务多步子集保留非查询业务意图且至少有一对官方槽值，训练 3,485 句、测试 319 句。语义辅助覆盖无槽发言、查询等其他意图。训练与测试的原句比分别为全体 11.1∶1、业务子集 10.9∶1。默认任务继续逐项评判给定候选，模型只输出概率。错项沿用同句证据规则，原声中缺少可核验错项时保留正项。Train 有 6,189 句、Test 有 548 句含至少一个错项。[业务与辅助划分](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/datasets/SLURP-COVERAGE.md)

## 怎样读语义覆盖

以下三句均来自官方 Train，主意图为 `alarm/set`，唯一绑定为 `(time, seven thirty am)`。

| 源句 ID | 原句 |
|---|---|
| 5172 | please wake me up at seven thirty am |
| 4488 | set an alarm for seven thirty am |
| 5171 | can you set my alarm for seven thirty am |

这里有三种表达、一个约束组合、一个完整规范帧。仅将同一模板里的时间换成八点，会增加完整帧数；再加一个日期约束，则会增加约束组合数。[官方训练标注](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/dataset/slurp/train.jsonl)

- **表达模板**以主意图及其去槽值词序为键。用官方跨度把值替换为类型，保留其余词、词序和同类型的重复位置。
- **约束组合**以主意图和槽位类型多重集为键，保留同类槽出现次数。**完整规范帧**使用原标意图和具体（类型，值）绑定。训练有 4,987 个不同规范帧，其中 881 个含槽帧至少有两种表达模板。测试相应为 647 个、52 个。相同原标帧可用于配对分析；原标没有编码的否定、角色或语用差异仍需个案检查。
- Test 有 854／978 句的模板在 v5 Train 中未出现，其中是否含有训练未见约束另行核对。全 Test 共有 41／978 句的约束组合未在 Train 出现。这些计数采用完整 v5 训练清单；只训练业务或真人子集时，评分器可用对应训练视图重算。模板新颖度衡量词面和结构差异，与语义理解性能分别报告。
- 训练按原句抽样。`train-sampling.jsonl.gz` 的概率一半沿用意图与槽类型平衡权重，另一半先均匀取意图，再均匀取该意图中的约束组合和表达模板，最后在同模板原句中均匀取一句。每句另含读音抽样概率。语义和声学两个阶段分别归一。

## 怎样读语音覆盖

Train 有 24,293 条真人录音引用和 7,965 条官方合成引用。合成仅补同一官方 Train 源句的真人录音在本划分中不可用的情况。匹配时核对源句 ID、全文、词元、场景、动作、意图和完整实体标注，并排除 clean-v7 中的记录。合成仅在 Train 出现，音色身份未知。Devel 和 Test 全部是真人。

对真人分别记录说话人组、录制事件和麦克风。按官方文件名识别近讲与远讲，按说话人和 `recid` 归并同次发言。Train 有 14,838 次真人录制，9,455 次同时有两种麦克风；3,316 个不同原句有多位真人录制。Test 相应为 1,302 次、844 次、186 句。抽中一个真人原句后，先均匀取说话人，再取该人的录制事件，最后取该事件的麦克风。`diversity.json` 另列官方说话人编码的录音数，未知身份单列。公开资料未提供足够信息逐类验证口音、年龄或真实噪声分布。[官方录音、ASR 与说话人编码说明](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/README.md) · [官方语音归档](https://zenodo.org/records/4274930) · [许可与署名](SLURP-NOTICE.md)

**分区隔离。** v5 为补足稀有类别，将原先分派给训练的 14 个说话人组整体预留给开发或测试。v5 Train、Devel、Test 的真人说话人、录制事件、录音文件、源句 ID 与归一词面的交集均为空。v4 的 8,088 个训练源句在 v5 中保留 7,890 个，其余 198 个缺少符合 v5 规约的录音。原来的 148 段测试仍可按 v4 口径复算。使用 v4 训练的模型做 v5 扩展测试时可能见过部分测试说话人，论文中应注明训练版本。[预留组及逐文件收据](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/datasets/locks/slurp-diversity-v5.json)

**证据强度。** `strict` 要求发布方状态正确、整句自动 ASR 词错误率为零，有槽时实体词错误率也为零。`entity_exact` 保留发布方判正确且实体 ASR 对齐、整句 ASR 有差异的录音。`publisher_correct` 仅用于补填仍缺类别的官方留出分区，其 ASR 对齐较弱；Devel 有 2 条，Test 有 12 条。`--view strict` 可单独复算严格条件。分层来源仍保留官方标签，本版未逐条人工复听。

**稀有类。** Train 的 `music_album` 只有官方 5056 一句，三条合成引用、一个模板，归档完全沿用官方将 *theme song for frasier* 标作 `music_album` 的做法。这项可核对标签和接口，缺少支持真实专辑口语泛化的证据。`email_address` 有 22 句、21 种模板、7 位可识别真人。`game_type` 仅有 1 个训练源句。更多读音不能扩大这类标签的语义覆盖。

## 测试边界

全量扫描官方真人分区时，有 163 个录音文件主名对应多个源句或分区。扩展视图剔除这些主名下的全部声道，以免两支麦克风录到同一次说话却被当成两个不同标签。收据保留完整排除索引。冻结主测试按原版字节复现，扩展统计按修订后的人口计算。

`test.jsonl.gz`、`test-blind.jsonl.gz` 和 `test-upstream.jsonl.gz` 是锁定主测试。`test-groups.jsonl.gz` 用于同一官方 Test 来源上的扩展测试。`heldout-index.jsonl.gz` 分别指向 978 个 Test 源句和 3 个 Devel 源句，两者合看可核查全部 115 个标签。后者是开发集的子集，按开发诊断单报，尤其是已用 Devel 选模时。

| Test 缺的标签 | 官方 Devel 源句 | 可验证的范围 |
|---|---:|---|
| `cooking/query` | 6613 | 原句只有 “cooking”，是极弱的意图证据 |
| `game_type` | 10279 | “Play a race game”，`race` 为原标槽值 |
| `sport_type` | 8491 | 询问足球赛的精彩片段，`soccer match` 为原标槽值 |

## 复建与评测

```shell
python datasets/slurp_diversity.py build --data .local/spoken --cache .local/spoken-cache
python datasets/slurp_diversity.py export .local/spoken/slurp-diversity-v5/test-groups.jsonl.gz .local/test-voices.jsonl.gz --blind
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/test-voices.jsonl.gz --out .local/test-audio
python datasets/score_slurp_diversity.py .local/spoken/slurp-diversity-v5/test-groups.jsonl.gz predictions.jsonl --train .local/spoken/slurp-diversity-v5/train-groups.jsonl.gz
```

每个 `*-groups` 条目将来源、官方原标、判决候选、模板及同句的多条语音引用绑定在一起。`export` 为每次给分生成唯一读音 ID；训练导出时去掉 `--blind`。`--purpose business` 仅取业务多步语义，`--view human` 仅取真人，`--view strict` 仅取严格真人。评分时使用与预测导出相同的筛选参数。预测文件沿用 v3 的 `id`、`condition`、`branches`、`final` 格式。可按 `--condition absent_binding` 等条件复算适用原句的拒绝。

评分器先在每句内按说话人、录制事件、麦克风等权汇总判决和交付，再按原句等权平均。另报多说话人同句全部判对率、成对麦克风都判对率，以及训练已见／未见模板和约束组合的判决率与分母。类别覆盖、模板覆盖和工程核验均为数据统计，本次没有运行模型实验。
