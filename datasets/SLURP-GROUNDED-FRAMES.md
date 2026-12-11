# SLURP 同句候选的并行判决与拒绝

给定一段原声和一个待审方案，Jev 估计该方案完整、准确地表达这次请求的概率。Harness 对已提供的每个方案分别应用同一阈值（≥ 0.5 采纳），允许全拒。研究问题是当前置意图或槽值判断有错漏时，最终节点能否保留有原声支持的完整方案，并拒绝不完整或错配的方案。一个正确的拒绝即可完成对该候选的判决。

## 三个节点和两个层级

| 节点 | 模型每次收到的输入 | 概率所对应的命题 |
|---|---|---|
| I 意图 | 原声、一个给定的业务意图 | 说话者要求的是这个动作 |
| S 槽值对 | 原声、一个给定的（类型，值） | 原声支持这对绑定 |
| D 完整方案 | 原声、I 与 S 的实际候选及概率和采纳状态、一个待审方案 | 这个意图与整组绑定合起来，完整表达原标所记的请求 |

I 与各个 S 并行，D 读取这些结果。局部正确的绑定在漏配方案里仍有正标签。负标签落在不完整的整帧上。前置概率是 D 可采信或推翻的证据。候选由数据构建器或应用侧 harness 提供，三类模型调用都只输出一个概率。全拒以空集合表示，该句判决至此结束。这里的交付指选中已有的正确语义方案，实际日历、闹钟等服务的执行不在测量范围内。

## 如何给漏配判分

官方 TEST 的 SLURP 6744 要求安排明天上午十点与 Pawel 的会议。给定“安排会议、Pawel、上午十点”时，这三项各自有语音依据，但作为整帧缺了明天，D 应给低分。如果菜单另有含明天的完整方案，即便 S 给日期打了低分，D 仍应采纳完整项。若所有给定方案都缺明天，正确集合为空。[原始分区与标注](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/dataset/slurp/test.jsonl)

设 C 为当次可见菜单，g 为该句官方规范帧的 ID，A 为 harness 最终采纳的集合。判决奖励为 **1[A = C ∩ {g}]**。交付指标为 **1[A = {g}]**。只有菜单含 g 时，单看两者才会得到同一个结论。评分器拒绝菜单以外的输出。

| 可见菜单 | harness 最终决定 | 判决奖励 | 完整方案交付 |
|---|---|---:|---:|
| 有完整方案，也有漏配方案 | 仅采纳完整方案 | 1 | 1 |
| 有完整方案，也有漏配方案 | 全拒，或同时采纳两者 | 0 | 0 |
| 完整方案已撤下，只剩不合格项 | 全拒 | 1 | 0 |
| 完整方案已撤下，只剩不合格项 | 采纳任一项 | 0 | 0 |

## 数据来源与负例边界

沿用 v2 的英语真人录音、官方分区、源句、说话人及原标。每个源句在标准菜单中有 1 个规范帧，至多 10 个去重错项。训练和测试使用同一组确定性规则。每个负例随参考清单附 `proof.rule`、原句 token 下标及引用片段，供核查原文中的要素和错误发生的位置。盲输入去掉原文转写、标签、构造规则和证据片段。[来源与改动说明](SLURP-NOTICE.md) · [版本收据和各意图样本量](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/datasets/locks/slurp-grounded-frames-v3.json)

| 官方来源分区 | 录音 / 正方案 | 错方案 | 有错项的录音 | 只有正项的录音 | 可做配对漏供诊断 |
|---|---:|---:|---:|---:|---:|
| Train | 1,451 | 2,793 | 1,155 | 296 | 1,155 |
| Devel | 32 | 65 | 24 | 8 | 24 |
| Test | 148 | 253 | 107 | 41 | 107 |

核查上一版固定十负例菜单时，训练有 3,546 / 14,510 个错项、开发有 76 / 320 个、测试有 346 / 1,480 个含句外槽值。此处的句外槽值指既非该句官方槽值、又非该句连续词段的候选值。新版本逐候选复核这项计数，三个分区均为零。词面来源可核查，语义负标签另由表中的规则解释。

| 负例类型 | 生成依据 | Train | Devel | Test |
|---|---|---:|---:|---:|
| 槽值漏配 | 删除一对原标绑定。仅有一对绑定时使用较保守的可省略候选清单，例如明确给出的日期和时刻 | 2,153 | 42 | 189 |
| 槽值错配 | 同句明示的日历日期、时刻、时段错绑到句中另一种时间类型，或把含非零分钟的时刻截成整点 | 320 | 11 | 32 |
| 槽值多配 | 已完整计入的词面另配给第二种时间类型，或把复合时刻中的小时又独立计一次 | 312 | 11 | 31 |
| 意图错配 | 句中确实提及的从属动作被当成当前请求。例如要求移除一个已设置的闹钟，候选却要设置闹钟 | 6 | 1 | 1 |
| 意图与绑定同时错 | 同一句分别有明确的从属动作证据与错绑证据 | 2 | 0 | 0 |

例如测试句 1575 只要求启动吸尘器，规则保留正确方案。难以从该句给出含义明确的错项时，允许零负例。冻结的 Train 和 Test 均覆盖 17 个主意图，Devel 有 13 个。训练原句与测试原句、说话人组和录音分区隔离。当前样本主要支撑**对漏配整帧的拒绝**；测试只有一段有原句依据的错误意图，没有两路同时错的受控案例。部分时间类型错配也可凭候选的类型和值辨认。报告这些类别的分母，不能由本包推断对所有意图错误的泛化或对声音的依赖。证据基于固定官方标注和确定性规则，本版未逐条人工复听。

## 训练和评测

1. 从 Train 取原句、音频和并行局部标签。按业务意图和原句取样，在句内对已有候选归一。只有正项的录音可训练正项识别。各类有效负例单列数量，跨句补词会改变任务。
2. `training_items(row)` 给出随题固定上游概率下的最终候选与二元标签。对有漏配对照的训练录音，再分别用 `missed_binding` 和 `absent_binding` 生成配对输入。前者保留正确整帧但上游误拒一对绑定，后者从同一次误拒出发，撤去该绑定及所有含它的最终候选，保留至少一个待拒方案。后者的所有候选标签为 0。回放同句的两个菜单不增加独立样本数。
3. 监督阶段可学逐项概率，rollout 阶段用模型自己的两路概率构成实际状态。集合动作的训练奖励用 `decision_reward`，输入为所选 ID、当次可见 ID 和参考 ID。空集在缺供时可得满分，在有正确项时得零分。`delivery_exact` 单列给系统侧追踪供给。
4. 主表用 `predicted` 测真实两路输出下的标准菜单。另在同一批适用录音上分别报告 `missed_binding` 与 `absent_binding` 的成绩。将条件交给评测驱动，模型只见协议规定的输入。训练、开发和测试的受控重放分别留在原分区。固定菜单检验有正确候选时的挑选能力，受控缺供检验全拒，两项的分母分别报告。

主指标是按录音等权的 `decision_set_exact`，并报按意图宏平均、`delivery_exact`、有可选正确项时的交付率、缺供时的正确全拒率。配对指标 `paired_decision_exact` 要求同一段录音在两个条件下都判对；恒定全拒在这项上得零分。只有正项的句子无法检验错误抑制，另报 `requests_with_foils` 与 `decision_exact_with_foils`。各负例类别分别报数量、误采纳率和概率。候选级 Brier 分数用于衡量概率误差。每项受控条件只计适用句；分母为零时结果记为 null。兼容字段 `select_exact` 对应旧版交付口径。

## 从源码复建

从仓库根目录运行。初次构建下载并校验来源标注，输出含源句与音频归档成员引用。第二条命令按引用从官方归档取测试音频。把分区改成 train 或 devel 可取相应音频。

```shell
python datasets/slurp_grounded_frames.py --data .local/spoken --cache .local/spoken-cache
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/spoken/slurp-grounded-frames-v3/test-blind.jsonl.gz --out .local/test-audio
python datasets/score_parallel_frames.py .local/spoken/slurp-grounded-frames-v3/test.jsonl.gz predictions.jsonl --condition predicted
python datasets/score_parallel_frames.py .local/spoken/slurp-grounded-frames-v3/test.jsonl.gz missed.jsonl --condition missed_binding --paired-absent absent.jsonl
```

每个分区有三份清单。`<split>.jsonl.gz` 含官方标注、监督和负例依据。`<split>-blind.jsonl.gz` 只含录音引用、候选及 ID。`<split>-upstream.jsonl.gz` 提供 `assigned` 模式的固定上游分数。评分器的 `evaluate` 接口使用模型的两种回调，局部逐项接收 `{audio, kind, candidate}`，最终逐项接收 `{audio, upstream, candidate}`。受控条件用 `controlled_inputs` 构造当次盲菜单，先用 `supports_condition` 检查适用性。离线预测每句一行 JSON，提供 `id`、`condition`、`branches`（分意图与槽两张 ID→概率表）、`final`（当次所有可见整帧 ID→概率）。[构建器](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/datasets/slurp_grounded_frames.py) · [训练接口、判决奖励和评分器](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/datasets/score_parallel_frames.py)
