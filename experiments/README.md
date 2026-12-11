# 实验协议与基础配置

复用已有结论或登记新研究时，从[复现与扩展指南](reproduce-and-extend.md)进入；方法和最终结论见[研究综述](../wiki/reports/research-synthesis.md)。下表中的早期协议按其冻结版本解释，具体数值不是后续实验的默认参数。

新实验、协议修订及运行配置的变更在这里登记，并从 Wiki 台账链接到对应版本。派发前固定研究假设、对照、模型与数据身份、预算、设备布局、检查点和验收口径。已冻结协议的修订另发版本，保留旧版与变更原因。

- 实验协议及配置索引放在 `experiments/`。执行器实际加载的配置通过相对链接引用原有模板与冻结发布件。机器私有地址和路径由本地宏解析。
- 协议和配置用于登记预期。过程状态、审核收据、分数据集成绩与结论在 Wiki 更新。[实验台账](../wiki/experiment-ledger.md) · [报告目录](../wiki/reports/README.md)
- 在 [pipelines/](pipelines/README.md) 将实验 ID 绑定到已有脚本、审核收据和评测清单。由根目录入口领取台账、执行并回填报告。[五步规约](../wiki/experiment-package.md)

| 入口 | 内容 |
| --- | --- |
| [SLURP 同句候选的判决与拒绝](../datasets/SLURP-GROUNDED-FRAMES.md) | 标准菜单 1 正、0 至 10 个有证据的负例。配对评测上游漏判及正确方案缺供，分别报告判决与交付。 |
| [SLURP 扩充覆盖](../datasets/SLURP-COVERAGE.md) | v4 保留 148 段主测试，业务与辅助分面板出表；逐类核验正例、错配、漏配及训练采样权重。 |
| [SLURP 官方全标签与多样性](../datasets/SLURP-DIVERSITY.md) | v5 按原句汇总多读音，分别统计语义帧、约束组合与表达模板。官方 Test 及开发补充逐来源报告。 |
| [历史 SLURP 固定菜单纠错](../datasets/SLURP-PARALLEL-FRAMES.md) | 每条录音 1 正 10 负，按该版冻结菜单复算。 |
| [历史 SLURP 逐步判决链](../datasets/SLURP-DECISION-CHAIN.md) | 意图、逐个槽值对及完整业务提议都有二元监督，测试比较参考与实际前缀。 |
| [并行供给与组合 Select](../datasets/PARALLEL-SELECT.md) | SLURP 的同句意图与实体候选汇合，比较一次提案和分步决策，共用实际供给与终局分母。 |
| [串行 Choice 决策链强化学习](../datasets/MULTISTEP.md) | [SpokenFC 同源协议](../datasets/SPOKENFC-CHAIN.md)以 3 段 Train-ID 和 9 段 Test-OOD 支撑训练与主评测。每句 2 个业务动作，按发言汇总回放结果。 |
| [无查询多步动作试评](../datasets/ACTION-ONLY.md) | 前一个动作的结果改变下一动作。VoiceAgentBench 4 条英文评测原声，9 条受控回放路径。 |
| [单步统一评测](../datasets/SINGLE-STEP-TASK.md) | 在冻结的原始人口上读取同一份成员概率。全部 124,534 题评 Select，88,588 道原生 Choice 同题评 Top-1。 |
| [规模连续决策与配对比较](../datasets/CONTINUOUS-SCALE.md) | 冻结 17,915 条测试录音、7,999 个文本键，并以固定 TEST 构建 20,877 条训练。按请求、类别与成对观察评价。 |
| [Spoken JEV Decision 数据与评测协议](../datasets/README.md) | [v3 连续决策](../datasets/CONTINUOUS-V3.md)登记中英文配对状态、原生条件与派生规则、测试先锁及独立训练。[v2 平铺与出行试评](../datasets/CONTINUOUS.md)及 [STOP v1](../datasets/DAG-PROTOCOL.md)保留旧口径。 |
| [JEV-216 预登记](216-linear-readout.md) | 移除 Transformer 判决头，两阶段共用线性 logit 读出和全部 Q/V LoRA，按真实长度验证扩批 |
| [214 尾部验证](stage1-positive-select-214.md) | 冻结端点测试跨任务泛化；[路由基线](../wiki/reports/JEV-214-results.md#固定-95-接收预算的路由结论) |
| [语义规约执行参数](card-execution-config.md) | 参数来源、操作配置覆盖、断点兼容性与自检 |
| [JEV-209 预登记](stage1-cards-tpo-209.md) | 0.6B r128 语义规约 Stage1 与融合 206、208 的单次 Stage2 |
| [JEV-210 预登记](stage1-cards-tpo-210.md) | 与 209 同一 0.6B、r128 和数据，Stage1 每条录音对比 K 张错卡 |
| [JEV-212 预登记](stage1-instance-negatives-212.md) | Stage1 按录音挖掘 Top‑5，首轮复用 211 末点，次轮用自身首轮末点刷新 |
| [Stage1 双向对比配置](stage1-card-bidirectional.md) | 同语音换卡与同卡换语音；有放回抽样，每个锚点当前 210 每个锚点 14 个配对 |
| [JEV-210 微批短测](stage1-batch-comparison-210-v1.md) | 两档 2 的幂次微批在相同 TRAIN 录音上的吞吐与显存 |
| [JEV-208 预登记](tpo-probability-gap-208.md) | 扩大可信错例覆盖，在 TPO 中加入当前最强错类的概率间隔 |
| [JEV-207 预登记](tpo-actor-pair-margin-207.md) | 验证新构造的源域音频对 + actor 排序项；按新视图推导预算 |
| [简单语音任务基础配置](simple-speech-baselines.md) | 实验范围、数据用途、评测口径、资源限制及两阶段对照设置 |
| [Omni 3B / 7B 接入验收](tpo-omni-provider-parity-v1.md) | 可选基座的音频缓存及 BF16 训推一致性验收 |
| [联合 TPO 实验协议](tpo-joint-comparison.md) | 从 Stage1 接续的 JEV-201 和全量单阶段 JEV-204 |
| [学术横向比较协议](academic-baseline-comparison-v1.md) | 公开模型、原生任务、派生 Jev 与交互任务的分层横比 |
| [缓存训练效率协议](context-cached-grpo-efficiency-v1.md) | 工程效率对照的完整计时口径 |
| [历史协议](archive/README.md) | 冻结基线、早期 RL、Span 与延期课题 |
