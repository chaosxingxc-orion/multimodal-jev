# v1 冻结分组 · 单步评测与 STOP 条件路由

当前任务使用 [v2 平铺判决与连续判决](CONTINUOUS.md)。下表是 v1 的分母与复现说明。

**分组单位是一条冻结测试记录和交给 harness 的任务。** 如果初始时刻就能提出全部语义问题，属于单步组 A。一个 Choice 或一组可并行的成员判断都只需一轮证据。如果下一项判决能否提出、采用哪条规约或如何解释，取决于前一项判决的结果，属于依赖 DAG 组 B。分组按任务预先冻结。预测错误造成提前结束，仍回到该题原有分母评分。1–5 级、候选数量和模型实际调用次数继续作描述变量。[决策图定义](DECISION-GRAPHS.md)

## 两组主测试如何组成

| 组别 | 来源和任务 | 冻结记录数 | 研究问题 |
|---|---|---:|---|
| A · Choice | SLURP 主意图 13,078，STOP 根意图 30,676 | 43,754 | 一次给定候选后，harness 能否根据概率选对唯一答案？ |
| A · Select | Audio2Tool 工具名集合 27,518，SpeechFCEval 工具名集合 1,252，AISHELL-NER 实体类型存在性 7,176 | 35,946 | 在合法答案可空、可单、可多时，一组成员概率能否支持可靠的接收集合？ |
| **A 合计** | 中文 8,047，英文 71,653 | **79,700** | 两个端点分别报告 |
| **B · 依赖 DAG** | STOP 英文，父意图 Choice → 只在所选父类下作子意图 Select | **44,834** | 上游误差如何影响可查询的下游任务及最终路由？ |

从原生测试的 124,534 条出发，优先将符合已锁分支规约的 STOP 记录分配给 B，再把其余记录分给 A。STOP 根意图原视图 75,510 条由此分为 44,834 和 30,676。后者包含父类缺少两项训练子候选的 30,665 条，以及子标记超出训练菜单的 11 条，其根标签仍有效。A 的 STOP 因此代表一个条件子集。两组交叉源记录 ID 为 0，交叉语音定位符为 0。仍有 5 个相同的来源请求家族键跨组，在 STOP 中它由归一文本生成。统计独立性不能由题号互斥直接推出。A、B 的结果分别报告。[冻结收据](locks/tracks-v1.json)

| 保留的对照或诊断 | 用法 |
|---|---|
| 原 STOP 根意图 75,510 | 按原协议报告全量根意图，或与 B 在同一录音上作根节点诊断。A 的 30,676 条残余人口不能代填全量分数 |
| MMSU 全量 5,000、语义专题 698 | 保留问题、候选顺序、原音频、时长和原答案。全量含语音主任务范围外的题，专题单报。AudioJev 论文中的短音频为 3,931 题，Qwen-Audio-Jev 的全量位置审计为 5,000 题。只有协议和题单一致时才做同题横比。[AudioJev 附录 C/D](https://arxiv.org/html/2610.01293v1) · [Qwen-Audio-Jev §4](https://arxiv.org/html/2610.21614v4) |
| Audio2Tool 改口 516、SLURP 菜单回放 13,078 | 都可在单轮语义证据上完成，作为 A 的附加诊断。前者复用工具录音，后者从同一份成员分数读出两个范围。二者不再增加主测试人口 |

## A 组怎样验证 Select 的贡献

AudioJev 报告菜单 Choice 与顺序稳定性，Qwen-Audio-Jev 还报告单个二元 Noul 的阈值和概率误差。在两文公开结果中，未见“同一发言逐类判 PER／LOC／ORG → harness 返回类型集合”的独立评分。本文将其列为新增 Select 端点，评估各项概率与集合动作，每类支持数、集合全对率和空集误接率均有明确分母。2INER 已在文本 NER 中用过句子级类型提取。原论文既有分和两模型在此端点的适配复测分分别列示。[两篇论文的证据与类型投影](RELATED-WORK.md) · [AudioJev](https://arxiv.org/html/2610.01293v1) · [Qwen-Audio-Jev](https://arxiv.org/html/2610.21614v4)

| 比较条件 | 输入与概率 | 报告什么 |
|---|---|---|
| 原生 Choice | 相同录音、问题、完整候选及顺序。注明菜单归一分布或单项成员打分 | Top-1。菜单概率报告分类 Brier，有穷尽金标的成员概率报告逐项 Brier。不同论文采用的 SLURP 菜单规模也要对齐 |
| 单步 Select | 固定候选与提示模板。Qwen 可逐规约取 Noul。仅有 Choice 接口的模型可逐规约作“成立／不成立”的二选一，报告为适配结果。两者均记录提示、顺序和语义查询数 | 在相同 harness、相同阈值下报告集合全对、micro-F1、成员 Brier、误接率与漏接率。按语言、来源和真项数报告分母。整表 softmax 的各项不能直接当作成员概率 |
| 策略效果 | 固定同一份成员概率，先给参考阈值 0.5 的动作，再回放预登记的成本策略 | 区分模型证据与策略收益。如果另设转交，列自动处置覆盖率、已处置错误率及失败数。阈值和校准只在获准源域 TRAIN 的留出部分拟定 |

35,946 条 Select 中，**4,800 条为空，26,277 条单真，4,869 条多真**。所有原生空集来自中文实体任务。工具视图可以检验多选与漏选，对“没有任何合适工具时应拒接”的原生证据目前为空。SLURP 删菜单回放另外列示。这里的未成立项是完整原标对当前规约给出的监督。

## 复现入口

新版 `build.py` 自动生成 `tracks-v1/`。已有冻结构建用以下命令生成或核验相同文件。每个分片保留录音引用、上游原标签、公开上下文、菜单引用以及说话人／家族元数据。金标只在训练和评分端读取。

```shell
python datasets/tracks.py --data .local/spoken-v1
python datasets/tracks.py --data .local/spoken-v1 --check
python datasets/evaluate.py export --data .local/spoken-v1 --track single-step --view stop-choice --out .local/a-stop.jsonl
python datasets/evaluate.py score --data .local/spoken-v1 --track single-step --view entity-select --evidence membership --predictions .local/entity-pred.jsonl --out .local/a-entity-score.json
```

`--track single-step` 和 `--track dag` 使用各自主测试分母。省略 `--track` 沿用原视图，可复现官方人口及附加诊断。原生两组逐条清单为 `tracks-v1/single-step-test.jsonl.gz` 与 `tracks-v1/dag-test.jsonl.gz`。依赖组另有训练、开发、实际路由与正确父节点诊断入口。[B 组独立评测与训练协议](DAG-PROTOCOL.md)
