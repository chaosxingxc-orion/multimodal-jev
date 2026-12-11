# 多步口语动作判决

一次发言可以授权一连串动作。多步组评估的是：harness 作出前一个决定后，已经选中的分支或该动作的执行结果，是否改变下一步该采取的动作？模型为候选动作输出成员概率，harness 按冻结规则决定和推进。业务实体、地址、编号、数量等执行参数由 harness 绑定。本阶段移除知识检索、状态查询、询价、查库存、地理编码和查工具的步骤。单次读取已有上下文后选一个动作只算一次判决。

## SLURP 与旧版 26 条并行题

SLURP 的同一发言带场景、动作、实体类型与词面值。并行判定场景、动作和槽位后，harness 可以一次组合出完整语义帧。把相容标签拼接、取最高分或汇总指标都不增加决策轮数。若未来把并行决定纳入多步组，需给出前项选择改变后续行动的可核查证据；串行、并行、先并行再汇合按实际依赖边登记。[SLURP 官方标注示例](https://github.com/pswietojanski/slurp)

| 旧版测试来源 | 数量 | 原标及本项目曾加入的步骤 |
|---|---:|---|
| SLURP | 22 段英文录音，9 个原句 ID | 原生意图为 `transport_taxi`。查价、查车源和两个模拟结果由旧版服务规则添加。 |
| VoiceAgentBench | 4 段英文录音 | 3 道订车、1 道同时问价及车源。原标包含相关工具，两个查询的并行安排与配对情境来自旧回放。 |

这 26 条的回放固定报价结果，只有车源结果变化。逐条核查旧规模集的 17,915 条 TEST 和 20,877 条 TRAIN，删去全部查询轮次后，每条至多剩一个终局动作决策。因此旧路径直接符合新口径的数量均为零。旧录音仍可用于其原始任务；旧版路径和发布收据可按历史协议复算。[逐条来源和旧路径审计](locks/action-only-legacy-audit.json) · [历史规则](decision_rules_v3.py)

### 交给单步组的联合评测口径

意图按 SLURP 的 `scenario/action` 判定；若还能预测每个实体的类型和实际词面值，harness 可以联合评分。并报意图准确率或 macro-F1、官方实体 SLU-F1、整帧完全正确率。官方 SLU-F1 用词级和字符级距离给实体填充值计分；整帧完全正确率要求意图及全部类型和值都正确。[SLURP 论文 §§3–4](https://aclanthology.org/2020.emnlp-main.588.pdf)

要单列“意图＋槽值”的联合 F1，可为每条录音各记一项意图，再为每次实体出现记一项 `(意图, 槽类型, 槽值)`。在同一录音内按多重集精确匹配，累计 TP、FP、FN 后计算 micro-F1。错意图使其关联的槽事实无法匹配；无槽句仍有意图项，多槽句贡献更多事实。整帧完全正确率则每句等权。这是供投稿组冻结的新指标。现有 SLURP 单步读出只交意图概率，槽类型存在性也不足以还原槽值。要评语音端到端，槽值候选应在真实推理时可得，漏掉的金标值计 FN；只在金标提供的槽值候选上选对，可另报候选内判决成绩。

## 四条独立的无查询测试原声

从 VoiceAgentBench 英语顺序调用的官方评测记录投影出 4 条单次发言。原语音、原始调用标注和官方给定信息按引用保留。公开规则给出两种执行回执：“上一项修改已生效”或“被拒绝且未改变状态”。前者允许继续执行依赖动作，后者终止余下修改并告知未完成。正向动作及顺序可追溯到发言和官方调用；拒绝回执和停止规则由本项目构造。每题的所有分支使用同一段原声。

| 官方编号 | 成功路径 | 哪一步会改变下一动作 |
|---|---|---|
| 9 | 加入定制三明治 → 发起结账 | 加购被拒则停止，以免结算缺少指定商品的购物篮 |
| 12、29 | 清空购物篮 → 加入所点商品 | 清空被拒则停止，以免新商品与原篮中商品混在一起。12 的发言还明确要求先清空 |
| 24 | 清空购物篮 → 加入定制汉堡 → 发起结账 | 清空被拒时不加购；加购被拒时不结账。两处失败都要告知未完成 |

4 条都属于英文餐饮服务。3 条的成功路径有两次动作判决，1 条有三次；共 9 条回放路径。只有串行样例。四个官方 WAV 均通过 SHA-256 校验并可解码，说话人身份未知。无独立 TRAIN、无中文样本、无真实失败日志，所得结果适于逐题核验。固定失败时停止的策略也容易记忆，应分开看成功路径动作与整题分数。源库的普通并列点单和仅靠上一步返回商品 ID 的调用没有纳入。[官方原始清单](https://huggingface.co/datasets/krutrim-ai-labs/VoiceAgentBench/blob/5ec6b7fcdaf25a1ffd5f538214d91dcf653c9ea4/data/seqdep_tool_data/english/seqdep_tool_english.json) · [本版测试收据](locks/action-only-v1.json)

## 复建与评测

以下命令从仓库根目录执行。第一条只需固定的官方元数据，可独立构建。原声通过第二条按发布方引用下载。模型接收解码语音、固定菜单、公开规则、已执行的动作及其回执；原标和转写只用于审计。提交每行含 `id` 和覆盖全部候选的 `probabilities`。

```shell
python datasets/action_only.py build --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/spoken-v1/action-only-v1/test.jsonl.gz --out .local/action-audio
python datasets/state_eval.py export --data .local/spoken-v1 --out .local/r1.jsonl
python datasets/state_eval.py export --data .local/spoken-v1 --predictions .local/p1.jsonl --out .local/r2.jsonl
python datasets/state_eval.py export --data .local/spoken-v1 --predictions .local/p1.jsonl .local/p2.jsonl --out .local/r3.jsonl
python datasets/state_eval.py score --data .local/spoken-v1 --predictions .local/p1.jsonl .local/p2.jsonl .local/p3.jsonl --out .local/score.json
```

评分器按 ≥0.5 接收动作，在该步要求的动作集合上做精确匹配。可见历史相同的分支共用一份提交，走错的分支记失败并截断，不补正确动作。先按每段录音所有回放路径均全对计主指标，再报逐路径全对率及每轮到达节点数、动作正确率、成员 Brier。可通过 `action_only.py audit-legacy --data .local/spoken-v1` 对已构建的历史规模集复核迁移计数。
