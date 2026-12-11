# Spoken JEV · 连续决策 v3

本页记录旧查询回放的 168 条核心测试与 605 条配套训练。扩充后的 17,915 条录音已另行冻结，见[连续决策规模版](CONTINUOUS-SCALE.md)。另行取得 SLURP 官方完整语音归档后，对核心集中 47 条测试和 195 条训练的 FLAC 成员计算了哈希，已检查两组间音频字节无重合。

同一条用户发言保持不变，harness 接到两个不同、完整的业务结果。若用户目标和公开规约要求不同的下一步动作，这条发言就可以构成连续决策题。每轮模型只返回候选动作的成员概率。harness 以 ≥0.5 接收动作、查询状态并负责绑定执行参数。查到零辆车或明确禁止录音都是完整的判决依据。模型选错要查的事项算决策错误。运行器漏掉已经选中的检查结果属于数据故障。

## 锁定的测试

**168 条来源录音，中文 61、英文 107，产生 336 条配对路径。** 覆盖 9 个语音来源、20 种具体动作规则。第一轮固定菜单，两个世界共享一份预测。167 条为两轮，1 条为三轮。每种车况、每个检查或同一时刻的并行规约均不另算录音。与 v2 共用的 7 条已计入 168 条。v2 的 6 条询价稳定性对照沿用旧协议、单独评分。两条来自不同来源的录音都说“导航回家”，按录音报 168 条，按规范化文字键报 167 种，其中 3 个 FDB 键是来源情境摘要。[锁定收据与题号](locks/state-test-v3.json) · [v2 稳定性对照](CONTINUOUS.md)

| 来源 | 中文 | 英文 | 使用范围 |
|---|---:|---:|---|
| SLURP | 0 | 47 | 来源 TEST 的合法意图和录音，核对原句后只选一个录音版本。[发布方](https://github.com/pswietojanski/slurp) |
| STOP | 0 | 34 | 官方 held-in TEST 的原语义树、录音位置和文本，按独立发言选择。[发布方](https://facebookresearch.github.io/spoken_task_oriented_parsing/docs/getting_started/) |
| CATSLU | 25 | 0 | 官方地图 TEST 的首句，要求有明确导航操作和终点。按不同说法限额。[挑战赛的 TEST 与 TRAIN 下载](https://sites.google.com/view/catslu/home/) |
| SpeechFCEval | 27 | 4 | 发行方的函数调用评测材料。通用加载器虽标记为 train，所有题只作评测。[发布方](https://huggingface.co/datasets/FunAudioLLM/SpeechFCEval) |
| Audio2Tool | 0 | 4 | 官方单次设备指令，选不同导航发言。[发布方](https://huggingface.co/datasets/RVtech/Audio2Tool) |
| VoiceAgentBench | 0 | 13 | 7 条原出行试评和 6 条要求把指定食品加入购物篮的请求。[发布方](https://huggingface.co/datasets/krutrim-ai-labs/VoiceAgentBench) |
| Contact-Attendant | 4 | 2 | 官方 TEST 的明确转接请求。剔除与完整官方 TRAIN 相同的请求家族，每个保留模板、联系人各不重复。[发布方](https://huggingface.co/datasets/Luigi/contact-attendant-zhtw) |
| MAGICDATA | 5 | 0 | 普通话 TEST 的真人点播请求，同一说话人。原声是用户说话，评测只读语音指令。[发布方](https://www.openslr.org/68/) |
| Full-Duplex-Bench v3 | 0 | 3 | 英语真人原声与同目录原标。用户给出条件或备用动作，两种阈值回放由本项目设定。[发布方](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v3) |

### 前一步的什么结果会改变动作

| 类别与测试数（中／英） | harness 查询什么 | 结果一 → 正确动作 | 结果二 → 正确动作 |
|---|---|---|---|
| 导航 27／8 | 指定路线是否可通行 | 可达 → 启动导航 | 路线封闭且有替代 → 提议改道，等待同意 |
| 对外拨号 8／0、来电转接 4／2 | 查目录，保留发言中的呼叫方向 | 唯一可接通 → 分别拨出或转接 | 两个不同部门的同名人均匹配 → 请用户选择 |
| 指定录音的通话 5／0 | 录音许可 | 已允许 → 拨号并开启录音 | 明确禁录 → 先问是否接受不录音通话 |
| 人、物或服务的预订 1／4 | 指定资源是否可订 | 可订 → 确认原请求 | 已订满且有替代 → 让用户选择，避免擅自替订 |
| 电源开启 0／7、关闭 0／9 | 设备实际开关状态 | 已开 → 要开则保持，要关则关闭 | 已关 → 要开则开启，要关则保持 |
| 暂停、恢复计时各 0／10 | 指定计时器是否正在运行 | 运行中 → 按发言暂停或保持 | 已暂停 → 按发言保持或恢复 |
| 取消日程 0／15 | 查匹配的可编辑日程 | 唯一 → 取消 | 两个不同日程都匹配 → 问用户取消哪一个 |
| 创建提醒 10／0 | 查等价的有效提醒 | 尚无 → 创建 | 已经有相同条件、相同内容的提醒 → 保留并告知 |
| 点餐 0／8、加入购物篮 0／6 | 全部指定餐品能否供应 | 齐全 → 分别提交订单或仅加购物篮 | 有品项售罄 → 征求替代意见 |
| 点播作品 6／10 | 查询所点作品的播放权 | 有完整播放权 → 播放原作 | 仅有试听权 → 先询问是否试听 |
| 查车源 0／3、同时问价查车 0／1、订车 0／11 | 查车源，后两类并行查价 | 有车 → 依发言报有车、同时报价，或订车 | 无车 → 报无车；同时问价的仍须报价 |
| 咖啡机 0／1 | 查指定商品价格 | 49 美元 → 加购物车 | 51 美元 → 改查先前订单 |
| 航班 0／1 | 查指定航线、日期的票价 | 299 美元 → 订票 | 301 美元 → 改为更新证件 |
| 租房通勤 0／1 | 先查匹配公寓，再查该房源的通勤时间 | 14 分钟 → 保留筛选并结束 | 16 分钟 → 调整搜索筛选 |

**证据分层。** 最后三行的条件或备用动作能追到发言和作者标注。其余 165 条采用本项目公布的服务规约，原标签支持请求目标，运行器提供配对状态和后续动作。例如 SLURP 原标可以证明用户要删日程；原库没有记录查询后到底出现了几个匹配。两类结果分别报告。20 种动作规则有多项共享同一个环境查询，这使“意图相同、状态不同”和“状态相同、意图不同”都能检验。单例只作案例证据。[动作及中英文语义规约](decision_rules_v3.py) · [来源审查与暂缓原因](CONTINUOUS-SOURCES-V3.md)

### STOP 与 SLURP 的划界

SLURP 的场景／动作合法配对和 STOP 的根意图、同轮可判的子意图都继续用于 A 组。给 STOP 解析树每一层安排一轮提示，不会自动产生新的行动依据。v3 只在一个明确的服务场景中重用同一发言。例如 STOP 的“暂停我的计时器”原标支持暂停意图，harness 读出当前运行状态后，才能决定发送暂停动作还是告知已暂停。SLURP 的“取消我的牙医预约”要先看有一个还是多个日程匹配。两组若复用同一录音，可以分别报端点，合计独立语音规模时按定位符去重。[STOP 官方 manifest 规约](https://facebookresearch.github.io/spoken_task_oriented_parsing/docs/getting_started/) · [SLURP 官方原标](https://github.com/pswietojanski/slurp)

## 构建、下载与复评

### 独立训练集

锁定后的训练集有 **605 条**，其中中文 163，英文 442。训练／测试比为 **3.60∶1**，中文 **2.67∶1**、英文 **4.13∶1**。中文包含 18 条中文语境夹英文姓名或开场白的转接请求。若仅数来源标为纯中文的 145 条，比例为 **2.38∶1**。比例以原声请求计算。[独立 TRAIN 收据](locks/state-train-v3.json)

| 训练来源 | 中文 | 英文 | 训练监督 |
|---|---:|---:|---|
| SLURP 官方真实语音 TRAIN | 0 | 195 | 电源、日程、提醒、订车、点餐、点播。检查原标与语义表达，选用来源标记正确且 WER 为零的录音 |
| STOP 官方 held-in TRAIN | 0 | 241 | 导航、计时器控制及点播。只取授权明确的单次行动请求，原树供审计 |
| CATSLU 官方 TRAIN | 139 | 0 | 导航 67、指定作品播放 72。逐行核对首轮原标、音频成员和可解码的 PCM，排除官方 DEV／TEST 重合 |
| Contact-Attendant 官方 TRAIN | 24 | 6 | 30 个不同联系人和发言家族。20 条原对话实际走到歧义澄清，10 条走到唯一匹配后转接，另一种目录状态由协议派生 |

| 冻结规则 | 训练中文 | 训练英文 |
|---|---:|---:|
| 导航、点播 | 67、72 | 25、97 |
| 来电转接 | 24 | 6 |
| 开、关电源 | 0、0 | 16、42 |
| 暂停、恢复计时 | 0、0 | 72、72 |
| 删除日程、创建提醒 | 0、0 | 29、40 |
| 订车、提交餐单 | 0、0 | 23、20 |

训练覆盖测试的 20 种动作规则中的 11 种。另 9 种为零样本规则，包括三个 FDB 原生条件题、指名拨号、录音通话、预订、购物篮加菜、仅查车源及同时问价查车。这些类单列迁移成绩。训练有 575 条以公布的服务策略构造两种状态，30 条保留一个来源实际观察过的后续动作。没有从测试录音、测试转写或其改写补训练。

训练按“语种 × 具体动作规则 × 来源”设上限 72，每种模板最多 3 条，轮转来源可核实的说话人，唯一原声、来源家族和规范化文本各计一次。Contact 还排除了完整官方测试的请求家族和测试音色。数据卡不把同一语义任务的多份规约单独算训练样本。联合 A、B 训练应按音频定位再去重。

按定位符与基础包直接交叉核对，168 条 B 测试中有 **113 条**也在基础测试，605 条 B 训练中有 **571 条**也在基础训练。新增的是这些发言的状态和行动监督。B 测试与基础训练、B 训练与基础测试的音频定位交集均为零。两组同分区合并后共有 124,587 个测试录音定位、245,577 个训练录音定位。v2、v3 的菜单大小不同，原 7 条可以复算 v2 结果，不应跨版本直接比较两组分数。

| 交叉核查项 | TEST 不同值 | TRAIN 不同值 | 交集 |
|---|---:|---:|---:|
| 音频定位符 | 168 | 605 | 0 |
| 有逐录音 SHA-256 的已知哈希 | 87 | 169 | 0 |
| 规范化文本键 | 167 | 605 | 0 |
| 可重算模板键 | 159 | 530 | 0 |
| 来源内请求家族 | 168 | 605 | 0 |
| 来源内已知说话人／合成音色 | 47 | 71 | 0 |

TEST 有 102 条、TRAIN 有 380 条说话人未知。来源间不能凭同名或 ID 不同断定真人身份。模板键可遮盖 SLURP 和 CATSLU 的已标实体、复用 Contact 的模板；其他来源主要靠文本规范化，语义近义改写仍可能跨分区。SLURP、STOP 的冻结行保留官方归档和成员定位，归档大小分别约 3.92 GB、51.03 GB。下载器可生成本地逐音频校验索引。表中哈希覆盖以冻结行内可核查的哈希为准。仓库仅分发代码、必要来源定位和规则，音频按各发布方条款从原始来源获取。

### 命令

先按[仓库入口](README.md)重建基础包，以下命令从仓库根目录执行。冻结 TEST 的提交为 `63f15d5`。构建 TRAIN 前必须通过本地 TEST 内容校验，训练收据引用该测试哈希。盲输入只传原声、同一套公开策略、当前历史和候选动作。目录、源 ID、参考转写、原始调用及标签供装载器和审计使用。

```shell
python datasets/state_data.py test --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/state_data.py train --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/state_data.py audit --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/spoken-v1/continuous-v3/test.jsonl.gz --out .local/continuous-test-audio
python datasets/state_eval.py train --population core --data .local/spoken-v1 --out .local/train-nodes.jsonl
python datasets/state_eval.py export --population core --data .local/spoken-v1 --out .local/r1.jsonl
python datasets/state_eval.py export --population core --data .local/spoken-v1 --predictions .local/p1.jsonl --out .local/r2.jsonl
python datasets/state_eval.py export --population core --data .local/spoken-v1 --predictions .local/p1.jsonl .local/p2.jsonl --out .local/r3.jsonl
python datasets/state_eval.py score --population core --data .local/spoken-v1 --predictions .local/p1.jsonl .local/p2.jsonl .local/p3.jsonl --out .local/score.json
python datasets/test_state_v3.py
```

每条提交为 `{"id":"…","probabilities":{…}}`，必须给当轮全部候选以有限概率。若没有第三轮请求，对应预测文件为空。harness 只披露实际选择的检查所得的结果。两种世界在当前观察相同时只发一行，不能通过题序预知世界。训练导出器把同一发言、相同可见历史下的监督去重，按录音成组。实际调用、收费、播放和拨号均由离线状态记录代替。

主指标为**同一请求的两种情境下，整条决策路径均完全正确的比例**。附报每条路径全对率、首轮全对率、每种规则等权的宏平均、语言、来源及证据类型。成员 Brier 按到达正确前缀的节点统计，报告每轮的情境节点分母。一次把完整计划写对不足以通过固定动作的双情境评分。检验去除音频或隐藏状态的对照时，仍用同一题单、菜单、压平后的两个相反终局和同一阈值。系统超时处理须在结果旁披露，评分器拒收缺题和多余题。

沿用 1–5 结构难度标记，两轮且前序结果改变终局记 4，先查房源、再查通勤、最后决策记 5。级别不表示实际模型错误率。本次只核验数据，并用构造概率检查评分器。
