# 连续口语决策的规模评测

本页登记历史查询回放。现行口径见[多步判决的任务定义](MULTISTEP.md)，旧路径迁移计数见[执行回执试评](ACTION-ONLY.md)。

测试问题是：给定同一句话，harness 查到不同的完整事实时，能否依据模型返回的候选成员概率，走到两个分别正确的动作？源语料提供录音、原标签和请求内容，本项目另外提供可公开执行的服务规约。查询对象、目的地、消息正文等由 harness 绑定。用户发言、候选菜单和第一步预测在两个世界中相同。

## 规模与旧版 STOP 的关系

| 冻结版本 | 评测单位 | 录音 | 规范化文本键 | 适合回答的问题 |
|---|---|---:|---:|---|
| STOP v1 | 有条件的子意图菜单 | 44,834 | 20,670 个来源请求家族 | 根意图不同，是否激活正确的子菜单？ |
| 连续 v3 核心集 | 同一录音的两个环境状态 | 168 | 167 | 在中英文和稀有业务上，两个完整动作路径是否都正确？ |
| 连续规模集 v1 | 同一录音的两个环境状态 | **17,915** | **7,999** | 在不同录音、语义类别和回放状态下，配对路径的正确率是多少？ |

核心集的 168 条全部包含在规模集中。规模集有 35,830 条环境路径，第一轮只有 17,915 份输入。旧 STOP 的 44,834 条路由题中，9,565 条的正确子意图集合非空，35,269 条应返回空集合。新 STOP 适配器按原解析、目标和发言文本筛出 15,860 条录音，其中 8,189 条也属于旧路由题，7,671 条来自旧路由视图以外。合并核心集并按录音去重后，规模集中 STOP 共 15,866 条。SLURP 有 443 条。两个协议均保留，评测分母随协议给出。[STOP 原始数据说明](https://facebookresearch.github.io/spoken_task_oriented_parsing/docs/getting_started/) · [v1 协议](DAG-PROTOCOL.md) · [固定 TEST 收据与重合计数](locks/scale-test-v1.json)

| 原声来源 | 中文测试 | 英文测试 | 证据 |
|---|---:|---:|---|
| STOP | 0 | 15,866 | 逐行匹配官方录音索引、转写、根意图与解析树。[筛选条件](scale_stop.py) |
| SLURP | 0 | 443 | 官方 TEST 的原句、原标和标记为正确的真实录音。[入选原句](scale_slurp.py) |
| CATSLU | 812 | 0 | 仅取官方 TEST 对话的首句，检查导航或点播请求以及归档中的语音成员。[提取程序](scale_zh.py) |
| Audio2Tool | 0 | 728 | 官方测试中的单次设备指令，含同一请求的不同合成音色。[工具与请求索引](scale_audio2tool.py) |
| SpeechFCEval | 35 | 4 | 保留原始正确调用，检查原声请求是否授权相应动作。[中文增补](scale_zh.py) |
| VoiceAgentBench / Contact-Attendant | 0 / 4 | 13 / 2 | 订车、购物篮、来电转接。[核心集来源](CONTINUOUS-V3.md) |
| MAGICDATA / Full-Duplex-Bench v3 | 5 / 0 | 0 / 3 | 点播请求与带显式条件的发言。[来源审查](CONTINUOUS-SOURCES-V3.md) |
| **合计** | **856** | **17,059** | 中文 713 个文本键，英文 7,286 个。 |

## 前一步如何改变动作

下表列出规模版新增的决策类别。每个检查都有两个具体结果。要求用户选择两个已找到的匹配项，是在观察到歧义后采取的动作。无需模型生成缺失参数，去重和计分均基于完整请求。

| 请求和录音数 | 第一步查询 | 第一种观察及后续动作 | 第二种观察及后续动作 |
|---|---|---|---|
| 建闹钟 5,154、建计时器 1,369 | 有无等价的有效设置 | 无 → 创建 | 已有 → 请用户确认是否再建 |
| 删闹钟 633、删提醒 1,148、删计时器 118 | 查发布方标注的目标描述 | 唯一匹配 → 删除 | 两项都匹配 → 请用户选择删除对象 |
| 发消息 2,594 | 查询指定收件人 | 唯一 → 发送 | 匹配两名联系人 → 请用户选择 |
| 安装应用 104 | 查本地安装状态 | 未安装 → 安装 | 指定版本已安装 → 保留并告知 |
| 重启设备 230 | 查能否安全重启 | 可重启 → 重启 | 正在执行不可中断的更新 → 延后 |
| 启动清扫 138 | 查电量与设备就绪状态 | 可用 → 清扫 | 电量不足且可回充 → 先回充 |
| 网络测速 52 | 查连接是否计费 | 不计费 → 启动测速 | 按流量计费 → 先征求同意 |

其余 20 种动作规则沿用核心集定义，覆盖导航、提醒、点播、录音通话、日程取消及阈值决策等。总计 30 种规则，难度 4 有 17,914 条，难度 5 有 1 条。17,912 条采用本项目公布的业务规则补充状态，另 3 条在原始发言或原标中就给出了条件或备用动作。一次状态查询后选择终局是串行决策，同时查车源和价格属于并行检查后汇合，通勤题另有依赖于查房结果的第三轮。单例只能支持案例分析。[逐类核心规则](CONTINUOUS-V3.md) · [完整双语动作与状态](decision_rules_scale.py)

## 测试先锁及独立训练

规模 TEST 先在提交 `f0d984b` 冻结，随后使用官方 TRAIN 构建训练清单。其哈希与所属 TEST 哈希一同登记。训练 20,877 条录音，18,832 个文本键，含 STOP 20,616、CATSLU 170、SLURP 55、Contact-Attendant 30 和 Timers and Such 6。最后一项来自官方真人朗读训练分区，每种入选表述最多一段。参与规模版训练时应使用本版清单；核心集的 605 条中仅 396 条通过扩大后的 TEST 隔离条件。[TRAIN 收据](locks/scale-train-v1.json) · [训练投影及排重](scale_training.py) · [Timers and Such 官方录音及标注](https://zenodo.org/records/4623772)

| 分母 | TRAIN | TEST | 训练／测试 |
|---|---:|---:|---:|
| 全部录音 | 20,877 | 17,915 | 1.17∶1 |
| 全部规范化文本键 | 18,832 | 7,999 | 2.35∶1 |
| 中文录音 | 194 | 856 | 0.23∶1 |
| 英文录音 | 20,683 | 17,059 | 1.21∶1 |

逐录音定位、已知音频哈希、规范化文本、可计算模板、来源家族及来源内已知说话人的跨分区交集均为零。测试有 16,729 条、训练有 20,786 条缺说话人身份，大多来自 STOP。身份未知和跨来源身份均无法证明隔离。哈希检查限已有逐录音哈希；STOP 保留官方原始归档及成员索引，未把整个约 51 GB 的音频归档逐条试听或验哈希。训练覆盖 30 种规则中的 17 种，应分别报告有训练与零样本规则。

## 如何报告成绩

主表并报同一录音在两种状态下整条路径均正确的比例、每种规范化文本等权的比例、每种规则等权的比例。按语言、来源、规则和证据类型给出分母；STOP 占测试录音的 88.6%，单报总体均值难以判断中文和稀有业务。文本键按语种、Unicode 规范化、大小写及字母数字内容计算，仍可能包含近义表达与相同动作模板。三个 FDB 键使用来源情境摘要。

比较两个系统时，应在同一冻结题单上计算逐录音配对差，先在同一文本内取平均，再按文本等权估计差值。比较程序给出按文本聚合的正态近似区间和正、负、相同的组数。小切片、说话人重复、服务规则复用和非随机抽样均限制区间解释。若只关心准确率，在独立随机二项样本、最不利正确率 50% 的近似下，10,000 个样本的 95% 半宽约 0.98 个百分点，7,999 个约 1.10 个百分点。1 万并非统计显著性的通用门槛。研究设计应先规定想分辨的差值、目标人群和抽样单位。[样本量与估计精度推导](https://online.stat.psu.edu/stat506/Lesson02)

## 重建与复评

先完成[基础包和核心集构建](README.md)。以下命令从仓库根目录运行；公开仓库保留定位和校验信息，原声从各发布方按其条款下载。模型侧只接收解码的语音、规约、当前历史与候选。文件名、定位符、原标和参考文本供 harness 装载审计。

```shell
python datasets/scale_data.py test --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/scale_data.py train --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/scale_data.py audit --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/spoken-v1/continuous-scale-v1/test.jsonl.gz --out .local/scale-test-audio
python datasets/state_eval.py train --population scale --data .local/spoken-v1 --out .local/train-scale.jsonl
python datasets/state_eval.py export --population scale --data .local/spoken-v1 --out .local/round1.jsonl
python datasets/state_eval.py export --population scale --data .local/spoken-v1 --predictions .local/p1.jsonl --out .local/round2.jsonl
python datasets/state_eval.py export --population scale --data .local/spoken-v1 --predictions .local/p1.jsonl .local/p2.jsonl --out .local/round3.jsonl
python datasets/state_eval.py score --population scale --data .local/spoken-v1 --predictions .local/p1.jsonl .local/p2.jsonl .local/p3.jsonl --out .local/result-a.json --units .local/units-a.jsonl
python datasets/scale_compare.py --data .local/spoken-v1 --a .local/units-a.jsonl --b .local/units-b.jsonl --out .local/paired.json
```

若每个文本只测一次，导出、评分及比较均加 `--population scale-text`，共 7,999 条录音代表。全录音协议可从同一文本的多段录音了解声学变化的影响。两种协议的分数应标明口径。确定性合约检查已回放全部 17,915 道题的参考路径；本次未运行模型实验。
