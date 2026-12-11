# 中英文单次发言业务执行链 TRAIN v1

本次从两个公开来源的作者训练分区纳入 **5 段合成语音**，英语 3 段、普通话 2 段。两次实际写入或设备操作各作一次 Choice，状态改变之后，harness 再选择下一动作。3 段属于创建或启用前置对象，2 段属于用户明确要求的同对象复原。每段都保留官方监督、固定版本的音频定位及 SHA-256。来源没有提供真实服务拒绝日志，本项目另行定义可复算的成功与拒绝回放。[训练锁](locks/serial-execution-train-v1.json)

| 原始 TRAIN 题 | 应完成的业务动作 | 什么会改变下一步 |
|---|---|---|
| SpokenFC 157，英语 | 创建名为 Gym 的 7 点闹钟 → 把该闹钟改至 8 点 | 创建成功才有这次请求所指的新闹钟。第一次写入被拒则停止并报告，避免修改其他闹钟。 |
| SpokenFC 316，英语 | 创建酒店预订 → 修改该预订的入住日 | 原调用的酒店、城市和原入住日共同指向刚创建的订单。预订被拒时没有该订单可改。官方轨迹开头的酒店查询作为已完成的准备工作，harness 绑定对象，该查询不占决策步。 |
| MAC-SLU 18772，普通话 | 打开车内摄像头 → 开始录像 | 以摄像头关闭为初态，启用成功后允许录像，拒绝后停止。源方两个语义标注分别给出开启摄像头和开始录制。 |
| SpokenFC 237，英语，复原 | 删除指定联系人邮箱 → 给同一人加回同一地址 | 删除成功才需要恢复。删除被拒且状态未变时，原地址仍在，停止并报告。回放明确同一联系人的邮箱按集合保存。 |
| MAC-SLU 18074，普通话，复原 | 打开车窗 → 关闭该窗 | 语音明确要求先开后关。初态为关闭，开启被拒时没有已开启的车窗需要关闭。只检查最终“窗已关”会误奖完全没有操作的策略。 |

英文三题来自 SpokenFC 的单轮多意图 Level 2。构建器逐行核对原始调用、正向反馈、处理版监督和 WAV。中文两题的原标是分句及语义元组，动作 ID 和执行状态由本项目映射。两种来源的负回执、正确停止策略和链级奖励均属项目派生。五条语音都是来源方生成的 TTS。[SpokenFC 来源与许可，CC BY-NC 4.0](https://github.com/QwenAudio/FunResearch/tree/f0b370f3876d95bdc7bdc3186c6fec16011f6057/SpokenFC) · [MAC-SLU 来源与许可，Apache-2.0](https://huggingface.co/datasets/Gatsby1984/MAC_SLU/tree/a6ff836e735de975451dfccefa33237d9dd7f2b5) · [MAC-SLU 论文](https://arxiv.org/abs/2512.01603)

## 整链回报与训练

同一条训练语音有三种可达情形。记两个业务动作为 A、B，S 为「停止并报告未完成」。

| 受控情形 | 获得整链奖励 1 的动作序列 | 实际业务办成 |
|---|---|---|
| 两次写入都生效 | A → B | 是 |
| A 被拒，状态未变 | A → S | 否 |
| A 生效，B 被拒且未改变状态 | A → B → S | 否 |

任一步越过前置条件、选错、重复执行或过早停止，本条轨迹在该步终止，奖励为 0。harness 隐藏下一参考动作和未来回执。训练策略可以在当前统一候选菜单上采样动作，评测策略可取 Top-1。本版每个语言使用相同的 11 个语义动作 ID，只有描述语言不同。每步供给原声、公开规约、允许的上下文和已执行的动作及回执。错动作分支可以计算轨迹失败，不另行编造其执行后果或恢复标签。[训练构建及 rollout 接口](serial_execution_train.py) · [奖励验算](test_serial_execution_train.py)

按原始请求计训练量为 5，按受控情形计为 15。采样时可先等概率抽请求，再分别抽取成功和拒绝情形。训练报告分开给出成功路径、正确停止和业务实际办成比例。单报拒绝分支容易高估学到的能力，本版所有拒绝均遵循同一种停止策略。等权的两组业务分别为前置创建／启用、按序复原时，应同时给出各组的请求数。

## 来源取舍与测试隔离

| 核查项 | 结果 |
|---|---|
| SpokenFC | 扫描 Level 2 官方 TRAIN 的 817 条，核对三个入选请求的原始有序调用及处理后的独立音轨。打车题的创建回执未给出与修改调用相同的订单 ID，暂不收。Level 3 的补参对话不补入本轮。原工作按函数、键、值匹配的奖励适用于原任务，本版按动作顺序和分支终态另算。[源数据格式](https://github.com/QwenAudio/FunResearch/tree/f0b370f3876d95bdc7bdc3186c6fec16011f6057/SpokenFC/data) · [原奖励实现](https://github.com/QwenAudio/FunResearch/blob/f0b370f3876d95bdc7bdc3186c6fec16011f6057/SpokenFC/project/plugins/sfc_reward.py#L1467-L1499) |
| MAC-SLU | 核查官方 TRAIN 的 18,000 行。导航和收藏同一地址、播放和收藏同一首歌允许分别完成。打开空调再调风量依赖车型是否允许预设风量。上述样本留作复议。只凭出现“然后”、共有实体或需要两个参数，均不能推出执行依赖。[固定版作者标注](https://huggingface.co/datasets/Gatsby1984/MAC_SLU/tree/a6ff836e735de975451dfccefa33237d9dd7f2b5/label) |
| SLURP 与已有工具基准 | SLURP 2689 的确认订单后发确认信息、8448 的创建预约后设提醒值得保留。当前基础 TRAIN 中这两句的真人录音均有已知说话人出现在原 DEV／TEST，暂不并入此版本。VoiceAgentBench 的 4 段受控业务原声、Audio2Tool 和 SpeechFCEval 的已用题继续留在评测侧。[SLURP 固定训练源](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/dataset/slurp/train.jsonl) · [已有业务测试](ACTION-ONLY.md) |
| 其他新查来源 | LiquidAI AudioFC 发布的依赖调用属 TEST。OmniAgentBench 的 embodiedbench 子集也全部用于测试。CubixAI voice-agent-sft-v1 提供文本。EmiliaDuplex-Compact 已抽查的工具记录尚未核实有可绑定的两次业务写操作及终态。以上来源均未计数。[LiquidAI 数据卡](https://huggingface.co/datasets/LiquidAI/audio-fc) · [OmniAgentBench 子集说明](https://huggingface.co/datasets/omniagentbenchspeech/OmniAgentBench/blob/48ea9caec4e48c78fdf5e35a6a159b9d7efdf9bb/embodiedbench/README.md) · [CubixAI 数据卡](https://huggingface.co/datasets/CubixAI/voice-agent-sft-v1) · [EmiliaDuplex-Compact](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex-Compact) |
| 有执行证据的客服来源 | Fluid Concepts ToolTalk 公开样例有分轨人声、工具调用和数据库写入，但样例条款限定用途，训练需另行约定。OpenVoiceCS-Bench 按 public-dev 与 sealed-test 发布。EmiliaDuplex 作者说明订单和退货调用位于此次发布之外的另一套训练语料。这些来源有助于核查业务定义，现有公开部分未作为本包训练语音。[ToolTalk 样例条款](https://huggingface.co/datasets/fluid-concepts/tooltalk-samples/blob/main/README.md) · [OpenVoiceCS-Bench 划分](https://github.com/0daycloud/openvoicecs-bench) · [EmiliaDuplex 数据卡](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex) |

构建时比对 SpokenFC 的 8 个原始 Test-ID／Test-OOD 分片（合计 2,579 行）以及 MAC-SLU 的 DEV 1,391 行、TEST 1,151 行。五句均无规范化同文重合，MAC-SLU 两个源 ID 仅在官方 TRAIN 出现。另对项目既有锁定清单核验内容哈希，在字段可得时检查音频定位、音频 SHA-256 及文本键。来源论文说明音色按分区分配，两库均未发布可据以逐条复核的音色 ID，不能声称跨库说话人完全隔离。[SpokenFC 论文](https://arxiv.org/abs/2608.05126) · [MAC-SLU 语音构建](https://arxiv.org/html/2512.01603v1#S3.SS2)

## 下载与复建

在仓库根目录执行以下命令即可单独重建 TRAIN，构建器会验证作者训练及评测标注和最终训练清单的固定哈希。下载器将中文的作者语音归档（约 1.66 GB）只读取一次，按成员取两段 WAV。英文直接按固定版本逐段取 WAV。五个文件分别对照内容 SHA-256。有完整历史构建的团队可给第一条命令添加 `--verify-project-splits`，在本地重复此次发布执行的十份项目清单隔离审计。[基础数据入口](README.md)

```shell
python datasets/serial_execution_train.py --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/spoken-v1/serial-execution-train-v1/train.jsonl.gz --out .local/spoken-v1/serial-execution-train-v1/audio
python datasets/test_serial_execution_train.py
```

训练端从 `train.jsonl.gz` 读取监督，通过 `rollout(row, policy, reject_at=...)` 收取奖励。`None`、`0`、`1` 分别选择全成功、第一次被拒和第二次被拒三种情形。`policy` 是 harness 的回调：加载器把引用解析为音频，模型根据音频、公共上下文、菜单及实际历史给出候选概率，harness 负责采样或取 Top-1 并返回动作 ID。训练采用随机策略时，记录实际采样分布及所选动作的对数概率，便于用整链回报更新策略。每条分支都能离线复算。本训练包和既有 4 段英文业务 TEST 来自不同业务域，目前没有对应的中文业务 TEST。这是验证奖励和训练接口的小型跨域训练集。
