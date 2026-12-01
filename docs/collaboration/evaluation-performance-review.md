# 评测工程提速复盘与审查指南

Jev 的评测要让语音模型直接读取一条录音和各候选的语义规约，逐候选输出成员概率。按录音块共享八卡队列可以缩短长尾。每卡多进程能填补设备空闲，复用经身份核验的特征和预测则能减少重复工作。MINDS 的快速路径还要专门验证批处理形状变化带来的数值差异。以下经验来自 JEV-205 至 JEV-211，适用于接手评测工程和审查类似系统。

## 已验证的收益

| 审查问题 | 证据 | 适用范围 |
| --- | --- | --- |
| 按数据集分卡会造成多少空档？ | JEV-205/206 的小面板约 1 分钟结束，最后一片约 32 分钟退出，先结束的卡不能接手。 | 旧调度长尾观测，采用共享队列后的净收益需同输入对照。[样本块调度记录][blocks] |
| 每卡多进程能增加多少吞吐？ | 181 上同镜像、同检查点、同 3,000 条音频，两组各四卡。每卡从 1 进程增至 6 进程，评分墙钟 **1,145.3 → 307.4 秒**，评分吞吐 **3.73 倍**，计入容器启动为 **3.35 倍**。两组各核对 **133,968** 个候选概率，差异均为零。AI Core 平均占用 **19.80% → 86.16%**，HBM **22.30% → 78.31%**。 | 同工作量的固定样本 A/B。包含六类面板，结论绑定此次硬件、模型和运行配置。[JEV-210-CAL 并发对照][cal] |
| MINDS 数值对齐后能有多快？ | rc25 在两个 0.6B 端点，每端点 20 块、640 条录音，两轮共比较 **17,920 个概率/端点，零差异**。相对同轮原生路径，评分吞吐 **1.825 / 1.805 倍**，首条完整判决 P95 **2.800 → 1.622 秒 / 2.926 → 1.702 秒**。 | MINDS 工程验收，低于 2 倍探索目标。全量墙钟及 1.7B 需独立实测。[JEV-209 rc25 验收][latency] |
| 新版正式评测用了多久？ | 三轮各用八卡，在 **30,890 条去重留出录音**上重算各自的 Stage2 端点。JEV-209、JEV-210、JEV-210-CAL 的评分窗口分别为 **1:56:37、1:34:48、23:50**。CAL 实测 **1,017 候选/秒**，从封包到审核完成 **31:24**。 | 同一留出人口、不同检查点的历史观测。CAL 整轮复用了 Stage1 预测和冻结校准，209/210 重算两端点，210 另含源 TRAIN 阈值拟合。并发的单项收益取同检查点 A/B。[正式墙钟与审核收据][cal] |

## 审查点一｜共享样本块队列，减少末段卡空闲

一个数据集的计算量同时取决于录音数、候选数、有效音频帧、文本 token 和推理遍数。固定给每个数据集分卡会把这些差异变成尾部空档。检查每卡领取的块数、估算工作量、最后一次提交时间，以及空闲时全局队列是否还有待算块。

在申请设备前，由 CPU 从无标签的封存人口生成确定性块清单。每块绑定一个数据集、一个检查点及若干完整原批次，按检查点组织，同检查点内较重的块先入队。每个单卡 worker 加载主模型、保留已打开的索引和有界预取，完成后继续领取块。跨卡只改变块由谁计算。`logical_partitions` 固定原批边界和样本顺序，避免换卡数时顺便改变 padding 或批内邻居。收集按数据集、检查点与样本 ID 还原，最后才进评分器。块过大时末端仍会掉卡，块过小则会提高领取和落盘成本，可用末端空档及每块开销选择粒度。[样本块协议][blocks] · [计划与收集实现][block-code]

在固定普通批、长批、尾批和历史失败批上逐候选重放。正式任务审核块计划、参加的物理卡、每卡领取数、端点分母及最后几块的时延。统计设备工作时间总和可以分析资源成本，整组交付时间取实际墙钟。

## 审查点二｜先确认瓶颈，再选每卡进程数和批大小

每卡物理批宽、服务在途请求数、每卡独立模型进程数、读取线程数和预取深度控制的是不同资源。JEV-209 在 181 的同输入对照中，物理批从 128 扩到 224，9,792 对的吞吐 **313.1 → 109.5 对/秒**，两组最慢卡累计等输入仅 **0.22 / 0.24 秒**。另一次 1 TiB 容器的 256 行试验遇到设备 OOM，未观察到主机内存触顶。主机 cgroup、进程 RSS 和设备 HBM 需要分别监测。[扩批对照][batch] · [内存对照][memory]

先固定批内形状及输入清单，在同一主机用少量真实块对照每卡进程数。保留短、中、长、混合批和尾批，并观察评分吞吐、首判 P95、AI Core、HBM、主机内存及排队时间。设备在等输入时，优先处理重复读取、过慢的预处理和有界预取。模型运行间有可利用的空档且 HBM 留有余量时，独立进程可以重叠准备与提交，填补空档。每个进程有模型和缓存开销，记录峰值及长尾余量。组批同时限制行数和补齐后的音频块成本。对于线上服务，另测在途请求阶梯下的排队与尾延迟。[并发筛查协议][blocks] · [JEV-210-CAL 并发对照][cal]

固定样本逐候选通过后，用正式运行的收据确认每卡进程数和每进程完成块数。JEV-211 将 `sample_blocks.replicas_per_device = 6` 固化到最终测试配置，并在收集时核对运行收据及 Stage1、Stage2 两个新端点的覆盖。`eval_single_validation` 对完整批集中做一次 head 输入检查，保留逐行判分。独立 HF 校验仍用单进程路径。[JEV-211 最终测试配置][eval211] · [并发审核实现][block-code]

## 审查点三｜先定位首判时延，再逐层解决数值漂移

生成服务的 TTFT 通常是首 token 时间。Jev 的使用者要拿到同一录音的完整候选向量。应分别记录领块、首输入就绪、首分数回主机、首条完整判决及整块提交。历史 MINDS 的领取到首输入约 0.05 秒，首输入到整块提交约 64 秒。另记首条完整判决才能量出用户等待。混合形状的 BF16 运算也可能改变舍入路径，Top-1 一致时单个概率仍可能变化。[MINDS 性能与数值定位][latency]

用同权重同输入的已对齐实现作数值基线，用同轮原生版作性能基线。交替重放同一批次，保留有效音频帧、文本长度、attention mask、位置和读出位置。先确认参考可复现，再逐层查最早偏差。在 MINDS 中，同批同录音只算一次声学编码，按有效长度组织注意力，完成后恢复原始行序并继续逐卡输出。合并语言投影调用的对照中，首个差异落在第 0 层 `o_proj`。rc25 保留 `o_proj` 和 `down_proj` 的原分块，只合并验证过的 9 类投影。JEV-211 在 MINDS 配置 `reuse_audio_tiles`，其他面板继续走限制音频组批成本的 `bounded_batch`。[算子定位与 rc25 验收][latency] · [面板路由配置][modes]

保留历史失败批，在同一输入上换批内邻居、覆盖长短和尾批。有限独立 HF 对照逐项比较 logit 和概率，锁定通过的运行配置。插桩用于定位编码、注意力、MLP、判决 head、回传和重排成本，真实性能用无插桩重放。候选放开全部投影曾在一个端点达到原生 2.258 倍吞吐，但 2,688 个概率中有 2,394 个变化。聚合指标之外，按候选逐项验收能挡住这类退化。[rc25 筛查与正式验收][latency] · [独立 HF 对照实现][block-code]

## 审查点四｜按内容复用数据，取消重复评分和校准

| 可复用产物 | 身份与复用边界 |
| --- | --- |
| 封存人口、音频和特征 | 核对划分、录音内容摘要、处理器版本、裁剪、padding、mask 和索引。内容身份一致后可从共享盘只读消费。 |
| 声学塔输出 | 同一录音、相同窗口及 mask、相同声学塔权重和数值路径。后续仍须对每条语义规约独立判分。 |
| 端点的候选概率 | 同一实际策略、候选与模板、封存输入、运行时和批块身份，并有完整审核收据。CAL 导入 969 个已审核 Stage1 块，只对新 Stage2 重算 969 块。两个端点均更新时，仍可复用封存输入和特征。 |
| 源 TRAIN 校准 | 明确区分 harness 阈值拟合、已有概率映射和 Stage2 挖掘所需的全 TRAIN 评分。只报告原始概率、Top-1 和 F1 时，`fit_harness_thresholds: false` 可跳过额外阈值诊断。启用诊断时只用源 TRAIN，复用时核对策略、人口、评分协议和收据。新 Stage1 的全 TRAIN 分数仍须按挖掘和固定参考的契约生成。 |
| 前缀 KV 与单请求 KV | 分别核对实际 token、位置、音频身份和 LoRA 版本。启动开关代表功能允许，命中量与输出一致性由冷/热重放验证。历史探针块大小 128 token、可共享前缀 64 token，四次实际命中均为零，候选概率差也超出当时门限。[KV 探针][kv] |

收据分别记录复用量、新算量和首次构建开销。分块导入同时检查原端点身份、批界和行序。以 CAL 为例，对同检查点归档抽取的 93 块共 141,760 个候选概率逐项核对，差异为零。全量审核另检查所有块和完整分母。TRAIN 评分与最终测试可继承同一高性能部署经验，分别验证各自的范围。JEV-211 的 TRAIN 配置固定八卡、每卡六进程，有限训练态 FSDP 对照使用 `2e-6` 概率绝对误差上限，且检查 Top-1 和类别混淆排序。首窗覆盖约 3,000 条真人与合成录音，直接使用正式块，审核通过即计入全量。最终测试另走逐候选独立 HF 检查。[CAL 收据][cal] · [JEV-211 流水线说明][r211] · [TRAIN 高并发配置][train211]

## 审查点五｜让故障成本停在未提交的块

块输出在运行主机本地持久盘原子提交，绑定计划摘要、数据集、检查点、录音 ID 顺序和候选宽度。通用样本块队列支持在新部署句柄下从已结束的运行续接，逐块查验完整性并重用通过的结果。缺块重算，残留临时文件视作未提交，已提交文件损坏则停止并记录证据。共享盘用于只读输入和已有发布产物。恢复能力取决于冻结包的配置。JEV-211 最终测试的 `require_concurrent_workers` 要求两个新端点的完整 worker 收据，封包器会拒绝直接叠加通用 `resume_from` 参数。[分块恢复协议][blocks] · [并发封包约束][prepare]

通用续跑路径应验证同计划中断后仅补缺块，以及计划变化、已提交块损坏时拒绝复用。正式运行确认准确容器退出后释放 NPU，后续合并、评分和审核在 CPU 完成。收集检查缺失、重复、越界、错端点、候选顺序及内容摘要，全部通过才写回台账。单标签任务报告 Top-1 macro-F1、准确率和平均最高原始概率，逐数据集给出分母，SLURP 官方 TEST 的重叠人口只按封存规则合并。完整评测仍由根目录 `run_experiment.py` 按台账与版本化配置衔接。[正式收集实现][block-code] · [实验包交付规约][package]

## 复用这套方法时要留下的证据

1. 记录代码、镜像、模型与 adapter/head、候选模板、输入清单、原批边界、设备拓扑、实际并发与冷/热状态。确定数值基线、性能基线和要复用的产物。
2. 从已登记工作量中选择同样本、同端点、同卡数的对照，覆盖长尾和历史失败形状。输出逐值误差、首判 P50/P95、候选/秒、完整录音/秒、设备平均和峰值占用。比较不同数据集时同时列候选总数，避免录音数相近却实际工作量悬殊。
3. 用实际时间戳记录准备与首次缓存构建、排队、启动、评分首尾、设备退出、收集和审核。评分吞吐按同一窗口内已提交的有效候选数除以窗口墙钟，完整交付按首次准备至审核完成计时。各数据集可并发，重叠区间只计一次。用固定样本对照判断单项优化的收益，用全量墙钟衡量交付。记录更换检查点、复用端点或省去阈值诊断带来的工作量变化。
4. 最少保留块计划和内容摘要、worker 收据、独立数值审核、预测与指标收据、数据集覆盖和各阶段时间。以 `score-collected.json` 等审核产物作为完成依据，报告中注明有限对照的覆盖，以及正式全量中实际重算和复用的端点。[实验交付规约][package] · [JEV-210-CAL 可追溯示例][cal]

[blocks]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/docs/engineering/tpo-evaluation-sample-blocks-v1.md
[block-code]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/tools/reports/tpo_evaluation_blocks.py
[cal]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/reports/JEV-210-CAL.md
[latency]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/reports/JEV-209-inference-latency.md
[batch]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/reports/JEV-209-scoring-181-batch224.json
[memory]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/reports/JEV-209-scoring-181-memory.json
[kv]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/reports/JEV-209-prefix-kv-probe.json
[modes]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/configs/experiments/jev-209-aligned-inference.json
[eval211]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/configs/portable/operations/card-paired-endpoints-211.json
[train211]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/configs/portable/operations/card-scoring-endpoint-concurrent-dp8.json
[prepare]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/tools/reports/prepare_paired_card_evaluation.py
[r211]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/reports/JEV-211.md
[package]: https://github.com/chaosxingxc-orion/multimodal-jev/blob/6a4d2d71b74a9fb47cc577db6c760d2e442c946c/wiki/experiment-package.md
