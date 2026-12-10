# JEV-220 · 1.7B，LoRA r384 / alpha768

使用与 219 相同的训练目标、录音覆盖和评测协议，在 1.7B 基模型上验证多模态判决和概率质量。规模间比较同时包含模型参数量及 LoRA rank 的变化。

220 已通过 181、175、69 三机 DP24 验收。219 训练及四个 checkpoint 的评测全部通过收集审核后，后台自动派发 220 正式训练和后续评测。

## 训练定义

每轮使用 109,550 条经转写冲突过滤的 SLURP TRAIN 锚点。每条锚点录音扫描其余 67 条规约，选出 Top-3 难负卡。每组 16 个规约–录音配对含 4 正、12 负。排序目标奖励整组正例排在负例之前，允许各组内部任意排序。

七项 loss 按单位权重相加：规约–语音双向 logit InfoNCE、录音–转写 InfoNCE、Select 成员 BCE、正例一致性、全正负对概率间隔、PL 正集负对数似然、排序期望奖励损失。**概率 margin=0.1** 作用于每组的 48 个正负比较。两项 InfoNCE 的温度均为 0.25。转写辅助任务以录音为查询，候选为其参考转写、3 条异类录音和 3 条独立抽取的异类转写。音频有效帧和文本有效 token 分别取均值、做 L2 归一化，再计算点积。推理直接使用规约和录音。

[DP24 验收收据](results/jev-219-220-m01-m160-g32-dp24-admission.json)：长桶完整步和跨桶尾批分别覆盖 3840、3428 条锚点，两个更新均审核通过。

## 执行与判读

| 项目 | 配置 |
|---|---|
| 模型 | Qwen3-ASR-1.7B，LoRA r384 / alpha768，从本模型基座初始化 |
| 部署 | 181、175、69 各 8 卡，DP24 |
| 长度桶与 micro batch | ≤176、177–187、188–226、>226；各桶每卡固定 160 条锚点 |
| 前向分组 | 菜单扫描与入选配对均 G=32，Top-K=3 |
| 日程 | 跨桶合并尾批，四轮各 29 步；第 29、58、87、116 步保存权重、FP32 master 和 Adam |
| 评测 | 四个 checkpoint 分别评测 SLURP clean TEST60、MINDS native14、SIB-FLEURS 英语 topic7；24 卡，每卡 6 进程 |

目标 G=16 在四个桶均于反向重计算时显存不足。保持每卡 160，G=32 在四个桶均完成更新，单卡每步 199.8–204.5 秒，最高预留显存 40.60 GiB。台账保留 G=16 的实验结果，统一采用 G=32。单卡探测固定录音与 micro batch，每个设置每桶测一个完整更新；DP24 稳态吞吐须以正式日志衡量。[逐桶证据](results/jev-219-220-fixed160-g16-g32-v4.json)

每个 checkpoint 单列 Choice 的 Top-1 macro-F1、准确率和 Select 的真卡概率、最强负卡概率、两者间隔及 Brier。评测配置中的间隔达标线为 0.1；旧报告按 0.3 统计的命中率需用同阈值重算才能比较。长桶 DP24 在反向重算时曾耗尽显存；当前实现对冻结的 decoder MLP 单独做激活重算。保持 G=32、micro=160、样本和 loss 计算一致。按冻结规约评测，不启用全 TRAIN 阈值拟合。同尺寸的末位置、未归一化点积对照只用于说明如何隔离读出方式的影响；本次没有派发该对照。

[训练设计](../configs/experiments/jev-220-dp24-m01-m160-g32-mlp-v5.json) · [训练入口](../configs/portable/operations/jev-220-dp24-m01-m160-g32-mlp-v5.json) · [逐 checkpoint 评测](../configs/portable/operations/jev-220-dp24-m01-m160-g32-mlp-v5-evaluation.json)

评测修复包 [R384 attention v2](../configs/portable/operations/jev-220-dp24-geometry-parity-v2-evaluation.json) 沿用同一训练收据、四个端点、三个 TEST 人口、24 × 6 并发和逐值相等验收；SLURP 与 MINDS 改用复用声学、按有效长度计算注意力的批量路径，不沿用 219 的九项合并投影。

容量修复 [profile reuse v3](../configs/portable/operations/jev-220-dp24-profile-reuse-v3-evaluation.json)：E1 复用已审核完整评分，E2–E4 逐轮验收；三面板均复用声学，pair batch 32、音频 chunk 上限 192，每卡 6 副本。E2 的旧队列缺副本收据，不作为正式评分。
