# JEV-224 / 225：负例来源、偏序奖励和音文对齐的单变量消融

224 用 0.6B / R128，对照 222；225 用 1.7B / R384，对照 223。每臂从本尺寸基模型独立起训，直接复用[同尺寸基线](../wiki/reports/class-mean-baseline.md)的四点评分。三个消融均与完整基线相比，不串联，不用 224 的 TEST 成绩选择 225 的臂。

| 臂 | 相对基线唯一改动 | 要区分的解释 |
| --- | --- | --- |
| uniform | 将异类均匀混合比例从 0.1 改为 1；仍从 67 个异类无放回抽 3 张，照常统计、同步和保存中心 | 类中心挑选近邻是否比同成本任取三类更有用？在固定 TRAIN 面板核验三强召回，再看迁移，不用训练 loss 推断难度。 |
| no-expected-reward | 精确期望奖励损失仅统计，不回传；保留 PL 整组成功事件的负对数似然 | 在已有整组排序监督之上，整组与逐对信用的期望奖励是否仍有增量？不把该臂解读成移除全部排序学习。 |
| no-speech-nce | 音文对齐 InfoNCE 仅统计，不回传；保留判决双向 InfoNCE | 配对成员监督相同，独立音频/转写对齐是否帮助迁移？保留该分支采样和前向，不能据此估算移除整条分支后的吞吐。 |

两个损失消融均按 L′ = L − Lᵢ 更新；其余六项系数保持 1，不重新归一化。保留原始分项和加权贡献；同输入上梯度差应等于被移除项梯度。模型更新之后后续类中心与样本轨迹自然可能分化。该设计不能估计因子交互，单种子的区间也不代表跨种子方差。

每臂沿用 109,494 条源 TRAIN、种子、16 个配对、概率 margin 0.1、DP24、micro 160、G32，四轮共 116 步。所有 checkpoint 使用同规约和封存人口逐点评测，24 卡 × 6 进程，不拟合阈值。主要比较 E4 MINDS（3,270 条）Choice macro-F1；同时分列 SLURP（12,991）、SIB（320）的 macro-F1、准确率、真卡领先最强错卡至少 0.1 的比例及正负 Brier，不报 Select 接收率。E1–E3 只看曲线。同尺寸按录音 ID 配对，固定类内重采样 2,000 次、种子 21606，报告差值及 95% 区间；缺行或规约/标签身份不同则不做配对结论。单臂比较是探索性证据，不据六次比较挑冠军。

预登记方向为「完整基线 − 消融臂」：MINDS E4 F1 区间下界大于 0 支持该项有增量；区间跨 0 记未分辨。若要建议简化，还需消融臂在三个面板各自 F1 差值下界 ≥ −1 个百分点、正负 Brier 差值上界各 ≤ 0.01（此处差值为消融减基线）。间隔单列，排序与概率出现权衡时不称全面提升。采样诊断按[固定源域录音面板](221-222-online-mean-comparison.md#对照预算和验收)在同一 checkpoint 比较两种提名，实际训练热路径不全扫。成本另报 anchors/s、NPU 卡时和评测墙钟。

## 配置与执行

[矩阵配置](../configs/experiments/jev-224-225-ablation-v1.json)固定父队列哈希，由父队列递归校验训练模板、评测模板和算法配置。生成文件不手工编辑；历史运行包保持不变。仓库根目录执行：

```sh
python run_experiment.py ablation configs/experiments/jev-224-225-ablation-v1.json .local/ablation-224-225-v1
```

每个尺寸复用基线的固定镜像、投影、设备与宏绑定，新增 ABLATION_RUN_ROOT（各机可按既有方案访问的本地运行根，置于源码树外）。每臂生成独立 design、训练、评测模板、部署命名空间；训练及评测根自动带臂名。先逐臂用已有准备器生成 prepare.json：

```sh
PYTHONPATH=src:. python -m tools.reports.dynamic_menu_driver TRAIN_TEMPLATE SIZE_BINDINGS prepare
```

用本地宏解析生成的 series-template.json：PREDECESSOR_TRAIN / SHA256 与 PREDECESSOR_SERIES 指向已完成的 223；每个尺寸绑定 JEV_224_BINDINGS 或 JEV_225_BINDINGS 及对应 SHA256；每臂绑定 JEV_<编号>_<大写臂名，下划线分词>_PREPARE_SHA256。用 multimodal_jev.local_config.load_config 解析到独立目录的 QUEUE.json。执行 `python run_experiment.py series QUEUE.json --check`；正式运行时去掉 --check。调度器依次执行各臂的 DP24 有限验收、训练、四点评测，收据完整才继续。只做设计或 CPU 验收时止于 --check。
