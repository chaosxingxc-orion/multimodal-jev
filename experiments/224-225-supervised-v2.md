# 224 / 225 v2：先测五项纯监督目标

224（0.6B/R128）对 222，225（1.7B/R384）对 223。每个尺寸只运行一个 supervised-only 臂，同时移除 PL 整组事件负对数似然与精确期望奖励；不计算策略分布、排列枚举或奖励。保留类中心负采样、四正十二负配对、同批双向判决 InfoNCE、正例一致性、成员 BCE、逐对 0.1 概率间隔和音文 InfoNCE。五项系数均为 1，不因移除两项重新归一。排序达标率仍可独立观测。与完整基线的差异估计两项策略损失的**合计**贡献。

复用相同训练人口、起点、预算（DP24、micro 160、G32、四轮 116 步）及同尺寸基线评分。主端点为 MINDS E4 Choice macro-F1，SLURP、SIB 分列，另报 0.1 间隔达标率及正负 Brier，E1–E3 只看曲线。沿用[配对统计、业务容差与准备流程](224-225-paired-ablations.md)。v1 六臂暂停，不派发，不与 v2 串跑。新队列只含两个纯监督实验，224 评完后接续 225。

从根目录生成：`python run_experiment.py ablation configs/experiments/jev-224-225-supervised-v2.json .local/ablation-224-225-v2`。以独立运行根和准备收据绑定新队列；有限验收前执行 `python run_experiment.py series .local/ablation-224-225-v2/queue.json --check`。
