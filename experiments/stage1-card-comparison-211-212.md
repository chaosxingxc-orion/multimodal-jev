# JEV-212-CARDS · 在同一知识卡上比较 211 与 212

固定 211 Stage1 step 1359（类别 EMA 采样）和 212 Stage1 step 1380（逐录音难负样本）。以 212 为现行基线，按 SLURP clean selection 的 Top-1 macro-F1 选择两者中较高的策略，平分保留 212。报告配对 95% 区间，区间跨零时将选择记为工程默认。SLURP 官方 TEST、clean TEST 及 MINDS 目标 TRAIN 辅助的留出结果用于报告泛化。Stage2 沿用已审核的 A 路线，阶段边界与知识卡内容修订分别登记。

SLURP 对全部 109,610 条准入 TRAIN 做录音身份和标签核对，按 68 类归纳成员和邻类判据。语义证据按规范化文本去重统计。候选判据、双边证据计数及未决项均已冻结。训练人口含 8 个合成对话意图。正式评分按封存的 60 类原顺序从母库投影，包括裁去卡面上不在当前菜单的邻类。缺少执行参数时仍可判别意图。附完整官方 13,078 条、clean 12,991 条和 selection 9,226 条的分母。两模型都直接听音频、一次只对一张卡输出概率。SLURP 用同一单卡系统指令、无示例模式和问题，变化仅为知识卡描述。MINDS 两组共用已冻结的 14 张卡和 3,270 条项目 TEST，212 复用最近审核的逐录音预测。历史 MINDS 全集与当前留出单列。

工程入口按台账复用两个权重并独立收集两组预测。先做原生单样本数值核对，八卡每卡四进程按音频块并发。主要指标为单标签 macro-F1，另报准确率、原始概率、Brier 及配对变化。SLURP 官方完整面板沿用准确率。同文跨录音和两模型不同训练步数限制了对训练算法独立贡献的归因。以本次源 selection 选择 Stage1 路线，测试成绩不用于修改卡面或拟合参数。

[68 类卡库](../configs/tasks/slurp/train-derived-68-cards-v1.json) · [TRAIN 证据匹配条件](../configs/tasks/slurp/train-semantic-criteria-v1.json) · [正式 60 类菜单](../configs/tasks/slurp/native-clean-60-menu.json)
