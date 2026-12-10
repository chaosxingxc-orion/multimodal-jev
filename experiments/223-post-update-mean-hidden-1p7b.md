# JEV-223 · 1.7B 更新后 mean hidden 采样

以 [222](222-post-update-mean-hidden-0p6b.md) 为工程基准。沿用同一份训练实现、清洗后的 109,494 条源域 TRAIN、四轮各 29 步、DP24 各桶 micro 160、G=32、K=3 和概率 margin 0.1。每步 Adam 更新后，无梯度重读本宏批真配对，先按完整正配对有效位置取 mean hidden，再按类内真实样本数合并，供下一步采样。菜单重扫为零，每轮保存 Adam、类均值、计数及版本。

从 1.7B 基模型的零更新端点起训，使用 LoRA R384 / alpha 768。沿用 1.7B 的投影、MLP 激活重计算和已验证的评测批量配置。与 222 比较检验规模变化下的表现，与 [220](220-transcript-mean-normalized-1p7b.md) 同轮比较检验同尺寸全扫与统计采样的差异；220 每轮多 56 条，不能把差异全部归因于采样。

222 的四个 checkpoint 经评分和收据核验后，223 才执行 DP24 有限验收；通过后训练并逐点评测。E4 为主端点，E1–E3 为曲线。按相同规约和人口分开报告三个 TEST 面板的 Choice macro-F1、准确率及 0.1 概率间隔达标率，本轮不报告 Select。保留[预登记业务容差](221-222-online-mean-comparison.md#对照预算和验收)。

更高训练 loss 可以提示负规约更难。验证时在固定源 TRAIN 录音面板上，用同一冻结 checkpoint 为候选采样方案全扫 67 张错规约，比较真最强错规约命中率、前三强召回、入选错规约概率与漏掉的最高错规约概率；与同预算均匀采样对照。报告训练吞吐和是否改善独立 TEST 上的排序及间隔，避免把训练 loss 直接作为收益证据。

[训练设计](../configs/experiments/jev-223-post-update-mean-hidden-v1.json) · [训练包](../configs/portable/operations/jev-223-post-update-mean-hidden-v1.json) · [四点评测](../configs/portable/operations/jev-223-post-update-mean-hidden-v1-evaluation.json) · [接续队列 v4](../configs/portable/operations/jev-222-223-train-evaluate-series-v4.json) · [原决策位方案](223-online-class-mean-1p7b.md)
