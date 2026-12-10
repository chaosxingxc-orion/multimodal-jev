# JEV-223 · 1.7B 类在线均值负规约采样

承接[原编号 222 的冻结协议](222-online-class-mean-1p7b.md)。以 220 为同尺寸全扫对照，1.7B / R384 使用更新前的正配对决策位 hidden 累计类中心；保留原训练、评测和验收口径。与 0.6B 的均值池化实验使用独立运行目录。待新 222 四点评测完成后顺序执行。

[训练设计](../configs/experiments/jev-223-online-class-mean-v1.json) · [训练包](../configs/portable/operations/jev-223-online-class-mean-v1.json) · [四点评测](../configs/portable/operations/jev-223-online-class-mean-v1-evaluation.json) · [接续队列](../configs/portable/operations/jev-222-223-train-evaluate-series-v2.json)
