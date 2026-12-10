# JEV-221 · 0.6B 类在线均值负规约采样

以 [JEV-219](219-transcript-mean-normalized-0p6b.md) 为同尺寸全扫对照。以 0.6B 基模型和 LoRA R128 / alpha 256 从零更新开始，检验每条录音按类统计抽取 K=3 个负规约后，能否提高端到端训练吞吐并保留跨任务判决能力。

每轮覆盖 109,494 条 SLURP TRAIN，DP24，各桶 micro 160，四轮逐轮保存 Adam、类别均值和计数。记录每次更新的真实样本覆盖，使用相同 epoch 的 219 端点评估 Choice 和 Select。研究状态为预登记，DP24 有限验收、正式训练、三数据集四点评测及结果审核待执行。

[共用采样公式、历史人口差与验收判据](221-222-online-mean-comparison.md) · [训练设计](../configs/experiments/jev-221-online-class-mean-v1.json) · [准备与训练](../configs/portable/operations/jev-221-online-class-mean-v1.json) · [四点评测](../configs/portable/operations/jev-221-online-class-mean-v1-evaluation.json)

执行登记：准备包 dp24-online-mean-v1；待 220 四点评测收据集齐后使用相同的 24 卡。有限验收通过才启动正式训练；正式端点使用[固定镜像读取评测封存的配置](../configs/portable/operations/jev-221-online-class-mean-v1-reader-evaluation.json)。

投影配置版本：[按模型规格注入的评测包](../configs/portable/operations/jev-221-online-class-mean-profile-v3-evaluation.json)。
