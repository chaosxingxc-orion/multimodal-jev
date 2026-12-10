# 224 与 222：E4 的 Select 工作点

按用户指定的新 Harness 使用场景，单独评估目标业务提供标注 TRAIN 时的校准，不作为零样本、源域阈值迁移或原 224 协议的主要结果。不改模型和规约。固定两个 E4（各 116 步），先 224 后 222，按正式评测基座 24 卡、每卡 6 副本。在三个库的冻结 TRAIN 录音上重新打分；复用对应 E4 的原 TEST 概率。逐库核对成员标签、规约、训练与测试的录音身份，并报告实际分母。

每个模型、每个数据集用一个全局阈值。对 n 条 TRAIN 真规约概率降序排列，取第 ceil(c*n) 大为阈值，c 为 0.90 或 0.95；以大于等于为接收，并列可使实际覆盖超出目标。只从 TRAIN 算阈值，锁定后在 TEST 报真规约覆盖、所有负规约误收率、至少一张负规约误收的录音比例和仅真规约通过率。辅助报告 Top-1 通过率及接收后的正确率，不能替代成员 Select。比较固定 TRAIN 覆盖预算下的 TEST 覆盖与误收，不用 TEST 选阈值或 checkpoint。若两预算或三面板存在权衡，分开报告。

冻结人口（TRAIN / TEST）：SLURP clean 60 类为 40,513 / 12,991；MINDS 14 类为 4,898 / 3,270；SIB-FLEURS 英语 7 类为 1,290 / 320。SLURP 的 40,513 条指封存的 clean TRAIN60 校准集合，与模型优化用的完整训练人口不同。录音 ID 和音频 SHA256 均按库核查不交叉。

复算入口为 `tools/reports/paired_select_coverage.py`，依次执行 `audit`、`prepare`、`run`。本地绑定提供 models（224、222 各自的 test、training、output）、template（冻结 TRAIN 缓存计划）、populations 和 train_modes。两个模型的 SIB TRAIN 均绑定 `hf_singleton`，因 224 原批量路径在 TRAIN 有实际逐对差异；其余端点使用原模式。保留原 TEST 审核结果。这只是推理实现的调整，两侧模型和卡文固定。每库的 `thresholds-*.json` 在读取 TEST 概率前写出；`select-results.json` 保存最终数值。
