# JEV-212：从目标 TRAIN 归纳语义规约，冻结后在 TEST 验证

固定 212 Stage1 step 1380，直接音频推理。估计 MINDS 目标 TRAIN 辅助编写整套知识卡、相对原始名称的配对效果；不作零样本迁移结论，也不分离长提示、成员规则及邻类规则的独立贡献。原 8,168 条的历史全量分析已存在，本次留出并非全项目从未见过的盲测。冻结后不据 TEST 修改；未来另行开发使用 TRAIN 内部分组验证。

[划分配置](../configs/tasks/minds14/transfer-splits-v1.json)和[构造脚本](../tools/reports/build_transfer_holdouts.py)：MINDS 按录音内容、同语言原句、英文参考文本建立连通组；按语言及意图平衡两侧。项目 TRAIN 4,898 / TEST 3,270。MMSU 无官方独立 TEST，按录音、问题、引号中的中心词成组做 59 / 39 项目留出；SIB-FLEURS 与 SLURP 保留官方边界，不洗牌历史 TEST。不同划分单列报告。

[语义规则](../configs/tasks/minds14/train-semantic-rules-v1.json)的两层分别是：什么请求结果属于本类；与特定邻类共享表面事实时，什么结果指向本类、什么结果指向对方。参考文本来自公开 ASR 和机器翻译，人工意图标注来自采集任务。仅在 TRAIN 做词组统计并写语义摘要；不按 TEST 添词，不把文本输入模型。对已登记的短语组合按录音计算本类支持、他类误匹配、语言覆盖。保留支持至少 4 条、来自至少 2 个语言变体、命中中本类占比至少 65% 的成员证据。语义判据是对 TRAIN 现象的归纳，并非短语触发器或官方优先级。邻类来自语义邻接和 TRAIN 预测的双向混淆率；双方均有支持才写入。未得到证据的混淆关系只作诊断。

复现：以 `python -m tools.reports.build_transfer_holdouts CONFIG DATASETS NATIVE_SEAL OUTPUT --train-prediction-archive ARCHIVE` 生成内容固定的名单、卡面和本地逐规则佐证；配置中的来源和策略摘要不匹配即停。来源目录由实验机绑定。运行入口 `python run_experiment.py run --experiment JEV-212-HOLDOUT --local LOCAL`。只对新卡的 TEST 音频调用模型；复用 212 的同权重原卡概率，先复核原全量成绩再取同名单。首尾块原生单样本数值对齐、181 八卡每卡四进程，收集审核后释放。主指标为 native14 Top-1 macro-F1，报告按语言组配对 bootstrap 95% 区间、准确率、原始概率、Brier、纠正及新增错误；不以固定阈值判定成败。
