# 复现与扩展两阶段 Jev

模型的输入是一条语义规约和一段音频。历史协议、配置和收据用 `card` 标识规约的工程载体。复现时先选定[研究结论](../wiki/reports/research-synthesis.md)所引用的端点、数据划分和指标：固定模型换规约、固定规约换训练端点，回答的是不同问题。

## 核对已发布的结果

以下命令只需 Python 标准库，在仓库根目录运行。它从已发布的[配对统计](../wiki/reports/JEV-212-HOLDOUT-metrics.json)核对 MINDS 更换规约的收益：

```bash
python3 - <<'PY'
import json
from pathlib import Path
panel = json.loads(Path("wiki/reports/JEV-212-HOLDOUT-metrics.json").read_text())["MINDS_native14"]
pair = panel["vs_prior_card"]
assert panel["prior_card"]["queries"] == panel["new_rules"]["queries"] == pair["recordings"]
print("录音数:", pair["recordings"], "净多判对:", pair["fixed"] - pair["regressed"])
print("macro-F1 变化: %+.2f 个百分点" % (100 * pair["macro_f1_delta"]))
PY
```

应得到 3,270 条、净多判对 480 条、+13.78 个百分点。这是核对汇总；**从逐条预测独立复算**还需要报告绑定的预测文件、策略身份、审核收据和封存的名单与标签。完整的 Top-1 复算示例见[固定端点评测](../wiki/reports/JEV-R64-S2.md#复算)，同规约录音对的复算见[配对分析](../wiki/reports/JEV-213-select-postmortem.md)。验证 Harness 收益时，以[路由报告](../wiki/reports/JEV-206.md)为准：每个端点从源 TRAIN 独立定阈值，覆盖率除以全体录音，接受错误率除以已接受录音，正确误拒率除以原始 Top-1 正确录音。不可用一个 Top-1 汇总还原阈值指标。

## 复跑训练和评测

1. 从[台账](../wiki/experiment-ledger.md)定位报告，按其执行提交和协议绑定固定镜像 digest、基模型、LoRA/head、语义规约版本、种子、音频/特征、名单和检查点。大文件从报告指定的实验存储读取；只有仓库源码不足以重跑模型。
2. 以[两阶段配置实例](pipelines/JEV-214.json)了解数据、Stage1、源 TRAIN 评分、Stage2 构建和训练、两端点评测之间的依赖。按[本地配置说明](pipelines/README.md)绑定本地资源。只复用身份匹配、审核通过的特征与评分；权重或规约内容变了，需要重新验证依赖这些内容的分数。
3. 使用已登记的可执行行。复现实验需另行登记或修订，保留已完成行的收据。设 `EXPERIMENT_ID` 为待执行 ID，`LOCAL_MACROS` 为执行入口的本地绑定文件；以下命令按需执行：

```bash
./run_experiment.py plan --experiment "$EXPERIMENT_ID" --local "$LOCAL_MACROS"
./run_experiment.py run --experiment "$EXPERIMENT_ID" --local "$LOCAL_MACROS"
./run_experiment.py status --experiment "$EXPERIMENT_ID" --local "$LOCAL_MACROS"
# 已启动的同一任务中断时
./run_experiment.py resume --experiment "$EXPERIMENT_ID" --local "$LOCAL_MACROS"
```

以冻结策略、完整人口、独立收据和指标复算判定完成。训练曲线、评测输出、最终或选定检查点及内容身份按[五步实验包](../wiki/experiment-package.md)登记。

## 哪些改动需要哪些验证

| 要扩展什么 | 修改和复用 | 如何验证 |
| --- | --- | --- |
| 新增候选或迁移任务 | 参照[源域规约库](../configs/tasks/slurp/train-derived-68-cards-v1.json)写明成员与邻类判据；使用独立任务监督，只从允许的 TRAIN 提取示例。可复用同一端点和评分接口。 | 固定权重与引擎，在独立留出上报告原始 Top-1 分数、准确率及适用的 macro-F1；固定划分做配对。 |
| 调整奖励或接受策略 | 奖励在实验协议和配置中修订；业务阈值由 Harness 独立冻结。仅调整阈值时可复用完整逐候选预测。 | 保留 Stage1 对照，同时核对排序、覆盖、接受错误和等价录音对；单一阈值不能代替概率质量评测。 |
| 更换模型或设备 | 按[配置入口](card-execution-config.md)设置模型、并行与资源绑定，重新确认缓存身份与长度分桶。 | 先核对训推逐概率的一致性，再看[训练吞吐](../docs/collaboration/training-inference-performance-review.md)和[完整评测耗时](../docs/collaboration/evaluation-performance-review.md)。 |
