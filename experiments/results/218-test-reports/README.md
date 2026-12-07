# JEV-218 测试集逐样本报告

[train-temperature-v1：四个 checkpoint 的完整明细与指标](train-temperature-v1/README.md)。实验版本分目录保存；音文对齐版本的目录名为 `transcript-alignment-v3`，在其四个 checkpoint 的正式评测通过收集校验后发布。每个文件名同时标明 epoch 和数据集。只能在同一数据集内用样本 ID 跨 epoch 或跨版本配对。

| TEST 范围 | 每轮录音 | 每条规约数 | 参考转写和说话人 ID 来源 |
|---|---:|---:|---|
| SLURP clean TEST60 | 12,991 | 60 | 官方 TEST 的 `sentence`；按录音文件关联该条 recording 的 `usrid` |
| MINDS native14 | 3,270 | 14 | 项目冻结 TEST 留出；保留原语种 `transcription`。发布数据没有说话人字段，填 JSON `null` |
| SIB-FLEURS 英语 topic7 | 320 | 7 | 官方 TEST；同一原句可有多条录音，使用 `raw_transcription` 并按文件位置关联 `speaker_id` |

每行对应一个 checkpoint 对一条真实录音的结果。模型直接消费录音；参考文本仅在报告导出时关联。说话人 ID 是各数据源内的标识，不跨数据集连接，也不能用 MINDS 的空值分组分析说话人。

| 字段 | 含义 |
|---|---|
| `sample_id`, `speaker_id`, `transcript` | 评测样本键、源数据说话人标识、参考转写 |
| `gold_label`, `gold_spec_id` | 真标签及对应的规约 ID |
| `epoch`, `policy_id` | 训练轮次和本次推理策略的内容标识 |
| `probabilities` | 以全部参评规约 ID 为键的原始成员概率。每张卡独立打分，概率不要求和为 1 |
| `top1_spec_id` | 概率最高的规约；并列时使用冻结面板顺序 |
| `spec_set_sha256` | 关联同目录 `specifications.json` 的键。目录逐卡给出 `spec_id`、`spec_version_sha256`、定义、判决问题、指令与模板版本 |

示例：在某个实验版本的目录中，读取一条 MINDS 录音的真卡概率和该卡的确切版本：

```python
import gzip, json
from pathlib import Path

catalog = json.loads(Path("specifications.json").read_text())
with gzip.open("epoch-1-MINDS_native14.jsonl.gz", "rt") as f:
    row = json.loads(next(f))
cards = {c["spec_id"]: c for c in catalog[row["spec_set_sha256"]]["cards"]}
gold = row["gold_spec_id"]
print(row["sample_id"], row["probabilities"][gold], cards[gold]["spec_version_sha256"])
```

每个版本的 `manifest.json` 给出文件 SHA-256、样本数、缺失字段数和复算指标。导出将完整概率向量与冻结 TEST 名单、规约顺序及 checkpoint 对齐；Top-1 准确率、macro-F1、平均最高概率和平均真卡概率均须与正式评分一致。具备冻结评测产物、训练收据、数据源及 PyArrow 的环境可运行：

```sh
PYTHONPATH=src:. python -m tools.reports.export_test_predictions "$EVAL_ROOT" "$TRAIN_ROOT" "$DATASETS_ROOT" "$REPORT_DIR"
```

**数据来源与署名。** 本报告将以下来源的参考标注按录音展开，并与本项目的规约、预测和内容版本关联；不分发音频。

- [SLURP](https://github.com/pswietojanski/slurp)，Emanuele Bastianelli 等。文本部分遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- [MINDS-14](https://huggingface.co/datasets/PolyAI/minds14)，Daniela Gerz 等，[论文](https://arxiv.org/abs/2104.08524)。文本遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- [SIB-FLEURS](https://huggingface.co/datasets/WueNLP/sib-fleurs)，Fabian David Schmidt、Ivan Vulić、Goran Glavaš、David Ifeoluwa Adelani；关联 FLEURS、FLORES 和 [SIB-200](https://huggingface.co/datasets/Davlan/sib200)。含这些标注的 SIB-FLEURS 明细以 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 发布。
