# JEV-218-train-temperature-v1：逐样本 TEST 报告

每个文件一行一条录音（gzip JSONL）；所有概率保持评测原精度。用行内的 `spec_set_sha256` 查[规约目录](specifications.json)，再用 `probabilities` 的键查各规约 ID 与版本。源码字段、授权及读取方法见[报告说明](../README.md)。[完整性清单和复算指标](manifest.json)。

| Epoch | TEST 明细 | 录音 | 每条候选数 | 有说话人 ID | 有参考文本 | Top-1 准确率 | Macro-F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [SLURP_clean_TEST60](epoch-1-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 80.21% | 75.53% |
| 1 | [MINDS_native14](epoch-1-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 73.94% | 72.82% |
| 1 | [SIB_FLEURS_eng_topic7](epoch-1-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 73.75% | 71.88% |
| 2 | [SLURP_clean_TEST60](epoch-2-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 86.58% | 83.22% |
| 2 | [MINDS_native14](epoch-2-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 76.39% | 75.19% |
| 2 | [SIB_FLEURS_eng_topic7](epoch-2-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 73.44% | 72.56% |
| 3 | [SLURP_clean_TEST60](epoch-3-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 87.75% | 84.97% |
| 3 | [MINDS_native14](epoch-3-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 71.47% | 70.47% |
| 3 | [SIB_FLEURS_eng_topic7](epoch-3-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 67.19% | 65.40% |
| 4 | [SLURP_clean_TEST60](epoch-4-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 88.11% | 85.17% |
| 4 | [MINDS_native14](epoch-4-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 63.70% | 61.36% |
| 4 | [SIB_FLEURS_eng_topic7](epoch-4-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 62.81% | 62.80% |
