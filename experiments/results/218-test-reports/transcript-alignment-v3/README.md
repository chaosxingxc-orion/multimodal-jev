# JEV-218-transcript-alignment-v3：逐样本 TEST 报告

每个文件一行一条录音（gzip JSONL）；所有概率保持评测原精度。用行内的 `spec_set_sha256` 查[规约目录](specifications.json)，再用 `probabilities` 的键查各规约 ID 与版本。源码字段、授权及读取方法见[报告说明](../README.md)。[完整性清单和复算指标](manifest.json)。

| Epoch | TEST 明细 | 录音 | 每条候选数 | 有说话人 ID | 有参考文本 | Top-1 准确率 | Macro-F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | [SLURP_clean_TEST60](epoch-1-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 70.68% | 67.31% |
| 1 | [MINDS_native14](epoch-1-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 80.46% | 79.92% |
| 1 | [SIB_FLEURS_eng_topic7](epoch-1-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 49.38% | 48.68% |
| 2 | [SLURP_clean_TEST60](epoch-2-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 81.71% | 77.65% |
| 2 | [MINDS_native14](epoch-2-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 79.63% | 79.09% |
| 2 | [SIB_FLEURS_eng_topic7](epoch-2-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 54.37% | 47.52% |
| 3 | [SLURP_clean_TEST60](epoch-3-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 86.08% | 83.04% |
| 3 | [MINDS_native14](epoch-3-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 76.54% | 76.45% |
| 3 | [SIB_FLEURS_eng_topic7](epoch-3-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 56.25% | 55.71% |
| 4 | [SLURP_clean_TEST60](epoch-4-SLURP_clean_TEST60.jsonl.gz) | 12,991 | 60 | 12,991 | 12,991 | 86.78% | 83.66% |
| 4 | [MINDS_native14](epoch-4-MINDS_native14.jsonl.gz) | 3,270 | 14 | 0 | 3,270 | 70.76% | 70.40% |
| 4 | [SIB_FLEURS_eng_topic7](epoch-4-SIB_FLEURS_eng_topic7.jsonl.gz) | 320 | 7 | 320 | 320 | 42.50% | 42.97% |
