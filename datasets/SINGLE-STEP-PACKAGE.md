# 论文单步数据包

本包可从此目录直接使用。给定一段语音和一个固定的候选菜单，模型输出每项成立的概率，harness 一次完成 Choice 或 Select。论文若仅授权某些源域训练，应按来源选择 TRAIN。这里给出的 245,543 条是可用训练池，实验训练量需另报。

| 内容 | 录音或题数 | 用途 |
|---|---:|---|
| `data/test.jsonl.gz` | 124,534 | 主测试。Choice 共 88,588（SLURP 意图 13,078、STOP 根意图 75,510），Select 共 35,946（Audio2Tool 工具 27,518、SpeechFCEval 工具 1,252、AISHELL-NER 实体类型存在性 7,176） |
| `data/train.jsonl.gz`、`data/dev.jsonl.gz` | 245,543、56,631 | 原标、可用官方信息、音频定位、家族与已知说话人。用 TRAIN 作配对或采样，按 DEV 的协议选模型 |
| MMSU 全量／语音专题 | 5,000／698 | 独立外部横比，专题包含于全量。全量中还有非语音题，保持官方口径 |
| 改口 Choice／SLURP 菜单回放 | 516／13,078 | 同原声附加诊断。菜单回放从同一份分数读出两个菜单 |
| `data/slurp_clean_test.jsonl.gz` | 12,991 | 论文 SLURP clean TEST 录音索引，2,947 个来源句组。它是主测试中 SLURP 的子集，沿用主测试中的题号、官方标签与录音引用 |
| `data/menus.json`、`restricted.json`、`difficulty.jsonl.gz` | 按视图 | 候选规约、缩减菜单及逐题难度。不同视图可能共用同一录音 |

主测试用 `--track flat-v2`。录音和源语料按原发布条款从官方引用获取。宏平均 F1 和偏序奖励的论文实验需依各研究协议另外预登记；包自带的通用 Choice 评分输出 Top-1，Select 评分输出集合与成员指标。两类结果分开陈述。来源与原标锁、逐条选样键在 `engine/locks/`，本包清单和内容哈希见 `receipt.json`。快照来源为 [multimodal-jev 单步工程](https://github.com/chaosxingxc-orion/multimodal-jev/tree/73b5712/datasets)。

**与投稿主表的口径。** 论文协议将 SLURP 的 12,991 条 clean TEST 用于 top-choice macro-F1。构造器按发布方清单逐项核对 27 个句组的 87 个录音文件名，再从 13,078 条原生 TEST 导出论文录音索引。本包的 Choice 候选和通用评分沿用 Spoken JEV 单步协议。复算论文主表时应使用论文指定的候选定义及 macro-F1。论文另列的 MINDS 3,270 和 SIB-FLEURS 320 迁移端点沿用各自的评测清单。[SLURP 清单及哈希](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/docs/engineering/slurp-quality-hold-v1.md)

从本目录执行以下命令。已有冻结数据可直接校验、导出或打分。

```shell
python single_step_bundle.py verify
python engine/evaluate.py export --data data --track flat-v2 --view slurp-choice --out slurp-inputs.jsonl
python engine/evaluate.py score --data data --track flat-v2 --view slurp-choice --evidence membership --predictions slurp-probabilities.jsonl --out slurp-score.json
python engine/train.py --data data --task slurp --per-group 100 --speaker-disjoint --out supervised.jsonl
python engine/resources.py audio --cache cache --manifest data/test.jsonl.gz --out test-audio
```

从上游重新构建需 Python 3.11+、网络或已准备好的来源缓存。原始录音可能是大型归档，数据包附录音引用。重建先校验固定上游，再保留单步分片，并逐文件与本包收据比对。输出需选新目录。

```shell
python -m pip install -r requirements.txt
python single_step_bundle.py rebuild --cache cache --out rebuilt
python single_step_bundle.py verify --base rebuilt
```
