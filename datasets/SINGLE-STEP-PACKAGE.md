# 论文单步数据包

本包冻结单步评测协议 `flat-unified-v1`。模型一次提交固定菜单中每项成立的概率，harness 在全部 124,534 题上评分 Select，并在其中 88,588 道原生 Choice 题上同时评分 Top-1。这两个分母互相包含。安装后参见 `TASK.md` 的任务定义、判分示例及分母。245,543 条为可用训练池，论文实际训练用量按获准来源另报。

| 内容 | 录音或题数 | 用途 |
|---|---:|---|
| `data/test.jsonl.gz` | 124,534 | 主测试。88,588 道原生 Choice（SLURP 意图 13,078、STOP 根意图 75,510）和 35,946 道原生 Select（Audio2Tool 27,518、SpeechFCEval 1,252、AISHELL-NER 7,176）统一提供 Select 统计 |
| `data/train.jsonl.gz`、`data/dev.jsonl.gz` | 245,543、56,631 | 原标、可用官方信息、音频定位、家族与已知说话人。用 TRAIN 作配对或采样，按 DEV 的协议选模型 |
| MMSU 全量／语音专题 | 5,000／698 | 独立外部横比，专题包含于全量。全量中还有非语音题，保持官方口径 |
| 改口 Choice／SLURP 菜单回放 | 516／13,078 | 同原声附加诊断。菜单回放从同一份分数读出两个菜单 |
| `data/slurp_clean_test.jsonl.gz` | 12,991 | 论文 SLURP clean TEST 录音索引，2,947 个来源句组。它是主测试中 SLURP 的子集，沿用主测试中的题号、官方标签与录音引用 |
| `data/menus.json`、`restricted.json`、`difficulty.jsonl.gz` | 按视图 | 候选规约、缩减菜单及逐题难度。不同视图可能共用同一录音 |

主测试入口是 `--view all`。一份提交覆盖五个来源，任意题序均可。结果中 `results.overall.choice` 同时给出原生 Choice 上的 Top-1 和 Select 完全正确率，`results.overall.select` 给出全部题的 Select 统计，`macro_task_select_exact` 给出五个任务等权的集合完全正确率。录音按原发布条款获取。来源锁在 `engine/locks/`，包内清单与哈希在 `receipt.json`。[工程源代码](https://github.com/chaosxingxc-orion/multimodal-jev/tree/main/datasets)

**与投稿主表的口径。** 论文协议将 SLURP 的 12,991 条 clean TEST 用于 top-choice macro-F1。构造器按发布方清单逐项核对 27 个句组的 87 个录音文件名，再从 13,078 条原生 TEST 导出论文录音索引。本包的 Choice 候选和通用评分沿用 Spoken JEV 单步协议。复算论文主表时应使用论文指定的候选定义及 macro-F1。论文另列的 MINDS 3,270 和 SIB-FLEURS 320 迁移端点沿用各自的评测清单。[SLURP 清单及哈希](https://github.com/chaosxingxc-orion/multimodal-jev/blob/main/docs/engineering/slurp-quality-hold-v1.md)

从本目录执行以下命令。已有冻结数据可直接校验、导出或打分。

```shell
python single_step_bundle.py verify
python engine/evaluate.py export --data data --track flat-unified-v1 --view all --out inputs.jsonl
python engine/evaluate.py score --data data --track flat-unified-v1 --view all --predictions probabilities.jsonl --out score.json
python engine/train.py --data data --task slurp --per-group 100 --speaker-disjoint --out supervised.jsonl
python engine/resources.py audio --cache cache --manifest data/test.jsonl.gz --out test-audio
```

提交文件每行包含一个题号与候选 ID 到概率的映射，例如 `{"id":"题号","probabilities":{"A":0.82,"B":0.63,"C":0.05}}`。必须使用导出题面的真实 ID 并覆盖全部候选。SLURP 论文清单用 `--view slurp-clean-choice`，MMSU 用 `--view mmsu_full_reference` 或 `--view mmsu_speech_tasks`，改口题用 `--view repair_choice`。分别导出、提交及评分。复算旧版主表可显式使用 `--track flat-v2` 及其原生分视图；复算旧版外部对照和改口诊断可用 `--track original`。

从上游重新构建需 Python 3.11+、网络或已准备好的来源缓存。原始录音可能是大型归档，数据包附录音引用。重建先校验固定上游，再保留单步分片，并逐文件与本包收据比对。输出需选新目录。

```shell
python -m pip install -r requirements.txt
python single_step_bundle.py rebuild --cache cache --out rebuilt
python single_step_bundle.py verify --base rebuilt
```
