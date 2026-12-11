# Spoken JEV Decision

给定一次中／英文发言，语音模型对每条语义规约给出成立概率。Agent harness 选择要查询的规约，并据此决定选哪一项、接收哪些项，或进入哪个子任务。本目录发布构建代码、固定来源、逐题选取索引、训练导出器和评分器。原始语音按引用从发布方取得。

**A 组单步判决**的全部 124,534 题均评分 Select，其中 88,588 道原生 Choice 同时评分 Top-1。模型对同一候选菜单给一次成员概率，harness 用同一份概率完成两种读出。MMSU 保留独立的外部对照。[冻结任务定义](SINGLE-STEP-TASK.md) · [单步数据包及构建方式](SINGLE-STEP-PACKAGE.md)

**B 组的 SLURP 任务采用并行意图与槽值对判决。** 最终节点逐项校验给定的完整方案，harness 按概率采纳或拒绝。标准菜单每句有 1 个正确方案与 0 至 10 个可追溯到原句的错项。锁定测试集有 148 段英语录音，其中 107 段可成对测量上游漏判后采纳已有完整项、完整项缺供时正确全拒。判决正确率和完整方案交付率分别报告。[任务、构建和评分](SLURP-GROUNDED-FRAMES.md)

**v5 覆盖官方意图与槽位，并分别度量语音和语义多样性。** 训练有 10,872 句、32,258 条语音引用，覆盖 60 种意图和 55 种槽位。扩展 Test 有 978 句、2,146 条真人录音，达到其官方原标的 59 种意图和 53 种槽位。余下三类由官方 Devel 单列诊断。原 148 段主测试继续用于同题比较。[v5 规约与复建](SLURP-DIVERSITY.md) · [逐类句数、真人数与模板数](SLURP-DIVERSITY-COUNTS.md) · [v4 业务与语义分层](SLURP-COVERAGE.md)

**串行业务执行**的训练与主评测均锁定 SpokenFC Level 2。Train-ID 有 3 段，Test-OOD 有 9 段，每句 2 个有依赖的业务动作，分别支持 9 和 27 条受控回放。VoiceAgentBench 作为外部试评单列。[同源分区、步数与整链奖励](SPOKENFC-CHAIN.md) · [外部执行回执试评](ACTION-ONLY.md) · [STOP 语义路由](SERIAL-TRAIN-AUDIT.md)

v1 的 79,700 条单步测试与 44,834 条 STOP 条件子菜单测试保留为历史协议，仍按原人口复算。[v1 冻结分组](TRACKS.md)

**数据与既有协议**　[五级难度与原视图](EVALUATION.md) · [数据来源及划分](DATA.md) · [基础包收据](locks/receipt.json)

**与已有研究怎样对齐**　[实体类型、连续读出与依赖路由的原文核查](RELATED-WORK.md)逐项列出两篇语音 Jev 论文的实测端点、DAG 的已有先例，以及本项目可单独主张的贡献。

**如何解读成绩**　[评测方案的十轮审稿](REVIEW.md)给出三级菜单回放的指标恒等式、四级分支的有效分母，以及面向 agent harness 的概率和动作指标。

**历史路由诊断**　[v1 决策图和逐题导出方法](DECISION-GRAPHS.md)列出各视图的串行、并行与串并行依赖。可按题目 ID 查看完整策略图，也可从 STOP 的第一阶段概率复算实际激活的分支。

## 从空目录构建

需要 Python 3.11+。以下命令从仓库根目录执行，示例环境使用独立的 Python 虚拟环境。首次下载包含 MMSU、MInDS-14 的 Parquet 和 CATSLU 归档；可以在联网机器准备缓存，再在离线机器构建。

```shell
git clone https://github.com/chaosxingxc-orion/multimodal-jev.git
cd multimodal-jev
python -m pip install -r datasets/requirements.txt
python datasets/resources.py metadata --cache .local/spoken-cache
python datasets/build.py --cache .local/spoken-cache --out .local/spoken-v1
python datasets/audit.py --data .local/spoken-v1
python datasets/tracks.py --data .local/spoken-v1 --check
python datasets/action_only.py build --data .local/spoken-v1 --cache .local/spoken-cache
python datasets/test_action_only.py
python datasets/test_protocol.py
python datasets/test_continuous.py
python datasets/test_state_v3.py
```

要将单步数据和构建工程交给论文作者，可在基础包生成后执行下列命令。新目录包含训练、开发、官方原生测试、SLURP clean 论文录音子集、外部对照及其独立校验收据。

```shell
python datasets/single_step_bundle.py install --base .local/spoken-v1 --out .local/paper/dataset
python .local/paper/dataset/single_step_bundle.py verify
```

构建器核验发布方文件的 SHA-256，按冻结清单回到相应源记录，恢复原标、候选及音频引用，并检查每个分片的条数和内容摘要。输出目录必须是新目录。失败的构建不会成为可用版本。Google Drive 若暂时限流，可以手动将作者发布的 CATSLU 训练归档存到缓存的 `cats` 文件，原命令会核验同一哈希并继续。

| 产物 | 用途 |
|---|---|
| `slurp-diversity-v5/` | 全标签来源、多读音清单、语义结构与原句分层采样、配对与未见结构评分。 |
| `slurp-coverage-v4/` | 业务与语义分面板的对照包，含固定主测试及逐类联合覆盖。 |
| `slurp-grounded-frames-v3/` | 冻结的同句判决对照，含负例依据、盲清单、配对漏供条件与全拒评分。 |
| `slurp-parallel-frames-v2/` | 历史固定 1 正 10 负菜单，用于复算该版结果。 |
| `slurp-decision-chain-v1/` | 历史串行前缀版，仅用于复算该版协议。 |
| `slurp-parallel-select-v1/` | 并行前置、组合采纳及单独的完整／缺供面板，按句等权评分。 |
| `spokenfc-chain-v1/{train,test}.jsonl.gz` | 当前串行执行链同源训练与主测试，含官方监督、语音引用及 Top-1 回放评分器。 |
| `serial-execution-train-v1/train.jsonl.gz` | 历史双来源训练清单及其奖励接口。 |
| `action-only-v1/test.jsonl.gz` | 冻结的 VoiceAgentBench 外部试评及其原评分口径。 |
| `continuous-scale-v1/{test,train}.jsonl.gz` | 旧版查询回放的测试、兼容训练和所在源分区。按 `--population scale` 复算全部录音；`scale-text` 对每个文本键取一条。 |
| `continuous-v3/{test,train}.jsonl.gz` | 独立的连续决策试题及训练请求，保留原标、音频引用和已公布规则的标识 |
| `continuous-v2/{official-audit,pilot-test}.jsonl.gz` | 40 条 VoiceAgentBench 原始证据与逐条取舍，13 条出行试评题及其录音引用 |
| `tracks-v1/{single-step-test,dag-test,dag-train,dag-dev}.jsonl.gz` | v1 两组测试分片与 STOP 结构路由训练／开发监督 |
| `train.jsonl.gz`、`dev.jsonl.gz`、`test.jsonl.gz` | 原生任务逐条记录，含音频定位、上游标注、任务真项及来源定位 |
| `menus.json`、`restricted.json`、`branches.json` | 常规规约、缩减菜单、由训练树生成的父子菜单 |
| `mmsu_full_reference.jsonl.gz`、`mmsu_speech_tasks.jsonl.gz`、`repair_choice.jsonl.gz` | 论文横向对照与语音专项，保留原候选或明确标记的项目投影 |
| `stop-branch.jsonl.gz`、`difficulty.jsonl.gz`、`counts.json` | 分支测试、每个“题 ID × 评测视图”的 1–5 级与语义因素、实际人口 |

## 获取语音与训练监督

下载器同时支持原始 URL、tar 成员和 Parquet 行。它输出录音文件及 `audio-index.jsonl`，把原定位符连接到本地相对文件名与本次读取的 SHA-256。已有官方逐条哈希时会验证。用 `--manifest` 选择需要的范围；同一压缩归档内的成员会按一次顺序扫描获取。全量语音可能显著大于标注缓存。

```shell
python datasets/resources.py audio --cache .local/spoken-cache --manifest .local/spoken-v1/repair_choice.jsonl.gz --out .local/repair-audio
python datasets/train.py --data .local/spoken-v1 --task entity --per-group 100 --seed 12 --speaker-disjoint --out .local/entity-train.jsonl
```

训练导出每行是一条语音、一条规约及其由原标决定的 0/1 监督。以语音 ID 聚合训练规模。同一录音的多个命题有相关性。未设 `--per-group` 时导出该任务的全部训练记录；设定后按“语言、任务、真实标签组合”设上限，组内轮转可核实说话人并去除重复请求家族。`--quotas` 接收该组键到非负整数配额的 JSON，可为覆盖面广的类别单独增配。采样只遍历 TRAIN。基准提供训练池，各具体研究仍应按其协议固定获准源域。执行参数专项单列为 harness 诊断。

## 交换盲输入与模型证据

```shell
python datasets/evaluate.py export --data .local/spoken-v1 --view mmsu_speech_tasks --out .local/mmsu-inputs.jsonl
python datasets/evaluate.py score --data .local/spoken-v1 --view mmsu_speech_tasks --evidence menu --predictions .local/model-scores.jsonl --out .local/mmsu-result.json
python datasets/evaluate.py export --data .local/spoken-v1 --view entity-select --out .local/entity-inputs.jsonl
python datasets/evaluate.py score --data .local/spoken-v1 --view entity-select --evidence membership --predictions .local/entity-scores.jsonl --out .local/entity-result.json
```

盲输入只给录音引用、问题、允许的上下文及候选。调用模型时解析录音，传原声和公开规约；ID、文件路径、难度、标注和说话人字段留在加载器。预测 JSONL 使用原题 ID 和 `probabilities` 映射。须提交每个候选的有限概率及整个视图的全部 ID。成员分数可以同时高或同时低。菜单内分布必须合计为 1。参考策略的平局按原顺序处理，Select 使用含边界的 0.5 工作点。可按官方题意读取整组菜单的模型参加 Choice；用逐命题接口得到成员概率的模型也可参加 Select。概率估计的构造方式随结果登记。

分支测试先导出根问题，再把第一阶段的实际概率提交给 `route`。每条记录将得到 `branch_root` 和该分支的 `criteria`；没有可用子菜单时提交空字典。第二阶段按这些规约给出成员概率。在原预测行加入 `branch_root`、`branch_probabilities`，调用 `score`。评分器复算第一阶段决策并核对子菜单，真实父标签不进入路由。

```shell
python datasets/evaluate.py export --data .local/spoken-v1 --view stop-branch --out .local/parents.jsonl
python datasets/evaluate.py route --data .local/spoken-v1 --view stop-branch --predictions .local/parent-scores.jsonl --out .local/children.jsonl
python datasets/evaluate.py score --data .local/spoken-v1 --view stop-branch --predictions .local/two-stage-scores.jsonl --out .local/branch-result.json
```

本次验收包括数据重建、录音取样和固定策略的合成输入检查。仓库不发布模型实验成绩。
