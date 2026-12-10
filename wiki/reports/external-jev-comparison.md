# 开源音频 Jev：在相同录音和候选上比较

先用 MMAR 的官方题目复核推理与评分，再用 MINDS-14 完整菜单比较意图判决。SLURP 另测候选集合对成绩的影响。此页只有候选敏感性的本地回放结果；外部模型成绩来自作者，尚未经本项目同题复测。

## 为什么要冻结逐题菜单

在 [218 E4 的逐条概率](../../experiments/results/218-test-reports/transcript-alignment-v3/epoch-4-SLURP_clean_TEST60.jsonl.gz)上，固定 12,991 条录音和模型分数，仅改变参与竞争的标签：

| SLURP 意图菜单 | Top-1 |
| --- | ---: |
| 全部 60 个候选 | 86.78% |
| 真标签 + 均匀无放回抽 35 个负标签 | 89.74% |
| 真标签 + 均匀无放回抽 7 个负标签 | 95.84% |
| 只删除每条录音当前模型得分最高的负标签（剩 59 类） | 93.01% |

复算时按分数降序、标签 ID 升序解决并列，完整菜单胜者与归档逐条一致。若真标签前有 h 个负标签，K 选 1 的精确胜率是 C(59−h,K−1)/C(59,K−1)，对录音取平均；不能选足时分子为零。均匀 8 选 1 只以 7/59 的概率包含指定的最强负标签。删最高负标签会使 810 条原排名第二的录音转对。这是读取既有分数的敏感性诊断，不是外部模型的预测；整份菜单共同前向的模型必须按菜单重新推理。

[AudioJev 原文](https://arxiv.org/html/2610.01293v1)报告内部说话人隔离的 384 个测试音源，候选数 2/4/8/16/36，其中 8 选 1 为 95.14%；官方 TEST 另取 512 条，8、36 个候选汇总为 91.89%。未在论文和公开推理仓库定位到可重建逐题负标签的清单；随机换序不等于随机抽标签。不能断言作者排除了难负例。[公开接口的 36 候选上限及本项目 68/60 类口径](SLURP-68-source-cards.md)。

## 数据集与执行口径

| 数据集 | 对齐方式与验收 |
| --- | --- |
| MMAR | 三家均有文献结果。用官方 1,000 题、原音频、原候选及顺序、publisher word-set scorer；空选项和多答案不删题。单个发布权重对应单权重参照，不用三个种子的均值替代。 |
| MINDS-14 | AudioJev 和 Qwen 均报告意图。本项目封存 3,270 条，每条完整 14 选 1，分别报准确率和 macro-F1。AudioJev 的 672 条、六种语言变体另表；Qwen 的专项微调权重与通用权重也须分表。 |
| SLURP | clean TEST60 是 12,991 条、每题 60 个意图；不评分槽位。对所有模型另建 @8/@36 两臂：一臂均匀无放回抽负标签；另一臂按源 TRAIN 的有向混淆表，为每个真类优先放入易误收其录音的意图，再补齐。每题包含真类；固定 seed、并列处理、候选措辞和顺序，先保存菜单及哈希再推理。禁止按参评模型的 TEST 分数删难例；这种构题衡量给定菜单后的排序，不衡量线上检索能否召回真类。 |
| SIB-FLEURS | 相同 320 条英语录音、完整 7 话题；衡量跨任务迁移。Qwen 的 FLEURS-20 语种识别是另一任务。 |
| MMAU | 优先在公开 mini 的 1,000 题上对齐。Optio 的 mini 与其他论文的 full 不直比；hidden 走官方评分，不能用公开部分代替。 |
| MMSU | Optio 的 5,000 题与 AudioJev 的 3,931 道短音频不同；用固定 ID 交集对照，同时报告各自原始人口、未匹配数。 |
| ESC-50 | Qwen 与 Optio 都报告，50 个声音类别适合测长菜单与换序。冻结同一 2,000 条录音和两份排列，单次预测与双次概率平均分报。AudioJev 单次不支持该 50 类菜单。 |

每题保存录音 ID、真标签、菜单版本/顺序、各候选得分、预测和失败原因。全分母报告覆盖、准确率；封闭意图或话题另报固定标签集 macro-F1。同录音结果做配对对照。菜单难度可额外报告：按完整菜单参考模型测得的最强负标签入选率（诊断，不参与构题）。TEST 不用于拟合阈值或调整菜单。

## 获取资产与复核来源

| 发布方 | 权重、代码与数据来源 |
| --- | --- |
| AudioJev | [权重](https://huggingface.co/shlv/AudioJev/tree/d23dddb9669021bb2ef8cae5c07fe24b3e35702d)；[推理代码](https://github.com/SihanLv/AudioJev-Inference/tree/8eeeab5e77d2c410fd6058e7bdf2b4125f11903e)。训练数据构成见论文附录 A；公开原始 SLURP 不等于作者逐题清单。 |
| Qwen-Audio-Jev | [通用模型](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev/tree/be16029396113b809b8ca5212b7851152f67fda4)和 [Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny/tree/f4175255f4c0d62389bab13ec17057b531af072e)，权重 CC-BY-NC-SA-4.0；[基准与逐题复现入口](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/abc15703fac4f10cb3b5b8e4596360e93bf1e102)。 |
| Optio-Audio-Jev | [官方实现与权重入口](https://github.com/idiap/optio-audio-jev/tree/97b3216ee2d4139da101ee47b83cbd1ab64ded9e)：7B 权重与 30B adapter 是两项独立资产，后者另需 Qwen3-Omni-30B-A3B-Instruct。仅持有底座不能复现 Optio。|

公共测试资产可复用；作者专有划分、需申请的语料、隐藏榜单答案不得视作已发布测试清单。模型的其他训练与专项评测数据不并入上述共同面板：[Optio 分数据集获取方式和许可](https://github.com/idiap/optio-audio-jev/blob/97b3216ee2d4139da101ee47b83cbd1ab64ded9e/docs/datasets.md)、[Qwen 基准目录](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/abc15703fac4f10cb3b5b8e4596360e93bf1e102/benchmark)。对照前再核对任务输入和数据身份，不能仅凭目录同名认定同一评测。
