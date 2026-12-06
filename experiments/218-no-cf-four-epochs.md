# JEV-218：从 0.6B 基础模型训练四轮

检验从相同的未训练初始化出发，延长训练能否把源 TRAIN 上的排序与概率间隔改善转化为独立测试集上的 Choice、Select 收益。218 从 Qwen3-ASR-0.6B 的冻结零步策略开始，策略 ID 为 `64aeb162379baaa93c68b87542ea4d98e7e436d230eacd1584c0da7ebe9fe008`；启用原有 LoRA 与线性判决读出，Adam 从第一步新建并跨四轮连续更新，学习率 8e-5、梯度裁剪 1.0。217 无反事实一轮末点只作为结果对照。

**训练预算。** 181、175、69 各 8 卡，四桶均为单卡 micro=128，满宏批 3,072 个锚点。四个 epoch 分别覆盖完整的 109,610 条源 TRAIN，沿用采样种子并按 epoch 索引 0、1、2、3 重新采样。每轮 38 次更新，共 152 次、438,440 次锚点暴露；两步有限验收不计入预算。保留 217 的裸规约、冻结声学特征、每锚点 4 正 12 负和在线 top‑3，不加入反事实分支。六项 loss 的系数以及概率 margin=0.30 均沿用 217，四轮内不重估梯度倍率。

**收敛参照。** 按累计 TRAIN 锚点对齐，217 无反事实组的倒数两个 20% 窗口，偏序 NLL 从 2.934 降至 2.100，偏序期望损失从 0.436 降至 0.338，概率间隔损失从 0.576 降至 0.243；完整偏序比例从 42.4% 升至 56.5%，48 对全部满足 0.30 的组由 9.7% 升至 26.7%。末段仍在改善，不能仅凭总 loss 宣称已收敛。作为历史参照，在同一末段窗口，用当前六项系数重算旧 micro96 组的共享目标为 0.323，当前组为 0.416；两组训练时在线选择的负例可能不同。正例单侧一致性还需单独报告：其初始值很低也可能是四个正例一起低分。见[五段完整曲线统计](results/217-no-cf-loss-exposure.json)。

**判据。** 每轮按实际锚点数加权报告六项原始 loss、整组排序成功率、逐对及整组 margin 达标率、最弱正例概率。仅在预登记的第 4 轮末点评 TEST；按该权重在源 TRAIN 上拟合并冻结 harness 阈值，使用同一规约和测试人口复评 SLURP clean TEST60、MINDS native14 和 SIB-FLEURS eng7（24 卡 × 6 进程）。直接参照是 217 无反事实末点。Choice 主看 Top‑1 macro-F1，Select 主看全人口正确执行率并联报覆盖率及接受错误率。分别报告各集退化；训练目标变好本身不能证明跨域收益。

**工程与复现。** [训练设计](../configs/experiments/jev-218-no-cf-base-4ep-formal.json)、[派发配置](../configs/portable/operations/jev-218-no-cf-base-4ep.json)、[评测配置](../configs/portable/operations/jev-218-no-cf-base-4ep-evaluation.json)。长度表用 [prepare_plain_ablation.py](../tools/reports/prepare_plain_ablation.py) 对同一父包与投影索引指定 `--epochs 0 1 2 3` 生成，摘要写入设计。顺序为 prepare → finite → train → 源 TRAIN 校准 → 三集 TEST → 独立收集。使用 218 独立运行根，任务终态分别以 `${JEV218_ROOT}/no-cf-base-4ep/train.json` 与 `${JEV218_ROOT}/evaluation-no-cf-base-4ep/metrics.json` 为准。
