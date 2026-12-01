# JEV-OMNI25-PARITY：语音基座接入验收

验证同一套 Jev 工程能否通过配置加载 Qwen2.5-Omni 3B 和 7B，在直接消费音频的情况下，让 BF16 训练与推理得到一致的判决。实验固定模型各自的官方 revision、初始 LoRA、marker、单层 Jev head 与处理器；每项比较都在同一个模型和同一份策略内进行。[模型身份](../docs/research/qwen-audio-backbones-after-2025.md) · [配置接口](../docs/engineering/model-provider-v1.md)

| 阶段 | 输入与资源 | 验收 |
| --- | --- | --- |
| CPU 前处理与封包 | 源域 clean SLURP TRAIN 40,513 条与 clean TEST 12,991 条分别封存。两款模型共享一致的处理器资产和输入特征；不占用 NPU。 | 独立脚本遍历完整输入，核对人口、音频、provider、处理器及缓存的张量身份；同一训练入口封出两份独立策略。 |
| 单卡 HF / vLLM | 181 上每款一卡。固定两段异长真实录音，测 Noul 和 1、2、3 项候选加 NONE。LoRA r64 / α128，取一次 BF16 更新后的策略对照。 | HF 单条与批量、训练前向与推理前向、保存重载及 HF/vLLM 分别比较；概率最大绝对误差 ≤ 2e-7，Top-1 与 0.5 阈值零翻转。vLLM 核对实际加载的 LoRA 槽、marker、head 和请求身份。 |
| 两步多卡验收 | 单卡通过后才进入。181 上六卡 veRL/FSDP actor，两张卡各运行一个单卡 HF reference。沿用 [单阶段目标与日程](../configs/experiments/tpo-single-stage-model-design-v1.json)，只运行前两步，global batch 384，microbatch 8，初始 seed 317。 | 固定 anchor 检查与每个 macro 的 actor/reference 概率对齐采用原有阈值。核对两步有效更新、reference 从上一步刷新以及 LoRA/head 导出收据。 |

调度优先级在 JEV-204 之后；CPU 准备提前执行。任一架构或引擎失败保留准确句柄和首次分歧，调整另封新包，沿用同一容差。两步验收用于工程准入；正式效果、完整评测与跨数据集迁移另行登记和执行。
