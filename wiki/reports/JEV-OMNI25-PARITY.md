# JEV-OMNI25-PARITY　配置切换与 BF16 训推验收

[冻结口径](../../experiments/tpo-omni-provider-parity-v1.md) · [接入指南](../../docs/engineering/model-provider-v1.md)

以下为 2026-11-21 的历史收据。两款官方权重已下载并校验。固定镜像内，3B 和 7B 均完成真实录音的音频前处理与策略初始化。对照的两段录音分别有 250 和 320 个有效 Mel 帧，与官方处理器一致；变长 Choice 覆盖 1、2、3 个真实候选及 NONE。用于全量封包的 seed 317 策略收据分别保存，四份处理器文件摘要逐项相同。

2026-11-21 11:41 UTC 核验 181，CPU 缓存版本 v0.0.206 已编码 TRAIN 6,400 / 40,513 条、TEST 6,144 / 12,991 条。上一个 CPU 包 v0.0.205 在并发初始化时遇到 Transformers 延迟导入冲突。后继版把处理器初始化串行化，保留编码并发。当前仍需跑完并收集全量独立审核。

vLLM 0.30.0 的 CPU 输入预检已通过。两款模型各用两段真实录音，分别走 Noul 和三种带 NONE 的 Choice，共 16 个输入。vLLM 解析后的 token、BF16 Mel、有效帧数与 HF 输入逐项相等，并通过模型实际使用的音频输入 schema。

单卡探针 v0.0.205 等待 JEV-204 审核终态。v0.0.207 接续脚本已收集两份初始化策略，等待缓存审核，然后用共同的训练入口生成有限窗口包。只有对应的单卡 HF/vLLM 收据通过，才派发该模型的多卡验收。这些收据未给出 NPU 通过结论或正式训练结果。

| 阶段 | 证据目录（相对于本地运行操作根） |
| --- | --- |
| 初始化收集 | `omni25-provider-cpu-assets-v0.0.205/operations/init-{3b,7b}-collected.json` |
| vLLM 输入预检 | `omni25-provider-frontend-v1/vllm-frontend.json`，SHA-256 `a0518bcf5b753e1acf8bccc8d2c1eb9775d69dd180334ba25c07ad3cd95876e9` |
| 新缓存构建及独立审核 | `omni25-provider-cpu-assets-v0.0.206/operations/` |
| 单卡探针及阻塞状态 | `omni25-provider-parity-v0.0.205/operations/` |
| 两步验收封包及接续 | `omni25-provider-package-v0.0.207/` |
