# 评测时的投影合并配置

批量加速与模型权重分开配置。这里的「合并」指在 BF16 前向中把一个线性投影的多个 tile 合为一次 BMM，不把 LoRA 权重合入主干，也不改变训练。入口是[版本化配置表](../../configs/portable/evaluation/card-projection-profiles-v1.json)和[注入示例](../../configs/portable/operations/jev-221-online-class-mean-profile-v3-evaluation.json)。

实验配置以路径与 SHA-256 引用配置表，把需要按规格选择的面板设置成 `from_projection_profile`。控制器从已核验的端点读取基础模型身份和完整契约（含各层 LoRA A/B 形状、rank、adapter、判决头），再与镜像摘要集合、运行时、pair batch、音频 chunk 上限精确匹配。每个面板可分别指定 `backbone`、`lora_A`、`lora_B` 三个列表。例如只试验 Q 的 LoRA A 而保持 B 和主干不变，可以写 `{"backbone":[],"lora_A":["self_attn.q_proj"],"lora_B":[]}`。实际 adapter 名称从契约获取。空名单、无匹配规格或面板未登记，走声学复用与参考语言投影；显式配置成其他非合并模式的面板保留原模式。重复规格、混用内嵌合并名单或缺少逐 checkpoint 精度检查时拒绝打包。

每个端点的 `entry/projection-resolution.json` 保存匹配字段、配置表哈希与各面板最终名单。检查每个面板的正式推理是不是拿到同一名单，再检查逐值比较与评分收据。增加合并类别前，用相同权重和输入独立切换主干、LoRA A、LoRA B，并在目标卡数、批大小和并发下验证精度及峰值内存。[220 的单变量重放](../../experiments/results/jev-220-evaluation-parity-repair-v2.json)显示单独合并主干足以产生差异。有限抽查通过只说明该端点在该面板通过；不能作为新规格或新镜像的验收。

新增实验时，复用评测配置中的 `projection_profiles: {path, sha256}`，并在 `single_card_modes` 中显式将要按规格解析的面板指向 `from_projection_profile`。如果只换了 checkpoint、模型契约和推理条件均未变，仍可匹配同一条配置，但必须重做新权重的逐值抽查。改变 rank、基础模型或批宽时，无须修改 worker；只有需要开启新的合并路径，才发布新版本配置表与验收证据，并让新实验引用新哈希。不要就地修改在途包引用的配置表。

| 使用条件 | 生效的计算方式 |
| --- | --- |
| 0.6B / R128，64 对、最多 384 个音频 chunk，契约与镜像匹配；SLURP 或 MINDS | 允许 5 项主干投影和 4 项 Q/V 的 LoRA A/B 投影合批。 |
| 1.7B / R384，相同批宽，SLURP 或 MINDS | 已登记为空名单，使用参考语言投影。 |
| 220 的 1.7B / R384，32 对、最多 192 个音频 chunk，三个面板均请求按规格解析 | 当前表没有该批形状；三面板保留声学复用，均使用参考语言投影。实际收据中 `profile: null`、各面板名单均为空。 |

配置表约束投影选择；每卡同时运行多少副本仍由评测包决定。即使投影逐值验收通过，也须在计划并发下收齐所有 worker 收据，才能把该端点计为完整评测。
