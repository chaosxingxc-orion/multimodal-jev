# JEV-212-MINDS

[实验台账](../experiment-ledger.md)

此轮 14 张卡按类别名撰写，在全部 8,168 条录音上完成描述对照。平均候选 Brier 从 0.17060 升至 0.19985，按登记近邻统计的错误从 1,321 降至 1,272。TRAIN 归纳规则的 TEST 复评另列。[按类统计](JEV-212-MINDS-card-errors.json)

<!-- experiment-package:begin -->
## 实验入口执行记录

队列状态 **complete**。领取提交 `25872324e52e17c2720c85cc1715bf43d2ab08a1`，台账行 SHA-256 `c9b1a0f07df8958739117cdeea73c1cde0475fd521cefc8b3948dec41344b32b`，协议 SHA-256 `13bad155aa8767ba986c572035381c44cbee8d61a9bc7a8dc1d320ed43176e90`。
执行提交 `25872324e52e17c2720c85cc1715bf43d2ab08a1`，配置 SHA-256 `de96c997fed95e70dac066818ea6bad2637a416f933d2a5bc0d98958120fab1c`。

| 阶段 | 步骤 | 状态 | 执行方式 | 证据或待办 |
| --- | --- | --- | --- | --- |
| data | sealed-minds | audited | reused | `score-collected.json` SHA-256 `d5c027e25b9b468858eecaaab3ccdacbabf560679eff698094050a24d67a9fb3` |
| train | reuse-stage1 | audited | reused | `receipt.json` SHA-256 `3b2cb37bdc00e279016ff7251d54441dfd322b47bf03df2b8c49d56df5edad8e` |
| evaluate | evaluate-minds-cards | audited | executed | `score-collected.json` SHA-256 `c25058eb743a472bab07d903847aba7fed51582ec578865d85d101511843e72c` 评测每卡评分进程=4、MINDS_native14 stage1 vs 212 ΔF1=0.07353736597721083、MINDS_native14 stage1 vs 212 95% CI=[0.057242070055652246, 0.08959132627534484]、MINDS_native14 stage1 vs 212 结论=改善、原错转对=1021、原对转错=696；`receipt.json` SHA-256 `3b2cb37bdc00e279016ff7251d54441dfd322b47bf03df2b8c49d56df5edad8e`；`score-collected.json` SHA-256 `d5c027e25b9b468858eecaaab3ccdacbabf560679eff698094050a24d67a9fb3`；`terminal.json` SHA-256 `5d7e7862ce75250b6f2c13901d5bdacc7352a92c4db3868670a02c9afd78c5e5` |

### MINDS_native14

MINDS native14。配对人口 8,168。

| 策略 | 指标 |
| --- | --- |
| 212 Stage1 任务知识卡 | Top-1 准确率 59.59%、平均最高概率 68.56%、Top-1 macro-F1 59.62%、平均真类原始概率 65.90%、平均最强错类原始概率 60.20% |
| 212 Stage1 原始描述 | Top-1 准确率 55.61%、平均最高概率 59.45%、Top-1 macro-F1 52.27%、平均真类原始概率 54.73%、平均最强错类原始概率 51.11% |

相对 212 Stage1 原始描述，Top-1 准确率 +3.98 个百分点、平均最高概率 +9.11 个百分点、Top-1 macro-F1 +7.35 个百分点、平均真类原始概率 +11.16 个百分点、平均最强错类原始概率 +9.09 个百分点。

相对主对照，MINDS native14的 Top-1 macro-F1 上升。
<!-- experiment-package:end -->
