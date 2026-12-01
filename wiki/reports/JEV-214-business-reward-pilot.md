# Stage2 业务奖励的共享参数小试与规模实验决策

建议进入源 TRAIN 大规模对照验证，保留联合奖励、Select-only 和全局概率缩放三个对照。可以直接放大的训练范围是冻结原模型、扩大样本量、更新同一种共享读出层。最清楚的收益是等价录音中较弱一端的真卡概率提高。现有结果仍允许 Choice 的额外排名收益为零。放开整个 LoRA 的优化属于后续需要重新有限验收的算法迁移。

在 CPU 上训练 4,706 个可学习参数，各臂同初始化、同数据、24 次 Adam 更新。输入为 214 实际单卡音频推理的原始 logit、冻结卡面的 token 特征和 212 已审核的卡前 1,024 维语音向量。语音向量依赖 212 检查点的语音读出，在目标部署中需绑定同一语音分支或另验等价实现。共享的双线性映射可随音频和卡面改变排序，公共正斜率可调节概率尺度。录音 ID、说话人 ID、参考文本和标签均不进入读出，参考文本只用于隔离同措辞的组。首次试验已登记训练划分、预算与门槛，后两轮在各自确认人口评分前提交了修订协议。小试解决的是源域 Stage2 学习问题，冻结的 214 Stage1 曾见过源 TRAIN。[预登记及三轮修订](../../experiments/stage2-business-reward-pilot.md)

| 最后一轮，独立于 Stage2 小试训练的源 TRAIN 分组 | Top‑1 macro-F1 ↑ | 准确率 ↑ | 异人同句真卡分差 P90 ↓ | 两端中较低的真卡概率均值 ↑ | 真卡 / 负卡 Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 冻结 214 Stage1 | 93.08% | 95.77% | 4.49 点 | 88.22% | 0.01908 / 0.00689 |
| Choice-only | 93.08% | 95.69% | 4.89 点 | 86.42% | 0.02326 / 0.00663 |
| Select-only | **93.68%** | **96.08%** | 4.22 点 | **91.67%** | **0.01209** / 0.00691 |
| 两支共同更新 | 93.21% | 95.85% | 4.07 点 | 91.51% | 0.01235 / 0.00688 |
| 只应用联合模型学到的公共斜率 | 93.08% | 95.77% | **4.02 点** | 90.87% | 0.01398 / **0.00662** |

Choice 取 2,600 条录音，每条在 68 张卡中取最大值，宏平均覆盖有真实支持的 56 类。成员 Brier 取 2,000 条，异人同句主指标覆盖 1,000 个去重逐卡录音对。分差由原始 sigmoid 计算。联合相对冻结端点的 F1 差为 +0.13 个百分点，按 1,516 个组重采样的 95% 区间为 [−0.62, +0.66]。主格 P90 差为 −0.42 点，按 534 个同句组重采样的区间为 [−0.65, +0.04]。弱端提高 3.28 点，区间 [+3.12, +3.44]。多对共享录音或说话人，这些区间只刻画该分组方法下的波动。五项工程门槛全部通过，门槛是预登记的点估计方向和分侧 Brier 容差。[全量分组结果](JEV-214-business-shared-credit.json) · [独立复算](JEV-214-business-credit-verification.json)

三轮验证分别挑战了不同假设。第一轮用原始 Choice 对数份额和同卡 Select 共同更新，困难/回放留出 F1 从 58.87% 降到 57.40%，同句分差 P90 从 8.86 扩到 12.56 点，尽管训练目标改善且准确率上升。第二轮改为最强错卡排序和独立尾部项，仍出现共享概率尺度冲突。共同斜率降至 0.813，弱端从 87.85% 降到 81.44%。同一批数据的 Select-only 却改善了 F1 和弱端。第三轮保持第二轮的 reward 定义和训练预算，把 Choice 的参数信用限制在排序分支，再检查对 Select 的影响。后两轮分别使用 214 难例构造时已隔离的源 TRAIN 校准人口的 3/5 与 2/5 哈希组。两批均排除了第一轮用过的音频哈希、录音 ID、源组和规范化措辞。不同轮人口的绝对成绩应分别解读。[首轮](JEV-214-business-shared-pilot.json) · [第二轮](JEV-214-business-shared-confirm.json)

**最终 Choice reward** 直接作用于真卡与当前最强错卡的 logit 间隔。令 $z=\log(p/(1-p))$，$m=z_y-\max_{c\ne y}z_c$。取

$$
R_C=-T\log(1+\exp((\gamma-m)/T)),\qquad T=0.35,\quad\gamma=0.20 .
$$

这里的 0.20 是自然对数几率单位。仅在单真类、菜单完备的可信监督上计算。每批以观测类频和有支持类别均匀分布各占一半计权。若 $m\le 0$，风险 $-R_C$ 至少为 $T\log(1+\exp(\gamma/T))$。因此用风险除以该常数，得到 Top‑1 错误指示量的上界。对 $m$ 的奖励导数为 $\sigma((\gamma-m)/T)>0$，修复错排时有梯度。该上界针对错误率，macro-F1 仍由留出预测直接计算。

**最终 Select reward** 包含单卡成员正确性和配对正确性。单卡项按真卡、负卡分别取 Brier 风险，再各给一半权重，保护判决两侧。该加权口径的风险最优值会随抽样先验变化，实际部署概率需用代表性人口独立检查，不能以该风险证明绝对校准。

对同卡的一对录音，定义各自正确侧概率 $s_i=y_i p_i+(1-y_i)(1-p_i)$，分差 $D=|s_1-s_2|$。组容差 $\tau_g$ 取本轮训练面板冻结起点的分差 P90。置 $e=1-(s_1+s_2)/2+[D-\tau_g]_+/2$。等价边的奖励为

$$
R_E=-\tfrac12 e^2-5[D-\tau_g]_+^2.
$$

在超差区间，第一项只奖励改善较弱端。第二项惩罚超差，可以把梯度分给两端，包括压低较强端。因此必须同时验收弱端和正侧 Brier，保留实测 P90。对业务跨界，使用各自成员真值与 $\tau=0$，奖励为 $-\max_i(1-s_i)^2$。Select 内成员与配对各占一半。配对预算对已证明的等价真卡、等价负卡、有向跨界分别分配 70%、15%、15%。每格使用自己的分母，空格单列。这些系数是本轮试验选择，不宣称最优。[奖励配置](../../configs/reviews/stage2-business-reward-confirm.json)

**同一 Bernoulli 策略的信用计算。** 两支各自在当前前向读出的 $p$ 上计算 $g=\partial E[R]/\partial p$。正质量节点用其分母权重 $\rho$ 归一，按 $\mathrm{logit}(q)=\mathrm{logit}(p)+\mathrm{clip}(g/(\beta\rho),-1,1)$ 生成一步目标，$\beta=1$。这是有界 logit 位移下，线性化效用减 $\beta\rho\,\mathrm{KL}(q\Vert p)$ 的精确最大值。两支通过同一个 actor 的 Bernoulli KL 投影给出梯度。Select 的 Adam 提议位移为 $d_S$。Choice 用同一对角预条件器提出修正，排除公共尺度和偏置，并投影到以下集合后执行一次合并更新 $d_S+d_C$。

$$
\nabla L_S^\top d_C\le0,\qquad d_S^\top d_C\ge0,\qquad
\|d_C\|\le0.25\|d_S\| .
$$

$L_S$ 为当前批 **真实 Select 风险**，独立于镜像目标的 KL。零修正总是可行。代码对前两项半空间执行欧氏投影，再收缩至半径。两约束是过原点的锥，向零收缩保留可行性。它保证 Choice 的附加位移在当前批对 Select 不造成一阶损害。有限步、其他批和留出风险仍以实测为准。24 次更新均有非零 Choice 信用，附加位移的真实 Select 风险内积均小于零，Choice 镜像代理梯度内积也均小于零。中心差分对 Choice、成员、等价和跨界四类风险的最大导数误差为 $1.10\times10^{-10}$ 以内。[信用约束](../../configs/reviews/stage2-business-credit-assignment.json) · [共享参数更新](../../tools/reports/confirm_stage2_business_rewards.py)

**规模实验需要回答的问题。** 联合模型修正 17 条、新错 15 条。新增错误中 14 条原本判对但原始概率间隔小于 0.10，初始间隔至少 0.10 的 2,274 条没有翻转。6 条修正来自 general_quirky，4 条新增错误来自 calendar_set。Select-only 在相同确认人口上的 F1 比联合方案高 0.47 个点。公共斜率自身已能解释大部分同句分差改善。异人同句负卡分差 P90 从 18.79 扩到 20.43 点，最终确认人口可审核的跨界对为零。规模试验应保留 Select-only 与公共斜率对照，按固定 selection 和独立 SLURP/MINDS 评估排序、原始概率质量、强弱两端及边界行为。若联合方案未比这些对照取得可重复的额外业务收益，沿用更简单的方案。当前准入范围是开展有对照的大规模实验，工程证据来自真实音频的冻结模型输出与 CPU 上的共享读出训练。

复现时使用已归档的 214 Stage2 包、212 epoch2 卡前语音向量包、冻结标注与真人 release，按下方入口指定位置。脚本验证逐块身份、人口、声学缓存和卡面。输出头参数与逐录音预测保存在本地证据目录，仓库仅保存聚合与摘要。

```bash
PYTHONPATH=.:src python -m tools.reports.confirm_stage2_business_rewards \
  "$STAGE2_PACKAGE" "$SPEECH_VECTORS_PACKAGE" "$TRAIN_ANNOTATION" "$SPEAKERS" \
  configs/tasks/slurp/train-derived-68-cards-v1.json "$SOURCE_RELEASE" \
  configs/reviews/stage2-business-rewards.json configs/reviews/stage2-business-reward-pilot.json \
  configs/reviews/stage2-business-reward-confirm.json "$ARTIFACTS" "$REPORT" \
  --assignment configs/reviews/stage2-business-credit-assignment.json
PYTHONPATH=.:src python -m tools.reports.verify_business_reward_pilot \
  "$ARTIFACTS/predictions.npz" "$ARTIFACTS/panels.json" "$REPORT" \
  configs/reviews/stage2-business-credit-assignment.json "$VERIFICATION"
```
