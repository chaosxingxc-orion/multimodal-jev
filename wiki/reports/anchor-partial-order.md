# JEV-218：从成员概率到组间偏序

给定规约 $c$ 与录音 $x$，模型输出 logit $z_\theta(c,x)$，部署读数为 $p=\sigma(z)$。要让同一接口既能选意图（Choice）又能决定是否接收（Select），训练需要回答两件事：**正确配对在哪些错误配对之前，以及这些配对本身应该得多少分**。218 从 0.6B 基模型零步策略开始，在同一宏批联合优化六项损失。下文描述锁定配方；四轮训练是否带来测试收益，是独立的实验问题。

## 一个锚点的 16 个判决

设锚点为规约 $A$ 的录音 $a_0$。在 68 类源菜单中，当前 actor 对 $a_0$ 的 67 张错规约做无梯度评分，按 logit 降序取前三张 $B_1,B_2,B_3$（同分保留菜单顺序）。录音取自准入的源 TRAIN，按种子 21606 和 epoch 在每类内无放回抽取。训练用裸规约，不注入 few-shot、点名排除标签或编辑对。

| 记号 | 实际参与损失的配对 | 数量 |
| --- | --- | ---: |
| $P$ | $A$ 配 $a_0$ 和三条其他同类录音；锚点记为正例 0 | 4 |
| $C$ | 固定 $a_0$，分别配三张 $B_j$ | 3 |
| $D$ | 固定 $A$，配每个 $B_j$ 类的三条录音 | 9 |

记 $N=C\cup D$，下文索引代表配对位置。只为这 16 个位置建立有梯度的计算图；同一批内重复请求可去重再还原。下文的 **48** 指 $4\times12$ 个正负分数比较，全部复用这 16 个 logits。负例身份属于配对，例如 $B_1$ 的录音配上 $A$ 是负例，并不表示其自身的标签错了。[提名实现](../../src/multimodal_jev/harness_topk.py) · [采样与配对](../../src/multimodal_jev/cartesian_harness.py)

## 成员监督：区分、定标和概率间隔

**① 双向 InfoNCE。** 对一个正 logit $u$ 和负 logits 集合 $V$，取局部 softmax 的正位置负对数：

$$
H_T(u,V)=\log\left(1+\sum_{v\in V}e^{(v-u)/T}\right),\qquad
L_{\rm ctr}=\tfrac12 H_T(z_0,z_C)+\tfrac1{2|P|}\sum_{i\in P} H_T(z_i,z_D),\quad T=0.1.
$$

第一项在同一录音上换规约；第二项在同一规约上换录音。每个正例有自己的分母，正例之间不抢份额。两项都用原始 logits，概率间隔由下文单独计算。

**② 正例一致性。** 取四个正 logit 中第二高者 $s$，令 $t=\mathrm{stopgrad}(\sigma(s))$。只拉升低于参考的正例：

$$
L_{\rm con}=\frac1{4}\sum_{i\in P}\mathbf1[z_i<s]\,
D_{\rm KL}(\mathrm{Bern}(t)\Vert\mathrm{Bern}(p_i)).
$$

在激活侧，对 $z_i$ 的导数为 $(p_i-t)/4$；参考端不回传。这样既不让单个异常高分充当教师，也不靠压低强正例实现一致。四个正例同低时此项为零，因此还需要绝对分数监督。

**③ Select 成员 BCE。** 每种角色先取均值，再分配权重：

$$
L_{\rm sel}=-\tfrac12\,\mathrm{mean}_{i\in P}\log p_i
-\tfrac14\,\mathrm{mean}_{j\in C}\log(1-p_j)
-\tfrac14\,\mathrm{mean}_{j\in D}\log(1-p_j).
$$

单项对 logit 的导数为 $p-y$ 再乘角色权重并除以该角色数量。即使负例已被错判为接近 1，也能得到向下纠正的梯度。各角色按各自的均值计分，9 条错录音不会因更多而淹没 3 张错规约。这是采样人口上的监督，不能直接把分数解释成部署人口的已校准后验概率。

**④ 全部正负对的概率间隔。** 对 $u=z_i,\ v=z_j,\ i\in P,\ j\in N$ 要求 $\sigma(u)-\sigma(v)\ge m$，其中 $m=0.30$。把 sigmoid 代入，乘以正数 $(1+e^u)(1+e^v)$，再除以 $e^u$，即得

$$
m e^{-u}+(1+m)e^{v-u}+m e^v \le 1-m.
$$

令左侧为 $S(u,v)$。对正数取对数不改变不等号，于是实现可在 logit 空间用 log-sum-exp 稳定计算同一条概率边界：

$$
L_{\rm gap}=\frac1{48}\sum_{i\in P,j\in N}
\left[\log S(z_i,z_j)-\log(1-m)\right]_+ .
$$

每对达标后贡献零，分母仍是 48。激活时 $\partial_u\log S=-(m e^{-u}+(1+m)e^{v-u})/S<0$，$\partial_v\log S=((1+m)e^{v-u}+m e^v)/S>0$。所以沿该项的负梯度会抬正、压负；零损失等价于最弱正例与最强负例也至少相差 0.30。它既不把 0.30 当 logit 差，也不允许容易配对的超额间隔抵消违约。

## 偏序策略：只要求前四位全为正例

对已提名的组，以 $w_i=\exp(z_i/T_r)$、$T_r=1$ 定义 Plackett–Luce（PL）排序策略：每一位从**尚未取走**的位置中按 $w_i$ 比例选一个。softmax 描述下一位的选择，四个正例可以依次入选。若以 $E$ 表示前四位恰为 $P$，其概率是所有合法正例前缀的质量之和：

$$
q=\Pr_\theta(E)=\sum_{\pi\in{\rm Perm}(P)}
\prod_{t=1}^{4}
\frac{w_{\pi_t}}{\sum_{j\in N} w_j+\sum_{s=t}^{4}w_{\pi_s}}.
$$

负例尾部可以任意排列，其条件概率和为 1，故只需精确求和 $4!=24$ 个前缀。若 16 个 logits 全相同，$q=1/\binom{16}{4}=1/1820$；同时平移所有 logits 不改变 $q$，这也解释了为何单靠排序无法确定 Select 的刻度。

**⑤ 集合负对数似然。** $L_{\rm set}=-\log q$ 是对已知正例集合的监督，不指定组内顺序。在相同的 $q$ 上，$\nabla(-\log q)=-\nabla q/q$；当完整成功的概率很小时，这项比单用 $1-q$ 更重视严重错排。

**⑥ 精确期望奖励。** 对一个完整排序 $\rho$，整组成功与逐对排对各占一半。用 $i\prec_\rho j$ 表示 $i$ 排在 $j$ 之前：

$$
R(\rho)=\tfrac12\mathbf1_E+\tfrac1{2\cdot48}
\sum_{i\in P,j\in N}\mathbf1[i\prec_\rho j].
$$

例如只有第四、第五位的一对正负颠倒时，整组成功项为零，但逐对仍对了 47/48，总奖励为 47/96。PL 可等价表为按独立指数时钟（速率 $w_i$）的到达次序排序，因而 $\Pr(j\prec i)=w_j/(w_i+w_j)=\sigma((z_j-z_i)/T_r)$。由期望线性性，

$$
L_{\rm RL}=1-\mathbb E_\theta R
=\tfrac12(1-q)+\tfrac1{2\cdot48}
\sum_{i\in P,j\in N}\sigma((z_j-z_i)/T_r).
$$

对固定组，$\nabla_\theta\mathbb E R=\mathbb E[R(\rho)\nabla_\theta\log\Pr_\theta(\rho)]$，因为奖励只取决于排序，而非参数本身。实现对上述精确期望直接求导，无需采样排列、估计优势或训练 critic。离散 top-3 提名不传梯度；期望只覆盖本组，不是对全菜单所有负例或未来提名取期望。[六项实现](../../src/multimodal_jev/partial_order.py) · [精确枚举与梯度对照](../../tests/test_positive_set_policy.py)

## 宏批联合更新与评测

对宏批 $B$ 个真实锚点，更新目标为 $L=B^{-1}\sum_{a=1}^B\sum_h\lambda_h L_h(a)$。下面给出正式配置的近似系数，复算使用配置中的完整精度。

| 分项 | 配置键 | $\lambda_h$ |
| --- | --- | ---: |
| ① 双向 InfoNCE | contrast | 0.020581 |
| ② 单侧一致性 | positive_consistency | 0.219529 |
| ③ 成员 BCE | select_bce | 0.112841 |
| ④ 逐对概率间隔 | all_pairs_margin | 0.084925 |
| ⑤ 集合负对数似然 | set_nll | 0.056103 |
| ⑥ 期望奖励缺口 | expected_reward_loss | 0.506021 |

系数来自源 TRAIN 探测。设 $b_h$ 为原权重，$g_h$ 为实测该项对 logits 的平均梯度范数，令 $a_h=b_hg_h$，$G$ 为正 $a_h$ 的几何均值。先算 $\tilde b_h=b_h\,\mathrm{clip}(\sqrt{G/a_h},0.25,4)$（零梯度项保留原权重），再归一化 $\lambda_h=\tilde b_h/\sum_s\tilde b_s$，四轮固定。[配平实现](../../tools/reports/freeze_balanced_probe.py) · [校准证据](../../experiments/results/jev-217-no-cf-balanced-credit.json)。该平滑缩小了测得的梯度量级差异；权重 0.506021 不代表每步实际参数更新有 50.6% 来自 RL。共享参数、难例切换及批间差异均不允许从单项梯度符号推出每一步所有业务指标单调改善。

**复现与判据。** 使用冻结声学特征，从基础模型更新 LoRA 和线性读出。完整源 TRAIN 每轮 109,610 个锚点，四个长度桶均为单卡 micro=128，24 卡满宏批为 3,072；每轮 38 步，共 152 步。Adam 从第一步新建并跨轮保留，学习率 $8\times10^{-5}$、梯度范数上限 1。训练不使用动态 Harness 阈值。只在第四轮末点用源 TRAIN 拟合接收阈值并冻结，再以 24 卡 × 6 进程评 SLURP clean TEST60、MINDS native14、SIB-FLEURS eng7；MINDS 是跨数据集意图判决，SIB 是跨任务话题判决。主对照为同初始化、同配方的 217 无反事实一轮端点。按集报告 Choice 的 Top-1 macro-F1 和准确率，以及 Select 的全人口正确执行率、接收覆盖率和接受错误率。单靠训练偏序、间隔命中率或平均概率不能证明泛化收益。

[四轮实验协议](../../experiments/218-no-cf-four-epochs.md) · [训练配置](../../configs/experiments/jev-218-no-cf-base-4ep-formal.json) · [派发配置](../../configs/portable/operations/jev-218-no-cf-base-4ep.json) · [评测配置](../../configs/portable/operations/jev-218-no-cf-base-4ep-evaluation.json) · [一轮对照结果](../../experiments/results/jev-217-no-cf-balanced-review.md)
