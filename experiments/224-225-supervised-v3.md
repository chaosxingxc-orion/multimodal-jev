# 224 / 225：纯监督消融的通信修复包 v3

沿用 [v2 研究协议](224-225-supervised-v2.md) 的训练人口、初始化、预算、损失、对照和四轮评测。v3 仅为梯度传输启用分层 Gloo SUM：节点内八个 rank 求和至 leader，三个 leader 求和，节点内广播；不新增除数。浮点求和顺序不同，不能要求与 v2 逐位复现。标量及类中心仍走原归并路径。

从根目录运行 `python run_experiment.py ablation configs/experiments/jev-224-225-supervised-v3.json .local/ablation-224-225-v3`。绑定独立运行目录和准备收据后，先检查 series，然后以同一队列依次执行 224 有限验收、正式训练、四轮评测，再执行 225 的同一流程。验收关注：各 rank 梯度和正确，DP24 通过，正式步 21 完成，步 29 保存首个可恢复 checkpoint。
