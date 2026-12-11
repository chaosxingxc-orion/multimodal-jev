# SLURP 来源、改动与分发许可

Spoken JEV 的 SLURP 子集取自 Emanuele Bastianelli、Andrea Vanzo、Pawel Swietojanski 和 Verena Rieser 的 *SLURP: A Spoken Language Understanding Resource Package*，发表于 EMNLP 2020。文本使用上游版本 `8eb16545762be97ace75334109d73824217311f1`；录音来自 Zenodo 记录 4274930。[论文](https://aclanthology.org/2020.emnlp-main.588/) · [原始标注](https://github.com/pswietojanski/slurp/tree/8eb16545762be97ace75334109d73824217311f1/dataset/slurp) · [原始录音](https://doi.org/10.5281/zenodo.4274930)

| 材料 | 上游许可 | 派生数据发布时的处理 |
|---|---|---|
| 仓库中的文本和语义标注，包括意图、槽位类型、标注跨度与词面值 | CC BY 4.0 | 允许改编与再分发，包含商业用途。分享时保留署名、来源、许可链接及上游提供的相关声明，标明改动。 |
| Zenodo 上的真人及合成录音 | CC BY-NC 4.0 | 允许在非商业目的下复制、改编、再分发；同样须署名、链接许可并说明改动。下载、剪辑或转码后继续适用。作者为其他许可安排提供了联系邮箱 info@emotech.co。 |

以上区分见作者仓库的固定版 LICENSE 和 README。音频归档随附的 LICENSE.txt 明示 CC BY-NC 4.0。非商业条件按具体用途是否主要面向商业利益或金钱报酬判断。代码、我们新增的标注和上游材料应分别说明授权范围。[上游 LICENSE](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/LICENSE.txt) · [作者许可说明](https://github.com/pswietojanski/slurp/blob/8eb16545762be97ace75334109d73824217311f1/README.md#license) · [音频随附许可](https://zenodo.org/api/records/4274930/files/LICENSE.txt/content) · [CC BY 4.0 正文](https://creativecommons.org/licenses/by/4.0/legalcode.en) · [CC BY-NC 4.0 正文](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en)

本项目按原分区筛选发言与录音，将官方场景、动作和实体跨度映射为可判定的候选，另行构造干扰项、组合与采纳标签。官方参考保留在 `native` 字段。已发布的候选标签由构建程序派生；人工复核或修订应另记版本、依据及状态。随清单提供录音归档和成员引用，按需从 Zenodo 下载音频。Spoken JEV 的任务定义、派生标签和评测结果由本项目负责。
