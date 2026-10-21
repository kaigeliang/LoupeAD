# 当前未决研究问题

这份列表是待验证问题，不是已确认缺陷。证据与边界见 outputs/literature_review/。

| ID | 问题 | 必须区分 |
|---|---|---|
| Q01 | 少参考条件下，误报来自覆盖不足、匹配错误还是表征不区分？ | AnomalyDINO/PatchCore 的 reference 路线与 AnomalyCLIP 的 strict zero-shot 不同 |
| Q02 | 缺陷证据在 native scoring、空间后处理、整图评分或阈值哪一步失效？ | 同一个 FN 不能证明同一个原因；AnomalyCLIP 整图头与图聚合不同 |
| Q03 | 同一个干预能否在冻结超参数后迁移到另一类方法？ | 可接入、有效迁移和共享机制是三个不同主张 |
| Q04 | 改动是否仅等价于现有 masking/rotation/coreset/synthesis/fusion/calibration？ | 必须先超过公平的简单基线，再追加最近邻文献检索 |
| Q05 | 正常校准是否改善部署阈值，但不改变排序指标？ | 单调校准与改变 map 融合/排序不是一回事 |

现阶段没有批准新算法；真实模型诊断等待新 GPU 命令。旧 V01–V12 和处置记录已归档。
