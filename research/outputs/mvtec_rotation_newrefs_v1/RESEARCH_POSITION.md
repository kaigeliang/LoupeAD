# 研究定位与直接先例

**当前四视角/两视角分数均值是旋转测试时增强（TTA）的基线适配，不声称新方法或新颖技术贡献。** 增加参考种子只能检验当前实现的稳定性，不能单独提供方法创新或独立确认。本轮新参考运行不改变方法或先前证据，继续用于衡量参考敏感性及成本。

| 工作 | 已核范围与本实验的关系 |
|---|---|
| [DifferNet，WACV 2021](https://openaccess.thecvf.com/content/WACV2021/html/Rudolph_Same_Same_but_DifferNet_Semi-Supervised_Defect_Detection_With_Normalizing_Flows_WACV_2021_paper.html) | 官方摘要明确在训练与评价中使用多种变换；是工业异常检测中测试变换的直接先例。本次只核摘要，尚未完整核查其全部聚合细节。 |
| [Better Aggregation in Test-Time Augmentation，ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf) | 摘要和引言指出均值聚合可能次优，整体提升时也可能损害部分预测，并提出学习式聚合。当前逐样本改善/退化发现和一般性的“更好聚合”并非新颖性充分证明；未逐项核查其实现或与工业异常的完整差异。 |
| [AnomalyDINO，WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) | 论文方法与附录的旋转讨论针对正常参考图增强，说明旋转有可能把方向相关异常视为正常。这里对查询视图分数平均，是不同阶段的适配，但不能因此声称原创旋转机制。 |

后续如提出具体增量，需要在不使用确认集选方案的前提下阐明相对于现有TTA/近邻方法的可证伪差别；保留无增强、等预算简单聚合、相关负控制、类别损失及实测资源代价。视角选择、条件聚合或蒸馏均需先核对直接先例，不以改名或增加消融替代创新证据。
