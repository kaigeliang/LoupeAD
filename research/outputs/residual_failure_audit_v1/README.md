# 强基线的残余错误诊断

本轮从已完成局部融合的冻结结果出发，检查剩余错误属于局部命中/整图决策脱节、reference不稳定，还是现有臂的共同盲区。主基线为简单平均，global covariance为敏感性对照。这里只做CPU诊断，零新前向；不改旧方法、阈值或结论，不把复核队列中的错误当作已经修正。

执行范围、固定25%复核配额、margin与随机强对照、数据边界和停止条件见[协议](protocol.json)。结果将在此入口集中归档；当前状态见[TASKPLAN](../../../TASKPLAN.md)。四类96来源均为已曝光development，3seed不构成独立重复。

## 相邻工作与新颖性边界

2026-10-28检索，只将实际阅读范围当作证据：

- **AUTHOR_LIMITATION / VERIFIED（论文相应段落）**：[AnomalyDINO v2](https://arxiv.org/html/2405.14529v2)，§4.2、Appendix B.2和C.2已讨论top-1%聚合与reference未覆盖正常模式的问题。因此“换聚合”或“reference有影响”本身不是新贡献。
- **AUTHOR_RESULT / VERIFIED（摘要与§1；未独立复现）**：[Towards Adversarial Robustness and Uncertainty Quantification in DINOv2-based Few-Shot Anomaly Detection v1](https://arxiv.org/html/2510.13643v1)已研究AnomalyDINO的对抗脆弱性及Platt scaling不确定性。不能把“加置信度”当作空白；其监督/校准预算与本任务的normal-only约束需要单独核查后才可直接比较。
- **AUTHOR_RESULT / VERIFIED（仅官方摘要；未全文审读/复现）**：[ProCon v1](https://arxiv.org/abs/2607.04894v1)使用soft normal projection、扰动memory及跨层共识。单纯增加reference ensemble或一致性不足以主张新颖。
- **AUTHOR_RESULT / VERIFIED（仅官方摘要；未全文审读/复现）**：[SPARC v1](https://arxiv.org/abs/2608.18585v1)研究少量verified-normal图的空间子空间shift校正，明确无工程shift的基准收益较小且混合；不将其shift结果借作当前clean数据的预期收益。
- **AUTHOR_RESULT / VERIFIED（仅官方摘要；未全文审读/复现）**：[Leave-One-Out-, Bootstrap- and Cross-Conformal Anomaly Detectors v4](https://arxiv.org/abs/2402.16388v4)已有低数据量下重采样校准研究；本轮删除一张正常图仅作敏感性诊断，既不是复现该论文，也不提供conformal保证。

检索用于排除重复命名，不是完整系统综述。**OUR_HYPOTHESIS / UNVERIFIED**：值得研究的机会必须具体到当前失败模式、可用观测和公平成本，且在固定强对照之外有可复现增量；本轮诊断不自动赋予任何方向CVPR资格。
