# 文档目录

日常先看[当前任务](../TASKPLAN.md)；查结果从[实验索引](../research/outputs/README.md)进入。下表按用途导航，不维护第二份进度。

| 用途 | 首读入口 |
|---|---|
| 课程要求、评分指标和最终交付 | [COURSE_REQUIREMENTS](COURSE_REQUIREMENTS.md) |
| 课程交付到 CVPR 的路线、研究问题与继续/停止条件 | [研究路线](RESEARCH_SCOPE.md) |
| A/B Agent职责、人工审批、任务卡与交接 | [TEAM_WORKFLOW](TEAM_WORKFLOW.md) |
| B Agent启动与交付格式 | [B prompt](AGENT_B_PROMPT.md) |
| 范围变更与历史恢复 | [DECISIONS](DECISIONS.md) |
| 十二类 P3 共同设置与冻结条件 | [共同协议](P3_VISA12_COMPARISON_PROTOCOL.md) |
| 参考稳定性/小缺陷的研究依据 | [研究综述](P3_REFERENCE_SMALL_DEFECTS_REVIEW.md)；后续裁块证据从实验索引进入 |

接手直接读 [AGENTS](../AGENTS.md)，重复的 `CODEX_START.md` 导航已移除；原文见[恢复记录](../research/archive/20261025-repository-hygiene/recovery.json)。`RESEARCH_SCOPE.md` 承接2026-10-24新增的长期研究目标，进度仍只在TASKPLAN维护。新任务沿用一个入口；普通方案、执行、结论、复现作为章节，不逐阶段建新文件。

<details>
<summary>历史设计与复现附件（按需展开）</summary>

这些文件记录当时的预算、门槛与执行方式；其中的 NOT_RUN、待办和运行权限不能覆盖当前状态。保留原路径和字节，是因为已有脚本、结果引用或哈希链需要它们；这里列出附件用途，不重新解释实验结论。

| 实验 / 用途 | 附件 |
|---|---|
| 六类 P1/P2 | [原必做清单](REQUIRED_P1_P2.md)、[复现](COURSE_REPRODUCTION.md) |
| 早期跨模型诊断 | [诊断框架](COMMON_DIAGNOSIS.md) |
| D035 读出融合 | [方案](P3_IMPROVEMENT_PLAN.md) |
| D037 热点校正 | [方案](P3_NEXT_STEP_PLAN.md)、[复现](P3_HOTSPOT_REPRODUCTION.md) |
| D040 跨模型融合 | [方案](P3_CROSS_MODEL_PLAN.md)、[执行](P3_CROSS_MODEL_EXECUTION.md) |
| E-mean 校准预算 | [延后方案](P3_CALIBRATION_BUDGET_PLAN.md) |
| D043 A–F 筛选 | [方案](P3_AF_SCREENING_PLAN.md)、[执行](P3_AF_EXECUTION.md)、[复现](P3_AF_REPRODUCTION.md) |
| D046 RHPM | [方案](P3_REGION_HELDOUT_MATCHING_PLAN.md)、[复现](P3_RHPM_REPRODUCTION.md) |
| D048 RDR | [方案](P3_REFERENCE_DETAIL_RESPONSE_PLAN.md)、[执行](P3_RDR_EXECUTION.md)、[batching](P3_RDR_BATCHING.md)、[评价](P3_RDR_EVALUATION.md)、[复现](P3_RDR_REPRODUCTION.md) |
| D050 DPM | [方案](P3_DEFECT_PRESERVING_METRIC_PLAN.md)、[执行](P3_DPM_EXECUTION.md)、[复现](P3_DPM_REPRODUCTION.md) |

</details>

旧远端计划与旧分支整理说明已退出本目录；完整原文和哈希由[Git 恢复记录](../research/archive/20261023-doc-navigation/structure_recovery.json)定位。更早的入口快照见[归档入口](../research/archive/20261023-doc-navigation/README.md)。
