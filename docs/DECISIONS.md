# 范围决策与历史索引

这里只记录范围与维护决策。实时任务状态统一见 [TASKPLAN](../TASKPLAN.md)，科学设计与结果保留各版本原件。

## 2026-10-23：两人协作与数据扩展

用户确定先将 VisA 扩展至十二类，并让 MVTec AD 2 先做数据接入准备。A 负责方法/当前 DPM 与集成，B 负责十二类数据/基线及 AD 2 接入；具体预算、顺序、分支和交接以 [TEAM_WORKFLOW](TEAM_WORKFLOW.md) 为准。

新范围取代历史“仅六类”的后续任务限制，但不改写已有六类冻结实验，不使尚未通过资格的候选自动进入后续阶段。AD 2 当前不做正式模型评价或官方提交；GPU 使用需核对当前任务归属和排期。

## 2026-10-23：文档整理与持续维护

用户要求整理仓库，并在文档中写明适时推送、适时清理旧内容、保持简洁。

- README 只导航；AGENTS 保留长期规则；TASKPLAN 维护当前状态/待办；TEAM_WORKFLOW 维护分工和 Git；本文件维护决策。CODEX_START/RESEARCH_SCOPE 保留为短入口，兼容已有引用。
- 整理前七份入口的完整原文、路径、基准 commit 与 SHA256 存入 [文档归档](../research/archive/20261023-doc-navigation/README.md)，可恢复；D050 授权和检查点原文仍保留在 TASKPLAN。
- 冻结设计、脚本、协议、实验结果/回执和报告草稿保持原位；活动导航精简不修改旧哈希记录，不删除负结果。
- 完成可复核里程碑或交接时提交/push 自己负责的分支；每次里程碑/PR 合入检查重复状态、过时待办和临时内容。具体维护边界见 [AGENTS](../AGENTS.md) 与 [TEAM_WORKFLOW](TEAM_WORKFLOW.md)。

## 2026-10-23：参考稳定性与小缺陷定位独立研究

用户要求 DPM 继续原流程，同时结合旧失败案例和论文研究参考稳定性、小缺陷定位，先不用 GPU。[研究入口](P3_REFERENCE_SMALL_DEFECTS_REVIEW.md)记录 CPU 旧结果重放、定向论文阅读、候选与反证控制；不是正式执行冻结或新方法成绩。

两条新研究线独立于运行中的 DPM v1，不修改其源码/损失/门槛。若以后组合，先证明单独收益，再另设包含独立方法和组合的对照；不在看到结果后把组合目标或旧 NO_GO 改写。新增参考选择池、裁块编码或十二类评价均须明确各自信息预算与执行协议。

## 2026-10-23：区域读出 CPU 可行性筛选

用户授权验证新区域读出。固定旧六类clean、K4三seed、原50fit/50threshold，先封存公式与分数再评价；使用完整旧native缓存，无新GPU。检测与同几何定位均未通过预先冻结的扩展门槛，保留负结果，不扩十二类、不修改运行中DPM。具体结果与数学边界统一见[研究入口第7节](P3_REFERENCE_SMALL_DEFECTS_REVIEW.md)，本文件不另存实时成绩。

## 历史决策

[整理前完整 DECISIONS](../research/archive/20261023-doc-navigation/DECISIONS.before.md) 保留 D050 及更早的逐项记录，内容未改写。按标题中的 D 编号搜索；文中历史 NOT_RUN/权限描述只适用于当时阶段。

| 主题 | 入口 |
|---|---|
| D050 DPM 当前执行授权 | [TASKPLAN](../TASKPLAN.md) / [执行协议](P3_DPM_EXECUTION.md) |
| D049 DPM 机制设计 | [冻结设计](P3_DEFECT_PRESERVING_METRIC_PLAN.md) |
| D047–D048 RDR | [设计](P3_REFERENCE_DETAIL_RESPONSE_PLAN.md) / [结论](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) |
| D045–D046 RHPM | [设计](P3_REGION_HELDOUT_MATCHING_PLAN.md) / [结论](../research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md) |
| D042–D043 A–F | [设计](P3_AF_SCREENING_PLAN.md) / [结论](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) |
| 更早基线、诊断与文献 | [实验索引](../TASKPLAN.md#实验索引) / [历史全文](../research/archive/20261023-doc-navigation/DECISIONS.before.md) |
