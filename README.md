# AIAA3201 P2 · Few-shot Industrial Visual Anomaly Detection

少量正常参考图上的工业异常检测与定位。课程包含经典正常建模、foundation-model 基线及有依据的鲁棒性改进；当前协作目标为 VisA 十二类扩展和 MVTec AD 2 接入准备。

## 从这里开始

1. Agent 先读 [AGENTS.md](AGENTS.md)：执行边界、证据标准及维护规则。
2. 看 [TASKPLAN.md](TASKPLAN.md)：**唯一的当前状态、待办与运行交接入口**；具体结果以链接的回执为证。
3. 按 [两人分工与 GitHub 管理](docs/TEAM_WORKFLOW.md) 接手任务、开分支和推送。
4. 实施前核对 [课程要求](docs/COURSE_REQUIREMENTS.md) 与对应冻结协议。

## 按需查阅

| 内容 | 入口 |
|---|---|
| 六类 P1/P2 结果与报告素材 | [REPORT_READY](research/outputs/course_p1p2/REPORT_READY.md) / [复现](docs/COURSE_REPRODUCTION.md) |
| P3 各轮结果、停止结论与复现入口 | [TASKPLAN 实验索引](TASKPLAN.md#实验索引) |
| DPM 结果、设计与固定执行协议 | [结果](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md) / [设计](docs/P3_DEFECT_PRESERVING_METRIC_PLAN.md) / [执行](docs/P3_DPM_EXECUTION.md) / [复现](docs/P3_DPM_REPRODUCTION.md) |
| 文献与证据 | [基础综述](research/outputs/literature_review/README.md) / [扩展综述](research/outputs/literature_review/extended_review.md) / [证据台账](research/outputs/literature_review/evidence_ledger.csv) |
| 范围决策与历史记录 | [决策索引](docs/DECISIONS.md) / [文档整理前快照](research/archive/20261023-doc-navigation/README.md) |
| Git 分支历史 | [分支归档记录](docs/BRANCH_ARCHIVE_20261022.md) |

## 仓库与产物

- `research/course/`、`scripts/course/`、`tests/`：协议、模型接口、运行/评价代码与测试。
- `research/outputs/`：按实验版本组织的结果摘要、可复现证据和回执；不覆写已冻结结果。
- `docs/`：课程要求、协作规则、冻结设计和复现说明。旧方案的状态按 TASKPLAN/结果回执解释，不把设计时的 NOT_RUN 当作今天的进度。
- `research/archive/`：历史上下文与可恢复快照，不作为当前任务指令。
- `report/`、`research/outputs/writing_20261020/`：受保护的已有草稿，按后续写作任务单独整合。
- 数据、权重、特征、原始大数组和日志保留于本地/服务器忽略目录，交接需提供路径与哈希；不提交课程/第三方 PDF 或凭据。

资料完整性可用 `python3 scripts/research/validate_course_review.py` 检查；它不运行模型，也不证明新方法有效。各轮科学复现使用对应结果入口。

完成一个可复核里程碑就推送自己的任务分支；每次交接或 PR 合入时整理过时导航与重复状态。详细规则见 [协作文档第 6 节](docs/TEAM_WORKFLOW.md#6-commitpushpr-和合并规则)。
