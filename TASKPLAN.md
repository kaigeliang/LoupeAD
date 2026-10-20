# TASKPLAN

更新：2026-10-20。负责人：项目组 / 接手研究的 Codex。
截止日期、硬件预算尚未确认；本文件不采用前期聊天中未经确认的 21 天排期。

## 状态

| ID | 任务 | 依赖 | 当前状态 | 验收产物 |
|---|---|---|---|---|
| R00 | 建立研究范围与证据规范 | 无 | DONE（初始化包） | README、AGENTS、scope、任务书 |
| R01 | 创建私人远程仓库并核验推送 | 授权 CLI | BLOCKED（当前会话无写入接口） | 实际 repo URL、main/dev SHA |
| R02 | 核验课程原件及所用版本 | 原始 PDF | TODO | course source hash、页码、歧义清单 |
| R10 | 精读 AnomalyDINO 正文/补充材料 | R00 | TODO | papers/anomalydino.md |
| R11 | 精读 AnomalyCLIP 正文/补充材料 | R00 | TODO | papers/anomalyclip.md |
| R12 | 精读 ReMP-AD 正文/补充材料 | R00 | TODO | papers/remp_ad.md，特别记录全文获取状况 |
| R13 | 三模型官方代码静态审查 | R10–R12，可交错 | TODO | code_audit.md、固定 commit、接口证据 |
| R20 | 相关工作检索与新颖性重叠检查 | R10–R12 | TODO | related_work_overlap.md、检索记录 |
| R21 | 建立跨模型失败机制矩阵 | R10–R13 | TODO | failure_matrix.csv、evidence_ledger.csv |
| R30 | 提出至多三个可证伪候选方向 | R20–R21 | TODO | candidate_directions.md |
| R31 | 设计最小诊断实验与公平协议 | R30、R02 | TODO | pilot_protocol.md、comparison_protocol.md |
| R32 | 给出主方向/备选与适用边界 | R30–R31 | TODO | RESEARCH_DECISION.md |

R01 阻塞不妨碍在本地执行 R10–R32。不得把本初始化包误计为文献研究已经完成。

## 研究闸门

### Gate A：证据是否足以讨论方向？

- [ ] 三个核心模型都有完整阅读记录；无法取得的内容准确标为 BLOCKED。
- [ ] 动机、已解决问题、剩余问题分栏记录。
- [ ] 每个主要剩余问题都有具体原文/图表/代码定位；推测则明确标为假设。
- [ ] 训练数据、目标参考预算、辅助异常监督、权重来源已审查。
- [ ] 已核对候选机制在原版中是否已经实现。

### Gate B：是否值得做共享模块？

- [ ] 至少两种模型存在机制层面的证据，而非只共享 FP/FN 表象。
- [ ] 给出模块所需信息：score-only、feature-access、reference-dependent 等。
- [ ] 不通过偷加目标数据或更多算力制造不公平收益。
- [ ] 与最近的已有模块有可描述的实质差异。
- [ ] 最小实验有明确的失败/放弃条件。

Gate B 未满足时，允许推荐受限适用范围或单模型方向；不得硬写通用性贡献。
文献只能支持假设，跨模型有效性最终仍需真实干预实验确认。

## 后续阶段（保留但当前不执行）

| 阶段 | 工作 |
|---|---|
| E1 | 数据 manifest、reference seeds、normal-only 校准协议和统一评估单元测试 |
| E2 | Part 1 classical/reconstruction baselines；Part 2 官方方法复现 |
| E3 | 在隔离开发数据上运行诊断 pilot，作 go/no-go 决策 |
| E4 | 实现通过诊断的 Part 3 改进；做消融、强简单基线和迁移测试 |
| E5 | VisA 全 12 类确认实验、误差分类、效率与鲁棒性分析 |
| D1 | 6–8 页报告、引用审核、Demo、公开代码和固定 Release |

## 更新规则

DONE 必须链接到已存在产物。实验 DONE 必须链接配置、日志和真实结果。
任何 scope 改变都在 `docs/DECISIONS.md` 记录理由和证据。
