# 当前状态与待办

更新：2026-10-23。这里是项目当前状态的唯一维护入口；成员分工和 GitHub 规则见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。D050状态已由负责人依据服务器退出记录、模型哈希和独立结果重建核对；其他任务保持各负责人记录，不推断额外实验已运行。

## 当前工作

| 工作 | 状态 | 负责人 / 下一步 |
|---|---|---|
| DPM D050 | COMPLETE_DIAGNOSTIC / NO_GO；谱范数审计FAIL | A：已完成固定S0和独立标量重建，按门槛停止；[完整结论](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md) |
| VisA 十二类数据/协议 | PLANNED | B：独立分支做 manifest、历史暴露、正常池分离和 CPU 检查；A 复核 |
| VisA 新增六类 P1/P2 | NOT_RUN | B：协议通过后补齐基线；旧六类仅在源码/配置/输入一致时复用 |
| VisA 十二类 P3 | PLANNED | A：先确定冻结候选和关键对照；不把尚未通过资格的 DPM 预定为主方法 |
| MVTec AD 2 | PREPARATION_PLANNED | B：来源、manifest、loader 与正常图 CPU 检查；正式评价/提交未运行 |
| 最终报告 / Demo / 课程提交 | PENDING | A/B 分工见协作文档；现有报告草稿保持 |

## 最近待办

1. A/B 复核DPM完整负结果及实现局限；S1/S2/S3未运行，不重启当前版本或将其预定为扩类方法。
2. B 同步最新 origin/dev，从 `data/visa12-protocol` 开始；先核对数据位置/权限，缺项单列，不虚构审计完成。
3. B 提交十二类协议 PR，A 复核后安排新增六类基线的 GPU 时段；AD 2 的 CPU 准备可穿插进行。
4. A 根据完整已有证据确定 P3 扩类候选；结果分别列原六类、新增六类及十二类，保留种子/类别和成本。
5. 每完成可复核里程碑，更新本文件对应行和证据链接，适时 push 负责的分支；交接时整理重复/过时入口。

新输出路径和数据预算见 [协作文档第 3–4 节](docs/TEAM_WORKFLOW.md)。原六类已用于开发；新增类中的 pcb1/macaroni1 也有历史 pilot，须按样本审计，不能整批称为未见 holdout。

## D050：DPM执行授权（2026-10-23）

用户授权实现D049，使用GPU先完成正常/未见合成S0，通过后六类三seed八臂，达标后新扰动及384正常审计；允许使用全部空闲显存。独立course_p3_dpm_v1，先冻结实现、normal来源/生成器和固定步数，不能读取真实test选参数。40训练+10源留出属于原50fit的用途调整，另50threshold独立。S0失败即停止后续阶段，但完整报告S0所有预定配置；不把未运行的真实八臂报告为完成。旧结果、report/、writing保持。已完成实现、7项测试、输入与批量特征核验、合成案例查看及全部固定S0训练/评价；真实八臂按S0门槛未运行。执行细化见docs/P3_DPM_EXECUTION.md。

### D050最终检查点

18个类别×seed配置、108个适配器均完成1000步；126行指标、30,240行合成读出、12,600行正常分数的独立重建通过。固定资格仅3/6类通过，S0为NO_GO；其中三类因identity标准化q90非正而比值不可辨识，不能等同真实性能恶化。另8/108个谱范数超过原0.250001检查界（最大0.250001779155），原审计FAIL保留，未放宽界或改模型。最终身份为 **COMPLETE_DIAGNOSTIC / NO_GO / CONSTRAINT_AUDIT_FAILED**，不是全部实现合规。

M5相对identity正常误报13→14/360、copy合成漏检197→193/2880；相对普通一致性M7误报相同、仅少2次合成漏检，区间跨0，未建立核心配对贡献。真实S1八臂、新扰动S2、384正常审计S3均为NOT_RUN_S0_GATE_FAILED，无真实AUROC/Pixel AP结论。

[完整结论](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md) / [七臂及逐类seed表](research/outputs/course_p3_dpm_v1/README.md) / [独立重建](research/outputs/course_p3_dpm_v1/independent_S0_audit.json) / [谱约束失败](research/outputs/course_p3_dpm_v1/S0_constraint_audit.json) / [完成回执](research/outputs/course_p3_dpm_v1/completion_receipt.json)。原identity修复与调度无损接续、原最终审计失败、模型和日志均保留，见复现说明。最终结果推送并交付后删除本线程dpm heartbeat；不因已有失败结果启动S1或追加调参。


## 实验索引

以下是已经完成或明确延后的研究记录；各版本结果回执是详细数值与完成状态的证据，不从旧设计中的 NOT_RUN 推断当前状态。

| 阶段 | 已记录结论 | 结果 / 复现 |
|---|---|---|
| P1/P2 六类 D033 | DONE_VERIFIED；完整基线与报告素材 | [验收](research/outputs/course_p1p2/REPORT_READY.md) / [复现](docs/COURSE_REPRODUCTION.md) |
| 读出融合 D035 | 完成，未达到全部目标 | [结果](research/outputs/course_p3_readout_v1/README.md) / [原方案](docs/P3_IMPROVEMENT_PLAN.md) |
| 正常热点校正 D037 | 完成并按门槛停止 | [结果](research/outputs/course_p3_hotspot_v1/README.md) / [复现](docs/P3_HOTSPOT_REPRODUCTION.md) |
| 跨模型融合 D040 | 完成，稳健性/类别保护未通过 | [结论](research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md) / [执行](docs/P3_CROSS_MODEL_EXECUTION.md) |
| 后续方向诊断 D041 | DONE_DIAGNOSTIC，无新候选效果 | [证据](research/outputs/p3_direction_d041/README.md) |
| A–F 筛选 D043 | DONE_VERIFIED；A 有收益及误报/成本代价 | [结论](research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) / [复现](docs/P3_AF_REPRODUCTION.md) |
| RHPM D046 | COMPLETE_VERIFIED / NO_GO；S2/S3 未运行 | [结论](research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md) / [复现](docs/P3_RHPM_REPRODUCTION.md) |
| DPM D050 | S0诊断完成 / NO_GO；谱约束审计FAIL，S1/S2/S3未运行 | [结论](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md) / [结果](research/outputs/course_p3_dpm_v1/README.md) / [复现](docs/P3_DPM_REPRODUCTION.md) |
| RDR D048 | COMPLETE_VERIFIED / NO_GO；S2/S3 未运行 | [结论](research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) / [复现](docs/P3_RDR_REPRODUCTION.md) |
| E-mean 校准扩量 | DEFERRED / NOT_RUN | [冻结预算方案](docs/P3_CALIBRATION_BUDGET_PLAN.md) |
| AnyUp D027 pilot | 当前接法开发集 NO_GO，不泛化为所有上采样 | [结果](research/outputs/ad_upsampling_d027/README.md) |
| 文献与共同诊断 | 阅读/静态审查不等于模型效果；ReMP 完整推理未运行 | [综述](research/outputs/literature_review/README.md) / [扩展](research/outputs/literature_review/extended_review.md) / [共同诊断](docs/COMMON_DIAGNOSIS.md) |

## 状态更新与历史

- 负责人更新自己的任务行、运行检查点和证据路径；另一人复核。不要把长日志和每个进度百分比复制到这里。
- 完成任务移入实验索引，保留结论、停止原因和结果链接；运行细节归对应结果目录。未运行的条件阶段明确单列。
- 阶段进展/资源变更不是新方法成功；课程 Part 3 的目标以 [课程要求](docs/COURSE_REQUIREMENTS.md) 为准，旧工程门槛不冒充评分标准。
- [整理前完整 TASKPLAN](research/archive/20261023-doc-navigation/TASKPLAN.before.md) 保留 D050 及更早沿革；[决策索引](docs/DECISIONS.md) 提供范围变更入口。历史快照不随实时进度更新。
