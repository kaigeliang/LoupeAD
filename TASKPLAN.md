# 当前状态与待办

更新：2026-10-23。这里是项目当前状态的唯一维护入口；成员分工和 GitHub 规则见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。状态来自已有仓库记录；本次文档整理没有核对服务器实时进程，也没有启动新实验。运行进度必须按负责人最新回执更新。

## 当前工作

| 工作 | 状态 | 负责人 / 下一步 |
|---|---|---|
| DPM D050 | RUNNING_S0；identity 数值检查修复后已恢复 | A：沿下方原授权和检查点继续，按阶段门槛交付完整结果 |
| VisA 十二类数据/协议 | PLANNED | B：独立分支做 manifest、历史暴露、正常池分离和 CPU 检查；A 复核 |
| VisA 新增六类 P1/P2 | NOT_RUN | B：协议通过后补齐基线；旧六类仅在源码/配置/输入一致时复用 |
| VisA 十二类 P3 | COMMON_PROTOCOL_DRAFT_READY / CANDIDATE_PENDING / NOT_RUN | A：[共同对比协议与已有证据](docs/P3_VISA12_COMPARISON_PROTOCOL.md)已准备；等待 B 的数据审计及 DPM 完整结论后冻结候选 |
| MVTec AD 2 | PREPARATION_PLANNED | B：来源、manifest、loader 与正常图 CPU 检查；正式评价/提交未运行 |
| 最终报告 / Demo / 课程提交 | PENDING | A/B 分工见协作文档；现有报告草稿保持 |

## 最近待办

1. A 核对 DPM 回执和 GPU/自动推送归属，继续当前固定阶段；不因新成员接入重复启动。
2. B 同步最新 origin/dev，从 `data/visa12-protocol` 开始；先核对数据位置/权限，缺项单列，不虚构审计完成。
3. B 提交十二类协议 PR，A 复核后安排新增六类基线的 GPU 时段；AD 2 的 CPU 准备可穿插进行。
4. A/B 复核[十二类 P3 共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)，衔接 B 的 manifest/历史暴露台账；待 DPM 完整结论后确定候选及必要机制臂。原六类、新增六类及十二类分别报告，尚不启动新 GPU。
5. 每完成可复核里程碑，更新本文件对应行和证据链接，适时 push 负责的分支；交接时整理重复/过时入口。

新输出路径和数据预算见 [协作文档第 3–4 节](docs/TEAM_WORKFLOW.md)。原六类已用于开发；新增类中的 pcb1/macaroni1 也有历史 pilot，须按样本审计，不能整批称为未见 holdout。

## D050：DPM执行授权（2026-10-23）

用户授权实现D049，使用GPU先完成正常/未见合成S0，通过后六类三seed八臂，达标后新扰动及384正常审计；允许使用全部空闲显存。独立course_p3_dpm_v1，先冻结实现、normal来源/生成器和固定步数，不能读取真实test选参数。40训练+10源留出属于原50fit的用途调整，另50threshold独立。S0失败即停止后续阶段，但完整报告S0所有预定配置；不把未运行的真实八臂报告为完成。旧结果、report/、writing保持。已完成实现、7项测试、输入与批量特征核验、合成案例查看，S0六学习臂固定1000步训练进行中；真实八臂尚未运行。执行细化见docs/P3_DPM_EXECUTION.md。

### D050持续执行检查点

截至本次实时核验，candle 三个 seed 的六臂各1000步均完成，checkpoint SHA 保持。切换 capsules 时旧 identity 标准化绝对容差触发退出；保留失败日志和原源码后，完成六类三个seed、900次正常图重放：原/选中参考后端差为0，原生距离最大差9.48e-6、特征最大差1.61e-5，均通过既有2e-5检查。5次标准化误差超出旧2e-4，仅修复 identity 检查为实际原生误差经固定IQR传播的界，并逐图复核独立重放；科学定义/门槛/步数不变，丢弃更新0。见[修复回执](research/outputs/course_p3_dpm_v1/identity_guard_resume.json)与[复现说明](docs/P3_DPM_REPRODUCTION.md)。

当前由 `resume_p3_dpm_identity.py` 接续，训练PID822350已进入capsules_17，日志 `train_identity.log`；后续完整训练→S0评价→独立审计仍自动顺序执行。最终以 `s0_selected_exit.json` 和18份training回执为准，不能仅凭PID或进度判完成。已完成3/18配置，S0结论和真实S1均尚未产生。

本线程每15分钟heartbeat id=dpm（DPM 完成与结果核验）负责后续检查、必要工程修复、条件性S1/S2/S3及最终完整结果。正常训练不重复通知；全部结果核验并提交推送dev后停用。若S0失败，交付完整S0负结果且S1/S2/S3明确未运行。S1脚本已准备，只完成导入和门槛拒绝检查；GO后仍需正常数值核验再封存真实分数。TAI四卡正在同步训练，当前不在那里启动任务。保持冻结源、旧输出、report及writing不变。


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
| RDR D048 | COMPLETE_VERIFIED / NO_GO；S2/S3 未运行 | [结论](research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) / [复现](docs/P3_RDR_REPRODUCTION.md) |
| E-mean 校准扩量 | DEFERRED / NOT_RUN | [冻结预算方案](docs/P3_CALIBRATION_BUDGET_PLAN.md) |
| AnyUp D027 pilot | 当前接法开发集 NO_GO，不泛化为所有上采样 | [结果](research/outputs/ad_upsampling_d027/README.md) |
| 文献与共同诊断 | 阅读/静态审查不等于模型效果；ReMP 完整推理未运行 | [综述](research/outputs/literature_review/README.md) / [扩展](research/outputs/literature_review/extended_review.md) / [共同诊断](docs/COMMON_DIAGNOSIS.md) |

## 状态更新与历史

- 负责人更新自己的任务行、运行检查点和证据路径；另一人复核。不要把长日志和每个进度百分比复制到这里。
- 完成任务移入实验索引，保留结论、停止原因和结果链接；运行细节归对应结果目录。未运行的条件阶段明确单列。
- 阶段进展/资源变更不是新方法成功；课程 Part 3 的目标以 [课程要求](docs/COURSE_REQUIREMENTS.md) 为准，旧工程门槛不冒充评分标准。
- [整理前完整 TASKPLAN](research/archive/20261023-doc-navigation/TASKPLAN.before.md) 保留 D050 及更早沿革；[决策索引](docs/DECISIONS.md) 提供范围变更入口。历史快照不随实时进度更新。
