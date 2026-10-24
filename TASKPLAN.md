# 当前状态与待办

文档更新：2026-10-25。12臂正常矩阵与同特征六种评分/读出对照已核验；正在按用户新指令，复用冻结六类分数/地图做排序—真实FP/FN桥接及单一HiFusion top-only小缺陷保护检查。CPU-only，不启动新GPU或改动MVTec流水线；CVPR研究GO尚未建立。分工与执行规则见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| 新增六类 P1/P2 / B | 旧启动回执为RUNNING；本轮实时状态未查询，当前仓库仅有准备/启动/恢复回执，完整矩阵尚未交付 | [执行入口](research/outputs/course_p1p2_visa12_v1/README.md)：接收完成回执与评分、CPU评价、旧六类复用和十二类汇总，再做独立效率/oracle/案例检查；冻结源码 `43b8a2d`、历史启动PID见[回执](research/outputs/course_p1p2_visa12_v1/launch_receipt.json)，不得据旧PID执行操作 |
| 裁块/边界与前景研究 / B，A 复核 | dev已有B1 NO_GO及B2 normal-development几何；较新moving v1/v2均保留NO_GO。正常视觉复核发现338漏包；v2的8条OOB在零额外locator漂移反事实下仍存在 | [原研究入口](research/outputs/p3_crop_boundary_v1/README.md)；追加证据见[路线§5.4.1](docs/RESEARCH_SCOPE.md#541-出界归因与外框复核)。旧框只作历史几何代理，不认证真实产品覆盖；本研究不晋级当前v2、不修改源分支/实验。未读后续结果文件或服务器状态；视觉代理读取源TASKPLAN的摘要文字暴露已登记 |
| 十二类 P3 / A，B 复核 | 共同协议和数据审计已合入；来源/近重复组资格、候选和执行条件未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：接入[数据审计](research/course/visa12_v1/README.md)，完成候选及消融取舍；R/L/BNET 不因文档合入获得运行授权，BNET 仍为 DISCUSSION_ONLY / NOT_RUN |
| MVTec AD 2 / B，A 复核 | PREPARATION_PLANNED | 按[接入清单](docs/TEAM_WORKFLOW.md#4-mvtec-ad-2接入准备)完成来源、manifest、loader 和正常图 CPU 检查；正式评价和官方提交未运行 |
| 排序与真实误报/漏检 / 本线程，独立agent复核 | PROTOCOL_FROZEN / CPU_PREPARING：完整库Hi/Lo逐图回放；唯一新对照HF top-only，禁止扫参；原图聚类统计，小缺陷门控损失单列 | [路线§5.2.4](docs/RESEARCH_SCOPE.md#524-排序与真实错误及小缺陷保护)：先完成源哈希与地图读出parity，再运行固定诊断和独立复核；容量/cross-HL异常矩阵仍NOT_RUN |
| 课程到 CVPR 可行性 / A统筹，后续B复核 | COMPLETE_VERIFIED：原12臂21600行/216校准组；同特征6头129600行/1296校准组，独立CPU审核PASS。两项解释检查有结果，研究GO未建立 | [研究路线§5.2.3](docs/RESEARCH_SCOPE.md#523-同特征强简单对照与两个研究关口)。后续先确定正常排序变化与真实错报/漏检的关系及缺陷保留条件，再决定是否提出方法。没有异常/shift/独立确认结论。冻结source2ba857a及独立服务器run根`/data/disk1/home/kgliang033/runs/cvpr_feature_method_controls_normal_v1_20261024`保留；历史PID见启动回执，不据旧PID操作。不自动扩参或重跑 |
| 课程论文初稿 / A+B | WAITING_FOR_BASELINE_VERIFICATION；用户已授权核验后开始写作 | 新六类、旧六类复用与十二类汇总核验后，在独立写作副本整合 CVPR 草稿、完整结果及 P3 负结果；保留原稿、编译检查并交付，不等待新方法实验 |
| Demo / 外部提交 / A+B | PENDING | 本地论文写作之外，Demo、Overleaf 同步及 Canvas/arXiv 提交另行安排；交付要求见[课程要求](docs/COURSE_REQUIREMENTS.md) |

原六类已用于开发；新增类中的 pcb1/macaroni1 有历史 pilot，不能将新增六类整体称为未见 holdout。保护正在运行的基线目录/进程，共享GPU仅按本轮明确授权和资源上限，不重启 RHPM/RDR/DPM 等已停止版本。

已有交接记录设置了每 15 分钟跟进：基线正常时安静等待，核验通过开始课程论文初稿，仅在完成、异常或需用户操作时通知；初稿覆盖十二类 P1/P2、正常预算、FP/FN、定位/成本及 P3 受控研究与局限，未完成项明示，核验交付后关闭跟进。本次整理未修改该自动化。

## 分支与交接

2026-10-24 核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `main` | 稳定里程碑 `e46d168`；完整验收后另走 dev → main PR |
| `dev` | A 串行维护集成；包含十二类准备、基线实现/恢复修复与裁块交接，合入不等于实验完成 |
| `exp/visa12-baselines` | B的基线交付分支；服务器运行态本轮未查询，保护固定`43b8a2d`及既有产物；完整结果另行交付，负责人不用后再清理 |
| `research/crop-boundary-handoff` / `research/crop-boundary-b` / `research/crop-boundary-server-v2` | PR #5/#6/#8 已合入；保留冻结 commit、原交接及失败记录，负责人确认不用后再清理分支 |
| `research/course-to-cvpr-roadmap` | [Draft PR #14](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/14) → dev，尚未合入；交付研究路线、正常H/L导出、12臂及同特征方法对照的完整结果与独立CPU审核；旧来源只读引用commit与逐文件hash，不合并另一任务实验、不修改受保护报告 |

此前PR #7文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付，对照 #6/#8 消解状态冲突。该历史审核通过66项CPU测试、1,280项compact独立核算、369份冻结证据及25份交付文件哈希检查；不是本轮路线审计的检查数量。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。
