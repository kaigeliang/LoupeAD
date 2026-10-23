# 当前状态与待办

文档更新：2026-10-24。PR #6/#8 已复核合入；基线运行信息沿用已有交接回执，本次审核未重新查询服务器；操作前核对实时状态。分工与执行规则见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| 新增六类 P1/P2 / B | RUNNING；PR #4 已合入；用户已复核协议并授权矩阵及后续串行 CPU 核验 | [执行入口](research/outputs/course_p1p2_visa12_v1/README.md)：完成评分、CPU 评价、旧六类数值复核和十二类汇总，再做独立效率/oracle/案例检查；冻结源码 `43b8a2d`、启动 PID `839626` 见[回执](research/outputs/course_p1p2_visa12_v1/launch_receipt.json) |
| 裁块/边界与前景研究 / B，A 复核 | PR #5/#6/#8 已合入；server-v2 两类缓存与完整 B1 已交付，B1 仍 NO_GO；B2 仅通过 normal-development 几何门槛 | [研究入口](research/outputs/p3_crop_boundary_v1/README.md)：下一步先冻结真实正常 coverage 与坐标/出界规则；移动 crop GPU 仍 NOT_READY，不扫描旧失败规则或扩大实验 |
| 十二类 P3 / A，B 复核 | 共同协议和数据审计已合入；来源/近重复组资格、候选和执行条件未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：接入[数据审计](research/course/visa12_v1/README.md)，完成候选及消融取舍；R/L/BNET 不因文档合入获得运行授权，BNET 仍为 DISCUSSION_ONLY / NOT_RUN |
| MVTec AD 2 / B，A 复核 | PREPARATION_PLANNED | 按[接入清单](docs/TEAM_WORKFLOW.md#4-mvtec-ad-2接入准备)完成来源、manifest、loader 和正常图 CPU 检查；正式评价和官方提交未运行 |
| 课程论文初稿 / A+B | WAITING_FOR_BASELINE_VERIFICATION；用户已授权核验后开始写作 | 新六类、旧六类复用与十二类汇总核验后，在独立写作副本整合 CVPR 草稿、完整结果及 P3 负结果；保留原稿、编译检查并交付，不等待新方法实验 |
| Demo / 外部提交 / A+B | PENDING | 本地论文写作之外，Demo、Overleaf 同步及 Canvas/arXiv 提交另行安排；交付要求见[课程要求](docs/COURSE_REQUIREMENTS.md) |

原六类已用于开发；新增类中的 pcb1/macaroni1 有历史 pilot，不能将新增六类整体称为未见 holdout。保护正在运行的基线目录/进程，不争用服务器资源，不重启 RHPM/RDR/DPM 等已停止版本。

已有交接记录设置了每 15 分钟跟进：基线正常时安静等待，核验通过开始课程论文初稿，仅在完成、异常或需用户操作时通知；初稿覆盖十二类 P1/P2、正常预算、FP/FN、定位/成本及 P3 受控研究与局限，未完成项明示，核验交付后关闭跟进。本次整理未修改该自动化。

## 分支与交接

2026-10-24 核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `main` | 稳定里程碑 `e46d168`；完整验收后另走 dev → main PR |
| `dev` | A 串行维护集成；包含十二类准备、基线实现/恢复修复与裁块交接，合入不等于实验完成 |
| `exp/visa12-baselines` | B 的基线任务仍在运行；服务器固定 `43b8a2d` 不更新，完整结果另行交付；负责人不用后再清理 |
| `research/crop-boundary-handoff` / `research/crop-boundary-b` / `research/crop-boundary-server-v2` | PR #5/#6/#8 已合入；保留冻结 commit、原交接及失败记录，负责人确认不用后再清理分支 |

本次文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付；已对照 #6/#8 消解状态冲突，保留论文写作授权与最新研究结论。审核通过 66 项 CPU 测试、1,280 项 compact 独立核算、369 份冻结证据及 25 份交付文件哈希检查；未重跑 GPU。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。
