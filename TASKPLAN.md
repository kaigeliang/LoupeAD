# 当前状态与待办

更新：2026-10-23。本文件只维护当前工作与交接；已完成实验统一见[实验索引](#实验索引)，分工/流程见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 | 状态 | 下一步 |
|---|---|---|
| VisA 十二类数据/协议 | PR #3 已审查合入；CPU 数据与 P1/P2 分区通过 | [数据审计入口](research/course/visa12_v1/README.md)：P1/P2 runner已进入PR #4；P3来源/近重复组资格仍未通过 |
| VisA 新增六类 P1/P2 | PR #4 OPEN / RUNNING；2026-10-23约20:11服务器回执active_stage=ae，尚未完成 | B：保持独立冻结运行；源码43b8a2d，正常parity已过；最新状态读该PR/服务器回执，不因本交接重启 |
| VisA 十二类 P3 共同比较协议 | PR #1 已审查合入；候选/执行接口未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：承接已核验清单，补齐来源组资格、候选与执行条件 |
| 原图裁块/边界与前景方向 | 六类裁块及两类CPU诊断已完成；联合升级未通过；交接B继续CPU研究 | [本轮唯一入口](research/outputs/p3_crop_boundary_v1/README.md)：B先复核缓存/分数，再研究边缘保护和前景质量稳定性；新encoder/移动输入crop NOT_RUN |
| 本线程 BNET 候选 | DISCUSSION_ONLY / NOT_RUN | 聊天提出的假设，尚未实现/冻结；候选取舍应纳入已有研究入口，不另铺一套计划文档 |
| MVTec AD 2 | PREPARATION_PLANNED | B：来源、manifest、loader 与正常图 CPU 检查；正式评价/提交未运行 |
| 最终报告 / Demo / 课程提交 | PENDING | 现有草稿保持；整合和外部提交另行安排 |

原六类已用于开发；新增类中的 pcb1/macaroni1 也有历史 pilot。新增类别必须按样本审计，不能整体称为未见 holdout。数据预算和交接见 [TEAM_WORKFLOW §3–4](docs/TEAM_WORKFLOW.md#3-visa-十二类明确范围与顺序)。

## 分支与待审 PR

2026-10-23 核验：PR #1/#2/#3 均已合并；PR #4 为B的十二类基线Draft。原图裁块研究单独发布交接分支，尚未合入dev；操作前仍需查询实时状态。

| 分支 | 用途 / 当前证据 | 下一步 |
|---|---|---|
| `main` | 稳定里程碑 `e46d168`，未修改 | 日常看 dev；稳定验收后再走 dev → main PR |
| `dev` | 最新集成，含 DPM 完整 S0 负结果、#1 共同比较协议、#2 研究诊断与 #3 数据审计 | 候选与数据交付仍需各自冻结，合入文档不等于实验完成 |
| `exp/visa12-baselines` | B；[PR #4](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/4)，已推送1d8ca34，运行源码43b8a2d | 保持独立运行，结果完成后核验 |
| `research/crop-boundary-handoff` | A；本轮历史研究与CPU结果交接；服务器全量缓存迁移中，完成以传输回执为准；以本分支远端HEAD为交付身份 | B从该分支创建独立`research/crop-boundary-b`；未合入前不能只拉dev |

[PR #1](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/1) 和 [PR #2](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/2) 已按用户授权由 Codex 审查并以 merge commit 合入，分别为 `1fda50f` / `d217be9`；这不冒充第二位成员的人工审批。两条对应任务分支已清理，原 tip、审查范围与恢复依据见[合入记录](research/archive/pr12_merge_review.json)。参考研究工作目录中的忽略缓存保留于原路径，目录转为 detached HEAD，不属于活动分支。

[PR #3](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/3) 合并提交 `219b3b1`；接受范围、预算修正和恢复依据见[核验记录](research/course/visa12_v1/review_receipt.json)。对应远端及服务器本地任务分支已删除，服务器独立目录 detached 于成员 B 完整交付 `96f360a`，保留审计原件与日志。

长期保留main/dev；其余实际分支见上表。`research/crop-boundary-b`、`exp/visa12-p3`、`data/mvtec-ad2-prep`、`docs/report-integration`仍为建议命名，不能当作已经创建。

## 最近待办

1. 在已合入的共同协议和研究入口中完成候选取舍；R/L/BNET 均不能因文档合入而被视为有效或已批准运行。
2. B 保持PR #4的十二类基线独立运行；并按裁块交接入口先做CPU复核/新规则预检，不改正在运行的目录、不增加GPU任务。
3. B继续capsules边缘保护与chewinggum正常前景方向；A复核后决定候选/消融。GPU实验须另获用户授权，不自动复活旧NO_GO路线。
4. 文档在本次改动内完成归位：状态只写这里、每轮一个阅读入口、复现附件按需链接；提交前检查过时状态与失效链接。

## 实验索引

全部已完成实验、负结果、诊断和延后方案只维护在[结果索引](research/outputs/README.md)，此处不复制长表或运行日志。

### D050：DPM 已结束

固定 S0 诊断完成，**NO_GO / CONSTRAINT_AUDIT_FAILED**；真实 S1、新扰动 S2、预留正常 S3 未运行。完整数值、成本、局限和复现从[本轮结果入口](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md)查阅。不得把该合成资格结果当作真实检测效果，也不据此追加调参或启动条件阶段。

原授权和最终检查点保存在本次整理前的 Git 版本 `5f4004ad736a59565c9b7be63baae5c2213a5b91:TASKPLAN.md`；[恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)给出原路径、Git blob 和 SHA256。已完成任务不再在活动页保留长运行交接；历史执行权限不构成新实验授权。
