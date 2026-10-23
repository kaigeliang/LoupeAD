# 当前状态与待办

更新：2026-10-23。本文件只维护当前工作与交接；已完成实验统一见[实验索引](#实验索引)，分工/流程见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 | 状态 | 下一步 |
|---|---|---|
| VisA 十二类数据/协议 | PR #3 已审查合入；CPU 数据与 P1/P2 分区通过 | [数据审计入口](research/course/visa12_v1/README.md)：正式 P1/P2 runner 已接入下行基线任务；P3 来源/近重复组资格未通过 |
| VisA 新增六类 P1/P2 | RUNNING；实现与恢复修复已由 [PR #4](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/4) 合入 dev | B：用户已复核并授权开始；[执行入口](research/outputs/course_p1p2_visa12_v1/README.md)，PID `839626`，源码 `43b8a2d`；独立数据/权重及AD/AC四轨normal-only parity已通过；正式矩阵已启动，后续CPU评价与旧六类数值复核自动串行；[启动快照](research/outputs/course_p1p2_visa12_v1/launch_receipt.json) |
| VisA 十二类 P3 共同比较协议 | PR #1 已审查合入；候选/执行接口未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：承接已核验清单，补齐来源组资格、候选与执行条件 |
| 原图裁块/边界与前景方向 | 用户已复核并授权服务器接续；B1/B2旧负结果保留，server-v2协议/自诊断准备 | [唯一入口](research/outputs/p3_crop_boundary_v1/README.md)：[CPU审计](research/outputs/p3_crop_boundary_v1/member_b/cpu_audit.json)17份重放逐字节一致；[本机/资产](research/outputs/p3_crop_boundary_v1/member_b/local_environment_assets.json)核验534张图；[B1验收](research/outputs/p3_crop_boundary_v1/member_b/b1_results/acceptance.json)及[B2回执](research/outputs/p3_crop_boundary_v1/member_b/b2_results/receipt.json)保留负结果；服务器独立clone从`e7a80bc`接续；737份资产已核，GPU空闲。修正历史parity审计接入后一次重建两类缓存；B2只冻结一个正常occupancy候选，不扫参 |
| 本线程 BNET 候选 | DISCUSSION_ONLY / NOT_RUN | 聊天提出的假设，尚未实现/冻结；候选取舍应纳入已有研究入口，不另铺一套计划文档 |
| MVTec AD 2 | PREPARATION_PLANNED | B：来源、manifest、loader 与正常图 CPU 检查；正式评价/提交未运行 |
| 课程论文初稿 | WAITING_FOR_BASELINE_VERIFICATION；用户已授权核验后开始写作 | 新六类与旧六类复用/十二类汇总核验后，在独立写作副本整合现有CVPR草稿、完整结果及P3负结果；保留原稿，编译检查并交付初稿，不等待新方法实验 |
| Demo / 课程及论文外部提交 | PENDING | 本次仅授权本地论文写作；Demo、Overleaf同步及Canvas/arXiv提交另行安排 |

原六类已用于开发；新增类中的 pcb1/macaroni1 也有历史 pilot。新增类别必须按样本审计，不能整体称为未见 holdout。数据预算和交接见 [TEAM_WORKFLOW §3–4](docs/TEAM_WORKFLOW.md#3-visa-十二类明确范围与顺序)。

## 分支与待审 PR

2026-10-23 核验：PR #1/#2/#3 均已合并，对应任务分支已清理；新增基线 [PR #4](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/4) 已按用户授权合入 dev（merge `d7c7782`，恢复修复 `5d3c021`，30 项 CPU 测试通过）；实验仍运行中，完整结果尚未交付。[PR #5](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/5) 已审查合入 dev（merge `90232c5`，head `e0635e6`）；369 份附件、7,728 项边界审计、1,260 项 FPR 自检及15份结果重放通过；用户已叫停全量热图迁移；原图1,631张哈希一致，B在自己的本机优先一次重建两类缺失缓存。操作前仍需查询实时状态。

| 分支 | 用途 / 当前证据 | 下一步 |
|---|---|---|
| `main` | 稳定里程碑 `e46d168`，未修改 | 日常看 dev；稳定验收后再走 dev → main PR |
| `dev` | 最新集成，含 DPM 完整 S0 负结果、#1 共同比较协议、#2 研究诊断、#3 数据审计、#4 基线实现/恢复修复及 #5 裁块研究交接 | 候选与数据交付仍需各自冻结，合入文档不等于实验完成 |
| `exp/visa12-baselines` | B 的实验仍在运行；PR #4 已合入，远端分支保留供后续结果交付 | 服务器保持 `43b8a2d` 不更新；完整结果另行核验交付，负责人不再使用后清理分支 |
| `research/crop-boundary-handoff` | PR #5 已合并；原分支仅保留交接引用，确认负责人不再使用后清理 | B已在独立分支接续并正常同步dev，不动原交接分支 |
| `research/crop-boundary-server-v2` | B：从`e7a80bc`接续；用户明确授权服务器执行，源码/输出独立于基线；[Draft PR #8](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/8) → dev | `862e5ab`冻结；实际import/737资产通过，CPU自诊断完成；GPU attempt01 PID862688；依赖未合入的#6，由A复核 |
| `research/crop-boundary-b` | B：[Draft PR #6](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/6) → dev；本机起点`e0635e6`，规则冻结`6c9f99d`，已正常merge dev `9da75a1` | CPU审计、B1/B2结果和重建静态适配已push；A复核NO_GO/缺项；服务器baseline未操作 |

[PR #1](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/1) 和 [PR #2](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/2) 已按用户授权由 Codex 审查并以 merge commit 合入，分别为 `1fda50f` / `d217be9`；这不冒充第二位成员的人工审批。两条对应任务分支已清理，原 tip、审查范围与恢复依据见[合入记录](research/archive/pr12_merge_review.json)。参考研究工作目录中的忽略缓存保留于原路径，目录转为 detached HEAD，不属于活动分支。

[PR #3](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/3) 合并提交 `219b3b1`；接受范围、预算修正和恢复依据见[核验记录](research/course/visa12_v1/review_receipt.json)。对应远端及服务器本地任务分支已删除，服务器独立目录 detached 于成员 B 完整交付 `96f360a`，保留审计原件与日志。

本轮 B 从 `83dca308` 建立 `exp/visa12-baselines`，服务器新目录 `~/projects/aiaa3201-member-b-baselines`。RTX A6000启动前未见计算进程；本轮已获用户明确运行授权。PR #4 合并只接受实现与核验回执，不代表实验完成；本次 Codex 按用户授权修复、自检并集成，不冒充成员 B 的独立人工审批。

长期保留 main/dev；`exp/visa12-p3`、`data/mvtec-ad2-prep`、`docs/report-integration` 仅为后续建议命名。

## 最近待办

1. 在已合入的共同协议和研究入口中完成候选取舍；R/L/BNET 均不能因文档合入而被视为有效或已批准运行。
2. B 监控新增六类 P1/P2 已授权流水线；完整分数之后完成CPU评价、旧六类数值复核与十二类汇总，再做独立效率/oracle/案例检查。见本轮执行入口及服务器实时回执，未完成部分不称完成。
3. B按最新授权在独立服务器clone执行server-v2：先修复旧adapter接错历史clean-AD_P校验的实现缺陷，完成真实依赖/正常parity，再一次复现capsules/chewinggum既有矩阵并补齐完整B1定位代价。B2冻结单一normal-fit occupancy quantile候选，仅CPU几何检验；失败即止，不扫参或重编码移动crop。所有已有数据仍为development，保护基线与旧负结果。
4. 文档在本次改动内完成归位：状态只写这里、每轮一个阅读入口、复现附件按需链接；提交前检查过时状态与失效链接。
5. 已设置本线程每15分钟跟进：基线正常运行时安静等待，核验通过直接开始课程论文初稿；只在完成、异常或需用户操作时通知。写作覆盖十二类P1/P2、正常预算、误报漏检、定位/成本及P3受控研究与局限，未完成项明确标出；初稿核验交付后关闭跟进。

## 实验索引

全部已完成实验、负结果、诊断和延后方案只维护在[结果索引](research/outputs/README.md)，此处不复制长表或运行日志。

### D050：DPM 已结束

固定 S0 诊断完成，**NO_GO / CONSTRAINT_AUDIT_FAILED**；真实 S1、新扰动 S2、预留正常 S3 未运行。完整数值、成本、局限和复现从[本轮结果入口](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md)查阅。不得把该合成资格结果当作真实检测效果，也不据此追加调参或启动条件阶段。

原授权和最终检查点保存在本次整理前的 Git 版本 `5f4004ad736a59565c9b7be63baae5c2213a5b91:TASKPLAN.md`；[恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)给出原路径、Git blob 和 SHA256。已完成任务不再在活动页保留长运行交接；历史执行权限不构成新实验授权。
