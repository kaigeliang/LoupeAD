# 当前状态与待办

更新：2026-10-23。本文件只维护当前工作与交接；已完成实验统一见[实验索引](#实验索引)，分工/流程见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 | 状态 | 下一步 |
|---|---|---|
| VisA 十二类数据/协议 | CPU_AUDIT_VERIFIED / READY_FOR_PROTOCOL_REVIEW；[Draft PR #3](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/3) → dev | B：[数据协议与审计入口](research/course/visa12_v1/README.md)；10,821图+1,200 masks核验、历史319文件哈希和24图loader检查通过；A待复核 |
| VisA 新增六类 P1/P2 | NOT_RUN | B：数据协议通过后补基线；旧六类仅在源码/配置/输入一致时复用 |
| VisA 十二类 P3 共同比较协议 | DRAFT PR #1，未合并 | A/B：先审共同规则，更新草稿中的 DPM 待完成状态，再冻结候选 |
| 参考稳定性与小缺陷方向 | DRAFT PR #2，未合并 | 审阅研究诊断及反证条件；新来源匹配、裁块和十二类评价未运行 |
| 本线程 BNET 候选 | DISCUSSION_ONLY / NOT_RUN | 聊天提出的假设，尚未实现/冻结；候选取舍应纳入已有研究入口，不另铺一套计划文档 |
| MVTec AD 2 | PREPARATION_PLANNED | B：来源、manifest、loader 与正常图 CPU 检查；正式评价/提交未运行 |
| 最终报告 / Demo / 课程提交 | PENDING | 现有草稿保持；整合和外部提交另行安排 |

原六类已用于开发；新增类中的 pcb1/macaroni1 也有历史 pilot。新增类别必须按样本审计，不能整体称为未见 holdout。数据预算和交接见 [TEAM_WORKFLOW §3–4](docs/TEAM_WORKFLOW.md#3-visa-十二类明确范围与顺序)。

## 分支与待审 PR

以下为 2026-10-23 本次 GitHub / `git ls-remote --heads` 核验快照；操作前再次核对，分支职责不是永久运行状态。

| 分支 | 用途 / 当前证据 | 阅读与处理顺序 |
|---|---|---|
| `main` | 稳定里程碑，`e46d168`；不是最新实验成果 | 日常看 dev；后续稳定验收后再走 dev → main PR |
| `dev` | 开发集成；已包含 DPM 最终 S0 负结果与核验 | 由A串行集成；B任务从 `2cfb7a54` 隔离开始 |
| `data/visa12-protocol` | B：[Draft PR #3](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/3) → dev | 数据manifest、历史暴露和CPU审计；请求A复核，未合并 |
| `docs/visa12-p3-protocol` | `35051b2`；[Draft PR #1](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/1) → dev | **先看**：共同基线、正常预算、开发/确认边界；它不是 B 的数据 manifest 交付 |
| `research/reference-small-defects` | `21149d6`；[Draft PR #2](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/2) → dev | **再看**：参考稳定性与小缺陷两条研究线；区域读出实验已 revert，不在当前 PR 差异中 |

上述 #1/#2 研究 PR 的原核验快照均未合并、未见提交的审阅记录和 CI 检查记录；文中手动验证不等于 PR 已获批准。#1 仍引用 DPM 待完成状态，合入前需更新。二者独立基于 dev，编号顺序是阅读建议，不是依赖关系。仅核对当前差异与回执说明，未在本次重新运行两项研究检查。

`data/visa12-protocol` 已由 B 从 `2cfb7a54` 建立并核对远端基点；独立服务器目录 `~/projects/aiaa3201-member-b-visa12`，原目录保持。

其余 `exp/visa12-baselines`、`exp/visa12-p3`、`data/mvtec-ad2-prep`、`docs/report-integration` 是协作规则中的建议分支名，本次未在远端发现。长期保留 main/dev；尚有独有工作和未合并 PR 的 #1/#2 对应短期分支不清理。

## 最近待办

1. 复核 #1 的共同规则与 #2 的机制假设，修订已有入口；不要将研究草稿当成方法效果或已批准运行。
2. B 先交付十二类数据协议，A 复核后安排新增六类基线；GPU 启动前核对实际任务归属和排期。
3. A 在共同规则下确定一个 P3 候选及必要消融，再冻结运行版本；不自动复活旧 NO_GO 路线。
4. 文档在本次改动内完成归位：状态只写这里、每轮一个阅读入口、复现附件按需链接；提交前检查过时状态与失效链接。

## 实验索引

全部已完成实验、负结果、诊断和延后方案只维护在[结果索引](research/outputs/README.md)，此处不复制长表或运行日志。

### D050：DPM 已结束

固定 S0 诊断完成，**NO_GO / CONSTRAINT_AUDIT_FAILED**；真实 S1、新扰动 S2、预留正常 S3 未运行。完整数值、成本、局限和复现从[本轮结果入口](research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md)查阅。不得把该合成资格结果当作真实检测效果，也不据此追加调参或启动条件阶段。

原授权和最终检查点保存在本次整理前的 Git 版本 `5f4004ad736a59565c9b7be63baae5c2213a5b91:TASKPLAN.md`；[恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)给出原路径、Git blob 和 SHA256。已完成任务不再在活动页保留长运行交接；历史执行权限不构成新实验授权。
