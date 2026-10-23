# 范围决策与历史索引

这里只记录范围与维护决策。实时任务状态统一见 [TASKPLAN](../TASKPLAN.md)，科学设计与结果保留各版本原件。

## 2026-10-23：两人协作与数据扩展

用户确定先将 VisA 扩展至十二类，并让 MVTec AD 2 先做数据接入准备。A 负责方法与集成，B 负责十二类数据/基线及 AD 2 接入；具体预算、顺序、分支和交接以 [TEAM_WORKFLOW](TEAM_WORKFLOW.md) 为准。

新范围取代历史“仅六类”的后续任务限制，但不改写已有六类冻结实验，不使尚未通过资格的候选自动进入后续阶段。AD 2 当前不做正式模型评价或官方提交；GPU 使用需核对当前任务归属和排期。

## 2026-10-23：文档整理与持续维护

用户要求整理仓库，并在文档中写明适时推送、适时清理旧内容、保持简洁。

- README 只导航；AGENTS 保留长期规则；TASKPLAN 维护当前状态/待办；TEAM_WORKFLOW 维护分工和 Git；本文件维护决策。CODEX_START/RESEARCH_SCOPE 保留为短入口，兼容已有引用。
- 整理前七份入口的完整原文、路径、基准 commit 与 SHA256 存入 [文档归档](../research/archive/20261023-doc-navigation/README.md)，可恢复；D050 授权和检查点在后续收敛时转为 Git 原件恢复，入口见下文。
- 冻结设计、脚本、协议、实验结果/回执和报告草稿保持原位；活动导航精简不修改旧哈希记录，不删除负结果。
- 完成可复核里程碑或交接时提交/push 自己负责的分支；每次里程碑/PR 合入检查重复状态、过时待办和临时内容。具体维护边界见 [AGENTS](../AGENTS.md) 与 [TEAM_WORKFLOW](TEAM_WORKFLOW.md)。

## 历史决策

[整理前完整 DECISIONS](../research/archive/20261023-doc-navigation/DECISIONS.before.md) 保留 D050 及更早的逐项记录，内容未改写。按标题中的 D 编号搜索；文中历史 NOT_RUN/权限描述只适用于当时阶段。

各轮科学方案/结果不在本页重复列目录，统一见[实验结果索引](../research/outputs/README.md)。

## 2026-10-23：即时归位与单一实验入口

用户再次要求收敛文档。此前规则已存在，但仍保留重复目录、过时“当前方向”和完成任务的长交接；本次在原入口直接清理，而非新增一套说明。

- 当前状态和分支/PR 只维护 TASKPLAN；完成实验只维护一个总索引，每轮一个首读入口，旧冻结附件按需展开。
- 普通方案、执行、结论与复现默认同页；确需独立冻结或机器引用才拆出。文档改动当次归位，提交前核对链接、重复状态、旧待办和保护文件。
- 不再复制第二套 Markdown 快照；整理前版本由 Git 保留，[恢复记录](../research/archive/20261023-doc-navigation/convergence_recovery.json)记录基准 commit、原路径/blob 与 SHA256。旧归档/实验哈希不回写。
- 本次未合并研究 PR、删除任务分支、改变候选授权或运行实验。实际分支/审阅顺序见 [TASKPLAN](../TASKPLAN.md#分支与待审-pr)。

## 2026-10-23：成员 B 的 VisA 十二类版本边界

十二类协议和审计固定于 `research/course/visa12_v1/`，原六类协议、源码、结果原件保留。沿用 K=1/2/4/8、17/29/43 和旧分区随机命名空间；旧六类样本角色逐项保持，新增类先检查官方 train 正常预算再冻结。P3 本轮仅准备 50-fit/50-threshold 数据角色，不选择新方法或重启 NO_GO 路线。完整 archive 可用时直接做 CPU 内容审计，不自动下载/运行 GPU。当前进度与证据只维护 TASKPLAN。

## 2026-10-23：成员 B 新增六类 P1/P2 执行

用户确认协议复核完毕并要求开始运行。执行仅包括已审P1/P2矩阵（新增六类174 class-config），保留100正常校准、64 AE验证、AD四shot三seed及common/native几何。新 `research/course/visa12_baselines/` 执行协议与独立runner/cache/产物不回写原审计JSON和旧六类实验；先核权重、normal-only parity再正式推理，失败即停。旧结果须经lineage核验方可合并十二类。P3来源组资格、候选及阈值依共同协议另行冻结；DPM和AD2不在此次运行授权内。
