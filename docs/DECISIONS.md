# 范围决策与历史索引

这里只记录改变了什么及原因。当前状态/分支见 [TASKPLAN](../TASKPLAN.md)，科学方案、结果和负结果从[实验索引](../research/outputs/README.md)进入。

## 2026-10-23：两人协作与数据扩展

用户确定 VisA 扩至十二类，MVTec AD 2 先做接入准备。A 负责方法与集成；B 负责十二类数据/基线及 AD 2 接入，并在本机承接裁块/边界/前景探索；分工和预算见 [TEAM_WORKFLOW](TEAM_WORKFLOW.md)。

新范围取代旧“仅六类”的后续限制，但不改写六类冻结实验，不恢复已停止路线，不使未通过资格的候选自动进入下一阶段。原六类及 pcb1/macaroni1 的历史暴露身份保留。AD 2 本轮不做正式评价或官方提交。

## 2026-10-23：十二类数据与基线执行边界

十二类审计固定在 `research/course/visa12_v1/`；K=1/2/4/8、seeds17/29/43、旧分区命名空间及旧六类角色保持，新增类先核预算。P3 只准备 50-fit/50-threshold 角色，来源组资格、候选与执行条件另行冻结。

用户已复核并授权新增六类 P1/P2 共 174 class-config，使用独立 `research/course/visa12_baselines/` 协议、runner/cache/产物：100 正常校准、64 AE 验证、AD 四 shot 三 seed 与 common/native 四轨保留，先核权重和 normal-only parity，失败即停；旧结果先核 lineage 再合并。该授权不包括 DPM、P3 新方法或 AD 2 正式实验。

## 2026-10-23：文档收敛与维护

用户要求减少文档负担并适时推送。README 只导航，AGENTS 管边界，TASKPLAN 管当前工作，TEAM_WORKFLOW 管协作；完成实验每轮只有一个首读入口，普通阶段说明写为章节。

本次将已合并 PR 长交接移出 TASKPLAN，协作规则去重，课程要求去掉重复回核和旧实验待办；`docs/README.md` 作为文件夹目录，历史附件默认折叠。无运行依赖的旧远端计划/分支说明退出活动目录；受代码、结果或哈希引用的原件仍保持路径与字节。研究目录同时逐层检查：旧问题清单及四份空模板退出活动树；仍被十二类 runner/数据审计引用的 diagnostics、p1 配置和旧准备清单保留，实验/失败原件不动。完整目录检查表链接在研究入口。每次改文档当次整理、检查并推送，不再另建清理总结。

## 历史恢复

- D050 及更早决策：[原 DECISIONS](../research/archive/20261023-doc-navigation/DECISIONS.before.md)，按 D 编号搜索。
- D050 完整授权/检查点及上一轮入口：[此前 Git 恢复记录](../research/archive/20261023-doc-navigation/convergence_recovery.json)。
- 本次精简前原文、已退出目录的两份文件、基准 commit/blob/SHA256：[本次 Git 恢复记录](../research/archive/20261023-doc-navigation/structure_recovery.json)。在独立目录恢复，不覆盖当前工作；历史权限不是新实验授权。
