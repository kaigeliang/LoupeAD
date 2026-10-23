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

## 2026-10-23：成员 B 本机裁块边界研究

用户指定 B 从尚未合入 dev 的 `research/crop-boundary-handoff` 接手，先本机CPU审计，再按需复现既有两类缓存。B1固定检测/地图解耦及强whole/Lo对照，同时评价image门控后的端到端定位；B2固定正常fit/内部validation和单一归一化质量规则。只读取得小诊断包，不继续全量热图迁移；CUDA不支持时留在本机CPU路径，不自动转共享服务器或把MPS视为已验证兼容。真正移动原图crop再编码是另一个未授权的新方法实验。普通研究说明仍集中在既有裁块入口，当前状态只维护TASKPLAN；原冻结证据保持字节不变。

## 2026-10-23：复核后服务器自诊断与单一正常几何候选

用户确认已复核，要求深入自诊断并直接在空闲服务器推进；取代上轮默认只在本机执行的资源边界。新独立分支/clone以`e7a80bc`为起点，保护运行过的baseline和所有冻结原件，沿用共用GPU锁。范围为既有两类一次缓存复现、完整定位证据和一个预先冻结的normal-fit occupancy quantile定位候选；不因旧NO_GO扫宽度/融合权重/异常阈值，不重启DPM，也不把新正常几何实验当作检测有效性。B2候选失败停止，不自动追加新候选或移动crop重编码。

服务器自诊断后的取舍：边界检测+旧地图组合不晋级；前景occupancy候选只取得正常development几何资格，下一阶段优先准备真实正常覆盖与坐标/边界定义。原四角网格非零刚性移动必出界，全grid clamp会取消移动，逐窗clamp或padding均须作为新方法规则冻结。未完成这些条件前不将几何PASS当作移动crop编码或检测有效性的许可；保留whole/Lo强对照与原负结果。

## 历史恢复

- D050 及更早决策：[原 DECISIONS](../research/archive/20261023-doc-navigation/DECISIONS.before.md)，按 D 编号搜索。
- D050 完整授权/检查点及上一轮入口：[此前 Git 恢复记录](../research/archive/20261023-doc-navigation/convergence_recovery.json)。
- 本次精简前原文、已退出目录的两份文件、基准 commit/blob/SHA256：[本次 Git 恢复记录](../research/archive/20261023-doc-navigation/structure_recovery.json)。在独立目录恢复，不覆盖当前工作；历史权限不是新实验授权。
