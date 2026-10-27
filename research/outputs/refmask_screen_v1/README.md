# Reference-mask screen v1

**状态：FROZEN / NOT_RUN。** 既有 AnomalyDINO 基线对查询使用 PCA mask，正常参考库则保留全部 token。本筛查检验对参考视图应用同一 PCA 规则是否有帮助；该 mask 只是启发式选择，尚无语义前景真实性验证，不作新颖性主张。

[协议](protocol.json)固定三个臂：完整八旋转参考库、每个参考视图的 PCA mask 子集、每个视图保留同样 token 数的确定性随机子集。固定同一批开发图、K1/K4、3 seed、查询 mask 和 readout。对每视图和每个bank检查等容量；空mask、数值 parity 或子集包含关系失败即停止。完成全部评分并封存后才读取开发 GT；分析前将完整库分数与 RotRef A0 的1,344行核对。冻结的筛查条件包含随机对照、完整库保护与 patch-grid AP，不构成正式确认或方法 GO。

[执行器](../../../scripts/p1/run_refmask_screen.py)和[分析器](../../../scripts/p1/analyze_refmask_screen.py)及其SHA已在协议中固定。预算600前向、900秒、无训练；仅 kliang-server / kgliang033。记录完整目录、PID、日志和结果后更新本入口。
