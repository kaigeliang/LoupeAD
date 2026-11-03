# Reference-mask screen v1

**状态：`SCREEN_CRITERIA_NOT_MET`；固定 PCA 参考子集候选停止，Luna 滚动研究继续。** 既有 AnomalyDINO 基线对查询使用 PCA mask、正常参考库保留全部 token。本轮将每个正常参考视图的 PCA 子集与同视图、相同数量的随机 token 子集比较。PCA mask 是启发式选择，未验证语义前景；本比较不作新颖性主张。

预先冻结的晋级条件未满足。四类 PCA−随机对照的图像 AUROC 类别均值分别为 capsules **+0.0012**、cashew **−0.0046**、macaroni1 **−0.0347**、pcb1 **−0.0069**；PCA−完整库分别为 **+0.0035、−0.0116、−0.0637、−0.0012**。异常图 patch-grid AP 的 PCA−随机差分别为 **−0.0393、+0.0096、−0.0042、+0.0230**；PCA−完整库四类均为负。376个参考视图平均保留 **41.44%** token，范围 **26.93%–66.02%**。重复 reference 配置不是独立样本，未计算 bootstrap；patch-grid AP 不是 pixel AP 或 AUPRO。

## 运行与核验

- [协议](protocol.json)在 GPU 结果前以提交 `46e35d7` 冻结完整库、PCA 选择、每视图等容量随机选择三臂、开发数据、阈值、控制与预算。47参考图、128校准正常图、96开发查询、48开发异常GT；所有分数封存后读取开发 GT，2,066张确认预留未加载。空mask、等容量、包含关系和数值门槛均按协议检查。
- [preflight](attempt01/preflight.log)通过。kliang-server / kgliang033 独立目录 `/data/disk1/home/kgliang033/runs/luna_refmask_screen_v1_20261027/`，PID `1153859`，日志 [refmask_screen01.log](attempt01/refmask_screen01.log)；600次前向、174.68秒、4,032行分数、无训练，进程已结束。GPU结束时360 MiB已用/48,191 MiB空闲，另一个进程未改变。
- 完整库的1,344个分数与 RotRef A0 完全一致。72次 GPU/FAISS 距离检查最大差 **1.3113e−6**，小于2e−5容差；两处最近邻索引不一致（macaroni1/seed17/K1/random、cashew/seed29/K4/PCA），对应位置的来源归属存在数值歧义。运行器逐bank断言等容量和子集距离包含关系。
- [结果摘要](attempt01/analysis/summary.json)、[图像指标](attempt01/analysis/metrics.json)、[网格指标](attempt01/analysis/patch_metrics.json)、[保留量](attempt01/reference_retention.json)及[独立算术审核](attempt01/analysis/independent_audit.json)已保存。审核复算72组图像指标与288组异常图网格指标，最大误差2.23e−16；未独立重建参考PCA mask、图像预处理、GT占用或encoder。16份本地副本与远端SHA-256一致，见[证据清单](attempt01/evidence_manifest.json)；完整网格分数和GT网格保留在远端。

[执行器](../../../scripts/p1/run_refmask_screen.py)、[分析器](../../../scripts/p1/analyze_refmask_screen.py)和[算术审核器](../../../scripts/p1/audit_refmask_screen.py)用于复核。本轮没有独立确认或完整定位指标，也未建立方法有效性；不调整 mask 阈值或随机 seed 挽救此固定候选。

**GT访问更正：** 评分前已选开发mask文件被读取用于SHA核验；未在评分中解码或使用mask像素。原回执中 `gt_masks_read_before_seal: false` 不应作为文件读取断言。详见[统一更正](../rotref_minimal_v1/README.md#开发-gt-文件访问表述更正)。
