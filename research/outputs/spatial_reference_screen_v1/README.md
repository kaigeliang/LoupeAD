# Spatial reference screen v1

**状态：`SCREEN_CRITERIA_NOT_MET`；固定位置约束候选停止，Luna 滚动研究继续。** 四类位置限制−等候选数随机对照的图像 AUROC 类别均值分别为 capsules **约0**、cashew **+0.0579**、macaroni1 **−0.0069**、pcb1 **+0.0139**；位置限制−完整八旋转基线分别为 **−0.0208、−0.0370、−0.0347、+0.0093**。位置限制−八旋转基线的异常图 patch-grid AP 四类分别为 **−0.1294、−0.0383、−0.0393、−0.1913**。固定方案未达[冻结筛查条件](protocol.json)；不能将先前位置位移相关性写成已解决的语义误匹配。

类别各有12正常和12异常开发查询，三seed重用同一图；未做bootstrap，patch-grid AP不是pixel AP或AUPRO。这个窗口结果不能否定所有位置方法。归一化坐标不保证参考配准，位置先验已有先例：[PNI](https://arxiv.org/html/2211.12634v3#S3.SS2) 以位置直方图与学习的邻域模型建模，本筛查是简单参考库约束，不复现PNI、不声称新颖。

## 运行与核验

- [协议](protocol.json)在结果前由提交 `2c90ff3` 冻结四臂：八旋转全库、identity全库、归一化行列坐标差均不超过0.125的identity子集、逐query等候选数随机identity子集。每个query必须在4个参考文件中各保留候选；随机控制每图/seed只用一个固定排列并以循环偏移取子集，行间相关。47参考文件、128正常校准图、96开发查询、48开发异常GT；全部分数封存后才读取GT，2,066张确认预留未加载。
- 远端[自检](attempt01/selfcheck.log)与[preflight](attempt01/preflight.log)通过。kliang-server / kgliang033 独立目录 `/data/disk1/home/kgliang033/runs/luna_spatial_reference_v1_20261027/`，PID `1163572`，日志 [spatial01.log](attempt01/spatial01.log)。600次前向、259.21秒、2,688分数行、零训练；共享GPU时长不是独占效率。672个查询×seed位置子集平均保留identity库约 **7.44%**，单query最少140个候选；对应随机子集数量严格相同。
- identity与八旋转两种全库共1,344个K4基线分数与 RotRef A1/A0 最大差0。216项 GPU/FAISS 距离检查最大差 **1.1027e−6**（阈值2e−5）；24项全库检查索引分歧0，子集检查仅核距离。逐query在线检查子集距离不小于identity全库距离。
- [独立算术审核](attempt01/analysis/independent_audit.json)复算48组图像指标与144组异常图网格指标，最大误差3.34e−16。[不变量审核](attempt01/analysis/invariant_audit.json)从旧查询mask与identity bank几何独立重建144组异常图×seed的位置/随机候选，核对两种基线网格及子集包含关系；基线网格最大差0。未重新编码或逐格独立重算全部子集距离。19份本地副本与远端SHA-256一致，见[证据清单](attempt01/evidence_manifest.json)；完整网格分数和GT占用保留远端。

[运行器](../../../scripts/p1/run_spatial_reference_screen.py)、[分析器](../../../scripts/p1/analyze_spatial_reference_screen.py)、[指标审核器](../../../scripts/p1/audit_spatial_reference_screen.py)和[不变量审核器](../../../scripts/p1/audit_spatial_reference_invariants.py)用于复核。没有独立确认、自然位移条件、完整定位指标或方法有效性结论；不扫描位置半径或随机seed挽救该固定候选。

**GT访问更正：** 评分前已选开发mask文件被读取用于SHA核验；未在评分中解码或使用mask像素。原回执中 `gt_masks_read_before_seal: false` 不应作为文件读取断言。详见[统一更正](../rotref_minimal_v1/README.md#开发-gt-文件访问表述更正)。
