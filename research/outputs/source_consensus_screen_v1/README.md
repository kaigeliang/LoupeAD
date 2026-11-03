# K4 reference-source consensus screen v1

**状态：`SCREEN_CRITERIA_NOT_MET`；固定四参考文件组中位数候选停止，Luna 滚动研究继续。** 该筛查比较全库1NN与按四个参考文件分别1NN后的距离中位数；等容量随机打乱分组用于检查结果是否依赖文件分组。参考文件的采集组独立性未知；每类和seed只有一个固定随机分组，不作新颖性或因果结论。

四类文件分组中位数−打乱分组的图像 AUROC 类别均值为 capsules **+0.0231**、cashew **−0.0185**、macaroni1 **−0.0208**、pcb1 **−0.0116**；文件分组−全库1NN分别为 **+0.0185、−0.0278、−0.0347、−0.0116**。异常图 patch-grid AP 的文件分组−打乱分组差分别为 **+0.0267、+0.0066、+0.0009、−0.0187**；文件分组−全库分别为 **+0.0078、−0.0144、−0.0215、−0.0556**。这些结果未达[冻结资格条件](protocol.json)；三个 reference seed 重用同一查询图，不是独立样本。未做bootstrap，patch-grid AP不是 pixel AP 或 AUPRO。

## 运行与核验

- [协议](protocol.json)以提交 `5eb272a` 在 GPU 结果前冻结全库1NN、四文件组最近距离中位数及等大小随机组中位数：相同bank token、K4、三seed、四个已暴露开发类、查询 mask及normal-only校准。47个参考文件、128张校准正常图、96张开发查询、48张开发异常GT；全部分数封存后才读取开发GT。2,066张确认预留未加载。
- [preflight](attempt01/preflight.log)通过。kliang-server / kgliang033 独立目录 `/data/disk1/home/kgliang033/runs/luna_source_consensus_v1_20261027/`，PID `1155416`，日志 [source_consensus01.log](attempt01/source_consensus01.log)。600次前向、181.50秒、2,016行分数、零训练；进程已结束。该运行与其他GPU进程共享设备，时长不作独占性能测量。
- 672个K4全库分数与 RotRef A0 完全一致；108次 GPU/FAISS 距离检查最大差 **1.3113e−6**（阈值2e−5），索引分歧0。每个查询单元的文件组和打乱组最小值均在线通过全库距离还原检查；[分组记录](attempt01/partitions.json)保存12组大小及打乱索引哈希。
- [结果摘要](attempt01/analysis/summary.json)、[图像指标](attempt01/analysis/metrics.json)、[网格指标](attempt01/analysis/patch_metrics.json)及[独立算术审核](attempt01/analysis/independent_audit.json)已保存。审核复算36组图像指标及144组异常图网格指标，最大误差2.23e−16；未独立重建参考分组、预处理、GT占用或encoder。16份本地副本与远端SHA-256一致，见[证据清单](attempt01/evidence_manifest.json)；完整网格分数和GT网格保留在远端。

[运行器](../../../scripts/p1/run_source_consensus_screen.py)、[分析器](../../../scripts/p1/analyze_source_consensus_screen.py)和[算术审核器](../../../scripts/p1/audit_source_consensus_screen.py)用于复核。本轮没有独立确认或完整定位指标，也未建立方法有效性；不调整聚合方式或扫随机种子挽救该固定候选。

## 基线工作点的事后检查

[后续CPU审计](posthoc_operating_point_audit.json)仅使用封存的K4全库1NN分数、原selection标签和已复核的GT网格mask覆盖：每类每seed以32张校准正常分数的最大值为阈值、严格大于阈值判异常。48张开发异常图中，15张在三个reference seed下均漏检：capsules 1、cashew 4、macaroni1 8、pcb1 2；其中1张有部分GT网格被查询mask遮住。48张开发正常图中没有图在三个seed下均误报，但6张在至少一个seed下误报（capsules、macaroni1、pcb1各2张）。这不是独立FPR估计，也不证明调低阈值能够在可接受误报下提高召回；每类仅12正常/12异常、seed重用同一图，且这是看过结果后的探索。审计器为 [audit_persistent_operating_point.py](../../../scripts/p1/audit_persistent_operating_point.py)，没有选择新阈值或使用确认数据。

## 持续漏检的事后网格定位检查

[保存网格复核](posthoc_miss_localization_audit.json)重算了48张开发异常图×3 seed的144个全库 patch-grid AP，与原指标最大差0。15张跨seed持续漏检图的图内平均 patch-grid AP为0.386，GT阳性网格占比均值0.0047；其余33张分别为0.671和0.0171。两个组的缺陷占比及类别构成不同，不能把均值差解释为因果效应。15张持续漏检图的每个seed均能确定在全图最高1%分数网格中包含至少一个GT阳性格，33张其余异常图也同样如此；计算对分数边界ties给出上下界。

这表明本样本中图像工作点漏检可与粗粒度网格命中同时出现；任何一个GT阳性格只要求占用大于零，不代表精确定位、区域覆盖、小缺陷保护或有用的最终报警。GT占用和mask均为保存产物，未独立从原图重建；组划分与结果均为观察基于已暴露开发数据后的事后分析，不用于确认或选择阈值。复核脚本为 [audit_persistent_miss_localization.py](../../../scripts/p1/audit_persistent_miss_localization.py)，不执行模型前向。

**GT访问更正：** 评分前已选开发mask文件被读取用于SHA核验；未在评分中解码或使用mask像素。原回执中 `gt_masks_read_before_seal: false` 不应作为文件读取断言。详见[统一更正](../rotref_minimal_v1/README.md#开发-gt-文件访问表述更正)。
