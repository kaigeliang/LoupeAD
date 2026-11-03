# Local score contrast screen v1

**状态：`SCREEN_CRITERIA_NOT_MET`；固定局部环形对比候选停止，Luna 滚动研究继续。** 事后 K4 开发检查发现15张跨seed持续漏检图的最高1%分数网格均含GT阳性格；单格任意GT占用不等于充分定位。此观察引出的局部对比分数未达到[预先冻结的筛查条件](protocol.json)，不支持该固定候选晋级。

四类的局部环形−打乱邻域图像 AUROC 类别均值为 capsules **−0.0046**、cashew **−0.0046**、macaroni1 **+0.0093**、pcb1 **−0.0139**；局部环形−全图中位数分别为 **−0.0046、+0.0023、+0.0093、−0.0093**。局部环形−原始1NN的异常图 patch-grid AP 四类分别为 **−0.0434、−0.0327、−0.0014、−0.0386**。类别与seed重用查询图；每类仅12正常、12异常，没有bootstrap，patch-grid AP不是 pixel AP 或 AUPRO。该结果不能否定所有局部对比方法。

## 运行与核验

- [协议](protocol.json)在结果前以提交 `949042c` 冻结原始1NN、全图中位数、9×9去中心3×3环形中位数、同mask打乱邻域四臂；环内不足8个有效邻居时回退全图中位数。47个参考文件、128校准正常图、96开发查询、48开发异常GT，GT只在所有分数封存后读取；2,066张确认预留未加载。该已知风格的算子不作新颖性主张，既有 top-only 和参考见证 ContextNormal 的 NO_GO 不变。
- 本地和远端[合成自检](attempt01/selfcheck.log)覆盖稀疏回退、边界、固定打乱及逐格公式；远端[preflight](attempt01/preflight.log)通过。kliang-server / kgliang033 独立目录 `/data/disk1/home/kgliang033/runs/luna_local_contrast_v1_20261027/`，PID `1160106`，执行日志 [local_contrast01.log](attempt01/local_contrast01.log)。600次前向、118.45秒、2,688分数行、零训练；该运行共享GPU，不作为独占效率。启动前一次SSH banner超时且核查新目录不存在，随后成功准备目录；没有因此重启GPU作业。
- 672个K4原始基线分数与 RotRef A0 最大差0；12次 GPU/FAISS 距离检查最大差 **1.1027e−6**（阈值2e−5）、索引分歧0。672个查询×seed中，368,856个kept cells里228个使用稀疏环回退（约0.0618%；同图跨seed重复）。[回退记录](attempt01/fallbacks.json)保留逐组计数。
- [图像与网格指标](attempt01/analysis/)的[独立算术审核](attempt01/analysis/independent_audit.json)复算48组图像指标及144组异常图网格指标，最大误差3.34e−16。[独立逐格审核](attempt01/analysis/independent_map_audit.json)使用之前保存的原始1NN网格和mask，以独立循环重建144张异常图×seed的四臂分数及回退数，最大差0；未独立重建原始预处理、encoder、GT或正常图分数图。19份本地副本与远端SHA-256一致，见[证据清单](attempt01/evidence_manifest.json)；完整网格和GT占用保留在远端。

[执行器](../../../scripts/p1/run_local_contrast_screen.py)、[分析器](../../../scripts/p1/analyze_local_contrast_screen.py)、[指标审核器](../../../scripts/p1/audit_local_contrast_screen.py)和[逐格审核器](../../../scripts/p1/audit_local_contrast_maps.py)用于复核。本轮没有独立确认或完整定位指标，也未建立方法有效性；不扫描环宽、回退条件或打乱seed挽救此固定候选。

**GT访问更正：** 评分前已选开发mask文件被读取用于SHA核验；未在评分中解码或使用mask像素。原回执中 `gt_masks_read_before_seal: false` 不应作为文件读取断言。详见[统一更正](../rotref_minimal_v1/README.md#开发-gt-文件访问表述更正)。
