# Same-image nonlocal matching screen v1

**状态：`SCREEN_CRITERIA_NOT_MET`；固定非局部同图匹配与最大值融合候选停止，Luna 滚动研究继续。** 同图候选直接来自每张查询图，是逐图 transductive；网格距离不能证明来自不同物体，异常本身也可能进入候选库。此固定半径和融合结果不能否定所有同图方法。

四类融合臂−外部参考基线的图像 AUROC 类别均值分别为 capsules **−0.1181**、cashew **−0.0694**、macaroni1 **−0.0810**、pcb1 **−0.8241**；融合臂−等候选数随机融合分别为 **−0.0255、+0.0116、−0.0532、−0.7593**。融合臂−外部基线的异常图 patch-grid AP 四类分别为 **−0.1373、−0.2209、−0.1969、−0.3579**。固定条件未达[冻结筛查线](protocol.json)。每类只有12正常和12异常开发查询，三seed重用同一图，未做bootstrap；patch-grid AP不是pixel AP或AUPRO。

[INP-Former](https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf) 已利用测试图内正常信息，该论文使用学习的原型与重建；本轮是无训练简单距离诊断，不复现论文或声称新颖。候选源于事后查看两张已暴露 macaroni1 持续漏检图，不能代表其他样本；未使用部件语义mask或人工标注，没有恢复先前撤回的RGB部件代理任务。

## 运行与核验

- [协议](protocol.json)在 GPU 结果前由提交 `0238555` 冻结五臂：外部正常参考1NN、同图非局部1NN、同图等候选数随机1NN、外部距离分别与两者的逐格最大值。每个patch严格排除自身，非局部定义为网格Chebyshev距离大于4；随机控制逐patch匹配候选数量，仅一个固定随机抽样。47参考文件、128正常校准图、96开发查询、48开发异常GT；GT在全部评分封存后读取，2,066张确认预留未加载。
- 远端[合成自检](attempt01/selfcheck.log)与[preflight](attempt01/preflight.log)通过。kliang-server / kgliang033 独立目录 `/data/disk1/home/kgliang033/runs/luna_selfmatch_v1_20261027/`，PID `1162204`，日志 [selfmatch01.log](attempt01/selfmatch01.log)。600次前向、112.80秒、3,360分数行、零训练；共享GPU时长不作独占效率。224个查询各自建立同图候选，最少208、平均约488个；每查询在运行时检查自排除与等候选数。
- 672个K4外部基线分数与 RotRef A0 最大差0。12次外部 GPU/FAISS 距离检查最大差 **1.1027e−6**、索引分歧0；64次固定同图位置的 GPU/FAISS 距离检查最大差 **2.6078e−7**（均低于2e−5），同图检查未声称索引完全一致。
- [独立算术审核](attempt01/analysis/independent_audit.json)复算60组图像指标与144组异常图网格指标，最大误差4.45e−16。[不变量审核](attempt01/analysis/invariant_audit.json)从旧保存mask重建48张异常图的候选集合，核对672个分数组、144组融合图与seed一致性，融合图最大差0；没有重新编码或逐格独立重算同图距离。19份本地副本与远端SHA-256一致，见[证据清单](attempt01/evidence_manifest.json)；完整分数网格及GT占用保留远端。

[运行器](../../../scripts/p1/run_selfmatch_screen.py)、[分析器](../../../scripts/p1/analyze_selfmatch_screen.py)、[指标审核器](../../../scripts/p1/audit_selfmatch_screen.py)和[不变量审核器](../../../scripts/p1/audit_selfmatch_invariants.py)用于复核。本轮没有独立确认、完整定位指标或方法有效性结论；不扫半径、融合权重或随机种子挽救此固定候选。

**GT访问更正：** 评分前已选开发mask文件被读取用于SHA核验；未在评分中解码或使用mask像素。原回执中 `gt_masks_read_before_seal: false` 不应作为文件读取断言。详见[统一更正](../rotref_minimal_v1/README.md#开发-gt-文件访问表述更正)。
