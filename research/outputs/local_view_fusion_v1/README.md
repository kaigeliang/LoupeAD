# 正常内容条件的局部四视图融合

本轮检验：正常图估计的局部视图可靠性，能否补充四视图简单均值。当前执行状态仅在 [TASKPLAN](../../../TASKPLAN.md)。[协议](protocol.json)固定唯一候选、全部强对照、预算和停止条件；研究收益、机制支持、强对照增量和 baseline 替换分别判断。历史四类已用于开发，本轮不是独立确认。

## 缓存与范围

已核查旧 producer 和远端目录：rotation_gamma 保存逐视图整图分数；query_rotation 只保存异常查询的已融合图，缺正常四视图 raw grids 与原视角特征。因此这些缓存不能支持本轮零前向拟合，也不能从均值反推独立视图。新轮最小重建为 47 独立参考×8角 + 224 fit/cal/query×4视图 = **1272 次前向**，与旧探针3978/4000分账；旧冻结文件只读。

四类 capsules/cashew/macaroni1/pcb1，K4、seeds17/29/43；每类32正常图按路径SHA拆16fit/16cal，12正常+12异常历史查询。合计271不同RGB，包含47参考、64fit、64cal、96query；不能宣称总共只用4张正常图。旧32cal操作点不作为本轮matched baseline。先验证源清单/内容哈希和角色交叉，再重建原始网格并回放2688个旧逐视图分数。

## 固定方法与控制

每个fit图确定性抽64个前景token，共1024/class，以归一化DINO特征拟合8个KMeans簇。每seed在相同正常patch的4视图距离上估计各簇协方差，50%对角收缩；求非负最小方差权重，再与等权均值各混合一半，每视图权重至少0.125。簇不足32token或4张源图则回退全局。正常稳定性是否意味着缺陷可靠性是待检验假设。

全部臂：single、score_mean、map_mean、median、max、positive standardized zmean、global patch covariance、global image-score covariance、local diagonal variance、local covariance主臂、keep内权重置换、视图权重循环错配。局部对照共用同簇和源样本；空间置换保留每图前景权重向量集合。训练、权重、阈值均不读取异常GT。

主PixelAP是每类24张查询的原始分辨率pooled值，再跨类/seed宏平均；同一原query PCA支持、bilinear align_corners=False与sigma4平滑。图像阈值各用16正常cal最大值；像素阈值各用16正常cal的逐图99.9百分位最大值。阈值不是有限样本5%FPR保证。全分数封存后才读GT，报告PixelAUROC/AP、PRO@.05/.30、imageAUROC/AP、Recall/FPR与小组件联合命中。

2000次bootstrap在每类/标签内以原图配对重采样，三seed共享同一次抽样。区间固定fit/cal，未覆盖正常估计、采集组或多轮开发选择的不确定性；对8个强简单对照另报告保守同时区间。1pp仅是后续资源优先级目标；区间跨零为不确定，不强判无价值。本轮即使正向也不足以正式替换baseline。

## 复现与保护

[生产入口](../../../scripts/research/run_local_view_fusion.py)分 preflight / rebuild / score / evaluate；每阶段要求全新输出目录。协议与源码先复核、哈希冻结、提交，再运行。CPU数值检查、原始空间图/特征与参数哈希、独立复算随结果归档。数据/大缓存只留远端，仓库保留紧凑证据；报告和其他任务不修改。
