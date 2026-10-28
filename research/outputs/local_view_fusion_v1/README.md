# 正常内容条件的局部四视图融合

本轮检验：正常图估计的局部视图可靠性，能否补充四视图简单均值。当前执行状态仅在 [TASKPLAN](../../../TASKPLAN.md)。[协议](protocol.json)固定唯一候选、全部强对照、预算和停止条件；研究收益、机制支持、强对照增量和 baseline 替换分别判断。历史四类已用于开发，本轮不是独立确认。

## 缓存与范围

已核查旧 producer 和远端目录：rotation_gamma 保存逐视图整图分数；query_rotation 只保存异常查询的已融合图，缺正常四视图 raw grids 与原视角特征。因此这些缓存不能支持本轮零前向拟合，也不能从均值反推独立视图。新轮最小重建为 47 独立参考×8角 + 224 fit/cal/query×4视图 = **1272 次前向**，与旧探针3978/4000分账；旧冻结文件只读。

四类 capsules/cashew/macaroni1/pcb1，K4、seeds17/29/43；每类32正常图按路径SHA拆16fit/16cal，12正常+12异常历史查询。合计271不同RGB，包含47参考、64fit、64cal、96query；不能宣称总共只用4张正常图。旧32cal操作点不作为本轮matched baseline。先验证源清单/内容哈希和角色交叉，再重建原始网格并回放2688个旧逐视图分数。

统一16cal用于隔离融合；均值不需要fit，若比较同总32正常图预算的部署系统，它可以把全部32图用于校准。本轮未追加这个操作点对照，因此replacement_candidate_screen仅是matched16cal候选资格，不能等同预算最优系统替换。主PixelAP为阈值无关指标，不受此区别影响。

## 固定方法与控制

每个fit图确定性抽64个前景token，共1024/class，以归一化DINO特征拟合8个KMeans簇。每seed在相同正常patch的4视图距离上估计各簇协方差，50%对角收缩；求非负最小方差权重，再与等权均值各混合一半，每视图权重至少0.125。簇不足32token或4张源图则回退全局。正常稳定性是否意味着缺陷可靠性是待检验假设。

全部臂：single、score_mean、map_mean、median、max、positive standardized zmean、global patch covariance、global image-score covariance、local diagonal variance、local covariance主臂、keep内权重置换、视图权重循环错配。局部对照共用同簇和源样本；空间置换保留每图前景权重向量集合。训练、权重、阈值均不读取异常GT。

主PixelAP是每类24张查询的原始分辨率pooled值，再跨类/seed宏平均；同一原query PCA支持、bilinear align_corners=False与sigma4平滑。图像阈值各用16正常cal最大值；像素阈值各用16正常cal的逐图99.9百分位最大值。阈值不是有限样本5%FPR保证。全分数封存后才读GT，报告PixelAUROC/AP、PRO@.05/.30、imageAUROC/AP、Recall/FPR与小组件联合命中。

2000次bootstrap在每类/标签内以原图配对重采样，三seed共享同一次抽样。区间固定fit/cal，未覆盖正常估计、采集组或多轮开发选择的不确定性；对8个强简单对照另报告保守同时区间。1pp仅是后续资源优先级目标；区间跨零为不确定，不强判无价值。本轮即使正向也不足以正式替换baseline。

## 复现与保护

[生产入口](../../../scripts/research/run_local_view_fusion.py)分 preflight / rebuild / score / evaluate；每阶段要求全新输出目录。协议与源码先复核、哈希冻结、提交，再运行。CPU数值检查、原始空间图/特征与参数哈希、独立复算随结果归档。数据/大缓存只留远端，仓库保留紧凑证据；报告和其他任务不修改。

## 本轮结果

四类历史development、96查询、3参考seed；全部12臂已完成。下表均为百分数，PixelAP为原始分辨率逐类pooled后宏平均。研究信号和工程替换分开：冻结主判定为 **UNCERTAIN**，未晋级替换；原`fixed_version_stop=false`保持，不能改写成触发原NO_GO门槛。

| 臂 | Pixel AP | AUPRO@.05 | Image AUROC | Recall | FPR | 小组件联合命中 |
|---|---:|---:|---:|---:|---:|---:|
| single | 32.3830 | 88.4846 | 90.8565 | 71.5278 | 11.1111 | 48.2906 |
| score_mean | 32.3830 | 88.4846 | 92.3611 | 80.5556 | 13.8889 | 53.8462 |
| map_mean | 33.5915 | 88.8269 | 92.4769 | 81.9444 | 13.1944 | 61.5385 |
| median | 33.2393 | 88.5789 | 92.3032 | 77.0833 | 12.5000 | 60.6838 |
| max | 32.5542 | 85.7870 | 91.8981 | 79.8611 | 13.8889 | 60.6838 |
| zmean | 33.3754 | 89.1487 | 92.7662 | 79.1667 | 13.1944 | 60.2564 |
| global_cov | 33.6969 | 88.9541 | 92.5926 | 81.2500 | 13.1944 | 61.1111 |
| global_image_cov | 33.5495 | 87.9662 | 92.4190 | 80.5556 | 14.5833 | 61.5385 |
| local_diag | 33.6368 | 88.7069 | 92.5347 | 82.6389 | 13.1944 | 61.9658 |
| local_cov | 33.6548 | 88.6567 | 92.4190 | 81.2500 | 13.8889 | 61.5385 |
| support_shuffle | 33.6407 | 88.9225 | 92.5347 | 79.8611 | 13.1944 | 61.5385 |
| view_shuffle | 33.2632 | 89.0856 | 92.5926 | 79.1667 | 12.5000 | 61.1111 |

主臂local_cov相对各对照的PixelAP差（百分点）：

| 对照 | 差值 pp | 配对95%条件区间 pp |
|---|---:|---|
| map_mean | +0.0633 | [-0.0645, +0.2642] |
| global_cov | -0.0421 | [-0.1589, +0.1537] |
| local_diag | +0.0180 | [-0.0372, +0.1089] |
| support_shuffle | +0.0141 | [-0.1157, +0.2052] |
| view_shuffle | +0.3917 | [+0.1408, +0.7853] |

相对均值的三seed点估计均为正，但共享同一批查询，不能当作3次独立确认。宏增量仅+0.0633pp；最强简单PixelAP对照global_cov本轮点估计更高0.0421pp，且位置置换差仅+0.0141pp，均未建立稳定局部贡献。视图标签错配对PixelAP有影响，但其AUPRO/误报还有权衡，不足以证明局部内容匹配机制。全部8个简单对照的同时区间及经验数值带保留在[完整汇总](run/summary.json)。

研究上保留类别异质性：相对均值，capsules/cashew/macaroni1/pcb1分别+0.0475/+0.2225/+0.3958/−0.4126pp。这些是同一开发集的探索描述，不能据此事后选择获胜类别。1pp仅是资源优先级目标，不是研究价值门槛；本轮建议不扩GPU或扫权重，保留为P3受控消融，尚不支持CVPR主方法主张。

替换baseline未建立。8/8简单对照的宏观practical protection均通过；replacement_candidate_screen=false主要因为local_cov未超过global_cov点估计，并非被逐类不退化或过严保护门槛卡住。相对均值，Recall−0.6944pp、FPR+0.6944pp、AUPRO@.05−0.1702pp，小组件联合命中不变。78个不同小GT组件在3seed下重复评价，不能按234个独立组件推断。图像判定仅4处变化：救回1个FN、新增2个FN与1个FP，均为macaroni1的不同图/seed；两新增FN仍有局部响应，但整图分数越过各自阈值的方向不利。完整[错误迁移](run/image_transitions.json)、[逐组指标](run/metrics.json)、[逐图判定](run/decisions.json)可复查。

![全部4个变化案例](run/changed_cases.png)

图仅用于封存后的模型视觉核查；异常图围绕GT、正常图围绕均值热点裁切，热图每行共用色标，不参与拟合或选择参数，也不是独立人工验收。原图/GT/评分数组身份见[图例回执](run/qualitative_receipt.json)。

## 数值核验、成本与复现

[独立审核02](run/independent_audit02.json)通过：4次KMeans replay、216独立SLSQP/对角解析权重、8064张融合图与评分、672次支持区域置换、2688旧view分数、2304正常像素分位数、144组image指标与bootstrap。融合网格误差0，score最大误差2.66e-15；独立审核不重新编码或解码原始GT，pixel直方图继承生产来源，不能声称全面独立GT重建。生产另以65k/131k直方图和144组固定4图exact子集校验；未触发全组exact回退，bootstrap AP近似最大偏差0.008895pp。

最初[审核01失败](run/independent_audit01.json)及[日志](run/independent_audit01.log)保留：zmean的跨库插值分位数差3.45e-6超过固定3e-6。独立[诊断](run/interpolation_diagnostic.json)确认float32坐标/运算舍入与分数尺度有关。审核02用独立float64 half-pixel bilinear逐图核对输入导出的roundoff界及quantile的L∞界，并精确重放生产float32分位数；2304项全部通过。只修审核数值标准，生产源码、协议、权重、阈值、评分和科学门槛均未改。BLAS审核优化同样逐组与int64计数比对，1152行精确一致。

本轮新增1272前向，279.16秒共享GPU重建，峰值PyTorch allocated约1.43GiB；评分198.62秒CPU，原尺寸评价3404.86秒CPU，审核02为414.52秒CPU。旧探针3978/4000预算独立不变；无新增GPU重试或backbone更新，有正常KMeans/权重拟合。以上是全实验/审计墙钟，不是单方法推理延迟。首次preflight误选缺NumPy的旧环境，0前向；[原错误日志](run/preflight01_environment_failure.log)保留，实际使用aiaa3201-p1p2环境。

远端完整原件根：`/data/disk1/home/kgliang033/runs/probe_local_view_fusion_v1_20261028`。`rebuild01`约429MiB保存224图四视图raw grids、原视图features、keep与几何；`score01`约19MiB保存全部拟合/融合图；`evaluate01`保留逐图直方图。协议和生产源码冻结于`9a9a540`，输入由[缓存审查](run/cache_audit.json)、[缓存manifest](run/cache_manifest.json)、[评分封存](run/score_seal.json)及[评价回执](run/evaluation_receipt.json)绑定。审核01的远端源码原字节保留于`source/scripts/research/audit_local_view_fusion.py`，审核02独立保存于`audit02_source/audit_local_view_fusion.py`。

已有产物的CPU复核（使用新的审核输出文件名）：

```bash
cd /data/disk1/home/kgliang033/runs/probe_local_view_fusion_v1_20261028
CUDA_VISIBLE_DEVICES='' /data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python \
  audit02_source/audit_local_view_fusion.py \
  --protocol source/research/outputs/local_view_fusion_v1/protocol.json \
  --cache rebuild01 --scored score01 --evaluation evaluate01 \
  --output independent_audit_replay_NEW.json
```

交付前已清理本任务临时绘图脚本、4份下载的绘图数组副本和新脚本的本机字节码；原始缓存、冻结协议/源码及失败证据保留。紧凑产物身份见[交付manifest](run/delivery_manifest.json)。
