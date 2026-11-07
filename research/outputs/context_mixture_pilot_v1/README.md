# ContextMixture第一阶段小规模验证

**固定配方未获得真实增益，结论为 NO_GO_FIXED_RECIPE。** 实现、资格、379张测试图评分及精确像素评价已完成；B独立结果复核已PASS，封存后AI视觉归因及归档完成。技术正确与方法有效分别判断。用户2026-11-07只授权第一阶段，第二阶段和全量均未运行；不按已暴露test结果改阈值、调参、改主臂或自动扩展。当前操作状态只看[TASKPLAN](../../../TASKPLAN.md)。

范围：candle/pcb1（VisA）、capsule/carpet（经典MVTec AD），K4/seed0；**全部251张正常test＋128张原预选异常**，另80张cal、16张正常reference，共475个不同RGB来源。异常为原小试排序前32/类，有类型偏差；全部cohort有历史暴露，非独立确认，也不是鲁棒性评价或27类完整benchmark。固定架构/参数见[原设计](../reference_difference_design_v1/README.md)，执行授权与预算见[contract.json](contract.json)。三份旧设计文件原字节未改；新合同只覆盖旧execution=false授权状态，不改变方法。

## 全部固定实验臂

[score seal](execution/attempt01/score_seal.json)在GT读取前绑定459条含cal分数、379张测试图索引、阈值、资产身份与正常尺度。[evaluation seal](execution/attempt01/evaluation_seal.json)绑定以下[精确评价](execution/attempt01/evaluation.json)；本地mirror逐文件SHA均核验。FP/FN为总张数，后三列为四类等权宏平均百分数。Pixel指标包含所有正常图的全零mask及全部原图像素，不分箱、不按测试图单独缩放；非旧缓存报告中近似像素指标的复制。

| 方法 | 正常FP / 251 | 异常FN / 128 | Image AUROC % | Pixel AP % | Pixel AUROC % |
|---|---:|---:|---:|---:|---:|
| AD_official | 51 | 18 | 91.69 | 40.49 | 99.00 |
| W_map_top1 | 54 | 14 | 92.97 | 40.49 | 99.00 |
| CropFusion_K | 71 | 7 | 94.89 | 48.27 | 99.05 |
| LoFusion_K | 53 | 10 | 94.87 | 47.71 | 99.06 |
| **ContextMixture（主候选）** | 26 | 124 | 39.58 | 5.17 | 76.83 |
| UniformMixture | 36 | 121 | 37.42 | 5.05 | 76.71 |
| HardContext | 23 | 116 | 47.52 | 3.36 | 77.55 |
| DetailMin | 4 | 124 | 45.23 | 5.25 | 79.36 |
| PrototypeMean | 34 | 116 | 43.26 | 2.87 | 73.14 |
| LeakyPrior | 24 | 124 | 39.19 | 5.10 | 77.00 |
| LoDetail | 36 | 116 | 46.31 | 5.20 | 76.81 |
| ResidualOnly | 27 | 124 | 40.12 | 5.22 | 77.04 |

主候选仅检出4/128异常，Recall **3.125%**，官方为85.9375%。candle/pcb1/carpet各32异常全部漏检；capsule漏28/32。正常误报按类为0/25/0/1，对应正常数100/100/23/28；pcb1仍有25%正常图误报。汇总少25个FP不能写成无损改善：相对官方丢掉106个原TP，没有救回原FN。

## 配对变化与热点归因

以下来自[全部配对记录](execution/attempt01/paired_changes.json)及[固定归因](execution/attempt01/rescues_attribution.json)，方向均为ContextMixture相对列出对照。R支持、KL主导与无GT-top1可同时独立判断，不能把GT外直接称背景。

| 对照 | 救回FN | 丢失TP | 新增正常FP | 移除正常FP | R支持救回 | KL主导救回 | 无GT-top1救回 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AD_official | 0 | 106 | 23 | 48 | 0 | 0 | 0 |
| CropFusion_K | 0 | 117 | 22 | 67 | 0 | 0 | 0 |
| LoFusion_K | 0 | 114 | 23 | 50 | 0 | 0 | 0 |
| UniformMixture | 1 | 4 | 4 | 14 | 0 | 0 | 0 |
| HardContext | 0 | 8 | 15 | 12 | 0 | 0 | 0 |
| DetailMin | 0 | 0 | 24 | 2 | 0 | 0 | 0 |
| PrototypeMean | 1 | 9 | 1 | 9 | 0 | 0 | 0 |

**相对官方、Hi和Lo，背景热点救回与KL主导救回名单均为空，因为根本没有救回。** 相对Uniform/PrototypeMean各有一条救回，实为同一张`capsule/test/crack/003.png`，不是两个独立样本：主score/tau=23.32127/22.36864，Uniform=23.96949/25.23704，Mean=24.93110/26.72400。它不满足冻结的R支持判据：M峰和R峰都在GT外，主top1中仅0.48%像素与GT相交；R/C贡献97.12%/2.88%，不是KL主导。因为top1仍少量相交，固定noGT-top1名单不包含它；不能据此冒称缺陷证据救回。封存后AI审图确认其主峰位于**正常胶囊左端轮廓与背景交界**，缺陷GT在右端；它是正常轮廓热点触发，不是纯背景内部，也不算有效缺陷证据救回。该AI语义观察不能替代人工GT或反过来修改数值标签。

## 封存后审图

[图册索引](execution/attempt01/visuals/manifest.json)覆盖214张主对照变化图及唯一simple-control救回，共54页。全图册保留远端run/visuals，本地只归档实际审阅的7页、28例（15正常、13异常），**251正常全部数值评价不等于全部目视检查**。[A AI逐例观察](execution/attempt01/visual_review.json)不冒称人工标注；每臂显示用p99.9色阶，R/C共用M色阶，不改变指标或报警分数。

- [唯一simple救回与胶囊漏检](execution/attempt01/visuals/page_000.jpg)：003主峰在正常左轮廓，005/006/007虽M/R峰在GT内，top1%均分9.90/13.73/8.67仍低于固定cal阈值22.37；存在局部证据也不等于图像判断成功。
- [正常胶囊](execution/attempt01/visuals/page_006.jpg)、[正常图与色斑漏检](execution/attempt01/visuals/page_007.jpg)：普通文字、logo和轮廓仍有响应；消除部分旧FP同时带来大量FN。
- [正常carpet](execution/attempt01/visuals/page_017.jpg)：014正常纹理新增FP，主响应散布编织结构；本轮其余32张异常全漏。
- [candle漏检](execution/attempt01/visuals/page_019.jpg)：响应显著集中正常圆形外轮廓；[pcb1漏检](execution/attempt01/visuals/page_034.jpg)、[pcb1正常图](execution/attempt01/visuals/page_042.jpg)显示正常金属环/网面热点，针脚缺陷分离不足。只是例证，不据28例估计全体成因比例。

[显示工具回执](execution/attempt01/visualization_receipt.json)：54页JPEG已全部生成后，索引保存因NumPy int64不能JSON序列化失败（return1）；保留此错误，单独从同一封存字段恢复整数索引（return0，56.12秒），0模型/0GPU、不覆写JPEG，不改score/evaluation seal。可复用visualize脚本已修正Python int转换并通过语法与NumPy序列化回归。原renderer及一次性索引恢复源码按回执hash保留远端独立postprocess目录，未来fixed脚本在Git；没有重跑实验。

## 缓存失败定位（2026-11-07，只读事后分析）

**判断：在已检查范围内未发现导致崩塌的确定实现BUG；首要诊断是共同的“低层外观距离＋固定位置候选”替换掉了官方有效的深层特征检索。正常模式选择未补偿这个损失，图像汇总又造成部分额外漏检。表示、距离、候选位置与尺度权重各自的因果份额，现有缓存不能分离证明。**

证据：[A完整CPU缓存诊断](cache_diagnosis.json)、[B独立语义审查](b_semantic_review.json)、[B诊断代码审查](b_cache_diagnosis_review.json)、[执行回执](cache_diagnosis_execution.json)。A重放379张已封存native map和379份模式metadata，包含全部251正常及128异常；80cal只读已有封存分数。0模型/权重读取/训练/GPU，0新增RGB或GT图像解码，0新检测臂或阈值，不扩cohort；GT位置统计来自已封存image_evaluation。成功重放97.49秒，和原实验耗时分开；不是一次新实验或独立确认。

### 1. 数值实现没有显示出相应错误

- 6064个区域独立scipy logsumexp重放：logπ最大误差1.78e-15，logw/KL/F最大误差0；区域平均R与ΣwE最大误差3.55e-15。原生M=R+C最大误差2.71e-14，原图render后的线性分解误差8.36e-14。
- 379张图的M/R读出与原封存分数最大误差均7.11e-15；使用原评价器相同top1边界tie规则，不用标签挑top像素。四类主细节/LoDetail尺度全部精确等于LOO记录的median，未触发floor，排除了自身全部旋转；没有重复平方variance、错source或阈值改写的证据。
- 原CPU/native资格已核raw展开、stem坐标/卷积、中心屏蔽、dtype与chunk等价。官方whole路径和缓存输入对齐、深层特征一致；因此不是同一个DINO backbone在新环境中整体失效。这些检查不等于证明绝无任何BUG，尤其缓存未存的计算不能由输出完整反演。

辅助诊断工具首轮在写JSON时遇到NumPy int64序列化错误：[原日志](cache_diagnosis_initial.log)保留；修正汇总整数、稳定LSE、tie和零分母处理后[成功日志](cache_diagnosis.log)完成。该辅助输出错误不在冻结检测源码内，没有改变任何旧分数或seal。B审查绑定最终diagnose源码`e1511cf9`；冻结core/run/evaluator未修改。

### 2. 架构实际换掉了官方的异常证据

| 项目 | 官方/Hi-Lo深层检索 | ContextMixture共同证据分支 |
|---|---|---|
| 缺陷表示 | 完整DINO最终patch token | raw4×4 RGB48＋仅第一层线性patch projection384 |
| 对应范围 | 在参考bank保留的空间位置中做归一化最近邻 | 仅32个source-angle在同一个fine cell索引的MSE，无平移/形状/纹理相位配准 |
| 完整DINO用途 | 构成异常距离本身 | 主要提供CLS prior与官方keep；其final patch-NN距离未进入候选异常图 |

依据：[`core.detail`](../../../scripts/context_mixture/core.py#L92)、[`core.energies`](../../../scripts/context_mixture/core.py#L162)、[`run.pilot`](../../../scripts/context_mixture/run.py#L463)、[原深层bank/NN](../../../scripts/crop_fusion/core.py#L51)。对于同位置预处理RGB差Δu，stem差为`W D_std^-1 Δu`，固定bias与mean相消；raw是中心4×4选择。残差因而是由DINO线性权重构成的局部RGB二次距离，不能等同于经过全部attention层的深层patch距离。完整检测器仍含非线性的DINO prior和Gibbs，不把它说成整个模型纯线性。

等尺寸、等网格只保证索引合法，**不保证同坐标是同一正常部位**。正常边缘/印字/网面的位置变化会产生高差异，而细小缺陷可能被正常外观差异压过；这与已审图例相符。它是由源码事实和所有同表示对照共同失败支持的首要解释，未做单因素新实验，不能宣称已经证明表示或配准单独贡献多少。

### 3. 坏的响应排序先于q95报警

下表每类32异常；“峰入GT”来自原图完整热图、与报警阈值无关。分数为该类同一方法的原始top1%分数，不跨类比大小。

| 类 | 官方异常峰入GT /32 | 新方法峰入GT /32 | 正常test分数median | 异常分数median | 冻结q95 | 新方法FN |
|---|---:|---:|---:|---:|---:|---:|
| candle | 14 | 0 | 7.549 | 7.168 | 9.225 | 32 |
| pcb1 | 10 | 0 | 3.802 | 3.657 | 3.943 | 32 |
| capsule | 22 | 12 | 10.660 | 12.803 | 22.369 | 28 |
| carpet | 28 | 5 | 1.666 | 1.639 | 2.097 | 32 |

总计主候选17/128峰在GT，官方74/128；主top1%与GT相交63/128，官方127/128。candle全部32异常分数低于20cal的median，其中22张甚至低于全部20张cal。三类Image AUROC低于0.5；因此不是单纯门槛过严，调低τ不能修复排序本身。

### 4. 正常模式选择有局限，但不是唯一坏掉的部分

- ContextMixture124FN；Uniform121、HardContext116、区域DetailMin124、PrototypeMean116。去掉context偏好、改硬选、在固定32同位置假设中选区域最低差异都未接近官方18FN。HardContext比主候选少8FN，说明混合配方确实有影响，但不能解释全部官方差距；DetailMin不是任意空间的GT oracle，不能据它声称所有正常模式策略都不可能有效。
- context先验的有效模式数`exp(H)`按类的区域中位数分别27.37/20.72/11.52/17.06（最多32），candle先验接近分散；最高prior与最低区域E仅879/6064区域相同（14.50%）。这是context偏好与低层能量偏好的分歧，**不是正常模式“选错率”**，因为最低E不是正确正常对应的真值。
- 一个posterior服务整个4×4划分区域，E对区域所有fine cells取均值；尺度拟合却用HardContext选中mode的keep内残差，最终报警又只看keep后的top1%。小缺陷只占区域很少位置，三种目标有设计失配风险。capsule的已选R残差质量约63–66%在PCA keep外，而carpet keep全为1仍32异常全漏；既不能把全失败归咎mask，也不能把keep外质量当成“真实背景驱动了选择”的证明。证明选择由背景驱动需要每mode的内/外E差，缓存没有该项。

### 5. KL、尺度和汇总分别能解释什么

- **KL不是主要来源**：在原M top1%位置上的C贡献，379图median1.19%、max9.32%，0张达到50%；去掉KL仍124FN，四张TP身份也相同。正常/异常C贡献median1.28%/0.78%，未提供有效缺陷分离。
- **尺度没有发现算错，但其建模并不被证明合理**：只用K4的跨来源外观差拟合，并不是测量到缺陷/噪声的概率分布；raw/stem相对权重与E相对prior的温度可能有影响。不能说“variance大把异常压小，所以改小就能好”：固定matching下整体正缩放分数也会同比缩放各自正常q95，判断不变。
- **汇总确实漏掉部分已有局部证据**：124张FN中14张M峰在GT；9张GT峰高于当前图像τ（capsule8、carpet1），却因top1%均分不足未报警。这是固定阈值下的描述，9不是max方法可救回数、可用干预上界或新性能结果。W_map_top1保留官方深层距离后仍仅14FN，说明top1%本身不是整体崩塌的充分解释。

**未辨识的部分**：没有保存query/reference raw、stem张量，也没有每参考逐格e及raw/stem分量；不能精确拆出raw和stem谁贡献最大，也不能在不重新编码的前提下验证“只改对应/只保留深层表示”各能恢复多少。此次按用户要求停在缓存证据，不补新模型、参数搜索、空间重路由、阈值替换、第二阶段或全量。

## 冻结判定保持

[四项科学条件](execution/attempt01/evaluation.json)仅“FPR不超过官方+2pp”满足；Pixel AP高于最强简单对照2pp、高于Hi裁块2pp、Recall不低于官方均失败。实用条件中的两数据集FP不增加满足，但总FN严格减少失败。**科学门和实用门均FAIL，仍为NO_GO_FIXED_RECIPE，不以诊断或次要臂改判。**

[2000次配对source-image bootstrap](execution/attempt01/image_bootstrap.json)固定K4及20cal、按类与标签分层。主减官方FN差的95%区间为[98,113]张，Recall差[-88.28,-76.56]pp；不含reference/cal不确定性，不估计Pixel显著性。

## 实现、官方与缓存资格

A实现与运行，B独立评价器实现（A复核）、27项独立CPU检查及pre-run复核；A集成34项CPU全部PASS，远端同源码34项亦PASS。[B pre-run](b_pre_run_review.json)、[CPU qualification](cpu_qualification.json)、[server CPU](cpu_qualification_server.json)。CPU只用合成数据，无预训练模型/真实GT读取。

- [官方一致性](execution/attempt01/official_qualification.json)：四类K4、每类2张normal cal，原官方runner与候选whole桥接路径，8pair距离/map/score最大误差0，共272forward。不是整个27类重跑。
- [原生资格](execution/attempt01/native_qualification.json)：原RGB中心干预后context输入完全一致，prior变化上界0；Hi/Lo真实预训练stem CPU/GPU/batch最大误差2.1458e-6，小于2e-5。全部四类资格通过后才test。
- [缓存资格](execution/attempt01/baseline_cache_qualification.json)：官方/Hi/Lo来自完全同名单、同cal、同源码/权重/环境的原attempt03 seal；RGB/input bytes与fresh whole特征核验，不引用论文分数或把旧值称新推理。

冻结评分源码里程碑f8d3f5f；[source receipt](execution/attempt01/source_receipt.json)绑定实际文件字节与环境。仅reference拟合每类2个主尺度，LoDetail另按同公式拟合2个控制尺度；cal仅各臂linear q95，无训练/合成异常/额外正常fit。每类尺度和阈值在自己的不可变文件封存，test前反复核SHA；评价后再核全部输入与seal。


[B独立结果审计](b_result_audit.json)状态`PASS_INDEPENDENT_SEALED_RESULT_AUDIT`，回执SHA256 `4928a6e5b1ba7cc28b19a7dbdf5cec97240f24fcad79785d2585d171c34fb548`。B在独立/tmp目录以0模型/0GPU复核475个RGB和128个GT文件hash、全部251正常全零mask、48组类/臂图像结果与q95、七组配对、379张主图R/C归因、2000次bootstrap、科学/实用门、源码资产和预算。48组预先固定的两图精确像素oracle与sklearn最大误差2.887e-15；**没有独立重复整个四类全像素排序**，不得写成全像素两份独立复现。独立审计耗时232.28秒，与评分/评价工作流时间分开。主候选最小绝对报警margin为0.00329082，未落入±2e-5数值临界区；只有旧Hi的pcb1正常0363（−7.344e-6）及旧Lo的capsule正常014（+2.348e-6）接近该绝对容差，不能把主候选失败解释为阈值边界浮点误差。

## 预算、运行与保留

[run receipt](execution/attempt01/run_receipt.json)：评分耗时1428.28秒，10259 full-DINO/1206 stem输入（含CPU/GPU资格），0训练；GPU allocated峰值13.33GiB，reserved峰值16GiB。[workflow](execution/attempt01/workflow_receipt.json)的run/evaluate均return0，合计4029.60秒。完整workflow有GNU timeout KILL 7200s，cap15187 full-DINO/24GiB GPU/64GiB RAM/30GiB新盘。未借用阶段B额度；共享GPU的自有评分进程已退出，未操作他人进程。

`scores.shared_inference_seconds`包含17DINO＋stem＋8新head的共同流水，不能当单臂部署延迟；baseline复用缓存，没有本轮独立测速，不主张加速。host_peak_kib仅评分进程，不当作整个评价工作流的RAM峰值。

远端唯一run：`kliang-server:/data/disk1/home/kgliang033/runs/context_mixture_stageA_v1_20261107/attempt01`；运行源码快照`projects/context-mixture-stageA-src-20261107`。本地归档metadata/seals/分数/阈值/拟合记录/回执；native高维数组和旧baseline maps保留远端，不入Git。seal后的可视化用单独source执行，只做显示归因，不改冻结评分/评价代码和阈值。原方案、原始负结果及未运行阶段全部保留。
