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

## 判定与现有证据边界

[冻结门槛](execution/attempt01/evaluation.json)四项科学条件仅“FPR不超过官方+2pp”满足；Pixel AP高于最强简单对照2pp、高于Hi裁块2pp、Recall不低于官方均失败。实用条件中的两数据集FP不增加满足，但总FN严格减少失败。**科学门和实用门均FAIL，停止固定版本；不以次要臂替换主候选。**

- 失败不只是当前q95阈值偏高：主候选candle/pcb1/carpet Image AUROC分别27.59%/29.03%/33.48%，排序本身缺乏有效分离；Pixel AP也明显低于官方。
- 失败不只由KL引入：ResidualOnly仍124FN，且主候选四张TP完全相同；移除KL不能恢复真实检出。
- 正常模式选择尚无有效性证据：Uniform、HardContext、DetailMin、PrototypeMean都严重漏检，中心泄漏prior与Lo细节控制也未挽回。共同失败与固定位置低层外观比较缺乏正确对应/缺陷分离的假设相符，但本轮不能把唯一根因归结为模式选择、配准、raw或stem某单项；不另跑新消融佐证。
- [2000次配对source-image bootstrap](execution/attempt01/image_bootstrap.json)固定K4及20cal、按类与标签分层。主减官方FN差的95%区间为[98,113]张，Recall差为[-88.28,-76.56]pp；不包含reference/cal不确定性，也不估计Pixel显著性。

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
