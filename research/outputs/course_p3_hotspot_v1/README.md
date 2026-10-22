# P3正常热点校正：固定缓存实验

**AC主候选未达到预设整图目标；未通过原划分加至少3/4辅助划分的稳健性条件。**

**执行完成，按预设条件停止扩大本路线。** C在AC上有小幅排序与低FPR定位收益，但C/H均未完成控制误报同时减少漏检的目标，不能替换首轮P作为更优方案。18项测试、独立分数/地图复算和完整像素精度修复已通过，63例实际agent视觉审查已完成；数值正确不等于方法有效。

证据：OUR_EXPERIMENT。AC与AD K4三个seed、六类；16个正常划分诊断，原划分及4个固定辅助空间划分。所有结果来自已暴露的960张development benchmark，不是独立确认。

C只减正常位置median；H再除正常位置IQR/共享尺度下限。两者仍使用原max融合和独立50-normal第49顺位阈值。原B0–P完整保留，不事后替换主假设。

## 原划分整图结果

| 配置 | Arm | I-AUROC % | I-AP % | FPR % | Recall % |
|---|---|---:|---:|---:|---:|
| ac_common448 | B0 | 89.13 | 93.53 | 5.33 | 63.67 |
| ac_common448 | B1 | 89.13 | 93.53 | 2.17 | 57.50 |
| ac_common448 | B2 | 91.48 | 95.63 | 4.33 | 75.67 |
| ac_common448 | B3 | 90.26 | 94.91 | 5.22 | 74.17 |
| ac_common448 | B4 | 93.02 | 96.32 | 5.17 | 78.17 |
| ac_common448 | P | 92.63 | 96.13 | 3.33 | 74.00 |
| ac_common448 | C | 93.19 | 96.40 | 3.00 | 73.33 |
| ac_common448 | H | 91.40 | 94.53 | 4.33 | 55.83 |
| ad_k4_mean | B0 | 95.58 | 97.38 | 6.70 | 81.22 |
| ad_k4_mean | B1 | 95.58 | 97.38 | 7.91 | 79.17 |
| ad_k4_mean | B2 | 95.74 | 97.48 | 4.70 | 78.00 |
| ad_k4_mean | B3 | 95.87 | 97.62 | 6.83 | 80.50 |
| ad_k4_mean | B4 | 96.05 | 97.67 | 6.26 | 80.50 |
| ad_k4_mean | P | 96.02 | 97.61 | 5.41 | 79.61 |
| ad_k4_mean | C | 95.72 | 97.44 | 3.81 | 77.28 |
| ad_k4_mean | H | 92.71 | 95.62 | 5.06 | 65.89 |

B0为原100-normal阈值context；B1为同50-normal的原生score；B2/B3为max/top1%，B4为平均融合，P为首轮max融合。AD均值的seed SD及每个seed结果在macro.json；以上不以B0与新臂的差值作匹配归因。

## 相对原P的收益与损失

| 配置 | Arm | ΔAUROC pp | ΔRecall pp | ΔFPR pp | 救回FN / 丢失TP | 新增FP / 消除FP |
|---|---|---:|---:|---:|---:|---:|
| ac_common448 | C | +0.56 | -0.67 | -0.33 | 4 / 8 | 2 / 2 |
| ac_common448 | H | -1.23 | -18.17 | +1.00 | 12 / 121 | 12 / 9 |
| ad_common448_k4_s17 | C | -0.21 | -2.00 | -0.83 | 8 / 20 | 3 / 6 |
| ad_common448_k4_s17 | H | -2.21 | -9.83 | +0.39 | 6 / 65 | 13 / 13 |
| ad_common448_k4_s29 | C | -0.33 | +0.00 | -1.00 | 7 / 7 | 1 / 4 |
| ad_common448_k4_s29 | H | -4.16 | -10.33 | +1.50 | 17 / 79 | 14 / 8 |
| ad_common448_k4_s43 | C | -0.36 | -5.00 | -2.94 | 6 / 36 | 0 / 10 |
| ad_common448_k4_s43 | H | -3.58 | -21.00 | -2.94 | 8 / 134 | 2 / 14 |

## 配对区间与迁移

| 配置 | Arm | 指标 | Δ vs P pp | 条件95%区间 pp |
|---|---|---|---:|---|
| ac_common448 | C | image_auroc | +0.56 | [+0.11, +1.00] |
| ac_common448 | C | image_ap | +0.27 | [+0.07, +0.48] |
| ac_common448 | C | fpr | -0.33 | [-1.50, +0.50] |
| ac_common448 | C | recall | -0.67 | [-1.83, +0.50] |
| ac_common448 | H | image_auroc | -1.23 | [-2.96, +0.56] |
| ac_common448 | H | image_ap | -1.59 | [-2.72, -0.36] |
| ac_common448 | H | fpr | +1.00 | [-1.50, +3.34] |
| ac_common448 | H | recall | -18.17 | [-21.33, -15.00] |
| ad_k4_mean | C | image_auroc | -0.30 | [-0.59, -0.03] |
| ad_k4_mean | C | image_ap | -0.17 | [-0.35, -0.00] |
| ad_k4_mean | C | fpr | -1.59 | [-2.70, -0.56] |
| ad_k4_mean | C | recall | -2.33 | [-3.39, -1.33] |
| ad_k4_mean | H | image_auroc | -3.32 | [-4.71, -2.05] |
| ad_k4_mean | H | image_ap | -1.99 | [-2.89, -1.16] |
| ad_k4_mean | H | fpr | -0.35 | [-2.28, +1.67] |
| ad_k4_mean | H | recall | -13.72 | [-15.67, -11.83] |

2000次按类及normal/anomaly分层的paired bootstrap；同图跨臂跨AD seed共用抽样。区间条件于固定fit/threshold和六类，不覆盖校准划分/方法选择偏差。

- AD H：跨seed召回判据未达到；三个seed的ΔRecall pp为 -9.83, -10.33, -21.00。同时保留AUROC、定位及误报变化。
- AD C：跨seed召回判据未达到；三个seed的ΔRecall pp为 -2.00, +0.00, -5.00。同时保留AUROC、定位及误报变化。

## 定位结果：与原地图M分别比较

| 配置 | 地图 | Pixel AUROC % | Pixel AP % | AUPRO@.05 % | AUPRO@.30 % | 背景像素FPR % |
|---|---|---:|---:|---:|---:|---:|
| ac_common448 | M | 96.49 | 31.26 | 72.70 | 90.36 | 0.36 |
| ac_common448 | C | 93.40 | 32.27 | 73.74 | 88.59 | 0.35 |
| ac_common448 | H | 92.00 | 27.21 | 65.79 | 83.56 | 0.28 |
| ad_k4_mean | M | 98.63 | 48.59 | 81.64 | 95.62 | 0.37 |
| ad_k4_mean | C | 98.13 | 48.95 | 78.42 | 94.19 | 0.36 |
| ad_k4_mean | H | 96.02 | 17.49 | 43.68 | 87.21 | 0.08 |

定位表逐行区分计算方式：63行保留通过核验的65536-bin histogram近似，9行使用全测试图/全448像素的exact tied-score排序；macro按这些明确标示的数值等权平均。保留histogram行的131072-bin最大差0.000668641，exact子集最大误差0.000699342。原失败行的分桶/子集最大误差分别为0.107749/0.121276，它们仍作为失败记录保留，现已用全量exact结果替代；没有放宽0.001阈值或修改地图/分数/拟合。修复清单和来源SHA见pixel_precision_resolution.json，pixel_per_class.csv的metric_computation标明每行。负值和大于1的地图保留；histogram数值范围只用于评价分桶，不参与方法拟合。

背景像素FPR与component coverage对M/C/H均采用相同50-normal的map-max阈值；不使用image decision给地图清零。原图与nearest448区域分开，任何像素命中都是宽松覆盖标准。

## 工程门槛和划分敏感性

| Arm | AC原划分整图目标 | 辅助划分通过/4 | 整图稳健条件 | AC定位数值目标 | 原划分单类FPR退化>5pp | 被简单臂支配 |
|---|---|---:|---|---|---|---|
| H | 未达到 | 0 | 未达到 | 未达到 | pipe_fryum | B2, C |
| C | 未达到 | 1 | 未达到 | 达到 | chewinggum | 无 |

整图目标为相对P AUROC≥+0.5pp、Recall不降、FPR不升；同时保留相对B1 Recall≥+5pp/FPR≤+1pp/AUROC≥−0.5pp，以及逐类误报门槛。定位数值目标为Pixel AP≥+1pp、AUPRO@.05≥−0.5pp，仍需结合小缺陷和丢失TP案例审查。C/H使用同一套门槛，辅助划分不能替换失败的原划分。

- 原标量P的16划分诊断，ac_common448：原macro工程目标达到13/16；ΔRecall范围[+11.00, +19.83]pp，ΔFPR范围[-2.83, +1.78]pp。逐类退化另列于stability/summary.json。
- 原标量P的16划分诊断，ad_k4_mean：原macro工程目标达到0/16；ΔRecall范围[-0.67, +3.22]pp，ΔFPR范围[-0.76, +0.93]pp。逐类退化另列于stability/summary.json。

这些重复划分复用同一批正常/测试图，不是独立重复，也不能据其范围生成独立确认或选择最佳split。

## 小缺陷有效响应的保留

| 配置 | 原图面积组 | 地图 | 区域数 | 任意命中 % | 平均覆盖 % | 相对M丢失命中 / 新增命中 |
|---|---|---|---:|---:|---:|---:|
| ac_common448 | <=1patch | M | 1651 | 57.42 | 53.26 | 0 / 0 |
| ac_common448 | <=1patch | C | 1651 | 56.15 | 52.38 | 25 / 4 |
| ac_common448 | <=1patch | H | 1651 | 11.75 | 9.02 | 759 / 5 |
| ac_common448 | <=4patches | M | 244 | 72.95 | 57.12 | 0 / 0 |
| ac_common448 | <=4patches | C | 244 | 72.95 | 56.41 | 2 / 2 |
| ac_common448 | <=4patches | H | 244 | 47.95 | 25.38 | 64 / 3 |
| ac_common448 | >4patches | M | 183 | 87.98 | 54.92 | 0 / 0 |
| ac_common448 | >4patches | C | 183 | 89.07 | 54.46 | 0 / 2 |
| ac_common448 | >4patches | H | 183 | 72.13 | 37.91 | 35 / 6 |

全部AD seeds、448与原图区域、≥10%/≥50%覆盖及保留/丢失/新增计数在component_size_summary.csv。面积组使用等效448像素：≤196、(196,784]、>784，不把缩放后消失的小区域丢掉。

## 成本与案例

| 配置 | H读出p50 ms | H读出p95 ms | p95≤5ms |
|---|---:|---:|---|
| ac_common448 | 0.731 | 0.854 | 是 |
| ad_common448_k4_s17 | 0.748 | 0.866 | 是 |
| ad_common448_k4_s29 | 0.771 | 0.860 | 是 |
| ad_common448_k4_s43 | 0.769 | 0.873 | 是 |

主派生缓存18.66GiB；fit/读取与hash/写入成本和内存另见cost_summary.json。本候选的模型forward、训练与GPU使用均为0；warm microbenchmark在两CPU worker实验期间测得，属于共享机器条件，不是独占机器或完整模型时延。

固定复查首轮24例，再分别取H相对P、C相对P的rescued FN/introduced FP/lost TP每配置前两张，按image ID排序并共同去重后63例。selected_cases.json保留每张图的全部选择来源及C/H标识；这只是增加简单对照的定性核验，不新增实验臂或改评分。全部63例/12页已经实际agent视觉复核，每例观察写入selected_cases.json，来源与图像SHA见visual_review_receipt.json；不代表人工批准。图中各地图的色条范围不同且明确标示，不能仅按颜色强弱跨M/C/H比较。

![FPR/Recall trade-off](tradeoff.png)

## 完成范围与文件

- per_class.csv、macro.json、paired_deltas.csv：全部主/辅助划分整图结果和主划分配对区间。
- pixel_per_class.csv、pixel_macro.json、pixel_verification.json：已核验定位结果；按行标示histogram或exact_full，不能把混合macro称为全部exact或全部histogram。
- pixel_precision_protocol.json、pixel_precision_resolution.json（若有）：数值修复协议、原失败误差及全量exact替代结果，不改变候选方法。
- component_size_summary.csv、pixel_components.csv.gz：保留原图/448区域与小缺陷覆盖变化。
- gate_assessment.json：预设门槛逐项值和单类失败，不把“无简单臂完全支配”当充分成功。
- figures/、selected_cases.json：固定选择案例及逐例实际视觉观察，状态VISUALLY_REVIEWED_BY_AGENT。
- source_verification.json、各score_receipts与执行协议：冻结评分、源缓存保护和无forward记录。

本轮固定矩阵至此结束；不因分数未达标追加类别权重、alpha、pooling、K或GPU训练。通过的工程目标也只支持本开发集范围内的结论，未自动扩P1/其他K、独立确认、旧报告或Overleaf。

## 结果解释与停止决定

- C在AC的I-AUROC提升0.56pp，条件95%区间[0.11,1.00]pp；但FN156→160。macro FPR3.33→3.00%同时FP总数仍12（新增2、消除2），是类别权重影响，不能声称总误报减少。
- C的AC Pixel AP提升1.0083pp、AUPRO@.05提升1.0403pp，达到预定数值门槛；Pixel AUROC下降3.0947pp、AUPRO@.30下降1.7651pp，小区域任意命中57.42→56.15%。这些是有限收益与损失，不是全面定位改善。AP提升距离1pp工程门槛很近，仍使用已披露的histogram近似；没有独立定位确认或像素增益置信区间。
- 小区域统计按全部组件等权汇总，不是类别macro或image recall。C在≤196等效像素组丢失25个原命中、新增4个；H丢失759、新增5个。低背景FPR不能抵偿未报告的缺陷响应损失。
- H部分位置的正常IQR及共享下限为0，实际分母退化到epsilon。例AD seed17 cashew有54.78%像素触及epsilon下限，H全类值域扩至约263201。视觉中背景尖峰、GT响应未过阈值、部分整图救回仅来自阈值改变同时存在；这些是失败诊断线索，未证明唯一因果。全部map保留float64原值，未裁剪或事后修改公式。
- 视觉例：AC candle007/008的M/C有效GT热点在H的阈值覆盖变为0并丢失TP；AC candle019被C整图救回但M/C覆盖同为0.445；AD seed17 candle013/054被H整图救回但GT覆盖为0。不能把image decision翻转直接解释为定位恢复。
- AC原P的16个scalar重划分macro三指标通过13/16，额外要求没有单类FPR退化>5pp则6/16。C空间辅助划分仅1/4通过，H为0/4；不挑选较好的辅助划分替代失败主结果。
- 现有63例已逐页检查。个别页面标题间距较紧但案例及数值可辨；H的巨大色条可能压暗主体，暗色不代表数值为0，逐例解释同时引用阈值和coverage。固定选择示例不能代表错误率估计，误差率以全量表为准。

结论限定为已暴露的六类development benchmark。保留C的有限AC定位证据和H的负结果，停止这轮固定热点校正，不追加调参、迁移K/P1或GPU训练。原报告和Overleaf未更新。复现与恢复路径见[复现说明](../../../docs/P3_HOTSPOT_REPRODUCTION.md)。
