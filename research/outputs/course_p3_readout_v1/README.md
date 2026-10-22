# P3首轮：AC与AD K4缓存消融

**结论：主候选在AC显著减少开发集漏检，但未通过预设误报增幅门槛；AD主要降低误报，Recall增益未获可靠支持。**

证据：OUR_EXPERIMENT。四配置、六类、6240份原始map缓存；公式和50/50正常划分先冻结，后评价。所有数字是已暴露课程benchmark上的开发结果，不是独立确认。

## 固定消融结果

| 配置 | Arm | I-AUROC % | I-AP % | FPR % | Recall % |
|---|---|---:|---:|---:|---:|
| ac_common448 | B0 | 89.13 | 93.53 | 5.33 | 63.67 |
| ac_common448 | B1 | 89.13 | 93.53 | 2.17 | 57.50 |
| ac_common448 | B2 | 91.48 | 95.63 | 4.33 | 75.67 |
| ac_common448 | B3 | 90.26 | 94.91 | 5.22 | 74.17 |
| ac_common448 | B4 | 93.02 | 96.32 | 5.17 | 78.17 |
| ac_common448 | P | 92.63 | 96.13 | 3.33 | 74.00 |
| ad_k4_mean | B0 | 95.58 | 97.38 | 6.70 | 81.22 |
| ad_k4_mean | B1 | 95.58 | 97.38 | 7.91 | 79.17 |
| ad_k4_mean | B2 | 95.74 | 97.48 | 4.70 | 78.00 |
| ad_k4_mean | B3 | 95.87 | 97.62 | 6.83 | 80.50 |
| ad_k4_mean | B4 | 96.05 | 97.67 | 6.26 | 80.50 |
| ad_k4_mean | P | 96.02 | 97.61 | 5.41 | 79.61 |

B0为原100-normal阈值context；B1为原生score同50-normal阈值；B2为map-max；B3为top1%；B4为标准化平均融合；P为预指定max融合。AD行是三个seed各自六类macro的均值，SD与所有单seed结果见macro.json。

## 主候选P相对B1

| 配置 | ΔRecall pp | ΔFPR pp | ΔAUROC pp | 救回FN / 丢失TP | 新增FP / 消除FP |
|---|---:|---:|---:|---:|---:|
| ac_common448 | +16.50 | +1.17 | +3.50 | 128 / 29 | 8 / 5 |
| ad_common448_k4_s17 | -0.33 | -2.94 | +0.06 | 13 / 15 | 4 / 13 |
| ad_common448_k4_s29 | +0.33 | -2.67 | +0.92 | 37 / 35 | 4 / 14 |
| ad_common448_k4_s43 | +1.33 | -1.89 | +0.34 | 25 / 17 | 4 / 10 |

## 配对bootstrap

| 配置 | 指标 | P−B1 pp | 条件95%区间 pp |
|---|---|---:|---|
| ac_common448 | image_auroc | +3.50 | [+1.87, +5.25] |
| ac_common448 | image_ap | +2.60 | [+1.62, +3.58] |
| ac_common448 | fpr | +1.17 | [-1.11, +3.39] |
| ac_common448 | recall | +16.50 | [+12.67, +20.34] |
| ad_k4_mean | image_auroc | +0.44 | [-0.00, +0.92] |
| ad_k4_mean | image_ap | +0.24 | [-0.00, +0.48] |
| ad_k4_mean | fpr | -2.50 | [-4.11, -0.87] |
| ad_k4_mean | recall | +0.44 | [-0.94, +1.95] |

固定2000次、按类和normal/anomaly分层、同图跨臂跨seed共享重采样；区间条件于固定正常fit/threshold，不覆盖方法选择偏差。

## 预设目标与适用边界

- ac_common448: 工程目标未达到；单类FPR增加>5pp：['chewinggum', 'fryum']；被简单臂支配：无完全支配。
- ad_common448_k4_s17: 工程目标未达到；单类FPR增加>5pp：无；被简单臂支配：无完全支配。
- ad_common448_k4_s29: 工程目标未达到；单类FPR增加>5pp：无；被简单臂支配：无完全支配。
- ad_common448_k4_s43: 工程目标未达到；单类FPR增加>5pp：无；被简单臂支配：无完全支配。

工程目标是ΔRecall≥5pp、ΔFPR≤1pp、ΔAUROC≥−0.5pp；不是显著性判据。不能仅以无完全支配宣称复杂融合有必要。B2/B3/B4结果全部保留，不根据这轮test结果修改参数或替换主候选名称。

![FPR/Recall trade-off](tradeoff.png)

## 案例审查结论

AC获救样例可见缺陷局部信号，但新增误报涉及正常物体凹边/轮廓。AD seed29 capsules/Anomaly/030.JPG虽从FN变TP，旧map阈值下GT覆盖仍为0；图像判断恢复不等于正确定位。所有24例按预定ID顺序选取，逐例说明及图像SHA见selected_cases.json和visual_review_receipt.json。

AC的chewinggum FPR为2%→8%，fryum为0%→6%，都不能由平均FPR3.33%掩盖。相对local-max简单控制B2，P的Recall低1.67pp、FPR低1.00pp；它是取舍，不是全面超越。AD Recall差区间跨0，保留全部seed的负向或微小变化。

## 文件与复现

- per_class.csv：144行类别/arm指标及阈值、FP/FN。
- paired_deltas.csv：含对B1及简单B2/B3的配对区间。
- decision_changes.csv：全部新增/消除FP及救回FN/丢失TP，比较基准B1。
- selected_cases.json、figures/：确定性选择的24例已完成agent视觉复核的案例，非最佳案例挑选。
- execution_protocol.json、score_receipt.json、verification_receipt.json：代码/输入/score哈希、正常预算、源map核验。
- cost.json：候选CPU开销，磁盘读取与模型成本另列，不能当完整推理时延。

源map未改、沿用原pixel threshold，没有image-score gating；pixel AUROC/AP/AUPRO/覆盖继承P1/P2不变，未冒称重新计算或定位提升。AC融合ranking为target-normal adapted；AD为K4+100正常预算。

在服务器项目根目录，使用原CPU依赖环境，CUDA_VISIBLE_DEVICES为空：
```bash
python scripts/course/run_p3_readout.py all
python scripts/course/report_p3_readout.py
```
已有冻结结果时all会拒绝覆写；阶段复核可运行verify。无模型forward、无训练、无GPU；未扩展P1/其他K或备选，未修改旧报告/Overleaf。
