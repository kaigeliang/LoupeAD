# P3 第三轮：AC–AD 连续融合固定缓存消融

**状态：缓存阶段已完成并独立复核；全部结果仍为暴露的 development benchmark。**

本轮执行 [D039 固定方案](../../../docs/P3_CROSS_MODEL_PLAN.md)：AC 与 AD K4 seeds17/29/43 分别配对，原主划分及16个既定正常划分，六类、13个臂。未把三个 seed 合成一个推理模型；未改权重、温度、reference、地图或正常信息预算。

**E-soft 未通过预设推进门槛，按计划停止本轮；不启动 GPU 正常图审计。** 简单控制的结果全部保留，不事后替换主候选或继续搜索温度/权重。

## 原主划分结果

下表是六类 macro 指标，再对三个配对 seed 求均值。FP/FN 是三个 seed 对同一960图的决策计数之和，不是2880张独立图。AC 行重复三次仅为配对显示。

| Arm | I-AUROC | I-AP | Recall | macro FPR | micro FPR | FP / FN（3 seed 决策总数） |
|---|---:|---:|---:|---:|---:|---:|
| AC_B1 | 89.127% | 93.526% | 57.500% | 2.167% | 2.500% | 27 / 765 |
| AC_B2 | 91.481% | 95.629% | 75.667% | 4.333% | 5.000% | 54 / 438 |
| AC_B3 | 90.262% | 94.912% | 74.167% | 5.222% | 6.111% | 66 / 465 |
| AC_B4 | 93.023% | 96.324% | 78.167% | 5.167% | 5.000% | 54 / 393 |
| AC_P | 92.631% | 96.127% | 74.000% | 3.333% | 3.333% | 36 / 468 |
| AD_B1 | 95.582% | 97.378% | 79.167% | 7.907% | 7.593% | 82 / 375 |
| AD_B2 | 95.736% | 97.479% | 78.000% | 4.704% | 4.537% | 49 / 396 |
| AD_B3 | 95.874% | 97.620% | 80.500% | 6.833% | 6.481% | 70 / 351 |
| AD_B4 | 96.054% | 97.665% | 80.500% | 6.259% | 6.019% | 65 / 351 |
| AD_P | 96.025% | 97.614% | 79.611% | 5.407% | 5.278% | 57 / 367 |
| E_mean | 97.209% | 98.403% | 82.722% | 4.167% | 4.167% | 45 / 311 |
| E_max | 96.725% | 97.980% | 78.667% | 3.500% | 3.611% | 39 / 384 |
| E_soft | 96.949% | 98.146% | 79.889% | 3.389% | 3.519% | 38 / 362 |

## 每个 seed 的主候选结果

| Seed | AD-P → E-soft Recall | AD-P → E-soft macro FPR | FP | FN | I-AUROC |
|---|---:|---:|---:|---:|---:|
| 17 | 86.000 → 82.833% | 6.500 → 3.333% | 23 → 13 | 84 → 103 | 96.873 → 97.433% |
| 29 | 73.500 → 74.833% | 4.000 → 2.667% | 13 → 9 | 159 → 151 | 95.892 → 96.593% |
| 43 | 79.333 → 82.000% | 5.722 → 4.167% | 21 → 16 | 124 → 108 | 95.309 → 96.820% |

## 配对变化与不确定性

E-soft 相对 AD-P 的三 seed 均值差；pp 为百分点。2000次 paired image bootstrap，类/正常异常分层，全部 seed/arm 共享图像抽样；区间条件于冻结 fit/threshold，不覆盖开发选择与校准划分不确定性。

| 指标 | 差值 pp | 95% CI pp |
|---|---:|---:|
| image_auroc | +0.924 | [+0.082, +1.771] |
| image_ap | +0.532 | [+0.080, +0.956] |
| fpr | -2.019 | [-3.908, -0.222] |
| recall | +0.278 | [-2.500, +2.779] |
| micro_fpr | -1.759 | [-3.426, -0.185] |

| Seed / arm | 救回 FN | 丢失 TP | 新增 FP | 消除 FP |
|---|---:|---:|---:|---:|
| 17 / E_mean | 37 | 33 | 5 | 12 |
| 17 / E_max | 29 | 53 | 4 | 12 |
| 17 / E_soft | 33 | 52 | 3 | 13 |
| 29 / E_mean | 64 | 38 | 7 | 7 |
| 29 / E_max | 51 | 55 | 5 | 10 |
| 29 / E_soft | 60 | 52 | 5 | 9 |
| 43 / E_mean | 59 | 33 | 5 | 10 |
| 43 / E_max | 55 | 44 | 5 | 10 |
| 43 / E_soft | 56 | 40 | 5 | 10 |

## 预注册门槛与稳健性

| Arm | primary 点估计及 seed/类别保护 | primary 三项 CI 保护 | 辅助划分通过 /16 | 全部门槛 |
|---|---|---|---:|---|
| E_mean | False | True | 6 | False |
| E_max | False | False | 0 | False |
| E_soft | False | False | 1 | False |

E-soft 未通过项：recall_gain_ge_3pp, all_seed_recall_nondecreasing, recall_ci95_low_positive, sensitivity_pass_count_below_12。所有判断使用未舍入差值；显示百分数不用于 gate。

16个划分复用相同正常图及测试图，属于阈值/拟合敏感性，不是16次独立确认；未挑最好划分。完整逐类误报回归在 [gates.json](gates.json) 和 [per_class.csv](per_class.csv)。

E-soft 相对 E-mean 与 E-max 的额外工程价值门槛：**False**。要求两个比较均 Recall 至少+1pp、macro/micro FPR不升且AUROC/AP不降；不通过时不能宣称soft组合本身必要。五指标 Pareto 见 [pareto.json](pareto.json)。

## 定位、小缺陷与案例

E-mean/max/soft 保持对应 AD 原 map，整图正常也不清零地图。Pixel AP/AUROC/AUPRO 按相同文件身份继承，不是新定位改善；[pixel_integrity.json](pixel_integrity.json) 记录地图引用和旧指标。AC 单模型联合指标使用 AC 原图。

原始分辨率 GT 8连通组件与既有正常阈值下的 coverage 只用于解释，未进入运行时选择或阈值。整图+GT命中见 [joint_detection.csv](joint_detection.csv)，按组件尺度的联合命中见 [component_joint.csv](component_joint.csv)。[small_defect_strata.csv](small_defect_strata.csv) 把图像分为“含至少一个≤1patch组件”和“仅更大组件”；含大小混合缺陷的图像归前者，不能把它当纯小缺陷效果。any-hit 是宽松诊断，不等于完整正确定位。

共固定选出 **69 个 pair/image 案例**。三个新臂相对 AD-P 的所有新增 FP 全纳入；rescued FN/lost TP 取每类哈希最小1与跨类哈希最小3的并集。原始选择及分数/阈值见 [selected_cases.json](selected_cases.json)，所有变化见 [decision_changes.csv](decision_changes.csv)。生成这些记录本身不代表已完成视觉审查；实际审查由独立视觉回执记录。

## 成本与预算

系统需要两个 backbone、原 K4 reference、同一批50 fit +50 threshold target normals。100个正常 ID 被两个模型使用，不是200个独立样本；未加入 memory bank。三个 AD seed 是报告重复，不在部署时投票。

| 既有单模型测量 | mean E2E ms | encoder ms | bank MiB | peak allocated MiB |
|---|---:|---:|---:|---:|
| ac_common448 | 136.513 | 94.499 | 0.000 | 1887.859 |
| ad_common448_k4_s17 | 66.061 | 12.487 | 48.000 | 205.772 |

上表来自 P1/P2 在 RTX A6000 的独立 batch1 测量，模型加载及reference编码另列在 [cost_summary.json](cost_summary.json)。组合系统端到端延迟与峰值显存 **尚未实测**；不能相加后称为测量结果。本轮 [scalar_timing.json](scalar_timing.json) 只测已缓存scalar的CPU组合，排除encoder、bank、I/O与加载。参数数量若有独立CPU清点则保存在 model_inventory.json，否则明确未核验，不虚报零成本。

## 核验与复现

先完成全部17个split的无标签导出再加载评价标签；[score_receipt.json](score_receipt.json) 绑定所有参数与分数。3978个 class×pair×arm 指标与 sklearn核对；既有单模型控制与D035/D037冻结结果一致。独立复算见 [independent_verification.json](independent_verification.json)，评价回执见 [evaluation_receipt.json](evaluation_receipt.json)。

```sh
python3 scripts/course/run_p3_crossmodel.py freeze
python3 scripts/course/run_p3_crossmodel.py score
python3 scripts/course/evaluate_p3_crossmodel.py
python3 scripts/course/verify_p3_crossmodel.py
python3 scripts/course/report_p3_crossmodel.py
```

本轮没有新模型forward、训练或GPU工作。若主候选通过缓存门槛，后续384张正常图审计必须保持全部对照与阈值冻结；它只检验正常误报，不证明异常召回泛化。未通过时停止当前固定矩阵，不自动转用备选或扩展参数搜索。
