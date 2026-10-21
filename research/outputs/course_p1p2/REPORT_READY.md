# P1/P2 报告结果包

本包保存已完成六类课程基线的真实结果与逐例审阅材料。最终跨机器哈希、保护文件和Git推送核验另见 completion_receipt.json；这份文字本身不是最终验收凭据。所有实验数字属于 OUR_EXPERIMENT；统计单位、输入与信息预算以冻结协议为准。

## 主结果：共同448输入

| Method | I-AUROC | I-AP | P-AUROC | P-AP | PRO@.05 | PRO@.30 | FPR | Recall |
|---|---|---|---|---|---|---|---|---|
| Template + ECC (K4) | 69.53 | 79.66 | 78.50 | 17.01 | 13.98 | 46.12 | 3.17 | 19.33 |
| Template, no alignment (K4) | 64.64 | 76.34 | 78.33 | 10.16 | 8.71 | 47.72 | 5.17 | 16.67 |
| Conv. AE | 84.86 | 89.16 | 74.31 | 9.68 | 33.59 | 63.00 | 4.06 | 45.67 |
| AnomalyCLIP | 89.13 | 93.53 | 96.49 | 31.26 | 72.70 | 90.36 | 5.33 | 63.67 |
| AnomalyDINO (K4) | 95.58 ± 1.06 | 97.38 ± 0.65 | 98.63 ± 0.03 | 48.59 ± 0.42 | 81.64 ± 0.38 | 95.62 ± 0.10 | 6.70 ± 0.27 | 81.22 ± 5.64 |

指标为百分数，六类等权macro mean。只有AD的±表示三次随机参考选择的sample SD（ddof1），先按类平均再跨seed统计；其他方法是固定配置单次结果。AE使用2261张正常fit图及384张正常validation图，不是K-shot同预算。模板固定K4/seed17；AD K4的主表平均seeds17/29/43。AC使用MVTec辅助监督训练的prompt，目标reference=0；其FPR/Recall阈值轨额外使用每类100张目标正常校准图，不能称为完全target-data-free部署。

所有方法每类用100张互斥正常校准图的第96顺位分数定阈值，严格score>threshold为NG。FPR与Recall是该固定阈值下的实际测试结果，5%是校准目标。逐类Wilson区间、阈值、FP/FN计数在 [完整类别表](tables/per_class_all_configurations.csv) 与 [误差/全局局部表](tables/error_counts_and_global_local.csv)。主表LaTeX为 [primary_comparison.tex](tables/primary_comparison.tex)。最终结果解释见 [RESULT_INTERPRETATION.md](RESULT_INTERPRETATION.md)。

## Shot稳定性与原生设置

| Track | K | I-AUROC | P-AP | PRO@.30 | FPR | Recall |
|---|---|---|---|---|---|---|
| common448 | 1 | 93.59 ± 1.83 | 44.90 ± 1.62 | 94.88 ± 0.08 | 6.04 ± 0.81 | 77.33 ± 3.88 |
| common448 | 2 | 94.48 ± 1.39 | 46.79 ± 1.12 | 95.22 ± 0.03 | 6.41 ± 0.50 | 78.28 ± 5.55 |
| common448 | 4 | 95.58 ± 1.06 | 48.59 ± 0.42 | 95.62 ± 0.10 | 6.70 ± 0.27 | 81.22 ± 5.64 |
| common448 | 8 | 96.14 ± 0.70 | 49.81 ± 1.07 | 95.72 ± 0.13 | 6.83 ± 0.48 | 84.39 ± 4.26 |
| native_ad448 | 1 | 94.63 ± 1.22 | 42.90 ± 2.18 | 95.05 ± 0.02 | 6.52 ± 1.32 | 81.00 ± 4.75 |
| native_ad448 | 2 | 95.24 ± 1.10 | 45.13 ± 0.69 | 95.20 ± 0.15 | 7.35 ± 2.83 | 84.00 ± 3.00 |
| native_ad448 | 4 | 96.22 ± 0.55 | 47.08 ± 0.47 | 95.48 ± 0.12 | 6.28 ± 0.38 | 85.83 ± 2.77 |
| native_ad448 | 8 | 96.57 ± 0.34 | 48.68 ± 0.84 | 95.59 ± 0.19 | 5.94 ± 0.50 | 85.17 ± 2.68 |

| AC input track | I-AUROC | P-AP | PRO@.30 | FPR | Recall |
|---|---|---|---|---|---|
| common448 | 89.13 | 31.26 | 90.36 | 5.33 | 63.67 |
| native_ac518 | 86.98 | 31.15 | 90.46 | 6.28 | 61.17 |

共同448是统一bilinear square RGB帧；AD原生轨是bicubic短边448/crop-to14，AC原生轨是bicubic square518，统一映射到448评估。AD原生map在原图大小上做sigma4平滑后再到448，AC原生在518上平滑后再到448；主轨sigma4在448上进行。原生轨包含几何、插值、token数、平滑尺度及算力差异，不能从其差值单独推断某个组件的因果作用。随机参考嵌套无放回；更多参考使同一query的nearest-normal距离不增，但排序指标、校准阈值及固定点Recall不保证单调。原始逐seed结果和逐类mean/std保留在tables/中。

![AD shot curves](figures/ad_shot_curves.png)

## Part1 训练、配准与敏感性

| Category | Normal fit | Normal val | Epochs | Best epoch | Best normal-val MSE | Train wall s |
|---|---|---|---|---|---|---|
| candle | 736 | 64 | 150 | 145 | 0.0003946 | 277.87 |
| capsules | 378 | 64 | 150 | 150 | 0.0018409 | 183.17 |
| cashew | 286 | 64 | 150 | 149 | 0.0031107 | 146.69 |
| chewinggum | 289 | 64 | 150 | 149 | 0.0012637 | 148.63 |
| fryum | 286 | 64 | 150 | 149 | 0.0011530 | 157.12 |
| pipe_fryum | 286 | 64 | 150 | 140 | 0.0002336 | 166.19 |

六个AE都达到预设150 epoch cap，按最小正常validation MSE选择checkpoint；达到上限不证明收敛。结构、优化器、无augmentation和预算见 [REPORT_METHODS.md](REPORT_METHODS.md)。[配准诊断](tables/registration_diagnostics.csv)披露ECC identity fallback；[学习曲线](figures/ae_learning_curves.png)保留训练及正常validation轨迹。

| Configuration | Condition | False alarms /48 | FPR (%) | Clean OK → false alarm |
|---|---|---|---|---|
| template_common448 | clean | 2 | 4.17 | 0 |
| template_common448 | dim_070 | 26 | 54.17 | 26 |
| template_common448 | bright_130 | 21 | 43.75 | 20 |
| template_common448 | shift_12_m8 | 2 | 4.17 | 0 |
| template_noalign_common448 | clean | 3 | 6.25 | 0 |
| template_noalign_common448 | dim_070 | 12 | 25.00 | 10 |
| template_noalign_common448 | bright_130 | 20 | 41.67 | 17 |
| template_noalign_common448 | shift_12_m8 | 14 | 29.17 | 14 |
| ae_common448 | clean | 1 | 2.08 | 0 |
| ae_common448 | dim_070 | 40 | 83.33 | 39 |
| ae_common448 | bright_130 | 42 | 87.50 | 41 |
| ae_common448 | shift_12_m8 | 2 | 4.17 | 1 |

该诊断是固定48正常图的配对合成变换，所有模型及clean-normal阈值冻结。ECC对所测(+12,-8)平移的误报为2/48，no-alignment为14/48；亮度变化使ECC与AE出现明显误报。各方法使用各自正常阈值，属于操作点比较；不宣称自然分布shift泛化或Part3确认。逐样本记录、paired flips与Wilson区间保留在p1_stress.json。

![P1 sensitivity](figures/p1_normal_stress.png)

## 小缺陷与GT分辨率边界

原始600张异常GT含2078个8-connected二值区域，nearest448后有364个完全无像素代表（17.52%）。重采样还会造成fragmentation/merge，448二值区域总数为2025；不能只用总数差估计丢失数。[逐类统计](tables/mask_resolution_summary.csv)与mask_resolution_audit.json保留该过程。

| Configuration | Equivalent448 area group | Original regions | Any-pixel recall (%) | Mean coverage (%) |
|---|---|---|---|---|
| template_common448 | <=1patch | 1651 | 0.00 | 0.00 |
| template_common448 | <=4patches | 244 | 4.10 | 1.64 |
| template_common448 | >4patches | 183 | 19.67 | 1.65 |
| template_noalign_common448 | <=1patch | 1651 | 0.00 | 0.00 |
| template_noalign_common448 | <=4patches | 244 | 0.82 | 0.06 |
| template_noalign_common448 | >4patches | 183 | 8.20 | 0.33 |
| ae_common448 | <=1patch | 1651 | 3.39 | 2.31 |
| ae_common448 | <=4patches | 244 | 19.26 | 5.74 |
| ae_common448 | >4patches | 183 | 41.53 | 3.70 |
| ad_common448_k4_s17 | <=1patch | 1651 | 55.00 | 50.86 |
| ad_common448_k4_s17 | <=4patches | 244 | 78.69 | 61.87 |
| ad_common448_k4_s17 | >4patches | 183 | 99.45 | 65.47 |
| ac_common448 | <=1patch | 1651 | 58.99 | 54.71 |
| ac_common448 | <=4patches | 244 | 74.18 | 60.37 |
| ac_common448 | >4patches | 183 | 91.80 | 57.23 |

上述表按原始GT区域数合并六类，使用上采样至原始GT大小的448预测图和正常map-max阈值，另列any-pixel检出与区域平均coverage。面积分组是≤196、197–784、>784等效448像素；“1patch”仅是14×14面积参照，不表示缺陷一定落在单个token。Any-pixel hit对大区域较宽松，且插值没有恢复模型原先未输出的细节；该补充分析不是原始分辨率的AUPRO。主AUPRO保持448官方GT、等区域权重，积分上限.05及.30。

Pixel指标为65536-bin近似并做131072-bin敏感性检查；42个固定8图子集的独立exact tied-score oracle最大绝对差为0.00023806（数值范围0–1）。这不等于全数据exact或形式化误差界。Image AUROC/AP精确计算。核验见pixel_oracle_validation.json与evaluation_receipt.json。

## 推理成本

| Configuration | E2E ms | Encoder/recon GPU ms | Scoring + map ms | ECC ms | Peak GPU MiB | Bank MiB | Bank build s |
|---|---|---|---|---|---|---|---|
| template_common448 | 92.23 | n/a | 16.27 | 49.61 | 0.00 | 9.19 | 0.14 |
| template_noalign_common448 | 43.53 | n/a | 16.19 | 0.00 | 0.00 | 9.19 | 0.12 |
| ae_common448 | 57.58 | 6.57 | 11.65 | 0.00 | 9.78 | 0.00 | 0.00 |
| ad_common448_k4_s17 | 66.06 | 12.49 | 25.55 | 0.00 | 205.77 | 48.00 | 1.46 |
| ac_common448 | 136.51 | 94.50 | 15.62 | 0.00 | 1887.86 | 0.00 | 0.00 |

平台RTX A6000，batch1/float32/TF32 off，Torch CPU4线程、OpenCV2线程。每配置6类×8图，另2张warmup/class；测量文件预读进OS cache，计时内重新decode/preprocess，无特征cache。E2E包括预处理、推理、评分、CPU map与operating mask，模型load和bank build分列；“Scoring + map”含GPU检索或文本匹配及CPU后处理。AE GPU阶段包括重建残差计算；模板无neural encoder。Peak为torch allocated，不含CUDA context或其他进程；原始前后GPU占用快照在benchmarks/中。AD成本只测seed17各K，科学指标仍用三seed。完整GPU kernel、模型load、每图耗时与bank items在tables/efficiency*.csv和benchmarks/。

![Efficiency](figures/efficiency.png)

## 已审查FP/FN

| Reviewed category | Selected cases |
|---|---|
| FN_fine_surface_defect_weak_response | 6 |
| FN_large_low_contrast_surface | 2 |
| FN_multi_instance_small_defect_not_distinct | 1 |
| FN_reconstruction_retains_anomalous_appearance | 1 |
| FN_structural_defect_response_below_threshold | 5 |
| FP_normal_appearance_response | 5 |

共20个不同图像，覆盖六类与四条主方法，保留FP/FN。为解释行为，按类别/方法覆盖与相对阈值margin选择，属于post-hoc案例；类别频数不估计总体失败比例。描述性归类与可能原因分开，未证明所有模型共享同一失效机制。完整字段、数值与原始map路径在failure_cases.json；逐页图位于 [failures/](figures/failures/)。VisA来源：Zou et al., SPot-the-Difference, ECCV2022，CC BY4.0；导出图应保留归属信息。

**C01 — template_common448, chewinggum, FP** (`chewinggum/Data/Images/Normal/461.JPG`): The GT is normal. The response follows the gum left/right outline, and the operating mask contains thin side strips. The aligned reference has a different apparent object extent; this supports an outline/reference mismatch observation, not an actual defect. Image score0.3985 exceeds0.2182.

**C02 — template_common448, candle, FN** (`candle/Data/Images/Anomaly/094.JPG`): The broad GT patch on the lower-left candle is almost absent from the residual map, which mainly traces circular rims and wick positions. The operating mask is empty and image score0.1042 is below0.4460. This failure is not restricted to a tiny annotated region.

**C03 — template_common448, candle, FN** (`candle/Data/Images/Anomaly/064.JPG`): The lower-left candle has a visible wax protrusion at its upper rim, with GT following that structure. A weak boundary hotspot is present but remains below the normal map threshold; the binary mask is empty and image score0.1348 is below0.4460. Weak response and thresholded miss are both visible.

**C04 — ae_common448, capsules, FN** (`capsules/Data/Images/Anomaly/055.JPG`): The dark area on the GT-marked lower-middle capsule remains visible in the blurred AE reconstruction. The residual has no suprathreshold pixels and image score0.01535 is below0.03057. This example is consistent with reconstruction retaining anomalous appearance, without proving that mechanism for other images.

**C05 — template_common448, cashew, FN** (`cashew/Data/Images/Anomaly/080.JPG`): The narrow GT mark near the upper-right of the cashew has no distinct bright residual. The map mainly shows broad background and object-outline differences, all below the normal map threshold; score0.1183 is below0.2019 and the operating mask is empty.

**C06 — ad_common448_k4_s17, chewinggum, FP** (`chewinggum/Data/Images/Normal/342.JPG`): The normal gum has no GT defect, but AD produces two strong interior hotspots and two small positive mask islands. The four references show normal gums with varying surface shading. The observed false response is on the normal object face, not a verified defect or an image-border artifact.

**C07 — template_common448, fryum, FN** (`fryum/Data/Images/Anomaly/096.JPG`): The GT marks a tiny spot on the lower rim of the wheel-shaped fryum. The template residual emphasizes spokes and the outer ring rather than that spot, with no operating-mask pixels; score0.2141 is below0.4812. This is a tiny-mark miss within broader normal shape residuals.

**C08 — ae_common448, pipe_fryum, FP** (`pipe_fryum/Data/Images/Normal/352.JPG`): This pipe_fryum is labelled normal. The AE reconstruction smooths its fine surface texture and changes the apparent boundary; the strongest residual and two positive islands lie on the right edge. Score0.01118 exceeds0.00625, showing a normal appearance/boundary false alarm.

**C09 — ac_common448, chewinggum, FN** (`chewinggum/Data/Images/Anomaly/037.JPG`): The annotated chipped lower-left gum corner does produce a localized hotspot. Its map peak0.3053 is below0.3773, while the independent global score0.7060 is below0.8340; the operating mask is empty. A nonzero local response should not be described as successful thresholded detection or complete signal absence.

**C10 — ad_common448_k4_s17, chewinggum, FP** (`chewinggum/Data/Images/Normal/467.JPG`): AD responds diffusely across a GT-normal gum face, with the strongest positive mask island near the lower-left surface and another very small island. Image score0.2429 exceeds0.1617. The example records a normal-surface false response; it does not establish which reference or backbone feature caused it.

**C11 — ae_common448, candle, FN** (`candle/Data/Images/Anomaly/037.JPG`): The GT is a narrow mark near the lower-right candle wick. Reconstruction removes fine wick/surface detail across the four candles; the residual at the marked area is weak and not separated into an operating mask. Score0.00281 remains below0.00710 despite the visible annotated mark.

**C12 — template_common448, pipe_fryum, FN** (`pipe_fryum/Data/Images/Anomaly/015.JPG`): The pipe_fryum has an annotated pale chipped area at its upper-right edge. The residual is weak and mainly outlines the object instead of yielding a strong defect region; its mask is empty and score0.1024 is below0.4188. The mark is visibly different from the aligned normal reference at that edge.

**C13 — ac_common448, capsules, FN** (`capsules/Data/Images/Anomaly/006.JPG`): The GT marks a small dark spot on a central slanted capsule. AnomalyCLIP gives weak responses to many capsules, without a distinctive suprathreshold region at that spot. Both global score0.7375 and local maximum0.3397 are below their separate thresholds0.8542 and0.4754.

**C14 — ad_common448_k4_s17, cashew, FN** (`cashew/Data/Images/Anomaly/075.JPG`): Several tiny GT spots are visible on the cashew face. AD gives a broad low response over the object rather than sharp spot responses; no operating-mask pixels survive. Image score0.1220 is below0.1843 and map maximum0.1245 is below0.2284, consistent with weak tiny-mark sensitivity in this selected case.

**C15 — ae_common448, candle, FN** (`candle/Data/Images/Anomaly/031.JPG`): The lower-left candle carries a narrow GT scratch/mark. Its reconstructed face is smooth, but the resulting residual remains faint alongside normal circular rims and wick areas; no binary region is predicted. Score0.00329 is below0.00710. Erasing visible detail in reconstruction alone does not guarantee a detectable anomaly score.

**C16 — template_common448, pipe_fryum, FN** (`pipe_fryum/Data/Images/Anomaly/080.JPG`): A thin light scratch is annotated near the lower part of the pipe_fryum face. The template residual is strongest along normal outer edges, while the scratch has little distinct response. The operating mask is empty and image score0.1305 is below0.4188; this is a fine surface-defect miss rather than a large shape change.

**C17 — ac_common448, chewinggum, FN** (`chewinggum/Data/Images/Anomaly/034.JPG`): The GT marks a small chipped upper-left corner of the gum. The local map is nearly dark, with peak0.02751 far below0.37727; the global score0.7272 is also below0.8340. This is a visible small structural-corner miss, with both scoring branches below their own operating thresholds.

**C18 — ad_common448_k4_s17, candle, FP** (`candle/Data/Images/Normal/0427.JPG`): All four candles are GT-normal. AD activates most strongly on the lower-right candle, with two small positive islands, while the normal-reference montage shows comparable candle/wick variations. Score0.2712 exceeds0.2032; the map records a false normal-surface response, not an annotated defect.

**C19 — ae_common448, candle, FN** (`candle/Data/Images/Anomaly/067.JPG`): The upper-right candle has a broad annotated low-contrast wax/surface patch. The AE reconstruction makes that face smooth, yet the error map remains faint, mostly tracing circular rims and wicks; the operating mask is empty. Score0.00351 is below0.00710, so this miss is not attributable to tiny GT size alone.

**C20 — template_common448, candle, FN** (`candle/Data/Images/Anomaly/087.JPG`): The lower-left candle has a visibly dark central pit marked by GT. The template map has a local response there, but its maximum0.2922 remains below0.5718 and image score0.1423 is below0.4460. The empty operating mask reflects a below-threshold response, rather than no visible residual at the pit.

![Same six images across methods](figures/six_class_qualitative.png)

## 方法、数据与可复现性

- [方法/预算/英文写作材料](REPORT_METHODS.md)、[方法流程图](figures/baseline_pipeline.svg)、[完整复现命令](../../../docs/COURSE_REPRODUCTION.md)。
- 冻结protocol SHA256 `440a147db2604f0bd9a88a956db01bdebf27f9b2316ddb48da865c959fff4e26`；manifest SHA256 `cfcbff0b036ae99856cae89e7b6477315e1a2befb97fd3168e7451e3cdbd078b`。数据source/权重/官方代码版本在research/course/和setup/；AE checkpoint哈希与学习曲线在execution/。
- 29个全数据配置、174个类别配置、45240个calibration/test预测记录；主测试图960、正常校准600、正常validation384、正常fit2261。原始图、map、checkpoint、RNG/optimizer保存在服务器 `runs/course_p1p2_v1/`，不进Git。
- 当前官方test包含48张旧labelled development及912张旧reserved图；原历史清单不变，当前benchmark全套作为后续研究的development evidence，不作为Part3独立确认。未用测试标签定阈值、选择epoch或调整既定模型参数。
- P3改进、ReMP补训/缺失投影、12类扩展、最终报告PDF、Overleaf同步、公开仓库/Canvas/arXiv不属于本次P1/P2完成声明；当前受保护报告保持原样。
