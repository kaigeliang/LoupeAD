# 原始 VisA 上的四档 few-shot 比较

HiFusion 使用 K 张正常参考图建库，固定权重融合，没有额外正常图参与拟合。每类另用 20 张正常图定阈值。AUROC 和 AP 均直接从连续分数计算。结果覆盖原始 VisA 的 12 类，先按类别平均，再按三个参考种子平均。跨论文比较中的参考图、骨干和预处理可能不同。

## 作者论文中的图像 AUROC（%）

| 方法与来源 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion，[本项目完整结果](course_runtime/hifusion_matched_image_results.json) | 91.46 | 92.24 | 94.01 | 94.94 |
| AnomalyDINO-S，672 像素，[WACV 2025 表 3](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) | 87.4 | 89.7 | 92.6 | 93.8 |
| Mao 等，跨模态视觉原型方法，[CVPR 2025 表 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Mao_Beyond_Single-Modal_Boundary_Cross-Modal_Anomaly_Detection_through_Visual_Prototype_and_CVPR_2025_paper.pdf) | 91.4 | 92.5 | 93.7 | 94.7 |
| GATE-AD，[NeurIPS 2026 主会录用](https://neurips.cc/virtual/2026/poster/151322)，[作者版本表 1](https://arxiv.org/pdf/2603.15300v2) | 93.5 | 93.0 | 94.5 | 95.3 |

AnomalyDINO 采用基于冻结 DINOv2 特征的局部匹配。Mao 等在辅助模态上训练可迁移原型。GATE-AD 表 1 的受控实验使用 DINOv3 ViT-B/16、图像分数 top 1% 聚合，并在参考集上训练图网络。表 1 中带星号的其他方法是 GATE-AD 团队的复评。

## 作者论文中的像素 AUROC（%）

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion | 98.19 | 98.39 | 98.56 | 98.66 |
| AnomalyDINO-S 672 | 97.8 | 98.0 | 98.2 | 98.4 |
| GATE-AD | 97.7 | 98.0 | 98.3 | 98.4 |

## 本项目在同一份参考图与测试清单上的比较

以下方法均覆盖 12 类 × 3 个种子 × 4 档 shot，每个方法 144 个配置。表中每组四个数依次对应 1、2、4、8-shot。

| 方法 | 图像 AUROC（%） | 像素 AP（%） | AUPRO 至 30% FPR（%） |
|---|---|---|---|
| HiFusion | 91.46 / 92.24 / 94.01 / 94.94 | 44.27 / 46.03 / 47.83 / 48.99 | 93.93 / 94.50 / 95.23 / 95.61 |
| SubspaceAD | 93.45 / 93.67 / 94.97 / 95.63 | 37.49 / 39.39 / 41.53 / 42.36 | 95.45 / 95.74 / 96.13 / 96.21 |
| AnomalyDINO | 88.81 / 90.63 / 92.28 / 93.67 | 36.55 / 38.45 / 40.02 / 41.54 | 91.21 / 91.97 / 92.87 / 93.49 |

像素 AUROC、像素 AP 和 AUPRO 对缺陷像素和缺陷区域的加权方式不同。SubspaceAD 的项目复评覆盖 8-shot，其原论文补充表 6 列出 1、2、4-shot。[SubspaceAD 主会论文](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html) · [原论文补充表 6](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lendering_SubspaceAD_Training-Free_Few-Shot_CVPR_2026_supplemental.pdf)

[HiFusion 像素结果](course_runtime/hifusion_matched_pixel_results.json) · [SubspaceAD 复评](course_runtime/subspace_tai_results.json) · [AnomalyDINO 图像复评](course_runtime/anomalydino_native_image_results.json) · [AnomalyDINO 像素复评](course_runtime/anomalydino_native_pixel_results.json)
