# HiFusion 与已完成基线的全 shot 对比

每个数值为百分数，先在同一数据集内对类别等权平均，再取三个参考种子（0、1、2）的均值 ± 样本标准差。每类 K 张正常参考，另留固定 20 张正常图作阈值校准。HiFusion 使用无额外拟合的 DINOv2 版本。各方法预处理几何、骨干、计算量不同。加粗为本表该档最高均值。

## VisA12

### Image AUROC

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 91.46 ± 0.94 | 92.24 ± 0.21 | 94.01 ± 0.22 | 94.94 ± 0.21 |
| SubspaceAD | **93.45 ± 0.57** | **93.67 ± 0.20** | **94.97 ± 0.47** | **95.63 ± 0.26** |
| AnomalyDINO | 88.81 ± 0.81 | 90.63 ± 0.72 | 92.28 ± 0.46 | 93.67 ± 0.33 |
| WinCLIP (native crop) | 82.19 ± 1.36 | 83.88 ± 2.01 | 86.79 ± 0.15 | 87.85 ± 0.77 |
| D&C + PatchCore | 75.82 ± 0.75 | 79.68 ± 0.77 | 83.31 ± 1.00 | 84.99 ± 0.37 |
| Template Difference | 60.30 ± 1.14 | 61.36 ± 1.57 | 62.39 ± 1.14 | 63.43 ± 1.12 |
| WinCLIP (square adaptation) | 81.73 ± 0.97 | 83.97 ± 0.75 | 86.02 ± 0.71 | 86.89 ± 1.12 |

### Pixel AUROC

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | **98.19 ± 0.09** | **98.39 ± 0.03** | **98.56 ± 0.04** | **98.66 ± 0.04** |
| SubspaceAD | 98.17 ± 0.10 | 98.34 ± 0.04 | 98.45 ± 0.02 | 98.48 ± 0.01 |
| AnomalyDINO | 97.39 ± 0.16 | 97.67 ± 0.11 | 97.93 ± 0.03 | 98.09 ± 0.02 |
| WinCLIP (native crop) | 94.09 ± 0.04 | 94.30 ± 0.05 | 94.54 ± 0.10 | 94.65 ± 0.08 |
| D&C + PatchCore | 95.01 ± 0.14 | 95.86 ± 0.25 | 96.72 ± 0.05 | 97.10 ± 0.10 |
| Template Difference | 82.63 ± 0.56 | 83.27 ± 0.37 | 83.77 ± 0.35 | 84.16 ± 0.31 |
| WinCLIP (square adaptation) | 94.89 ± 0.10 | 95.23 ± 0.14 | 95.51 ± 0.16 | 95.66 ± 0.09 |

### Pixel AP

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | **44.27 ± 1.43** | **46.03 ± 0.70** | **47.83 ± 0.85** | **48.99 ± 0.46** |
| SubspaceAD | 37.49 ± 1.07 | 39.39 ± 1.47 | 41.53 ± 0.33 | 42.36 ± 0.23 |
| AnomalyDINO | 36.55 ± 0.78 | 38.45 ± 0.09 | 40.02 ± 0.89 | 41.54 ± 0.58 |
| WinCLIP (native crop) | 17.29 ± 0.20 | 19.02 ± 1.19 | 22.20 ± 1.43 | 23.37 ± 0.52 |
| D&C + PatchCore | 22.11 ± 1.67 | 25.83 ± 1.70 | 31.79 ± 0.41 | 34.07 ± 0.97 |
| Template Difference | 4.16 ± 0.62 | 5.78 ± 0.13 | 6.91 ± 0.26 | 7.92 ± 0.14 |
| WinCLIP (square adaptation) | 16.58 ± 0.20 | 18.45 ± 1.59 | 21.30 ± 1.02 | 22.24 ± 0.40 |

### AUPRO@0.30

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 93.93 ± 0.30 | 94.50 ± 0.15 | 95.23 ± 0.12 | 95.61 ± 0.13 |
| SubspaceAD | **95.45 ± 0.32** | **95.74 ± 0.25** | **96.13 ± 0.09** | **96.21 ± 0.08** |
| AnomalyDINO | 91.21 ± 0.38 | 91.97 ± 0.62 | 92.87 ± 0.16 | 93.49 ± 0.08 |
| WinCLIP (native crop) | 81.21 ± 0.45 | 81.81 ± 0.27 | 82.34 ± 0.40 | 82.66 ± 0.26 |
| D&C + PatchCore | 80.17 ± 0.88 | 82.75 ± 0.58 | 85.58 ± 0.41 | 87.32 ± 0.33 |
| Template Difference | 50.11 ± 0.67 | 51.37 ± 0.29 | 51.77 ± 0.23 | 51.81 ± 0.42 |
| WinCLIP (square adaptation) | 77.10 ± 0.54 | 77.70 ± 0.52 | 78.10 ± 0.30 | 78.51 ± 0.17 |

结果文件：[course_runtime/hifusion_matched_image_results](../related_baselines_20261117/course_runtime/hifusion_matched_image_results.json) · [course_runtime/hifusion_matched_pixel_results](../related_baselines_20261117/course_runtime/hifusion_matched_pixel_results.json) · [course_runtime/subspace_tai_results](../related_baselines_20261117/course_runtime/subspace_tai_results.json) · [course_runtime/anomalydino_native_image_results](../related_baselines_20261117/course_runtime/anomalydino_native_image_results.json) · [course_runtime/anomalydino_native_pixel_results](../related_baselines_20261117/course_runtime/anomalydino_native_pixel_results.json) · [course_runtime/winclip_native_course_results](../related_baselines_20261117/course_runtime/winclip_native_course_results.json) · [course_runtime/dac_course_results](../related_baselines_20261117/course_runtime/dac_course_results.json) · [course_runtime/template_course_results](../related_baselines_20261117/course_runtime/template_course_results.json) · [course_runtime/winclip_course_results](../related_baselines_20261117/course_runtime/winclip_course_results.json)

## VisA 课程六类

### Image AUROC

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 96.21 ± 0.66 | **97.20 ± 0.10** | 97.21 ± 0.26 | 97.63 ± 0.02 |
| SubspaceAD | **97.03 ± 0.37** | 97.19 ± 0.16 | **97.50 ± 0.12** | **97.68 ± 0.13** |
| AnomalyDINO | 94.55 ± 0.90 | 96.20 ± 0.37 | 96.51 ± 0.16 | 96.97 ± 0.18 |
| WinCLIP (native crop) | 91.78 ± 0.18 | 92.71 ± 0.45 | 93.38 ± 0.29 | 93.82 ± 0.26 |
| D&C + PatchCore | 79.76 ± 2.19 | 83.23 ± 0.97 | 85.49 ± 1.63 | 87.32 ± 0.11 |
| Template Difference | 61.36 ± 0.58 | 62.79 ± 1.01 | 62.71 ± 1.91 | 64.38 ± 0.84 |
| WinCLIP (square adaptation) | 90.17 ± 0.52 | 91.83 ± 0.53 | 92.62 ± 0.15 | 92.62 ± 0.14 |

### Pixel AUROC

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 98.46 ± 0.10 | 98.66 ± 0.02 | 98.76 ± 0.04 | 98.84 ± 0.01 |
| SubspaceAD | **98.54 ± 0.11** | **98.71 ± 0.02** | **98.83 ± 0.02** | **98.87 ± 0.01** |
| AnomalyDINO | 97.67 ± 0.14 | 97.95 ± 0.04 | 98.08 ± 0.04 | 98.20 ± 0.01 |
| WinCLIP (native crop) | 94.44 ± 0.13 | 94.58 ± 0.05 | 94.69 ± 0.05 | 94.72 ± 0.03 |
| D&C + PatchCore | 94.91 ± 0.36 | 95.62 ± 0.02 | 96.10 ± 0.10 | 96.41 ± 0.09 |
| Template Difference | 77.74 ± 0.90 | 78.45 ± 0.89 | 78.63 ± 0.57 | 78.84 ± 0.39 |
| WinCLIP (square adaptation) | 96.49 ± 0.12 | 96.67 ± 0.02 | 96.83 ± 0.05 | 96.89 ± 0.08 |

### Pixel AP

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | **49.82 ± 2.21** | **52.66 ± 0.70** | **53.90 ± 0.55** | **54.72 ± 0.37** |
| SubspaceAD | 42.59 ± 2.46 | 44.96 ± 2.20 | 46.83 ± 0.37 | 47.17 ± 0.86 |
| AnomalyDINO | 43.02 ± 1.84 | 46.19 ± 0.48 | 46.87 ± 0.60 | 47.91 ± 0.25 |
| WinCLIP (native crop) | 26.39 ± 0.74 | 27.19 ± 0.28 | 27.60 ± 0.93 | 27.95 ± 0.49 |
| D&C + PatchCore | 32.02 ± 2.54 | 36.22 ± 0.57 | 39.00 ± 0.65 | 41.64 ± 0.42 |
| Template Difference | 6.30 ± 0.95 | 9.26 ± 0.35 | 11.12 ± 0.58 | 12.90 ± 0.27 |
| WinCLIP (square adaptation) | 26.11 ± 0.59 | 27.00 ± 0.16 | 27.76 ± 0.89 | 28.16 ± 0.49 |

### AUPRO@0.30

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 96.57 ± 0.33 | 96.79 ± 0.17 | 96.86 ± 0.12 | 96.96 ± 0.04 |
| SubspaceAD | **97.45 ± 0.15** | **97.55 ± 0.07** | **97.71 ± 0.05** | **97.74 ± 0.02** |
| AnomalyDINO | 95.07 ± 0.17 | 95.41 ± 0.12 | 95.54 ± 0.04 | 95.70 ± 0.09 |
| WinCLIP (native crop) | 86.25 ± 0.18 | 86.70 ± 0.53 | 87.03 ± 0.41 | 86.99 ± 0.26 |
| D&C + PatchCore | 83.47 ± 1.33 | 85.06 ± 0.28 | 86.82 ± 0.43 | 88.07 ± 0.17 |
| Template Difference | 48.01 ± 1.78 | 49.09 ± 0.81 | 48.77 ± 1.01 | 47.52 ± 0.59 |
| WinCLIP (square adaptation) | 83.65 ± 0.19 | 84.34 ± 0.33 | 84.50 ± 0.25 | 84.31 ± 0.20 |

结果文件：[course_runtime/hifusion_matched_image_results](../related_baselines_20261117/course_runtime/hifusion_matched_image_results.json) · [course_runtime/hifusion_matched_pixel_results](../related_baselines_20261117/course_runtime/hifusion_matched_pixel_results.json) · [course_runtime/subspace_tai_results](../related_baselines_20261117/course_runtime/subspace_tai_results.json) · [course_runtime/anomalydino_native_image_results](../related_baselines_20261117/course_runtime/anomalydino_native_image_results.json) · [course_runtime/anomalydino_native_pixel_results](../related_baselines_20261117/course_runtime/anomalydino_native_pixel_results.json) · [course_runtime/winclip_native_course_results](../related_baselines_20261117/course_runtime/winclip_native_course_results.json) · [course_runtime/dac_course_results](../related_baselines_20261117/course_runtime/dac_course_results.json) · [course_runtime/template_course_results](../related_baselines_20261117/course_runtime/template_course_results.json) · [course_runtime/winclip_course_results](../related_baselines_20261117/course_runtime/winclip_course_results.json)

## MVTec AD 15 类

### Image AUROC

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | **95.70 ± 0.44** | 96.45 ± 0.39 | 97.58 ± 0.17 | 98.05 ± 0.11 |
| AnomalyDINO | 95.64 ± 0.42 | **96.63 ± 0.44** | **97.59 ± 0.23** | **98.05 ± 0.05** |
| WinCLIP (native crop) | 93.67 ± 0.40 | 94.11 ± 0.72 | 95.36 ± 0.36 | 95.73 ± 0.19 |
| Template Difference | 63.72 ± 1.36 | 65.84 ± 2.21 | 65.89 ± 3.24 | 66.80 ± 2.39 |
| CNN Whole (4-shot control) | — | — | 91.12 ± 0.21 | — |
| CNN LoFusion (4-shot control) | — | — | 91.94 ± 0.05 | — |
| CNN HiFusion (4-shot control) | — | — | 91.93 ± 0.10 | — |
| DINOv2 Whole (4-shot control) | — | — | 97.29 ± 0.34 | — |
| DINOv2 LoFusion (4-shot control) | — | — | 97.54 ± 0.20 | — |

### Pixel AUROC

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 82.18 ± 0.06 | 82.33 ± 0.03 | 82.57 ± 0.02 | 82.69 ± 0.03 |
| AnomalyDINO | 80.77 ± 0.08 | 80.96 ± 0.04 | 81.21 ± 0.02 | 81.36 ± 0.01 |
| WinCLIP (native crop) | **93.88 ± 0.08** | **94.10 ± 0.15** | 94.56 ± 0.09 | **94.81 ± 0.02** |
| Template Difference | 76.46 ± 0.85 | 77.15 ± 0.70 | 78.98 ± 0.18 | 79.62 ± 0.35 |
| CNN Whole (4-shot control) | — | — | 96.02 ± 0.04 | — |
| CNN LoFusion (4-shot control) | — | — | 96.14 ± 0.08 | — |
| CNN HiFusion (4-shot control) | — | — | **96.22 ± 0.06** | — |
| DINOv2 Whole (4-shot control) | — | — | 82.44 ± 0.03 | — |
| DINOv2 LoFusion (4-shot control) | — | — | 82.52 ± 0.03 | — |

### Pixel AP

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | **51.78 ± 0.18** | **52.15 ± 0.43** | 53.48 ± 0.16 | **53.98 ± 0.20** |
| AnomalyDINO | 46.30 ± 0.30 | 46.82 ± 0.37 | 48.04 ± 0.20 | 48.71 ± 0.18 |
| WinCLIP (native crop) | 39.90 ± 0.48 | 40.50 ± 1.25 | 42.21 ± 0.18 | 43.11 ± 0.11 |
| Template Difference | 15.48 ± 0.60 | 16.37 ± 1.04 | 17.70 ± 0.34 | 18.66 ± 0.24 |
| CNN Whole (4-shot control) | — | — | 54.81 ± 0.38 | — |
| CNN LoFusion (4-shot control) | — | — | 56.14 ± 0.65 | — |
| CNN HiFusion (4-shot control) | — | — | **56.66 ± 0.65** | — |
| DINOv2 Whole (4-shot control) | — | — | 49.22 ± 0.07 | — |
| DINOv2 LoFusion (4-shot control) | — | — | 53.22 ± 0.23 | — |

### AUPRO@0.30

| 方法 | 1-shot | 2-shot | 4-shot | 8-shot |
|---|---:|---:|---:|---:|
| HiFusion (DINOv2) | 72.49 ± 0.12 | 72.76 ± 0.05 | 73.20 ± 0.06 | 73.39 ± 0.03 |
| AnomalyDINO | 71.02 ± 0.13 | 71.40 ± 0.09 | 71.88 ± 0.07 | 72.13 ± 0.02 |
| WinCLIP (native crop) | **84.76 ± 0.11** | **85.14 ± 0.31** | 85.79 ± 0.05 | **86.19 ± 0.10** |
| Template Difference | 48.48 ± 0.69 | 50.18 ± 1.44 | 53.20 ± 0.62 | 55.04 ± 0.39 |
| CNN Whole (4-shot control) | — | — | 88.92 ± 0.14 | — |
| CNN LoFusion (4-shot control) | — | — | 90.02 ± 0.18 | — |
| CNN HiFusion (4-shot control) | — | — | **90.16 ± 0.14** | — |
| DINOv2 Whole (4-shot control) | — | — | 72.48 ± 0.09 | — |
| DINOv2 LoFusion (4-shot control) | — | — | 73.06 ± 0.09 | — |

结果文件：[mvtec_course_20261118/hifusion_image_results](../mvtec_course_20261118/hifusion_image_results.json) · [mvtec_course_20261118/hifusion_pixel_results](../mvtec_course_20261118/hifusion_pixel_results.json) · [mvtec_course_20261118/anomalydino_native_image_results](../mvtec_course_20261118/anomalydino_native_image_results.json) · [mvtec_course_20261118/anomalydino_native_pixel_results](../mvtec_course_20261118/anomalydino_native_pixel_results.json) · [mvtec_course_20261118/winclip_native_results](../mvtec_course_20261118/winclip_native_results.json) · [mvtec_course_20261118/template_results](../mvtec_course_20261118/template_results.json) · [patchcore_style_metrics/results](../mvtec_crop_retrieval_20261118/patchcore_style_metrics/results.json) · [dino_cached_metrics/results](../mvtec_crop_retrieval_20261118/dino_cached_metrics/results.json)

MVTec 的 CNN 和 DINOv2 三臂补实验只覆盖 K=4。CNN 为 WideResNet-50-2 欧氏检索的自定义实现。原生 AnomalyDINO 在 MVTec 的 8 个类别×种子×shot 单元触发像素直方图精度复核。表中排名来自未舍入均值；它不表示差异显著。HiAD 尚缺完整结果。
