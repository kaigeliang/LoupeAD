# D046 RHPM：六类三个seed九臂消融

状态：EXECUTION_COMPLETE / NO_GO。全部648个类别级主配置已完成；独立数值与来源复核通过。

协议：K4、seeds17/29/43、冻结DINOv2-S/14、共同448、八旋转、九臂及四条件；每类同50 fit/50 clean threshold，rank49严格>，所有扰动沿用clean阈值。原960图为已暴露development；三seed重复使用同一图像，不是独立样本。

九臂分别检验identity、直接扩库、全图共享、区域留出、均值、宽范围、随机排除、配对方向投影及等秩随机投影。C7不代表NFAD完整复现。

## clean

| Arm | 方法 | I-AUROC% | I-AP% | Recall% | macro FPR% | FP / FN | Pixel AP% | 联合命中 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | AD-P | 96.025 | 97.614 | 79.611 | 5.407 | 57 / 367 | 48.650 | 1318 |
| C1 | AugBank | 96.150 | 97.737 | 79.722 | 5.426 | 55 / 365 | 49.036 | 1311 |
| C2 | Shared | 96.005 | 97.580 | 79.111 | 4.648 | 49 / 376 | 48.523 | 1313 |
| C3 | RHPM | 95.968 | 97.559 | 79.056 | 4.667 | 49 / 377 | 48.538 | 1313 |
| C4 | Mean | 95.964 | 97.560 | 79.722 | 5.000 | 52 / 365 | 48.618 | 1313 |
| C5 | Wide | 95.924 | 97.541 | 79.167 | 4.778 | 50 / 375 | 48.438 | 1314 |
| C6 | Random exclusion | 96.012 | 97.589 | 79.333 | 5.167 | 54 / 372 | 48.536 | 1309 |
| C7 | Paired projection | 95.999 | 97.535 | 79.556 | 6.500 | 69 / 368 | 49.087 | 1300 |
| C8 | Random projection | 96.042 | 97.623 | 80.056 | 5.093 | 54 / 359 | 48.507 | 1318 |

## dim_070

| Arm | 方法 | I-AUROC% | I-AP% | Recall% | macro FPR% | FP / FN | Pixel AP% | 联合命中 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | AD-P | 95.960 | 97.615 | 79.444 | 5.148 | 53 / 370 | 48.625 | 1314 |
| C1 | AugBank | 96.093 | 97.746 | 79.222 | 4.981 | 51 / 374 | 48.969 | 1306 |
| C2 | Shared | 96.000 | 97.605 | 79.000 | 4.611 | 47 / 378 | 48.492 | 1292 |
| C3 | RHPM | 95.949 | 97.583 | 78.778 | 4.704 | 48 / 382 | 48.500 | 1297 |
| C4 | Mean | 96.002 | 97.619 | 79.167 | 5.037 | 52 / 375 | 48.582 | 1297 |
| C5 | Wide | 95.969 | 97.598 | 78.722 | 4.870 | 50 / 383 | 48.418 | 1300 |
| C6 | Random exclusion | 95.969 | 97.583 | 79.278 | 4.648 | 48 / 373 | 48.507 | 1294 |
| C7 | Paired projection | 95.811 | 97.475 | 79.278 | 6.370 | 65 / 373 | 49.040 | 1302 |
| C8 | Random projection | 95.985 | 97.620 | 79.667 | 4.981 | 52 / 366 | 48.468 | 1318 |

## bright_130

| Arm | 方法 | I-AUROC% | I-AP% | Recall% | macro FPR% | FP / FN | Pixel AP% | 联合命中 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | AD-P | 94.638 | 96.665 | 77.833 | 6.185 | 70 / 399 | 46.269 | 1250 |
| C1 | AugBank | 95.341 | 97.260 | 75.444 | 3.759 | 37 / 442 | 47.134 | 1228 |
| C2 | Shared | 95.171 | 97.169 | 74.833 | 4.222 | 43 / 453 | 47.049 | 1210 |
| C3 | RHPM | 95.170 | 97.183 | 75.167 | 4.278 | 43 / 447 | 47.090 | 1223 |
| C4 | Mean | 95.225 | 97.218 | 75.944 | 4.333 | 43 / 433 | 47.159 | 1223 |
| C5 | Wide | 95.122 | 97.175 | 74.778 | 4.611 | 46 / 454 | 47.006 | 1222 |
| C6 | Random exclusion | 95.148 | 97.158 | 75.000 | 4.222 | 43 / 450 | 47.059 | 1216 |
| C7 | Paired projection | 94.464 | 96.548 | 76.556 | 5.944 | 69 / 422 | 47.041 | 1223 |
| C8 | Random projection | 94.649 | 96.665 | 77.778 | 6.019 | 69 / 400 | 46.126 | 1238 |

## shift_12_m8

| Arm | 方法 | I-AUROC% | I-AP% | Recall% | macro FPR% | FP / FN | Pixel AP% | 联合命中 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| C0 | AD-P | 95.205 | 97.140 | 79.944 | 6.352 | 68 / 361 | 48.809 | 1321 |
| C1 | AugBank | 95.272 | 97.177 | 79.556 | 6.481 | 66 / 368 | 49.232 | 1313 |
| C2 | Shared | 95.124 | 97.085 | 79.889 | 6.074 | 66 / 362 | 48.730 | 1308 |
| C3 | RHPM | 95.099 | 97.069 | 79.833 | 6.130 | 65 / 363 | 48.723 | 1318 |
| C4 | Mean | 95.127 | 97.091 | 79.889 | 6.185 | 65 / 362 | 48.818 | 1311 |
| C5 | Wide | 95.037 | 97.036 | 79.500 | 6.630 | 70 / 369 | 48.635 | 1311 |
| C6 | Random exclusion | 95.115 | 97.082 | 80.111 | 6.463 | 70 / 358 | 48.749 | 1313 |
| C7 | Paired projection | 95.275 | 97.080 | 80.333 | 8.481 | 91 / 354 | 49.228 | 1324 |
| C8 | Random projection | 95.218 | 97.139 | 79.944 | 5.963 | 65 / 361 | 48.648 | 1318 |

## 推进门槛

结论：**NO_GO**。未通过项：clean_FN_minus_5pct, clean_AUROC_plus_0.3pp, clean_image_ap_noninferior, clean_pixel_ap_noninferior, clean_joint_tp_noninferior, clean_seed_17, clean_seed_29, clean_seed_43, clean_recall_CI_positive, dim_070_protection, bright_130_protection, shift_12_m8_protection, mechanism_C1_recall, mechanism_C1_FP, mechanism_C1_pixel, mechanism_C1_seeds, mechanism_C2_recall, mechanism_C2_FP, mechanism_C2_seeds。

结果不通过时停止当前固定版本，不扩大曝光范围/块数/normal池、不挑另一个臂改名成功。S2新扰动及384正常审计的状态见gate_receipt.json；未通过门槛时不运行。

## 成本与复核

新参考view前向4544；S0合成query前向144；成本测量前向360。正式S1 query沿用已验证缓存，没有新query前向。
C0端到端p50/p95=42.96/45.86 ms；C3=62.79/72.25 ms，p95比=1.58。采样时发现其他GPU进程=False。计时包含query encoder、mask、匹配和读出，排除RGB磁盘读取；bank预驻留，不代表冷启动或连续独占。

验证：5079输入文件hash；36个identity预检；C0全13320分数重放；1296个float64 NN点、72个投影点及18整图区域选择独立复算；所有39960份raw/retained/audit文件hash。像素评价采用nested histogram和exact subset检查，超阈值自动全量exact；详细修复逐项保留。

## 文件

- `per_class.csv`：648行逐类/seed/condition/arm及定位、FP/FN。
- `macro.json` / `summary.csv`：均值、SD与重复决策计数。
- `paired_deltas.csv`：相对C0/C1/C2的2000次图像成对bootstrap。
- `paired_flips.csv`：救回FN、损失TP、新增FP、纠正FP。
- `gate_receipt.json`：逐项门槛和S2/S3状态。
- `cost_summary.json` / `benchmark.json`：部署耗时与资源快照。
- `synthetic_diagnostics.json.gz`：已知合成干预，仅作机制诊断。
- `independent_verification.json`：独立oracle及产物完整性。

原始距离、近邻索引、各状态排序及区域选择保留在服务器runs/course_p3_rhpm_v1；排序ID前缀按各臂trim比例给出全部保留patch，C3/C4/C5共享区域外排序。没有修改旧冻结结果。

## 解读与可视化

完整判断见[RUN_CONCLUSION.md](RUN_CONCLUSION.md)，实际案例审查见[回执](visual_review_receipt.json)。

![四条件比较](figures/comparison.png)
