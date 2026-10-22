# D043：A–F六类三个seed有限筛选结果

固定矩阵已执行；结论限于六类已暴露development及预定合成光照/平移。backbone冻结，仅C训练轻量head；100 target-normal IDs/类（50fit/50threshold），未扩K或正常池。工程替换目标与课程完成要求分列，旧负结果保持。

**方向判断与强基线比较见 [RUN_CONCLUSION.md](RUN_CONCLUSION.md)。A的空间收益最明显，但相对AD-P仍多6个FP，亮光FPR也更高，尚不能无代价替换。**

## Clean结果与成本

六类macro后取三个seed均值；FP/FN为三个seed在同一960图上的重复决策之和。AD为原生AD_B1同50-normal阈值，不能与P1/P2的100-normal阈值或D040的AD-P混用。

| 方向/臂 | I-AUROC % | I-AP % | Recall % | macro FPR % | FP/FN | Pixel AP % | small GT hit % | latency ms | bank MiB |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| baseline/AD | 95.582 | 97.378 | 79.167 | 7.907 | 82/375 | 48.650 | 42.541 | 86.47 | 48.00 |
| prior control/AD_P | 96.025 | 97.614 | 79.611 | 5.407 | 57/367 | 48.650 | 42.541 | 未单测 | 48.00 |
| A/Amulti | 96.549 | 97.939 | 85.278 | 5.870 | 63/265 | 53.111 | 51.604 | 173.21 | 156.00 |
| A control/A672 | 95.998 | 97.559 | 82.333 | 6.000 | 64/318 | 53.013 | 48.708 | 127.77 | 108.00 |
| A control/Ainterp | 95.848 | 97.591 | 80.500 | 7.259 | 75/351 | 50.124 | 44.345 | 80.58 | 48.00 |
| B/Bmask | 95.297 | 97.188 | 76.778 | 5.852 | 63/418 | 47.456 | 38.475 | 79.82 | 18.16 |
| B control/Bdilate | 95.591 | 97.373 | 79.056 | 7.407 | 77/377 | 48.374 | 41.876 | 82.68 | 24.44 |
| C cutpaste/Ccutpaste | 95.294 | 97.220 | 80.333 | 5.241 | 57/354 | 51.280 | 38.176 | 79.75 | 48.00 |
| C scar/Cscar | 94.075 | 96.209 | 69.889 | 4.481 | 49/542 | 46.562 | 24.996 | 85.55 | 48.00 |
| C shuffled/Cshuffle | 81.232 | 87.878 | 47.889 | 4.185 | 44/938 | 24.131 | 18.389 | 81.86 | 48.00 |
| D/E_mean | 97.209 | 98.403 | 82.722 | 4.167 | 45/311 | 48.650 | 42.541 | 231.59 | 48.00 |
| D control/E_soft | 96.949 | 98.146 | 79.889 | 3.389 | 38/362 | 48.650 | 42.541 | 230.18 | 48.00 |
| D control/E_max | 96.725 | 97.980 | 78.667 | 3.500 | 39/384 | 48.650 | 42.541 | 229.76 | 48.00 |
| E50/E50 | 95.571 | 97.383 | 79.611 | 7.944 | 82/367 | 48.672 | 42.614 | 78.77 | 24.00 |
| E25/E25 | 95.528 | 97.364 | 79.222 | 7.741 | 81/374 | 48.765 | 42.304 | 78.15 | 12.00 |
| E random50/Erandom | 95.479 | 97.341 | 79.056 | 5.667 | 60/377 | 48.220 | 40.803 | 80.81 | 24.00 |

补齐的预定AD-B2控制：AUROC95.736%、Recall78.000%、macro FPR4.704%，FP/FN49/396，联合TP1340；其地图/pixel指标与AD相同，延迟未单独测量，bank48MiB。额外72组CPU回放见ad_b2_control.csv，原21臂冻结结果不改。

small GT hit为原始GT组件≤196等效448像素的宽松任意像素命中；不是完整定位。像素operating阈值也由共同50 threshold normals确定，不能与旧100-normal像素阈值直接比较命中数。完整SD、各seed/类别、AUPRO、覆盖与联合TP见macro.json/per_class.csv。

## 固定clean阈值的鲁棒性

| 臂 | dim FPR / Recall % | bright FPR / Recall % | shift FPR / Recall % | worst class×seed FPR % |
|---|---:|---:|---:|---:|
| AD | 7.74 / 79.06 | 14.91 / 78.78 | 11.41 / 79.94 | 74.00 |
| AD_P | 5.15 / 79.44 | 6.19 / 77.83 | 6.35 / 79.94 | 18.00 |
| Amulti | 5.54 / 85.33 | 16.37 / 85.06 | 7.93 / 85.78 | 62.00 |
| Bmask | 6.39 / 76.61 | 11.69 / 76.33 | 10.35 / 78.67 | 32.00 |
| Bdilate | 8.54 / 78.89 | 15.91 / 78.94 | 12.11 / 79.61 | 72.00 |
| Ccutpaste | 5.46 / 79.89 | 8.35 / 77.72 | 6.85 / 81.22 | 26.00 |
| Cscar | 4.50 / 70.00 | 8.39 / 68.11 | 5.63 / 70.61 | 42.00 |
| E_mean | 3.17 / 82.11 | 5.33 / 79.56 | 4.44 / 83.67 | 24.00 |
| E50 | 7.81 / 79.17 | 15.52 / 78.89 | 11.31 / 80.17 | 76.00 |
| E25 | 7.57 / 78.94 | 15.41 / 78.06 | 10.80 / 79.89 | 70.00 |
| Erandom | 6.02 / 78.89 | 11.59 / 77.72 | 8.26 / 80.44 | 60.00 |

局部最大值强对照AD-B2的dim/bright/shift FPR分别为4.43/3.87/5.11%，Recall为77.78/74.50/77.56%；图仅展示主臂子集，完整强对照与配对区间另表。

![robustness](figures/robustness.png)

完整clean→error flips见stress_flips.csv；paired_deltas.csv给同图共享重采样的条件区间。真实视角/自然背景变化、未见类别泛化及另外六类尚未评价。合成平移裁切GT已单列，不能将不可见部分计为检测恢复。

## F：三态决策与复核代价

| condition / expert, delta0.5 | coverage % | accepted error risk % | random risk@same coverage % | auto NG FP | auto OK FN | uncertain normal/anomaly |
|---|---:|---:|---:|---:|---:|---|
| clean/AD | 87.71 | 11.48 | 15.87 | 44 | 246 | 106/248 |
| clean/E_mean | 92.88 | 9.76 | 12.45 | 19 | 242 | 64/141 |
| dim_070/AD | 87.60 | 11.53 | 15.89 | 40 | 251 | 115/242 |
| dim_070/E_mean | 93.37 | 9.89 | 12.27 | 18 | 248 | 43/148 |
| bright_130/AD | 85.90 | 13.95 | 18.55 | 86 | 259 | 165/241 |
| bright_130/E_mean | 90.03 | 12.11 | 15.35 | 27 | 287 | 131/156 |
| shift_12_m8/AD | 88.09 | 11.86 | 16.44 | 58 | 243 | 124/219 |
| shift_12_m8/E_mean | 92.40 | 9.17 | 11.72 | 27 | 217 | 72/147 |

![risk coverage](figures/risk_coverage.png)

UNCERTAIN不是TP，也不默认由人工正确解决。delta=0/.25/.5/1全部预定结果见selective.csv；未根据测试曲线挑delta。随机对照仅以label-blind固定hash匹配实际accepted数量，是cohort匹配诊断，不是部署策略。

## 成本、精度和证据边界

- 18个bank的50% coreset构建总时间24.45s；构建阶段单进程allocated峰值8464.1MiB。压缩的临时显存/一次性开销不等于部署bank大小。
- C共54个head，每个24705参数、200更新，总10800更新，head训练时间合计27.67s；synthetic生成/encoder时间另列在feature metadata，不隐入“训练免费”。每个seed仅4原始normal来源。
- 预测/合成阶段新DINO image forward 8880，新AC image forward 2880；fresh成本测试另有DINO2880、AC600次（含warmup），不将这些额外计算隐去。GPU资源/其他PID记录于运行回执。batch1 fresh8图/类/seed、2 warmup，分开实测单模型和双模型；峰值排除CUDA context和其他进程。
- F复用底层模型成本，额外CPU三态dispatch实测平均10.759µs/图；不含人工复核时间，复核负担由uncertain数量单列。
- 共有1512组class×seed×condition×arm指标。nested65536/131072敏感性及确定性normal+anomaly exact子集检查，31个独立地图配置使用全量exact替换（地图别名复用相同精确值）；敏感性不是形式误差上界。
- 独立复核32760个旧分数、13320份raw预测、54head来源/更新及全部拒判计数通过；旧输入和新feature内容重新核对。k-center全部indices及嵌套关系已查，greedy前16步独立复算。
- 所有参数、合成生成器、normal阈值和扰动先冻结；分数全部导出后才统一评价真实GT。bootstrap条件于这些冻结选择，不覆盖A–F探索/选择偏差，三个seed不是独立图像扩样。
- A672由448 canonical RGB放大，测试的是更密patch网格，不声称恢复原图细节。B沿用原版PCA实现，不能由一个过滤结果否定所有分割方法。C的两种synthetic及shuffle均保留，synthetic验证不能替代real迁移。
- D本轮复用E-mean不改变D040原E-soft主候选未达标的历史；所有融合地图仍为AD。F风险下降必须同时看coverage、异常拒判量和人工负担。

![efficiency](figures/efficiency.png)

效率图AUROC纵轴局部放大，所有压缩点差值不足0.11pp；区间跨0，不能视觉夸大差异。计时有其他GPU训练并发，小幅延迟差仅是本环境观察，不能据此声称C head有额外加速。鲁棒性图error bars为三个reference seed的sample SD。

补充核验见numeric_audit.json（含6次额外AC oracle forward）、visibility_audit.json及visible_anomaly_metrics.csv。固定synthetic样例显示PCA proxy可包括背景/边界，见synthetic_visual_receipt.json；生成器未据结果改变。

## 文件与复现

- execution_protocol.json、input_audit.json、score_receipt.json：先冻结的方案、输入与预测。
- per_class.csv、macro.json、paired_deltas.csv、stress_flips.csv、selective.csv：完整主结果、条件区间和拒判。
- benchmark_*.csv、cost_summary.json：fresh实测成本；原始bank/head/feature位于runs/course_p3_af_v1。
- independent_verification.json、evaluation_receipt.json：数值/计数/来源复核。
- selected_cases.json、gallery_receipt.json、figures/cases_*.png：固定诊断案例；视觉审阅状态另见visual_review_receipt.json，渲染不等于已审阅。

服务器复现先读docs/P3_AF_EXECUTION.md及固定执行协议。已有产物不得覆写；本结果不是最终报告、公开发布、课程提交或独立泛化确认。
