# Δ-Memory：尺度与聚合设置小试

状态：**COMPLETE_VERIFIED / SMALL_POINT_GAIN_UNCONFIRMED**。九臂完成，修正版主候选Image AUROC **96.3216%**，原版 **96.2728%**，仅提高 **0.0488个百分点**；正常FP均4/192，FN47→46。五项调整后AUROC区间均跨零。没有发现实现错误，这两项预定设置修正未带来明显提升；保留微小正向点值及取舍，不将其说成已证实的大增益。

用户2026-11-02追问设定能否改善收益后另立本轮，科学冻结 `558276f23593b4377ce1adf0d43af6e7260ff5a7`。未回写[原版结果](../delta_memory_pilot_v1/README.md)或原冻结结论；本轮仍是历史development两类128图，未用测试标签挑权重或最佳配置。

## 要检验的问题

原版没有发现实现错误。`Δ=unit(z12)−unit(z6)` 的距离除以8可保证理论范围与末层距离一致，但理论范围不代表正常分数尺度相同。另一个选择是先融合热图再取 top1%：不同分支的高分位置不一致时，它与先取各分支 top1% 再融合不同。这两个选择都可能抑制异常或正常噪声，不能预设修改后有收益。

记 `D=min ||deep_q−deep_r||²/2`，`M=min ||mid_q−mid_r||²/2`，`A=min ||Δ_q−Δ_r||²/8`，`Q` 为原版固定通道置换/符号对照；四分支各自独立检索。`T` 是原官方完整grid上top floor(1%)均值，mask外为零。原始距离图全部复用封存预测，不重编码。

## 冻结设计

每类/seed仅用原来4张参考图的0°缓存，沿用官方PCA前景mask。原图等权：`μ_f = mean_i mean_p f_ip`，`v_f = mean_i mean_p ||f_ip−μ_f||²`。取 `α_A=4v_D/v_A`、`α_Q=4v_D/v_Q`、`α_M=v_D/v_M`；非有限或≤1e−12的方差直接失败。全程不使用cal20、query正常或异常估计尺度。这里匹配的是参考特征边际平均两两距离，不是最近邻尾部分布；4张参考图的估计有限，也不代表K1已有验证。

`B_α(X)=(D+αX)/(1+α)`。以下9臂一次性冻结，不跑权重网格，不按测试结果换主候选：

| 臂 | 像素图 | 图像分数 | 用途 |
|---|---|---|---|
| official | D | T(D) | 复用已验证的官方父产物，逐值保留 |
| independent_mean | (D+M)/2 | T((D+M)/2) | 原强简单对照，逐值保留 |
| delta_mean_v1 | (D+A)/2 | T((D+A)/2) | 原版Δ，逐值保留 |
| delta_late_v1 | (D+A)/2 | (T(D)+T(A))/2 | 单独改变图像聚合 |
| delta_unit_map | (D+4A)/5 | T((D+4A)/5) | 固定单位换算对照 |
| delta_balanced_map | B_αA(A) | T(B_αA(A)) | 单独改变尺度 |
| **delta_balanced_late** | B_αA(A) | (T(D)+αA T(A))/(1+αA) | **预定主候选：两项组合** |
| shuffled_balanced_late | B_αQ(Q) | (T(D)+αQ T(Q))/(1+αQ) | 相同拟合/聚合的机制对照 |
| independent_balanced_late | B_αM(M) | (T(D)+αM T(M))/(1+αM) | 相同拟合/聚合的强简单对照 |

由于top-k均值是凸函数，late原始图像分数不低于early；这对正常图也成立，且demo阈值会重新校准，所以原始分数变大本身不代表AUROC或召回收益。

尺度修正和late fusion本身不作为新颖性主张。`Δ`不是原始残差流更新，差分可能抵消缺陷；单个Q对照不能建立随机化显著性。分支整体乘正数不会改善其单独AUROC，改变的是融合权重。

## 数据、评价与边界

完整机器契约见[protocol.json](protocol.json)。沿用capsules/cashew、K4、seeds0/1/2、每类32正常+32异常query、20正常demo阈值图、固定参考/旋转/PCA/原生后处理；0新encoder、0新GT用于拟合、0新增正常图。cal20只用于逐方法/类/seed `q95(linear)`、严格 `>` 的demo阈值，不能保证样本外5% FPR。

Image AUROC精确计算；Pixel AUROC/AP包含所有正常图（全零mask），131072 bins主值、65536敏感度与固定1N+1A精确子集。图像FPR/FNR、成对增加/减少误报漏检完整报告。组件指标继续使用query正常像素oracle，仅作诊断，不用于选设置或部署。

主候选对official、independent_mean、delta_mean_v1、shuffled_balanced_late、independent_balanced_late共5项预定AUROC比较：2000次按类×标签分层的原图配对bootstrap，同一次抽样跨3参考组及所有臂，报告边际95%和Bonferroni99%区间。另5项固定消融差值只报描述性95%区间。区间条件于固定参考、cal20和已暴露development样本；不把3个seed当独立数据。

评价分开报告：点估计是否提高、误报/召回和像素代价、区间是否支持排序优势、相对同设定Q/双层对照是否还有Δ特有收益。区间跨零不抹去已观察的正向变化，也不支持“已稳定优于”。本轮完成后停止固定矩阵，不根据结果继续追权重、Q种子、层或阈值。

## 执行与核验

运行前绑定源码与父产物SHA，先保存仅参考图拟合回执，再生成并seal全部预测；独立复算参考统计、504份地图/图像分数后才打开GT评价。原版两个run及源码/协议/回执保持字节不变。结果与完整核验见下文；[总回执](closeout.json)绑定源码、封存产物和旧文件保护记录。


## 完整结果

指标单位为%；AUROC的±是3组固定参考的sample SD，不是置信区间。FP/FN分别以192次正常/异常判断计数（各64张原图×3参考组），不是192张独立图像。像素指标包含全部正常图。

| 方法 | Image AUROC ± SD | Pixel AUROC | Pixel AP | FPR | Recall | FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| official | 96.1751 ± 0.7115 | 96.0920 | 46.8427 | 2.0833 | 73.4375 | 4 / 51 |
| independent_mean | 97.1191 ± 0.4229 | 95.8735 | 47.4587 | 7.8125 | 83.8542 | 15 / 31 |
| delta_mean_v1 | 96.2728 ± 0.4537 | 96.1062 | 47.2849 | 2.0833 | 75.5208 | 4 / 47 |
| delta_late_v1 | 96.2565 ± 0.3532 | 96.1062 | 47.2849 | 2.0833 | 75.5208 | 4 / 47 |
| delta_unit_map | 96.3216 ± 0.3793 | 95.9809 | 47.0348 | 1.5625 | 74.4792 | 3 / 49 |
| delta_balanced_map | 96.3053 ± 0.3665 | 96.0519 | 47.3054 | 1.5625 | 75.5208 | 3 / 47 |
| delta_balanced_late | 96.3216 ± 0.1229 | 96.0519 | 47.3054 | 2.0833 | 76.0417 | 4 / 46 |
| shuffled_balanced_late | 96.3379 ± 0.4883 | 96.0398 | 47.1302 | 2.6042 | 77.6042 | 5 / 43 |
| independent_balanced_late | 96.8913 ± 0.2689 | 96.0518 | 47.8514 | 4.1667 | 77.6042 | 8 / 43 |

主候选相对原版：Image AUROC +0.0488pp，Pixel AP +0.0206pp，但Pixel AUROC −0.0543pp；不是定位全面改善。小区域oracle命中112→115/162，图像报警与区域同时命中63→69/162；这些是query正常像素oracle下54个真实组件×3组参考的描述性事件，不能用于部署。

### 主要配对比较

| 主候选减对照 | Image AUROC差（pp） | 99%调整区间（pp） | 救回FN / 新增FN | 移除FP / 新增FP |
|---|---:|---:|---:|---:|
| official | +0.1465 | [-0.9115, +1.2046] | 8 / 3 | 0 / 0 |
| independent_mean | -0.7975 | [-2.7345, +0.7000] | 0 / 15 | 11 / 0 |
| delta_mean_v1 | +0.0488 | [-0.6674, +0.7325] | 3 / 2 | 0 / 0 |
| shuffled_balanced_late | -0.0163 | [-0.6674, +0.6510] | 2 / 5 | 1 / 0 |
| independent_balanced_late | -0.5697 | [-1.9695, +0.4883] | 2 / 5 | 4 / 0 |

FPR/FNR区间为边际95%，见[配对bootstrap](evaluation/paired_bootstrap.json)。相对原始双层平均，主候选FPR少5.7292pp（95%区间[−9.8958,−2.0833]），FNR多7.8125pp（[+3.6458,+12.5000]）；低误报付出了召回代价。相对官方FNR区间上界为数值近零（原始浮点−2.7e−17），按0解释，不能据此宣称严格排除零。

### 设置诊断与结论边界

- 单改尺度Image AUROC +0.0326pp；单改late −0.0163pp；平衡后再late +0.0163pp。五个预定消融差值的描述性95%区间全部跨零。
- 主候选在capsules为98.0794%（原版98.1771%），cashew为94.5638%（原版94.3685%）；类别效果并不一致。
- 主候选相对原版救3、丢2，净少1次漏检，不能写成无代价找回一张独立图片。两者正常报警集合相同。
- 单改尺度移除的一次FP是capsules/Normal/427.JPG、seed0；late又恢复该报警。这是正常图也会受聚合影响的实际例子。
- 同设定Q为96.3379%，略高于主候选；同设定双层平均为96.8913%，原始双层平均97.1191%。未建立Δ坐标配对或抵消机制的额外收益，也不能用一个Q样本证明该机制绝不可能有效。
- α4对照与主候选宏观AUROC恰好相同，但各类排序及FP/FN不同；不据此事后改选主候选。
- 实测主候选跨参考SD较小，但只有3组固定参考，不宣称一般稳定性已获验证。
- 保留原版及本轮微小正向点值，不推荐把修正版当作“大提升”或无条件替换强对照。完成本轮固定矩阵，不追加测试驱动的调参；结论只约束这两个预定调整及当前development子集。

### 参考图拟合的实际系数

| 类别 | seed | αΔ | αQ | αMid |
|---|---:|---:|---:|---:|
| capsules | 0 | 2.336074 | 1.448000 | 0.565395 |
| capsules | 1 | 2.315939 | 1.444253 | 0.560655 |
| capsules | 2 | 2.357432 | 1.447723 | 0.562922 |
| cashew | 0 | 2.529982 | 1.727599 | 0.746018 |
| cashew | 1 | 2.507801 | 1.715223 | 0.739648 |
| cashew | 2 | 2.531883 | 1.739451 | 0.758692 |

系数在预测数组打开前已封存，见[参考拟合](fit.json)、[拟合seal](fit_seal.json)和[执行事件](events.jsonl)。公式只匹配原始0°参考边际离散程度，部署仍检索8旋转全部token；不能称为经过验证的NN尾部校准。

## 审核、成本与复现

- 预测审计：28,944项PASS，24张原始参考的独立中心化方差/PCA mask、504文件×9臂共4,536地图和分数公式；所有地图/分数误差0，统计量最大误差5.56e−16。原三臂逐值保留。见[预测审计](audit_predictions/receipt.json)。
- 指标审计：21,148项PASS，4,536 NPZ分数→3,456 query记录和1,080 cal记录的链路、54组指标、阈值、FP/FN及两组bootstrap对照独立重算；最大误差1.49e−16。见[统计审计](audit_metrics/receipt.json)。像素指标未另用独立实现全量重算。
- 本轮像素数值检查无flag：54组×AUROC/AP的精确子集和双bin共216项敏感度比较均≤0.001。它们不是整体像素误差上界。原版纯Δ对照的一项AP flag原样保留；本轮未改写或消除历史flag。
- CPU producer内部21.37秒（含进程启动23.93秒）、预测审计7.29秒、完整评价715.02秒、指标审计1.69秒；整个流水线751.27秒，0新encoder、0训练、0GPU检索、0新增拟合图。此为缓存重组/评估成本，不是含特征提取的端到端推理速度。重构负值clamp次数0。
- 冻结head的[CPU CI](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/actions/runs/41443457552)通过；本地及服务器3个selftest通过。原版96份受保护源码/产物字节保持。

本次真实命令如下；已封存目录禁止覆盖。复跑需新输出目录，保留父运行缓存与协议所绑定依赖，并核对路径/源哈希；Git含小型回执/指标/manifest，原始NPZ与feature banks保留服务器，未打包成完整课程一键复现包。

```bash
RUN=/data/disk1/home/kgliang033/runs/delta_memory_settings_v1_20261102
PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" "$RUN/source/run_delta_settings.py" infer --protocol "$RUN/protocol.json" --run "$RUN"
"$PY" "$RUN/source/audit_delta_settings.py" --run-root "$RUN" --stage predictions
"$PY" "$RUN/source/evaluate_delta_settings.py" --run-root "$RUN" --protocol "$RUN/protocol.json" --output "$RUN/evaluation"
"$PY" "$RUN/source/audit_delta_settings.py" --run-root "$RUN" --stage metrics
```

所有阶段退出码0，见[流水线回执](pipeline_receipt.json)；输入、封存、日志及失败拒绝设计保持。未修改报告、Overleaf、课程提交或仓库可见性。清理仅移除本任务外置临时目录；冻结父元数据副本因seal引用保留，未复制原始大缓存。
