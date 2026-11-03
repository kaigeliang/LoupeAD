# Δ-Memory：跨层差分记忆小试

**方案及解释边界。** 用户在2026-11-02接受五臂小试；当前执行状态只维护在[TASKPLAN](../../../TASKPLAN.md)。本页集中公式、冻结协议、结果和复现，不重启已停止的BNM。所有样本均为已曝光development，不能称独立确认。方法名是工作名称，不代表新颖性已成立。

## 固定方法与五臂

正常参考及query的DINOv2-S/14第6、12层单位特征记为`mid, deep`。构造同patch的`delta = deep - mid`，不再次单位化。正常delta组成完整记忆库；`d_delta = min_j ||delta_q - delta_j||² / 8`。候选`delta_mean = (d_official + d_delta)/2`，两分支分别检索。除8只对齐理论[0,2]范围，不是正常分布校准。

五臂顺序固定为：`official`、`independent_mean`、`delta_only`、`delta_mean`、`shuffled_delta_mean`。前两臂逐值复用[BNM受控小试](../bnm_pilot_v1/README.md)；第四臂为唯一候选。第五臂使用`delta_Q = deep - mid[:,perm]*sign`，Q为同一个固定正交signed permutation，生成seed=20261103，对全部query/reference/class/reference-seed统一使用。显式数组及canonical SHA写入[协议](protocol.json)。它保留每层自身的距离与patch身份，只改变跨层通道对应；不是打乱参考token，也不代表随机化显著性检验。

同一参考下，差分距离包含`-2<e12,e6>`交叉项，故不同于两个标量距离的均值。共向变化可以抵消正常变化，也可能抵消真实缺陷。单位特征差不等于原始Transformer block更新；不能据表现变化就断言深层抹除了缺陷。相关工作已有[FBFT](https://arxiv.org/html/2407.04092v1)的层间预测，不声称首次利用层间关系。

## 数据、计算与评价

- 完全继承原两类capsules/cashew、K4、seeds0/1/2：每类32正常＋32异常test原图，20正常demo calibration；共128测试、40cal、24不同参考来源。旋转、mask、resize和postprocessing均继承原缓存。
- cal20仅产生每方法/类别/seed的q95图像阈值，不用于拟合差分、权重或Q。零额外normal-fit、零新encoder forward、零训练；不读取RGB或GT生成预测。
- 原features/banks/predictions与元数据在独立源run只读。新run复制cohort/feature_manifest/bank_manifest原字节；这些cache路径始终相对于`protocol.source_run`，不是新run。新协议绑定完整父级SHA链；全部blob在推断前验hash。
- 原始层距离仍为cosine对应的L2²/2；新非单位差分必须使用一般平方L2/8，不能误用`1-dot`。FP32全库穷举、TF32关闭，保留first-index ties；负浮点舍入clamp0，无上界截断、无逐图归一化。
- 主指标Image AUROC；所有正常及异常图一起评估native Pixel AUROC/AP。正常GT为零。FPR/FNR/Recall、逐图新增FP/FN和小区域损失一起保留。Query-normal像素阈值仅为诊断oracle，不是部署指标。像素直方图/精确子集核验沿用冻结BNM评价原语。
- 候选对其余四臂做2000次class×label分层的原图配对bootstrap，同原图在所有方法与三个参考组共用权重。Image AUROC报告95%及四比较校正98.75%区间；FPR/FNR为边际95%区间。参考组不是独立图像样本。
- 方向性排序收益需对official和independent_mean的调整后区间下界均大于零；坐标配对机制还需胜Q臂，仅支持坐标对应有用。必须披露误报、漏检和定位代价。只胜BNM或点估计更高不算已确认增益。固定五臂结束即停止，不扫层、Q种子、权重或替换cohort。

## 复现入口

- [producer](../../../scripts/research/run_delta_memory.py)：父缓存核验、五臂预测、baseline逐值重放及封存；`selftest`比较FP64直接距离、Q距离不变性、tie及零差分。
- [evaluator](../../../scripts/research/evaluate_delta_memory.py)：绑定自身和未修改的`evaluate_bnm.py`，显式使用第3索引候选，对四对照计算统计。先封存核验，再解码GT。
- [independent auditor](../../../scripts/research/audit_delta_memory.py)：独立FP64完整bank计算固定8个kept token/record，并重算全部图像分数、两baseline地图与元数据。
- [independent metrics audit](../../../scripts/research/audit_delta_metrics.py)：不导入producer/evaluator，以保存逐图分数独立重算q95、AUROC/AP/FPR/FNR、原图索引bootstrap及旧两臂结果一致性。新像素指标不称第二套独立重算。

在包含固定source、protocol以及父缓存路径的服务器独立run根执行：

```sh
python source/run_delta_memory.py selftest
python source/evaluate_delta_memory.py --selftest
python source/run_delta_memory.py infer --protocol protocol.json --run .
python source/audit_delta_memory.py --run . --source-run PARENT_RUN --output audit_matching --budget-seconds 1200
python source/evaluate_delta_memory.py --run-root . --protocol protocol.json --output evaluation
python source/audit_delta_metrics.py --run-root . --output audit_metrics
```

协议在运行前提交；结果与失败日志追加保存，不覆写原BNM或本轮已封存文件。完整五臂结果及核验范围见下文。

## 实测结果与决定

**COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED；固定配方不晋级。** [判定回执](decision.json)按原协议作结论：四项Image AUROC的调整后区间全部跨零，未建立对官方、独立平均或Q对照的优势。保留正常误报与漏检的取舍，不扫层、权重、Q种子，不扩大矩阵。此结论不等于证明所有跨层差分无效。

下表为两类等权macro、再跨三个参考组平均；Image AUROC的±为参考组间sample std。全部单位%。官方分数为本项目原受控小试的实测缓存复用，不是论文总表；本轮没有第二次encoder复现。

| 方法 | Image AUROC ↑ | Pixel AUROC ↑ | Pixel AP ↑* | 正常FPR ↓ | 异常召回 ↑ |
|---|---:|---:|---:|---:|---:|
| 官方AnomalyDINO（原受控复现） | 96.18 ± 0.71 | 96.09 | 46.84 | 2.08 | 73.44 |
| 双层独立平均 | 97.12 ± 0.42 | 95.87 | 47.46 | 7.81 | 83.85 |
| 纯Δ记忆 | 95.64 ± 0.29 | 95.63 | 44.53 | 4.17 | 76.56 |
| Δ融合（候选） | 96.27 ± 0.45 | 96.11 | 47.28 | 2.08 | 75.52 |
| 固定Q对照融合 | 96.13 ± 0.35 | 96.07 | 47.20 | 2.08 | 76.04 |

*Pixel指标使用冻结直方图近似，包含所有正常及异常图。唯一数值flag见下文；它位于纯Δ对照的精确子集AP，不影响精确Image AUROC。

### 配对不确定性与正常代价

| Δ融合减去对照 | Image AUROC差（pp） | 95%区间（pp） | 四比较98.75%区间（pp） |
|---|---:|---:|---:|
| 官方AnomalyDINO（原受控复现） | +0.0977 | [-0.326, +0.521] | [-0.488, +0.716] |
| 双层独立平均 | -0.8464 | [-2.426, +0.439] | [-2.962, +0.798] |
| 纯Δ记忆 | +0.6348 | [-0.700, +2.019] | [-1.107, +2.686] |
| 固定Q对照融合 | +0.1465 | [-0.195, +0.489] | [-0.309, +0.602] |

- **对官方：**192次重复seed正常判断的FP都是4；异常FN从51降到47，具体是救回5次、增加1次。正常误报决策没有新增或移除。AUROC仅+0.0977pp，不能称已确认增益。
- **对独立平均：**FP从15降到4，FN从31增到47（救回1次、增加17次）。ΔFPR −5.729pp，边际95%CI[−9.896,−2.083]；ΔFNR +8.333pp，CI[+4.167,+13.542]。这是降低误报同时漏掉更多异常的取舍。Pixel AP亦略低于独立平均，不能无条件推荐替换。
- **对固定Q：**AUROC仅+0.1465pp且区间跨零；同样4FP，FN为47对46。尚无证据把收益归因于原始跨层通道对应，更不能宣称正常噪声被抵消。

上述192次判断分别来自64张正常或异常原图×3参考组，不是192张独立图；bootstrap以原图为单位。cal20阈值属于demo操作点，不是总体5%FPR保证。

### 类别与小区域

| 类别 | 方法 | Image AUROC（%） | FP / 96 | FN / 96 |
|---|---|---:|---:|---:|
| capsules | 官方AnomalyDINO（原受控复现） | 98.2096 | 4 | 11 |
| capsules | 双层独立平均 | 98.2422 | 14 | 3 |
| capsules | 纯Δ记忆 | 96.9076 | 7 | 16 |
| capsules | Δ融合（候选） | 98.1771 | 4 | 12 |
| capsules | 固定Q对照融合 | 98.2096 | 4 | 11 |
| cashew | 官方AnomalyDINO（原受控复现） | 94.1406 | 0 | 40 |
| cashew | 双层独立平均 | 95.9961 | 1 | 28 |
| cashew | 纯Δ记忆 | 94.3685 | 1 | 29 |
| cashew | Δ融合（候选） | 94.3685 | 0 | 35 |
| cashew | 固定Q对照融合 | 94.0430 | 0 | 35 |

capsules候选略退，整图救回主要来自cashew，不能描述成两类一致改善。Query-normal像素oracle下，小区域命中官方109/162、独立平均122/162、纯Δ113/162、Δ融合112/162、Q110/162；同时要求图像报警的joint命中分别58、106、72、63、64。相对官方候选小区域增4失1，joint增6失1；相对独立平均小区域增2失12，joint增1失44。162为54个物理GT组件×3参考组重复；oracle使用query normals，非部署定位能力或新增独立病例。

### 核验、数值标记与成本

- [匹配审核](audit_matching/compactreceipt.json)：360特征文件、6bank、192reference blocks、504旧及504新prediction的身份/哈希核对；4032固定kept token以FP64完整bank核对，最大距离误差4.9893e−7。2520图像分数全部独立重算，误差0；两个旧臂的1008完整grid和1008score核对误差0。1个Δ索引与FP64 argmin不同，objective excess7.3931e−8，按预定近tie容差通过。并非独立重算每个token的最近邻。
- [独立图像统计审核](audit_metrics/receipt.json)：7325项检查通过、最大误差4.44e−16，覆盖q95、strict报警、AUROC/AP/FPR/FNR、配对bootstrap及旧两臂12组指标。旧图像指标完全一致，像素AP尾数在2e−12容差内一致。[分数链检查](score_lineage.json)把全部1920query＋600cal分数与504个封存NPZ逐值连接，误差0。
- **数值状态FLAGGED_DISCLOSED：**[numeric检查](evaluation/numeric_checks.json)及[numeric复核](numeric_review.json)共120项比较，仅`capsules/seed0/delta_only`的固定1正常＋1异常子集Pixel AP误差0.001098034（0.109803pp）超过预设0.001标记线；exact AP0.451760776，131072-bin AP0.450662742。保留原输出、未改变bins/阈值以取消flag。候选Δ融合的最大同类AP误差0.000128965，未flag；所有双hist比较未flag。这些敏感性检查不构成全数据误差上界，新像素指标也不是第二套独立精确复算。
- [运行回执](execution.json)：零新encoder、零训练；共享RTX A6000，两次新检索合计16.51秒，producer GPU阶段含I/O35.66秒、峰值263,131,136bytes（约251MiB）。完整producer进程含输入校验43.56秒，匹配审核264.69秒，评价405.50秒，独立指标审核0.62秒。它们是缓存计算/共享运行时间，不是方法完整推理延迟或对官方的速度优势。
- 科学实现冻结于`870421a`，补充独立指标审计于`7835642`。预测生成、独立匹配PASS、GT评价依次执行；未发生模型重试或参数变更。原BNM源码、协议、结果字节保持。
