# P3 改进方案：正常校准的 global/local image readout

日期：2026-10-22；决策 D034。状态：**DESIGN_ONLY / OUR_HYPOTHESIS / UNVERIFIED**。

建议主线是：复用现有模型的原生 image score 与 anomaly map，以正常样本标准化两路分数，融合后独立校准阈值，检验能否减少“局部已响应、整图仍判正常”的漏检。AC 是最明确的主验证宿主；AD 四 shot/三 seed 检查适用范围；AE/ECC 作为冻结规则后的迁移和负对照。此处 fusion 指**同一模型内的两路读出**，不把 AD 与 AC 合成一个更昂贵的 ensemble。

这是课程改进候选，不是新颖性或效果声明。当前完成了已有 CSV 的 CPU 交叉统计、设计清单和文档；没有实现候选评分、读取服务器原始缓存、启动 GPU、训练或重跑基线。

## 1. 从结果到方案的证据链

### 1.1 正式六类基线

证据 **P3-E01 / OUR_EXPERIMENT / VERIFIED**，来自 [REPORT_READY](../research/outputs/course_p1p2/REPORT_READY.md) 与 [结果解释](../research/outputs/course_p1p2/RESULT_INTERPRETATION.md)。VERIFIED 指已有结果文件支持，并非本轮重跑原始模型。

| common448 | Image AUROC | Pixel AP | FPR | Recall |
|---|---:|---:|---:|---:|
| AD K4，三 seed | 95.58 ± 1.06 | 48.59 ± 0.42 | 6.70 ± 0.27 | 81.22 ± 5.64 |
| AC | 89.13 | 31.26 | 5.33 | 63.67 |
| AE | 84.86 | 9.68 | 4.06 | 45.67 |
| Template + ECC | 69.53 | 17.01 | 3.17 | 19.33 |

单位为百分数，六类等权 macro；±为 AD 三个 reference seeds 的 sample SD。目标正常训练、reference、辅助监督预算不同，不能把表格解释成同信息预算比较。

### 1.2 真正支持 readout 干预的同图证据

证据 **P3-E02 / OUR_EXPERIMENT / VERIFIED**：按 `(configuration, image)` 连接已导出的逐图预测与原始 GT component 表；本轮只读 CPU 重聚合，来源 SHA 和逐类数字见 [readout_opportunity.json](../research/outputs/p3_design_20261022/readout_opportunity.json)。

| 宿主 | image FN | FN 且 local+ | 其中触及原始 GT 区域 | local+ 但未触及 GT | image TN 且 local+ |
|---|---:|---:|---:|---:|---:|
| AC | 218 | 125 | 113 | 12 | 13 |
| AD K4 seed17 | 82 | 18 | 15 | 3 | 8 |
| AD K4 seed29 | 149 | 47 | 44 | 3 | 3 |
| AD K4 seed43 | 107 | 24 | 23 | 1 | 6 |
| AE | 326 | 36 | 17 | 19 | 5 |
| ECC | 484 | 24 | 9 | 15 | 11 |

`local+` 为旧正常 map-max 阈值下 `thresholded_pixel_fraction > 0`，不是按 GT 选择峰值。GT 命中为预测图插值回原图后至少一个 component 有任意像素命中，是宽松的空间对应证据。AC 的125张中，96张存在 coverage≥10%的组件，73张存在 coverage≥50%的组件；这些只作描述性分层，不参与评分或参数选择。

因此，**113/218 个 AC image FN 有可见的缺陷局部信号**，值得测试读出干预；不能说113个一定能救回，也不能将其归因为 backbone 丢失信息。P1的局部信号更弱且更多落在非缺陷区域，不能强行假设共享机制。

直接 OR 的反例同样重要：AC 的 TP 从382变507，但 FP 从20变33；Recall 63.67%→84.50%，macro FPR 5.33%→8.78%。micro FPR 则为20/360=5.56%→33/360=9.17%，不可混用。该 OR 是**原阈值下的事后逻辑计算**，不是新方法验证结果。

### 1.3 暂不选其他主线的依据

- **P3-E03 / OUR_EXPERIMENT / VERIFIED**：AD K4→K8 的 I-AUROC/P-AP 只增加0.56/1.22个百分点，并增加 bank 成本。可作为预算对照，不是当前最有针对性的 P3。[结果解释](../research/outputs/course_p1p2/RESULT_INTERPRETATION.md)
- **P3-E04 / OUR_EXPERIMENT / VERIFIED**：D027 的 AnyUp query-only 接法使 AUPRO@.05 88.11→75.00%、I-AUROC 91.15→82.81%。保留该四类单 seed 负结果，不推广为所有上采样无效，不自动复跑。[D027](../research/outputs/ad_upsampling_d027/README.md)
- **P3-E05 / OUR_EXPERIMENT / VERIFIED**：AC native518 的 I-AUROC 86.98%低于 common448 的89.13%，但几何/插值/平滑同时变化，不能用来证明分辨率本身有害。
- **P3-E06 / OUR_EXPERIMENT / VERIFIED**：364/2078 原始 GT components 在 nearest448 后消失，是评估分辨率问题；它本身不证明特征丢失，更不证明上采样会恢复缺陷。
- **P3-E07 / OUR_EXPERIMENT / VERIFIED**：P1光照扰动误报严重，作为独立备选；AE cashew I-AUROC97.68%但 P-AP2.35%，读出层不可能修复原本错误的空间定位。

## 2. 主候选的完整规格

**P3-H01 / OUR_HYPOTHESIS / UNVERIFIED**：在部分图像中，局部异常响应为原生 image score 提供互补信息；正常校准可使这种补充不依赖直接放宽原有阈值。是否有净收益由以下固定对照检验。

### 2.1 固定输入与局部读出

对每个宿主、类别和 AD 的 `(K, seed)`，保留原始 score `g(x)` 与最终448图 `M(x)`：

\[
\ell(x)=\max_p M(x)_p.
\]

AC 的 `g` 是独立 global visual/text score，AD 是 masked native-grid top1% score，AE/ECC 是 final-map top1% score。不能把所有宿主的原生 `g` 都重定义为 map-max。固定 backbone、prompt、reference IDs、PCA mask、旋转、几何及 sigma4；不做逐图 min-max 归一化，不让 query cohort 参与统计。

### 2.2 只用正常样本对齐两路量纲

每类原100张 calibration normals 按 `SHA256("p3-readout-v1|" + image_id)` 排序，前50张为 `C_fit`，后50张为 `C_threshold`。不同方法/K/seed使用相同 ID 划分；[设计清单](../research/outputs/p3_design_20261022/normal_split_design.json)已生成，未运行候选分数。原 P1/P2 manifest 不改动。

对 `h ∈ {g, ℓ}`：

\[
m_h=Q_{.5}(h(C_{fit})),\quad
d_h=\max\{Q_{.75}-Q_{.25},\;10^{-6}\max(1,\max_{C_{fit}}|h|)\},\qquad
z_h(x)=\frac{h(x)-m_h}{d_h}.
\]

分位数固定用 linear interpolation；记录触发 scale floor 的类别/分支，不据测试表现调 floor。`z` 不 clip；它是标准化的异常强度，不是概率。正常统计按宿主/类别/K/seed独立计算，规则相同，数值不强求跨模型相同。

主候选固定为：

\[
S(x)=\max\{z_g(x),z_\ell(x)\}.
\]

此阶段不加可学习权重、区域筛选、多尺度特征或按类别选公式，避免先把一个可直接验证的问题变成多模块搜索。

### 2.3 融合后独立校准阈值

用 `C_threshold` 的50个**融合分数**从小到大排序，取第
\(\lceil(50+1)(1-0.05)\rceil=49\) 个作为 `τ`，严格 `S>τ` 判 NG。不能把两路各自5%阈值直接 OR，也不能复用旧 `g` 阈值到 `S` 上。

这是 normal-only finite-sample order-statistic calibration。50张的秩分辨率为1/51；连续、同分布可交换的理想条件下第49顺位对应的边际超阈值概率是2/51≈3.92%，有 ties 时可更保守。**不保证本次测试/未来 shift 的实测 FPR≤5%**，也不保证每次固定校准集条件下恰好5%。拟合、方法选择与 threshold 数据必须分离，真实 FPR/区间仍需报告。[Angelopoulos & Bates，v6，§1、§4.4](https://arxiv.org/pdf/2107.07511v6)

## 3. 固定消融：先证明比简单读出有用

| Arm | 分数 | 作用 |
|---|---|---|
| B0-context | 原生 `g` + 原100正常阈值 | 只引用已完成P1/P2；不是主因果对照 |
| B1 | 原生 `g`，同50张重定阈值 | 主 matched baseline |
| B2 | `max M`，同50张重定阈值 | 最重要的简单替代 |
| B3 | final-map top1% mean，`floor(.01HW)`且至少1像素 | 防止把普通 pooling 包装成复杂贡献 |
| B4 | `(z_g+z_ℓ)/2` | 等权平均融合，检查 max 选择是否必要 |
| P | `max(z_g,z_ℓ)` | 预指定主候选 |

B1–P 全部使用同50张 threshold normals；B4/P 的正常拟合都只用另外50张。B1–B3不需要拟合也不额外利用余下50张，不使用它们挑局部比例。B0不与P直接差分归因，否则会混入100→50的阈值变化。raw OR只保留为上面的描述性反例，不当候选或调参入口。

两个实现不变量：单分支正 affine 标准化不改变其**逐类**AUROC/AP；所有臂保持 `M` 的字节/数值相同，pixel AUROC/AP/AUPRO应不变；区域覆盖继续沿用P1/P2原100-normal map threshold，因此也应不变。image NG 变化不能用来把地图清零后伪称定位改进。

## 4. 比较范围、预算与数据暴露

1. **共同诊断**：六类AC + AD K4三个seed已具备上述同图证据。选择主宿主AC不等于取消跨模型研究。
2. **主实验**：common448 的AC及AD K4三个seed，全六类；先固定代码/分数导出，再打开候选评价表。不可根据候选test结果修改公式、alpha、pooling比例、normal split或类别路由。
3. **冻结规则迁移**：AE与ECC；ECC固定K4/seed17，AE沿用原normal-only checkpoint；随后AD K1/2/8三个seed保持相同规则，覆盖课程few-shot稳定性。P1的正常分布统计可按规则重新拟合，但不能为它重选公式；P1并非未见图片的独立测试。
4. **可选敏感性**：已有native轨用相同规则单列，不和common448混成因果分辨率消融。ReMP完整推理仍受缺权重限制，不补训、不用随机投影冒充方法。

主轨范围共 **15个现有配置**：AC1 + AD12 + AE1 + ECC1，no-align不纳入。每配置现有960 test +600 normals，总共23400条缓存记录；先完成其中AC/AD-K4的4配置，再完成剩余11配置。无需新增 backbone forward，前提是服务器原始缓存存在并通过哈希核验；本轮只验证了本地portable CSV，尚未在线核验服务器缓存。

信息预算需改名写清：AD是 **K references +100 target normals**；AC的融合排序本身也用50张target normals拟合，因此不能继续称严格 target-data-free/zero-shot ranking。AE仍有原2261正常训练+384正常validation预算。没有增加正常图片总数，不代表没有增加正常信息的使用方式。

严格K只允许K张目标图时，本候选不适用；K=1不能用self-match或伪造leave-one-out凑出5%阈值。严格K附表只保留原生/固定局部读出的无校准ranking，阈值指标N/A；不将其与K+100主轨混报。

**960张test均已经过基线评价与失败分析，含48旧pilot图和912原reserved图。后续都属于课程development benchmark；现在重新hash切分也不会恢复独立性。** 本方案的normal split仅划分正常拟合/阈值用途，不是在重新创造test holdout。若以后要求独立确认，须先冻结规则，再审计未曝光的新图/类别和旧pilot重叠；本轮不指定或解码新confirmation。

## 5. 怎样判断改进成立

以下是预设的工程目标，不是效果预测或统计学定理；所有差值先对B1计算，再核对是否优于B2/B3这些简单方法。

- **主要目标**：AC六类macro Recall提高至少5个百分点，同时macro FPR增加不超过1个百分点、I-AUROC下降不超过0.5个百分点。逐类列出TP/FP/FN和变化，任何单类FPR增加超过5个百分点必须标为局部失败，不能藏进macro。
- **额外价值**：若P被B2/B3在Recall/FPR/排序上支配，结论是融合必要性未获支持；报告简单读出结果，不为追赶表格继续加模块或调权重。平均融合B4可能更好，该结果保留，主假设P不能事后改名成B4。
- **跨方法主张**：只有AD也在预设评价下出现可重复净收益，才写“在AC/AD两种宿主观察到收益”；AD按三seed成对差值报告mean±SD，K1/2/8不能只选最好的K。只有AC改善时，将适用范围限定为AC。P1负结果说明局部证据不足的边界。
- **不确定性**：对image AUROC/AP/Recall/FPR的差值做固定2000次、seed20261022、按类别及normal/anomaly分层的成对图像bootstrap。同一image在所有臂/AD seeds用同一重采样索引，不能把seed当独立图片。区间是对当前类别和固定normal-fit/threshold条件下的描述性不确定性，不覆盖方法选择偏差；区间跨0不宣称显著改善。
- **定位与案例**：保留P1/P2全部pixel指标作为不变对照；分开列出获救FN、引入FP、丢失TP。固定按sample-ID排序各取前若干例展示input/GT/map/g/ℓ/z/τ，避免只展示获救的好例子。
- **成本**：记录单图CPU额外p50/p95读出耗时与fit/threshold一次性时间；将磁盘读取单列。建议额外纯读出p95≤5ms作为工程目标，实测前不承诺；增量GPU forward=0，原bank和encoder成本不变，不能把cache读取时延当整模型推理时延。

正式表建议：method/K/seed → B1/B2/B3/B4/P → I-AUROC、I-AP、FPR、Recall、ΔRecall、ΔFPR、paired CI、CPU开销、正常信息预算；pixel表另注明不变。即使目标未达到，受控消融与失败分析仍构成P3研究内容；“计划完成”不等于课程P3实现完成。

## 6. 备选：P1光照归一化残差，仅作另一项独立假设

**P3-H02 / OUR_HYPOTHESIS / UNVERIFIED**。ECC在固定normal brightness0.7/1.3下误报26/48和21/48，AE为40/48和42/48；已有证据足以提出光照不变性的检查，但没有AD/AC同条件结果，不预称通用。

若需要切换方向，先固定ECC reference选择和warp，只在残差前对query与warped reference各通道做全图median/IQR标准化；随后用相同绝对差分、sigma4和top1%读出。对照为原ECC与归一化ECC，各自在相同clean-normal threshold集重定阈值。输入global统计不使用GT，不在缺陷区域手工选背景；恒定通道使用预设scale floor。

先看clean +原有48对dim/bright/translation的FP变化，并在全部异常图上检查Recall/Pixel AP/AUPRO，特别保留颜色缺陷FN。**只减少brightness FP、同时抹掉变色异常不能算成功。** 这是ECC-only备选；冻结AE未经对应训练不能直接换输入归一化后声称公平改进。需要读取/重算RGB和残差，不能从平滑后的map还原全部必要信息。当前不实现或运行备选。

## 7. 接线和交付顺序

现有 `scripts/course/run_baselines.py:41–52` 保存 `map`、可选`native`及JSON原始score；AD native已过PCA mask，不等于pre-mask；AC保留独立global score。主方案只需final map和JSON，因此不依赖补原始tokens。服务器位置沿用完成回执的 `~/projects/aiaa3201/runs/course_p1p2_v1`，以实际连接后的路径/哈希为准。

| 阶段 | 操作与产物 | 当前状态 |
|---|---|---|
| D0 | 重聚合现有CSV；记录FN/local+/GT-hit/新增FP与来源SHA | DONE，本轮纯CPU |
| D1 | 公式、六臂、normal ID划分、预算/指标/停止条件 | DONE_DESIGN_ONLY |
| E1 | 只读核验缓存；新增独立score extractor，导出g/max/top1%及source-map hash | PLANNED，尚未实现 |
| E2 | fit/threshold、全部六类AC/AD-K4固定臂，配对指标/案例 | NOT_RUN |
| E3 | 冻结规则后P1迁移和AD其余K三seed；效率/适用边界 | NOT_RUN |
| W | P3方法图、消融表、失败案例、数据预算与局限 | PLANNED，不覆盖旧report/Overleaf |

授权范围是本次“根据p12结果设计P3的改进方案”；本次交付停在可直接实现的设计与已有结果重分析。没有新GPU、候选效果、独立确认、提交或公开回执。

## 8. 来源、重叠与复核

- **P3-C01 / CODE_OBSERVATION / VERIFIED**：AnomalyCLIP固定commit `3911738c0867544f545a076ad78f3f11d9ecbfdf` 的 [test.py L80–100](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.py#L80-L100) 区分global image score与local map。2026-10-22核对该段；不是全文新审读。项目固定源码文件SHA在 [source_snapshots.json](../research/course/source_snapshots.json)，论文设计已有LR-AC02。
- **P3-L01 / AUTHOR_RESULT / VERIFIED（方法依据，未复现）**：Anastasios N. Angelopoulos、Stephen Bates，*A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*，arXiv首次2021-07-15；本轮读v6（2022-12-07），§1/§4.4关于固定score、独立校准、有限样本和outlier detection的范围。来源文件SHA与本轮访问/阅读范围见 [source_checks.json](../research/outputs/p3_design_20261022/source_checks.json)。这里将规则应用于normal score，属于我们的设计；没有证明当前已暴露benchmark的独立泛化。
- 正常校准、max/top-k、global/local fusion本身不作为创新声明；原有综述LR-MS01–03已记录MuSc/RsCIN跨模型重评分与cohort依赖。本方案使用独立query、明确target-normal预算，仍不能据此直接宣称新颖。新近搜索线索不计入22篇全文阅读或穷尽查新结论。
- 复现本轮描述性统计：`python3 scripts/course/summarize_p3_opportunity.py`。它只读取portable CSV和旧manifest，输出到独立 `research/outputs/p3_design_20261022/`，不加载模型或修改旧实验。
