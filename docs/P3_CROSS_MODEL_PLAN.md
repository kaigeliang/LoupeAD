# P3 第三轮方案：保留单模型证据的 AC–AD 连续融合

2026-10-22 · D039 · **DESIGN_ONLY / OUR_HYPOTHESIS / UNVERIFIED**

用户要求根据两轮结果制定更有希望控制误报、减少漏检并提高分数的方案。本次完成历史结果复核、既有预测的交叉统计和设计；**新候选尚未实现、评分或运行 GPU**。当前开发分支为 `dev`，设计基准提交为 `4ef7cb34da37211871f37ba8ed2e8b8c851a3934`。本文件是新一轮入口；D034–D037 的设计、代码和结果继续冻结，不覆盖负结果或旧完成回执。

建议主线：**AC 与单个 AD K4 的连续分数融合，用正常图联合校准；保留可信单模型响应，允许两者中等响应共同贡献。** 优先检验新增信息是否有用，不再修改同一张地图的逐位置背景/尺度。第一阶段只改 image readout，定位继续输出原 AD map。

## 1. 两轮结果给出的方向

以下均是 `OUR_EXPERIMENT / VERIFIED`，指冻结文件与复算支持，不代表独立泛化验证。百分点简写为 pp；FPR 是六类 macro，不能代替误报总数。

| 比较 | I-AUROC | Recall | FPR | 结论 |
|---|---:|---:|---:|---|
| 第一轮 AC，B1 → P | 89.13 → 92.63% | 57.50 → 74.00% | 2.17 → 3.33% | 局部证据能救回缺陷，但原误报门槛未过 |
| 第一轮 AD K4 三 seed 均值，B1 → P | 95.58 → 96.02% | 79.17 → 79.61% | 7.91 → 5.41% | 主要减少误报，召回增量区间跨 0 |
| 第二轮 AC，P → C | 92.63 → 93.19% | 74.00 → 73.33% | 3.33 → 3.00% | FP 仍为 12，FN 156 → 160，未实现目标 |
| 第二轮 AC，P → H | 92.63 → 91.40% | 74.00 → 55.83% | 3.33 → 4.33% | 漏检显著增加 |
| 第二轮 AD 均值，P → C / H | 96.02 → 95.72 / 92.71% | 79.61 → 77.28 / 65.89% | 5.41 → 3.81 / 5.06% | 降低响应没有换来稳定的判别改善 |

H 还损害小缺陷：AC 原始小 GT component 的宽松命中率从 57.42% 降到 11.75%。C 的少量 AC 排序/定位收益保留为结果，但其 primary 与稳健性门槛没有同时通过。这里支持停止的是**当前固定坐标校正路线**，不是对所有空间方法作否定。

来源：[第一轮](../research/outputs/course_p3_readout_v1/README.md)、[第二轮](../research/outputs/course_p3_hotspot_v1/README.md)、两轮 `macro.json`、第二轮 `component_size_summary.csv`。完整数值与输入哈希见本轮[设计证据目录](../research/outputs/p3_crossmodel_design_20261022/README.md)。

## 2. 新增的描述性证据：两个模型确实有互补

以冻结 AC-P 的 156 FN、12 FP 为锚；AD 也是冻结 P，不计算新融合分数。

| 已有决策交叉统计 | AD seed17 | seed29 | seed43 |
|---|---:|---:|---:|
| AC 漏检、AD 已检出 | 106 | 69 | 89 |
| AD 漏检、AC 已检出 | 34 | 72 | 57 |
| AC 正常判对、AD 误报 | 22 | 13 | 20 |
| AC 误报、AD 正常判对 | 11 | 12 | 11 |
| 双方都漏检 | 50 | 87 | 67 |

这支持引入另一种证据，也说明直接 OR / AND 都有明显代价。前三行绝不是候选可以实现的净收益；它们只描述已暴露开发集上的互补机会。

还应放弃“必须同位置双图支持”的主线：在上述 106 / 69 / 89 个潜在 AD 救回中，AD 原 map 触及 GT 的有 87 / 53 / 62 个，AC 原 map 触及 GT 仅 8 / 2 / 11 个；双方触及同一 GT component 的只有 6 / 1 / 7 个。这里使用既有正常阈值下的宽松命中，不证明 AC 连续地图完全没有信息，**同一 GT component 命中也不等于预测像素相交**。但证据不足以把局部双图一致性设为救回的必要条件。

12 个 AC FP 中，10 个被所有 AD seeds 判正常；同时有 26 个 AC TP 被所有 AD seeds 判正常。因此不做三 seed 一致否决，也不依据类别事后挑模型。每个 seed 单独配 AC，三 seed 是参考选择重复，不是一个 12-reference ensemble。

## 3. 唯一主候选及强对照

### 3.1 输入与正常拟合

每类、每个 AD seed 构成一对专家 `AC + AD_k4_seed`。沿用 D035 原始地图和专家分数：

\[
P_m(x)=\max\{z_{g,m}(x),z_{\ell,m}(x)\},\qquad \ell_m(x)=\max_p M_m(x,p),\quad m\in\{A,D\}.
\]

`z_g,z_ℓ` 仍由 D035 的 `fit_scale` 在该划分 50 张 `C_fit` 上得到。AD 的 `g` 是原生 masked grid top-1% readout；不能误写成最终地图 max。AC 的 `g` 是独立 global score。对于 sensitivity split，按该 split 重算同一定义，不能拿主划分 P 当其它划分 P。

随后仅对每个专家的 P 做一次**全图标量**对齐：

\[
u_m(x)=\frac{P_m(x)-\operatorname{median}_{C_{fit}}P_m}{Q_{.75,C_{fit}}P_m-Q_{.25,C_{fit}}P_m}.
\]

分位数使用 linear interpolation；两个新增 median 和两个 IQR 是每个 pair/class 的全部新增拟合量。重复使用同一 `C_fit` 拟合两个步骤可以，但 `C_threshold` 不参与任何拟合或公式选择。u 不是高斯变量、概率或 p-value。

新增 IQR 必须有限且大于 `1e-6 * max(1, max_fit |P_m|)`；否则该 pair/class 标记 `DEGENERATE_NORMAL_SCALE`，本轮候选不可通过。保留单模型结果，不用 epsilon 除法放大，也不临时切换 MAD、CDF、clip 或额外尾分布。无逐像素尺度，无 test cohort 统计。

### 3.2 主候选：固定温度的 soft OR

\[
S_{soft}(x)=\log\frac{\exp(u_A(x))+\exp(u_D(x))}{2}.
\]

实现应为 `logaddexp(u_A, u_D) - log(2)`，固定温度 `T=1`、等权 `1/2`，所有类别与 seeds 相同，不进行温度、权重或类别路由搜索。

它也可写成：

\[
S_{soft}=\max(u_A,u_D)+\log(1+e^{-|u_A-u_D|})-\log2.
\]

一个专家远强于另一个时接近 `max−log2`，另一个专家的低分不会像算术平均那样无限抵消它；两者接近时减少这项扣分。严格地说 `max−log2 ≤ S_soft ≤ max`，相对 max 的排序差异只来自最多 `log 2` 的连续修正。联合重新校准后才判断净收益，不能预期它凭空产生很大的增益，也不假设两个模型统计独立。若正常误报也有同样的一致性，融合仍可能失败。

冻结上式后，在与本轮拟合隔离的 50 张 `C_threshold` 上取第 49 顺位为阈值，严格 `S > tau` 判异常，沿用 alpha=0.05。这些 ID 在既往实验中已经使用，不是研究历史中从未接触的新数据。**这是对最终融合分数重新校准，不是原二值判断做 OR，也不保证真实或逐类 FPR≤5%。** 重新定阈值仍可能丢失原 TP；分数单调不构成保 TP 保证。

### 3.3 固定消融

| Arm | 定义 | 要回答的问题 |
|---|---|---|
| AC-P、AD-P | 既有 P，各自原规则 | 是否超过已有可用模型，主要锚为 AD-P |
| 单模型 B1/B2/B3/B4 | 原定义与同一 normal split | 特别保留 AD-B4，避免挑弱对照 |
| E-mean | `(u_A+u_D)/2`，独立联合阈值 | 最简单的连续集成是否已经足够 |
| E-max | `max(u_A,u_D)`，独立联合阈值 | 单专家强响应与重新校准的收益 |
| E-soft（唯一主候选） | 上述固定 log-sum-exp，独立联合阈值 | 有界一致性加分是否有额外价值 |

mean/max/soft 使用完全相同 u 输入、相同 fit/threshold IDs。即使 mean 或 max 胜出，也完整保留 E-soft 主候选结论；不事后改名。简单融合若已达目标，可以作为课程 P3 的有效结果，但只能称简单集成改善，不能声称 soft 机制必要或提出新颖通用方法。

第一阶段输出 AD 原 map，**不使用整图正常判断将 map 清零**，也不相乘、平滑、过滤连通面积。Pixel AP/AUROC/AUPRO 应与对应 AD 原 map 完全相同，只作完整性校验，不计作融合收益。额外评价“整图检出且原 map 命中 GT”的联合成功，避免只提高图像判别、却把错误区域当作缺陷。

## 4. 数据、费用与有界执行顺序

固定 six classes、common448、AD K4 seeds 17/29/43，AC 公用。每类仍是 50 fit + 50 threshold，AD K4 references 不变。两个模型读同一批 100 正常 ID，不能把 100 算成 200 个独立样本；也不能把它们加入 AD memory bank。AC 使用既有辅助训练 prompt checkpoint，融合是 **two-backbone、K4 reference、100 target-normal adapted** 系统，不是 strict zero-shot 或零推理成本插件。

| 阶段 | 工作与产物 | 边界 |
|---|---|---|
| A，冻结 | 核对原 scalar、6240 source map provenance、配对 image ID、normal split；保存本公式和新参数 schema | 不修改旧缓存；新目录 `course_p3_crossmodel_v1` |
| B，唯一固定实验 | primary 加已有 00–15 共 17 个 normal split；每个 split 三个 AC–AD pairs，全部跑 E-mean/max/soft | 现有 scalar 足够，CPU、零新 forward；无论主结果好坏都完成这个固定小矩阵 |
| C，评估与停止 | 先存无标签分数、参数/阈值/hash，再统一评价；完整比较、病例、成本、独立复算 | 全部 960 图是暴露的 development benchmark；16 次重复划分不是 16 份独立确认 |
| D，达到推进条件后 | 冻结全部候选、对照与阈值；在每类既有但 AC/AD 未用于本轮拟合的 64 validation normals 上做正常误报审计，报告各臂逐类/整体 FPR 和区间 | 384 个新正常图；约 384 AC + 384 DINO forward，DINO features 在三个 seed 间共享；不将这些图回填阈值或 reference，不按此审计挑赢家 |

当前仅完成设计及旧预测统计，B–D 都是 `NOT_RUN`。D 需要 GPU 补缓存，列为有条件的下一阶段，不在设计任务中启动；其作用是额外正常 FPR 审计，没有新异常图，不能证明 recall 泛化。若未来扩大正常校准量，须单独建立所有对照同预算的实验，不能混入本轮提升归因。

两 backbone 的实际部署成本必须报告，包括加载参数、AC/DINO encoder、AD bank、总延迟、峰值显存。当前 CPU 融合耗时只代表缓存后处理；不能拿它冒充两模型端到端耗时。三个参考 seed 的均值只用于报告，不在推理时平均三份结果。

## 5. 验收：以更强的 AD 为锚，同时约束 FP 与 FN

下面是**工程推进目标，不是预测结果**。primary 为主要判定，不用最佳 sensitivity split 代替。所有 gate 用相对该 split 未舍入 AD-P 数值的精确差值计算；表中的绝对百分数仅为四舍五入展示。

| 指标 | E-soft 相对 AD-P 的推进门槛 |
|---|---|
| 减少漏检 | 三 seed mean macro Recall 至少 +3 pp（79.61% → 至少 82.61%，平均每 seed 净少至少 18 FN）；争取 +5 pp |
| 控制误报 | mean macro FPR 不高于 5.41%，mean micro FPR 不增；三 seed FP 决策总数不高于 57（23+13+21），不是 57 张不同图 |
| 提高排序 | mean I-AUROC 至少 +0.5 pp（96.02% → 至少 96.52%）；I-AP 不降；同时明确与 AD-B4 的 96.05% AUROC 对照 |
| seed / 类别保护 | 每个 seed Recall 不低于其 AD-P；任一 class×seed FPR 增加超过 5 pp 标为局部失败，不能被宏平均掩盖 |
| 不确定性 | paired Recall 差 95% CI 下界 >0 才称本开发集上有可靠净改善；macro 与 micro FPR 差都给出完整 CI，两个 CI 上界均≤+1 pp 才通过额外误报非劣保护 |
| 划分稳健性 | 16 个 sensitivity split 中至少 12 个通过前三行相对本 split AD-P 的相同差值门槛，且满足每 seed/类别保护；不把这些划分当独立重复 |

0 pp 的 FPR 点估计目标与 +1 pp 的 CI 非劣余量要分别报告：后者不是证明“真实误报绝不增加”。失败时照实写“仅有取舍/证据不足”，不能为了宣称成功改变门槛。

所有候选并列 AC-P、AD-P、AD-B4、E-mean、E-max 的 AUROC/AP/Recall/FPR、逐类与逐 seed、FP/FN 总数，并给 Pareto 表。只有 E-soft 同时比 E-mean 和 E-max 多至少 1 pp Recall、macro/micro FPR 不升且 AUROC/AP 不降，才主张 soft 组合本身具有额外工程价值；否则保留“集成可能有用，soft 机制未证”的结论。

采用既有 2000 次、seed=20261022、按 class×normal/anomaly 分层的 paired image bootstrap；同图在所有 arm、AD seeds 共用抽样索引。三 seed 共享 AC 和 960 图，不能当作 2880 个独立样本。区间条件于固定拟合/校准，不覆盖此前开发选择与 normal split 不确定性。

额外必须报告：rescued FN / lost TP / introduced FP / removed FP；按原 GT 尺度的小缺陷与其它缺陷分层；所有新 FP，以及按固定 image-ID 哈希选取的 rescued FN、lost TP 案例。保留正负结果，不据 GT 命中选择 runtime 专家、公式或阈值。Recall@5%FPR 可以作为冻结曲线的诊断指标，但由 test labels 得到的阈值不能用于主要运行点。

## 6. 若连续融合仍失败，下一步只转入机制诊断

备选为 **AD 的上下文引导 reference 匹配**，状态 `OUR_HYPOTHESIS / UNVERIFIED / NOT_RUN`。先查现有完整 DINO features 的最近邻来源，判断剩余 FP/FN 是否确与部件错配、异常中心被其它正常纹理解释有关；当前两轮尚未证明此原因。

若诊断支持，再另立固定方案：先用中心周围上下文匹配正常 reference 邻域，再比较中心残差。使用原 K4、原八角度，不能增加 50 张 fit normals 到 bank；不可靠匹配回退原分数，不把“找不到参考”直接判正常。上下文半径、池化与消融届时须在评分前冻结，本文件不预授权参数搜索。

代码核对：`scripts/course/run_baselines.py::run_ad` 缓存 query/reference 完整 DINO patch features，包括 reference 旋转；实际文件完整性需先盘点，最近邻重算可能适合 GPU。导出的 AD native 已经 mask，单靠 native scalar map 不能还原 pre-mask 信息或匹配来源。`run_ac` 没有缓存完整 CLIP patch embeddings，因此 AC 上做 reference 匹配需要新 forward，且信息预算也会改变。

本轮不直接选择该备选，是因为跨模型互补已有本项目证据，而 reference 错配仍缺直接诊断。如果 E-soft 及简单融合都达不到目标，完成固定矩阵后停止，不追调 T、权重、epsilon、类别 mask、K 或模型尺寸。

## 7. 来源、已有工作与交付状态

- **AUTHOR_RESULT / VERIFIED（方法描述，不是本项目复现）**：Qihang Zhou, Guansong Pang, Yu Tian, Shibo He, Jiming Chen, *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*, ICLR 2024，首次 2023-10-29。本轮重读已存 [arXiv v8](https://arxiv.org/abs/2310.18961v8) PDF pp.3–4 的文字方法描述：normal/abnormal prompts 与 global/local paths。没有更换已冻结 checkpoint。
- **AUTHOR_RESULT / VERIFIED（方法描述）**：Simon Damm, Mike Laszkiewicz, Johannes Lederer, Asja Fischer, *AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2*, WACV 2025，首次 2024-05-23。本轮核对 CVF PDF pp.3–4、[arXiv v3 §3.1](https://arxiv.org/html/2405.14529v3#S3.SS1)：normal patch nearest-neighbor 与 top-1% 聚合。两种来源提供不同信息，不意味着误差统计独立。
- **已有工作边界**：Hanhoon Park, *Semantic-Preserving Dense Localization via DINO-Guided Refinement of CLIP Anomaly Maps*, Electronics 2026，首次 2026-07-27。本轮重读已缓存 [publisher PDF](https://mdpi-res.com/d_attachment/electronics/electronics-15-03309/article_deploy/electronics-15-03309.pdf) pp.5–6 文字公式：DINO graph propagation 与 CLIP-gated memory residual。CLIP+DINO、normal calibration、softmax 都不是本方案的新颖性声明；本轮是针对实际失败的课程受控改善。
- 三份本地 PDF/text 的 SHA 已重新与既有 `source_manifest.json` 验证一致，详见设计目录 `design_receipt.json`；本轮只读所列章节，不声称通读所有附录或重新复现论文表格。网页访问日期 2026-10-22；在线 AC 最新版本与本项目冻结 v8 分开记录，不自动升级。
- [COURSE_REQUIREMENTS.md](COURSE_REQUIREMENTS.md) 允许 fusion 作为 P3 方向，但仍需真实消融、失败解释与效率代价；没有要求把已知融合包装成通用新算法。

交付包括本计划、可重跑的旧预测交叉统计、来源及保护文件哈希。本设计不更新旧 D037 完成回执中的文件；后续实现应使用新 core/runner/outputs，继续在 `dev` 开发，保留 `main`。
