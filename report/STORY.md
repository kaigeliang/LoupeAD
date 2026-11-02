# When Does an Anomaly Detection Gain Actually Repair a Defect?

*A controlled analysis of evidence, decisions, and reported localization*

2026-11-02。本轮判断：**继续写一篇受控分析稿；不启动新方法筛选，不宣称已有CVPR投稿强度。** 最接近工作的核查见[实质区别](PRIOR_ART.md)，原课程报告独立保留。历史STOP不改判，稿件不以通过原改进门槛为唯一贡献标准。

## 1. 经过先例核查后，还剩什么主线

AUPIMO已覆盖正常图低误报、逐图定位评分与统计比较；IAP/PL已评价“区域是否找到”；Positive-Congruent Training已指出平均改善伴随旧例退化。**因此删除“我们首次提出逐例评估/低误报/联合计数/负翻转”的定位。** 这也不是把AUPIMO与NFR拼起来换名字的新指标论文。

剩下的具体问题是：**当我们修改视图、正常匹配或图像读出时，观察到的收益究竟来自局部证据增强、正常/异常分数一起变化，还是图像决策重排？** 哪些控制足以排除一种解释，哪些仍不能？

当前可成立的中心句：在本项目已测试设置下，改善图像检测、增强缺陷区域响应、保留原有区域报告，是不同事件。我们利用固定地图、匹配的低细节视图和完整正常对照，定位这些事件的分离发生在哪一步。**现有证据支持若干受控反例，不支持统一物理根因、跨方法普遍规律或所有改进都是虚假。**

最有潜力的贡献是操作层面的解释。指标与翻转计数作为既有分析工具；需要读者因研究改变对某项设计的判断，不能只因表格列更多而称创新。

## 2. 用已有证据串成三幕，避免实验流水账

### 第一幕：图像收益能否证明恢复了细节？

动机使用十二类基线，但它不是新颖性证据。进入Hi/Lo对照：同类裁块几何、参考与读出下，高细节和低细节融合I-AUROC均约97.04%，召回87.39%与87.67%；高细节仍有局部指标优势。结论限定为：**低细节控制已复现大部分图像增益，因而当前结果不足以支持“该增益必须依赖恢复原始高频”的解释；定位收益应单独解释。**

这比“AUROC高也会错”多了一个干预对照，但不能说已经找到收益的唯一来源；低细节控制仍改变视图、尺度、上下文与插值。也不能把低细节图当作完全没有缺陷信息；近似均值不等于完成了统计等效性检验。

来源：[crop完整结果](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/README.md)。六类、三seed、四条件；960不同图，72配置不是独立数据集。HiFusion原联合门25/72保留，但“NO_GO”不是此分析的论据本身。

### 第二幕：降低正常误报，可能在哪一步伤到缺陷？

对照两个不同操作，不能合成单一队列或总效应：

- **地图变化**：boundary fallback在capsules shift下FPR16.67→3.33%，但edge pixel recall8.14→5.39%；原案例图像仍TP，边缘GT支持却全失。这说明图像是否正确不足以表达地图变化的代价。位置、地图与阈值影响按原臂披露，不能从单例外推全族。
- **地图固定、图像读出变化**：EA203→JOINT203使用同一Amulti地图和像素阈值。联合报告变化由图像决策变化产生，因而这里可以排除“新地图局部变差”的解释。它并不证明距离、尺度对齐等哪个子因素是根因。

JOINT203是主图最干净的例子，以下从原封存逐图CSV复核，未重跑模型、阈值或bootstrap：

| 条件 | 正常误报旧→新 | 新增小区域命中 | 丢失原小区域命中 | 净变化 | 新增含小缺陷图像漏检 |
|---|---:|---:|---:|---:|---:|
| clean | 40→42 | 37 | 19 | +18 | 38 |
| dim | 32→35 | 35 | 17 | +18 | 40 |
| bright | 90→72 | 79 | 20 | +59 | 39 |
| shift | 53→51 | 29 | 19 | +10 | 32 |

来源：[可复核表](generated/repair_transitions.csv)、[本轮核验](generated/story_evidence_verification.json)、[原评价](../research/outputs/course_p3_joint_calibration_v1/README.md)。每条件1080正常/1800异常**判断**，含3个参考seed；总11520记录来自960原图。149次新增含小缺陷图像漏检涉及58原图；75次区域损失不等于75独立物理缺陷。小区域沿用原common448等效面积≤196且以阈值地图any-hit计数，不是IAP/PL式充分定位。

必须同时报告正面：四条件净小区域命中都增加，旧命中基数分别2762/2719/2674/2798。**不能用75损失隐藏180新增命中，不能据此宣称总体系统恶化。** 失败源于原预设保护门，而不是证明所有用户都应采取零退化偏好。四条件相对EA203的召回/FPR配对区间均跨0；bright改善是点估计，非显著普遍收益。

由此要表达的insight是：净增益、原有成功保留率和正常代价共同描述改动；在固定地图这个控制下，还可定位报告损失发生在图像决策层。这是现有negative-flip概念的具体使用，概念本身不新。

### 第三幕：恢复一个漏检，是否获得了缺陷特异性的信号？

Reference cross-position控制在K8下恢复69次异常报警，同时新增141次正常报警；恢复报警且有GT any-hit为22次。因使用原阈值，结果是干预诊断，不能冒充重校准后的部署收益。正常同样受操作影响，限制了把异常分数上升解释为“发现缺陷”的说法。

来源：[决策回执](../research/outputs/reference_spatial_cover_v1/decision.json)。710图像-seed记录来自510不同图，K4/K8是重用队列；不能同JOINT203或crop拼接计算一个总修复率。

这一幕只作限制条件：改动必须同时交代正常响应。原始正常成本重要已有AUPIMO等先例；本项目区别若存在，来自对**具体干预解释**的核验，不能来自正常代价概念本身。

## 3. 形式化只为明确评价对象，不包装成新方法

对GT区域g，令：

- A(x)=1[s(x)>τ]：图像报警；
- L(x,g)：在固定像素阈值下的区域命中。当前历史结果是any-hit，不能改称充分定位；
- J(x,g)=A(x)L(x,g)：只在图像报警时报告区域的评价约定。

```mermaid
flowchart LR
    X[同一查询与正常参考] --> M[异常地图 M]
    X --> S[图像分数 s]
    M --> L[固定像素阈值下区域证据 L]
    S --> A[正常校准阈值下报警 A]
    L --> J[按约定报告区域 J = A × L]
    A --> J
```

对两版本，`J1−J0 = A1(L1−L0) + L0(A1−A0)`。这是代数恒等式，不是新因果定理；一般情况下交互的分配依赖展开顺序。仅在JOINT固定L时，差异严格归于A的变化。各层都保留成功/失败状态及旧→新身份，不能把四类状态叫作四种已识别的物理机制。

图像门控是本项目评价代码的约定：`scripts/joint_calibration/evaluate.py:24–37`读取固定Amulti命中数并乘图像判定。本轮没有证据证明实际部署一定隐藏地图。若系统始终输出地图，J不应替代L；若图像分数是地图max且阈值关系使L蕴含A，额外门控也可能没有新信息。论文必须明确这些适用边界。

AUPIMO对**相同原始地图和正常地图**给出相同结果，这只是其输入定义。把最终门控输出交给已有地图/区域指标，可能已经可以看见损失；把J定义成二元正确性后，NFR也能计算区域负翻转。因此不能宣称任何一种现有指标原则上无法处理我们的案例。

## 4. 可直接进入研究稿的文字

### Abstract draft

Improvements in few-shot visual anomaly detection can arise from changes in local evidence, image-level decisions, or both. Building on per-image localization evaluation and regression analysis, we examine which stage accounts for observed gains and losses in a frozen-feature inspection pipeline. Matched high- and low-detail crop controls yield nearly identical image-ranking gains, limiting a detail-specific explanation. Spatial fallback reduces some false alarms while removing previously localized defect responses. A separate fixed-map comparison isolates changes in reported region hits to image decisions: aggregate small-region hits increase in all four conditions, yet previously reported regions are lost in each. Reference interventions additionally recover anomaly alerts while introducing normal-image alerts. These controlled cases motivate an audit that relates each operation to localized evidence, decision transitions, and normal-image cost. We do not introduce a new metric or establish that all improvements are harmful. Our observations are conditional on exposed development data, an explicit reporting policy, and the evaluated configurations; broader design conclusions remain to be established.

### Introduction argument

Evaluation in anomaly localization has progressed beyond pooled pixel AUROC. AUPIMO exposes per-image localization performance under strict normal-image false-positive constraints, while IAP and Proportion Localised explicitly assess anomaly instances. Work on positive-congruent model updates further establishes that improved average accuracy can coexist with errors on previously correct examples. These advances provide the appropriate starting point for our analysis, rather than observations we claim to rediscover.

Our question concerns the interpretation of a change to an inspection pipeline. When an additional view, a spatial fallback, or a calibrated readout improves a headline result, which stage changed, and does the result support the proposed explanation? A paired evaluation can reveal gains and regressions, but identifying their source requires controls that hold a relevant part of the pipeline fixed. We examine this distinction using matched-detail views, fixed localization maps, and normal-image counterparts to reference interventions.

The evidence supports a limited but concrete account. The crop comparison weakens a high-frequency explanation for image gains without denying localization benefits. The fixed-map comparison attributes changed reported coverage to image decisions without concluding that aggregate coverage worsens. Normal controls show why recovered anomaly alerts alone do not establish defect-selective improvement. Each conclusion is restricted to its original cohort and protocol; we do not combine separate investigations into a single causal experiment.

### Contribution wording that is currently defensible

1. We organize controlled comparisons of view detail, spatial fallback, and image readout around the distinction between local evidence and reported defect coverage.
2. We document matched gains and regressions while preserving normal-image cost, supervision budgets, and the original reporting policy.
3. We delimit explanations supported by the controls, retaining positive results and explicitly separating recipe failures from representation or causal claims.

这些是当前实证贡献描述，不等于已满足CVPR新颖性/影响力要求。删除“first”“universal”“new evaluation metric”“causal defect mechanism”等措辞。

## 5. 正文图表顺序

| 图表 | 要回答的问题 | 现成证据 | 不能暗示 |
|---|---|---|---|
| Fig.1：地图不变的两版本，gain/loss并列 | 为何净覆盖增加仍有旧例损失？ | JOINT逐图表与上述复核 | 所有部署都门控；损失大于收益 |
| Table1：与AUPIMO/IAP/PL/NFR区别 | 哪些概念已有，本文具体分析什么？ | PRIOR_ART.md与原论文 | 拼指标就是创新 |
| Fig.2：Hi/Lo同视图控制 | 图像增益是否需要原始高频？ | crop现有表、同条件样本 | 高频对定位无价值 |
| Fig.3：boundary地图变化 vs fixed-map决策变化 | 损失发生在哪一层？ | 两组各自冻结证据，分面展示 | 两组是同一数据的连续干预 |
| Table2：正常代价与新增/丢失病例 | 所谓修复是否同时损伤正常判断？ | reference与JOINT分别成表 | 不同校准预算是等FPR比较 |
| Appendix：负结果和监督诊断 | 哪些解释仍未成立？ | 原收尾与各回执 | 多个STOP证明所有方案不行 |

本轮只设计图表结构，未生成新模型图、未重评AUPIMO/IAP/PL/NFR、未扩参数或队列。

## 全部既有工作的取舍

- **正文支柱**：完整基线、Hi/Lo对照、边界回退、EA/JOINT门控、参考跨位置与正常对照。保留改善和损失，不按是否GO筛选。
- **附录或边界讨论**：共同漏检分层、同主干辅助读出、监督对应/静态空间先验、同族迁移与类型覆盖、背景关联及反证。它们不是同一个实验条件。
- **负结果登记**：热点、跨模型融合、PCA、top-only、ContextNormal、paired response、固定残差/谱/非线性方案。用于防止选择性报告；不逐个占正文，也不把很多失败当普适规律的证明。
- **资格与工程附录**：DPM/RHPM/RDR未运行阶段、MIRAGE来源隔离、ResAD实现资格、公开数据交叉审查、V3权限缺口、各类文献排重。它们解释为什么没做，不能充当检测效果证据。
- **补充benchmark**：MVTec AD已完成基线和shared测时可作为范围说明；目前不能声称本文主机制已在MVTec复现。AD2未评价。

范围依据：当前[实验总索引](../research/outputs/README.md)全部条目及[研究路线](../docs/RESEARCH_SCOPE.md)，关键定量叙述核到对应收尾/结果文件。本轮未重算全部历史原始地图；不能称“所有实验独立复现完毕”。

## 6. 冲CVPR还缺什么：按影响而非工作量排序

| 缺口 | 当前状态 | 为什么影响投稿 | 不启动实验时能完成的部分 |
|---|---|---|---|
| 相对既有评价与回归分析的额外认识 | 部分澄清；新颖性未成立 | NFR与区域评价已能表达大部分现象，不能靠新术语 | 写明具体操作解释与可被反驳的中心主张；保留近期未核实近邻 |
| 对既有工具的实质增量 | 未验证 | 未证明AUPIMO/IAP/PL+NFR已经不足，或我们的控制会改变方法解释 | 完成定义/输入/阈值来源对照；不捏造这些指标的实测结果 |
| 从自研尝试到广泛设计认识 | 不足 | 多个改法依附少数流水线，不等于跨方法复现；MVTec只有基线 | 明确主张限于当前设置，列出需要将来确认的范围；不扩模型 |
| 区域单位与真实严重程度 | 不足 | any-hit、≤196的小组件可能受标注噪声影响，75次不是75物理缺陷；PL/IAP标准不同 | 披露单位/分母/重复结构，不把小面积自动当工业高风险 |
| 证据独立性与效应稳定性 | development；部分CI跨0 | 多次试探与后选故事有选择偏差；不能由筛选失败推出零效果 | 保留全集索引、原门槛、所有有利和不利点；不重标holdout |
| 真实输出语义 | 仅代码评价约定已确认 | 若用户看所有地图，门控造成的“丢失”不是同一任务；已知cascade误差不能冒充新发现 | 同时描述always-output与gated两种任务，避免普适部署措辞 |

明确结论：**这次不关闭分析线；完成一版可以被审稿人具体质疑的主线。仍不能声称稿件已经值得直接投CVPR。** 真正待建立的是超出既有指标和negative-flip常识的设计洞见及适用范围，不是新网络或更高均分。若后续证据最终只支持常识在当前项目中的重现，应据实保留课程/技术报告价值，而不是靠叙事强行扩大贡献。
