# Research Direction v3 — Research Gap Audit

状态：**定向 gap 审计完成 / 宽泛主张高度重合 / 非平凡 gap 尚未确认 / 实验 NOT RUN**。用户要求开始 Notion 第27节 v3；只审原论文和已有 v2 证据，不运行 M1–M3、模型、GPU、encoder 或新 GT，Stage D 和 RIA/RCA 原决策不变。定向检索截至 2026-11-10，非穷尽全球查新，不声明原创性或最终选题。

## 一、先把研究目标分清

1. **参考集级别预警**：给定正常 reference/calibration，部署前输出整个 bank 的稳定性统计、建议补采或重审。没有 query 时只能预估相对于正常或预定义扰动分布的风险，不是未来单个异常查询错误概率。
2. **逐 query 稳定性监测**：看到未标注 query 后，固定 detector 与扰动方案，比较同一 query 在不同 reference composition 下的 score / decision；不使用 query 的异常标签。但必须声明每个 query 的额外 bank、计算和正常来源预算。这个目标可观测的是相对于指定扰动分布的波动。
3. **逐 query 错误风险/拒判效用**：以 GT 定义 FP/FN、在固定覆盖率下错误富集或剩余错误。构造风险指标时可只用正常数据，但验证这种指标是否预测异常 FN，必须在角色隔离的标注异常评价数据上进行；该统计不是上面第2项的同义词。拒判后也要报告正常误拒和人工复核成本。

**可辨识性反例（本审计推理，不是论文定理）**：设正常分布 `P0(a)=P0(b)=0.5`，未标注 query 边缘分布 `P(a)=0.6, P(b)=0.4`，固定 detector 判 a 为正常、b 为异常。世界1异常率为0.4，异常分布 `Q(a)=0.75, Q(b)=0.25`，则条件错误风险为 a:0.5、b:0.75；世界2异常率为0.8，异常分布 `Q(a)=0.625, Q(b)=0.375`，则条件错误风险为 a:5/6、b:0.25。两个世界的正常数据、未标注 query 分布和 detector 完全相同，但错误风险排序反转。在允许任意异常分布及异常比例时，仅凭这些观测无法无条件识别 query 错误风险；额外结构或比例假设可能改变结论。

## 二、最接近的原论文与适用边界

阅读范围是摘要及列出的方法/结果部分，作者结果均为 AUTHOR_RESULT、未独立复现；预印本版本和日期如列。表中“未见”仅限所读范围。

| 原论文 | 任务 / 正常信息与标签 | 目标、假设及对本项目的影响 |
|---|---|---|
| **最高重合** [Lee & Kang, Verdict Instability of OOD Scores under Reference Resampling, arXiv:2609.00691v2](https://arxiv.org/html/2609.00691v2)，2026-10-23；§3–6、Appendix B | 固定encoder/后处理 OOD detector，对类内reference进行保持类样本数的bootstrap，逐query分数标准差；研究该不稳定度的预测、普通OOD score排序与选择性保留。reference 带 ID 类标签；目标 instability 可无 query 标签。 | 与“reference 扰动→逐query instability→选择性保留”直接高度重合，不能以这种宽泛任务当新贡献。其 centroid/类条件几何推导及参考数≥30等条件不能直接套用K4 patch hard-1NN；论文的 instability–coverage 不是异常FP/FN selective risk。作者报告某些排序在该指标上劣于随机，不是本项目漏检实测。是否存在具体工业缺陷机制差异仍未证明。 |
| [Geifman & El-Yaniv, Selective Classification for Deep Neural Networks, NeurIPS 2017](https://papers.nips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf)，§2–4 | 已训练分类器的选择性预测及独立标注数据风险校准；选择接受或拒绝。 | 风险–覆盖与高概率风险控制已有成熟框架；其 error 评估依赖有标签数据与样本假设，不能直接用20张 normal 保证 anomaly-FN。|
| [Angelopoulos et al., Conformal Risk Control, ICLR 2024](https://arxiv.org/abs/2208.02814)，摘要/§2、定理范围 | 对有界、随参数单调的损失控制期望风险；以带标签 calibration 损失为基础，在指定交换性等条件下。 | 期望风险界不等于训练条件下高概率证书；不自动适用于非单调选择性误差、未知 shift 或没有异常标签的FN。|
| [Xu et al., Selective Conformal Risk Control, arXiv:2512.12844v2](https://arxiv.org/html/2512.12844v2)，2026-04-27，§2、§4 | 先选择样本、再对选定子集构造 conformal 风险控制；讨论保交换性的联合版本和 calibration-only PAC 版本。 | selective + conformal 组合已有直接先例；方法需要匹配目标、校准标签及条件假设，不将其保证迁移到本任务20正常图。|
| [Thai & Nguyen, How Many Categories Are Enough?, arXiv:2610.00236](https://arxiv.org/html/2610.00236)，§3.3–3.7、§5，2026预印本 | target normal-only 阈值与 source类别证书；区分图像分布与新类别的目标。 | 类别数和 shift 的限制直接相关；其 CRESS/PCA 设定与本项目不同，论文下界及假设不能当本项目实测，但4类不构成新类别总体证据。|
| [Beyond Benchmark Scores, IEEE Access 2026](https://ieeexplore.ieee.org/abstract/document/11701006/)，DOI 10.1109/ACCESS.2026.3735579，索引展示§III-L及结论 | 冻结DINO等分支，正常 conformal、光照、读出敏感性；特定类别5 seed，报告score相关与决策一致率。 | 正常校准、seed与决策稳定性已非常接近。索引显示 can/sheet metal 的 DINO B9/B12 seed 42/51/54/73/101；同位置审计含vial，其他类不是5-seed。作者将私有配对图仅用于一致性。**IEEE全文/PDF请求返回418，未获取原PDF或完整独立阅读**；依赖搜索引擎索引正文及摘要，须以作者全文核实，不能称已完成全文排重。|
| [ReMP-AD, ICCV 2025](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf)，引言及方法摘要 | query相关的 reference relevance / 检索融合，CLIP视觉语言模型与可学习 prompt。 | 重合 reference 相关性与normal变化；不是相同的冻结DINO/风险指标协议。|
| [FastRef, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_FastRef_Fast_Prototype_Refinement_for_Few-shot_Industrial_Anomaly_Detection_CVPR_2026_paper.pdf)，摘要、§1–2 | 利用 query 迭代优化参考原型并抑制异常，亦接 AnomalyDINO。 | 强 test-time adaptation 对照；与不改变预测的 stability 诊断不同，但 query-conditioned reference 并非新意。|
| [Wong et al., Revisiting Deep Ensemble Uncertainty, MICCAI 2024](https://papers.miccai.org/miccai-2024/658-Paper1356.html)，摘要 | 医学异常检测研究模型 ensemble 的正常一致、异常不一致的失效及训练策略。 | “异常应该比正常更不一致”已有直接反例；深度模型ensemble与参考集扰动不相同，不能外推定量结论。|
| [Zimek et al., Subsampling for Unsupervised Outlier Detection Ensembles, KDD 2013](https://chbrown.github.io/kdd-2013-usb/kdd/p428.pdf)，摘要 | 无监督异常检测中对样本子集构建多模型 ensemble。 | reference重采样与集成并非新概念；目标主要是检测效果而非本研究的异常FN选择性风险。|
| [SWSA: Model Selection of Anomaly Detectors in Absence of Labeled Validation Data](https://arxiv.org/abs/2310.10461)，摘要 | 用正常支持生成合成异常，选择 anomaly detector / prompt。 | normal-only proxy selection已有先例；人工异常的选择偏差与真实异常风险不可互换，不能把未用真异常标签称完全无假设。|

20个 normal calibration 的例子：若 score 在 calibration 外固定、normal calibration 与未来 normal exchangeable，且使用标准 split-conformal one-sided rank p-value，非随机时最小 p=1/21≈0.0476，α=0.05 时通常对应严格超过最大正常校准分数（平局规则另定）；原实验的线性 q95 插值不是该 order-statistic 规则。这个正常 marginal 控制不等于给定训练样本的高置信FPR证书、异常 recall/FN 保证、选择后条件风险、跨类或 shift 保证。若在同一批 cal 选参考、定分数、定拒判并校准，简单套用保证无效，须证明对称性或独立角色。

## 三、Gap 判断与候选取舍

**结论：目前对 A 的宽泛提法为 NO-GO AS NOVELTY CLAIM；方向 A 仍可作为局部诊断问题，研究 gap UNVERIFIED。** Lee & Kang v2 已直接覆盖 reference resampling + 每 query score instability + selection，Beyond Benchmark Scores 已覆盖工业DINO、正常cal和多个reference seeds。简单改为工业图像、K4或换指标属于任务/应用差异，不能自行证明重要的机制创新。其 centroid 理论不适配 hard-min patch 1NN 是一个**待证的差异**，并不证明没有别的更近工作，也不证明足以发表。

如果继续研究，唯一值得核验的狭窄差异是：在来源身份为单位、每来源有8个强相关旋转视图的 K4 hard-min patch bank 中，有限参考的重采样能否估计**未来真实新来源替换**引起的 query 判定敏感性，并与固定参考数的外部替换一致？这先是 estimand/measurement 问题，不是异常错误的无监督保证或新网络。替换测得的不同之处仍可能来自来自不同采集/正常子群和正常cal适配；需要正常reference source独立来源和足够来源数才能将其作为总体评估。K4有放回抽4次共有256个有序样本，四源各出现一次概率为24/256=9.375%，唯一source数期望为4×(1−(3/4)^4)=2.734375；bootstrap具有唯一来源不足与极值硬minimum不光滑风险；8个旋转不是8个来源，bootstrap 重复样本对硬minimum不增加bank信息，不能套用平滑均值的渐近/1/sqrt(n)公式。没有 source 独立的 provenance 或足量正常参考时，本问题不可识别、应停止而非换个分数声称进展。

更强的延伸主张“正常来源稳定性可预测异常漏检”是另外的经验假设：可能成立也可能失败；必须预先冻结风险指标、独立标签测试，以及正常误拒、剩余FN/FP、相同覆盖率选择性风险。不能以现有379张历史图挑选最有利定义或阈值。

B（calibration tail）优先作为必要控制与统计限制，不能把bootstrap q95/普通conformal当新机制；C（空间证据）只保留为辅助解释，先有 B1/CFF/SubspaceAD/读出混杂，不能包装成可部署的稳定性证明。此前不同来源 LO O 与硬min winner margin 的数学耦合及 RCA NO-GO 原样保持。

## 四、下一步可审议的最小设计（NOT RUN）

目标先选**一个**：无标签逐query instability 的可测量性，而非先做异常错误选择或设计网络。以下仅供未来决策，不是运行许可或冻结合同。

- 数据资格：固定四类已有样本与采集来源清单；逐 source 的SHA、来源及可能近重复须核，按 source 分配 bank / held-out replacement / normal calibration，旋转绑定 source，bank 恒定 K=4。当前每组四源不足以估计 source 总体；多seed的12个正常来源不自动等于12个独立物理来源。候选来源不足或无法核验则 BLOCKED。任何补采/新增数据、预算与用途均须单独落实。
- 冻结比较：每个 query，预先固定同一源池的 K4 reference replacement（1-source替换、保持bank大小）；比较 source bootstrap预测的 instability 与 held-out source替换下实际波动。报告原始score相关、阈值相对margin、每图决策翻转、成对差异与原/重校准阈值两种口径。普通 bootstrap SD、source LOO margin、绝对score、阈值距离、随机对照均为必要基线；硬min下LOO和best–second关系不能重复当创新。参考复用成本、计算次数、额外采集数量都要匹配或列明。
- 只用独立正常 query 的角色资格先检验波动；不在现有 test 标签上选变体。若后续要评价是否预测错误，需先确定新图的标注与独立来源、类别及校准角色，封存风险预测后解封标签；报告每类、正常误拒、异常漏检、未拒样本FP/FN、固定覆盖率和随机/score-margin强对照，并把同query跨seed作为配对或分层聚类，绝不按seed扩充独立样本。未暴露确认集另行取得许可。
- 停止条件：① source 无可验证独立性/数量不足；② bootstrap在held-out replacement下无稳定预测力或不优于 margin；③ 重复参考变动与新source替换不一致；④ 风险信号只能靠异常标签反向选；⑤ 拒判减少漏检只是以大量正常误拒或更低覆盖换取。科学假设检验、计算预算及停止阈值须在实际可用样本量与资产审计后先行冻结，不能由本草案冒充预注册。

## 五、审计范围和复核

无新数据分析/模型推理/GT/GPU，来源为作者论文及既有 v2 结果。独立 reviewer 查核可辨识性、最接近论文及理论/指标边界；未独立复现任何论文。IEEE Access论文PDF不可取得，故 `FULL_PAPER_REVIEW_BLOCKED`；其原文获取前仍不能声称完成全球查新或发现明确gap。
