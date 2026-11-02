# 已有证据能否支撑分析型论文？

判断：**可以写出一条有实证支撑的统一分析故事，值得先写完整；当前证据尚不足以认定已达到 CVPR 接收强度。** 没有新方法、没有全面更高分，不是关闭分析论文的理由。历史方法 STOP 只关闭对应改进主张，不关闭其中可复用的科学观察。本轮不启动实验。

建议题目：**When Does an Anomaly Detection Gain Actually Repair a Defect?**
副题：*A Controlled Study of Detection, Localization, and Normal-Image Cost*。
这是论文定位草案，不是已证实的新颖性声明。

## 一句话论点

在我们已测试的少样本工业异常检测系统中，图像判定改善、局部缺陷证据改善和最终报告出缺陷，并不一致。只检查平均指标或一个输出层，会把部分失败迁移误认为失败修复；逐病例关联图像报警、区域证据和正常代价，能区分这些变化。

不能扩大为“现有异常检测普遍靠捷径”“所有收益都是虚假”“所有骨干均未学习缺陷”。也不把我们自定的保护门槛当作论文价值的唯一判据：局部阳性应写，未过门的原因也必须写。

## 叙事顺序与已有支柱

| 章节作用 | 已有观察 | 支持的解释 | 还不能推出 |
|---|---|---|---|
| 建立实际问题 | 十二类基线完整；native AD K4 AUROC92.61%、recall73.00%、FPR6.33%，常规指标和运行点均记录 | 排序、运行点、定位需共同解释 | “AUROC无用”或新发现仅是指标不一致 |
| 追问收益来源 | crop六类、三seed、四条件：Hi/Lo I-AUROC同为97.04%；Lo recall87.67略高于Hi87.39；Hi有局部指标优势 | 图像收益不足以证明恢复高频缺陷细节；区分图像与定位的收益归因 | Lo完全消除了所有细节；高频对所有定位无价值 |
| 展示修复如何转移失败 | 边界回退：capsules shift FPR16.67→3.33，但edge pixel recall8.14→5.39；图像仍TP而边缘GT全失的原例 | 降正常响应的操作也可能删掉真实区域证据 | 所有背景抑制必然有害；一个案例解释所有类别 |
| 最清楚的系统级反例 | JOINT203地图不变，新增149次含小缺陷图像漏检判断（58原图），损失75次原已命中小区域 | 即使pixel指标不变，图像门控后“被报告的缺陷”仍会变化；分别平均两项不能描述联合结果 | 149/75是独立图像数；所有部署都采用图像门控 |
| 排除“选一个参考就好” | K8跨位置控制在原阈值下恢复69异常报警，同时新增141正常报警；GT-free差值未区分缺陷与正常 | reference操作会同时改变正常与异常解释；恢复数不等于低误报修复 | 原阈值结果等于重校准部署收益；参考混合本身是新理论 |
| 将无报警和无信息分开 | 单参考持续漏检病例有图内显著GT响应，却与正常图分数重叠；共同68例中21有某读出的低成本排序，47所有已有读出均高重叠 | 不能由二元错误直接诊断表征失败；读出/阈值和区域信息应分开 | oracle选读出可部署；所有47例缺乏可学信息 |

前五项可以构成主体。第六项用于解释边界。各实验使用不同已暴露队列，不能拼成同一批样本的连续因果链或合并计算一个总效应。主线是多个受控反例揭示同一种评价盲点，不是假称已经找到统一物理根因。

若系统显式只在 image-positive 时输出区域，实际报告区域可记为 `R(x)=1[s(x)>tau]·1[M(x)>eta]`。保持 M、eta 不变而改变 s、tau，就能改变 R。这个恒等关系本身不新；有价值的是已有真实病例、影响规模、正常代价以及对改进结论的影响。若应用始终输出地图、不用图像门控，必须并列报告该语义，不能把门控后指标强加为唯一正确评价。

## 辅助监督线如何使用

局部读出、图像-mask交换、静态位置先验对照有真正的阳性价值：空间对应信息可读出，不能简单归为整图常量偏移或所测试的静态位置模板。但同族/跨族差距与缺陷类型、形态混杂，47难例联合恢复4例且均macaroni2。把它放入“可读出信息不等于可迁移修复”的讨论，不能作为已经建立的产品外观因果机制。

同CLIP特征下辅助学习44/183、NN45/183的GT命中，适合解释为什么强简单对照会改变增益归因；不能写成作者完整方法失败。四角RGB关联及干预失败只能说明“关联不充分”，不能作为数据集捷径依赖的核心指控。

## 全部既有工作的取舍

- **正文支柱**：完整基线、Hi/Lo对照、边界回退、EA/JOINT门控、参考跨位置与正常对照。保留改善和损失，不按是否GO筛选。
- **附录或边界讨论**：共同漏检分层、同主干辅助读出、监督对应/静态空间先验、同族迁移与类型覆盖、背景关联及反证。它们不是同一个实验条件。
- **负结果登记**：热点、跨模型融合、PCA、top-only、ContextNormal、paired response、固定残差/谱/非线性方案。用于防止选择性报告；不逐个占正文，也不把很多失败当普适规律的证明。
- **资格与工程附录**：DPM/RHPM/RDR未运行阶段、MIRAGE来源隔离、ResAD实现资格、公开数据交叉审查、V3权限缺口、各类文献排重。它们解释为什么没做，不能充当检测效果证据。
- **补充benchmark**：MVTec AD已完成基线和shared测时可作为范围说明；目前不能声称本文主机制已在MVTec复现。AD2未评价。

范围依据：当前[实验总索引](../research/outputs/README.md)全部条目及[研究路线](../docs/RESEARCH_SCOPE.md)，关键定量叙述核到对应收尾/结果文件。本轮未重算全部历史原始地图；不能称“所有实验独立复现完毕”。

## 与现有分析工作的关系

- [AUPIMO（作者论文，2024）](https://arxiv.org/abs/2401.01984)已经讨论高AUROC/AUPRO与实际定位不一致，并以每图召回和正常图低误报范围改进评估。本轮读取作者摘要；不是全文排重。**只讲“高分不可靠/正常代价重要”不足以作为我们的新贡献。** 可能的区别在于逐病例的改进归因、图像门控和区域损失，而非再发明一个正常成本指标；这一差异仍需完整相关工作核对。
- [Localization Is All You Evaluate，CVPR2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Lilja_Localization_Is_All_You_Evaluate_Data_Leakage_in_Online_Mapping_CVPR_2024_paper.pdf)及[作者说明](https://research.zenseact.com/publications/localization-is-all-you-evaluate/)证明问题诊断可以成为核心贡献：其定位到具体数据泄漏，并重新评测使既有结论改变。本轮读取作者摘要/说明，未做全文复核。此例支持论文类型的可行性，不意味着我们的证据强度等同。

## 目前能交付什么，CVPR还缺什么

**现在能交付**：一篇结论限定清楚、含正负结果的课程分析报告；一版以上述问题为中心的研究叙事与图表布局。无须为了写作再试新模块。

**仍缺的研究论证**：
1. 精确区别于已有低FPR/逐图/联合检测定位评价；目前没有完整的新颖性证明。
2. 主体机制主要来自一条retrieval/crop家族与开发集；多种改法不等于多种独立方法。第二数据集的基线不能补成机制重复。
3. 将“平均改进掩盖具体损失”提升到会改变哪些已发表设计结论，需要直接对应、预算明确的既有方法证据；当前主要解释我们自己的改进尝试。
4. 区域单位、图像门控语义和正常成本要一致；any-hit/GT峰值不能代替完整区域恢复，反复使用数据的选择偏差需要披露。

这些不是要求必须创造一个新模块、必须更高分或必须完成物理因果识别。它们是在判断“读者会因这篇分析改变什么认识”。当前可合理选择**继续写分析故事，不继续发散找模块**；不能承诺只靠文字润色就已足够CVPR，也不应因为方法STOP就放弃已有insight。

## 可直接用于研究稿的摘要草案

Improvements in visual anomaly detection are commonly summarized by image-level and pixel-level metrics, but these summaries need not describe whether an originally missed defect is recovered. We revisit frozen-feature few-shot inspection through controlled comparisons of crop detail, spatial fallback, reference composition, and image-level calibration. In the evaluated settings, low-detail crops reproduce most image-detection gains, false-alarm suppression can erase localized defect responses, and changing image decisions can reduce reported defect coverage even when anomaly maps remain unchanged. Reference interventions also affect normal images, preventing recovered anomaly counts from being interpreted as cost-free repairs. Together, these observations motivate an instance-linked audit of image decisions, localized evidence, and normal-image cost. Our evidence is drawn from exposed development data and does not establish a universal mechanism or a new detector. It supports a narrower conclusion: assessing an improvement requires tracking which defects it recovers, which it loses, and at what normal-image cost.
