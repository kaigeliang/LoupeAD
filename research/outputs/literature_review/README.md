# 基础与扩展文献 Literature Review

阅读与整理日期：2026-10-21。范围：用户截图 Section 4 的 **10 篇基础文献 + 前期扩展的 12 篇独立论文，共 22 篇**。WinCLIP / WinCLIP+ 不重复计数；PatchCore 只补 supplement；supplements 和版本对照另列来源，不增加论文数。

本页保留基础概念、十篇阅读卡与整体研究脉络；[扩展综述](extended_review.md)包含 ReMP-AD、APRIL-GAN、WinCLIP、MuSc、AA-CLIP、AdaptCLIP、SubspaceAD、TokenCLIP、LogSAD、SPDL、RobustFSAD 与参考污染研究的逐篇分析，以及跨路线失败比较、插件重叠和模型准备边界。新增文献不是自动新增的实验承诺。

这组文献展示了工业异常检测的四类关键选择：如何描述正常、怎样提取局部特征、如何把局部证据转成整图判断、怎样在实际误报约束下评价系统。**更强的 backbone、更多模型或更复杂的融合，都不能单独证明改进成立。** 我们仍以通用插件为长期目标，但先用这些区别建立诊断框架，不提前决定插件内容。

本文逐篇核对了原文方法、实验或局限所需章节，并查看关键图表；具体页码见 [阅读记录](reading_log.json)。长文与附录采用明确范围的定向阅读，不声称通读所有附录、所有表格或参考文献。此前扩展清单只用于找回材料；新分析以重新阅读的原文为依据。

所有主要技术结论用 `LR-*` ID 对应 [证据台账](evidence_ledger.csv)。`AUTHOR_RESULT` 包含作者报告的设计与实验，`VERIFIED` 仅表示原文支持；我们没有独立复现这些结果。基础综述三条推测，以及[主备方向](direction_selection.md)的两个候选假设，均为 `OUR_HYPOTHESIS / UNVERIFIED`。没有模型推理、训练、GPU 作业或新算法实现。

## 一、先把对象和任务分清

| 角色 | 本次文献 | 应怎样使用 |
|---|---|---|
| 数据集与评估协议 | MVTec AD、MVTec AD 2 | 学习缺陷定义、数据划分、评价与部署边界 |
| 视觉特征骨干 | DINOv2 | 生成 image/patch embeddings；需要另接正常建模与评分 |
| 正常特征建模 | PaDiM、PatchCore、AnomalyDINO | 正常分布、记忆库与局部匹配 |
| 重建与合成异常学习 | DRAEM、CutPaste | 用正常图构造训练任务，学习特征或判别边界 |
| 视觉语言迁移 | AnomalyCLIP | 从辅助异常数据学习通用正常/异常提示，再迁移目标域 |
| 高效蒸馏与全局建模 | EfficientAD | 同时处理局部结构与部分逻辑异常，并明确计算成本 |

因此，10 篇阅读材料不是 10 个需要全部运行的检测器。DINOv2 已作为 AnomalyDINO 的 backbone 出现，不能再单独计为第二个 detector。MVTec AD 2 用于理解鲁棒性问题，不意味着本轮下载新数据或把课程主数据从 VisA 改掉。[LR-MV01, LR-DI01–03, LR-M201]

### 1. Normal-only、few-shot 和 zero-shot 是不同维度

Normal-only 描述目标训练数据只含正常样本；few-shot 描述目标正常参考图数量很少；zero-shot 必须说明“对哪个目标、哪一类数据而言没有样本”。AnomalyCLIP 不用目标训练样本，但用辅助异常图和 mask 学习提示。DRAEM/CutPaste 不用真实目标异常训练标签，却使用合成异常及其自动生成的训练标签。PatchCore/AnomalyDINO 不做目标梯度训练，仍需构建正常记忆库；PaDiM 还要估计分布参数。[LR-PD01, LR-PC01, LR-DR01, LR-CP01, LR-AC01, LR-AD01]

“backbone frozen”只说明骨干参数不更新，不能据此省略 prompt 学习、Gaussian 拟合、coreset 选择或正常校准的预算。

### 2. Patch embedding 是什么

把图像表示成网格，每个网格位置有一个特征向量。它描述的内容不一定局限于网格对应的原始像素：CNN 有 receptive field，Transformer 有跨 token 交互。DINOv2 的 14×14 patch 大小也不意味着每个最终 token 只依赖那 14×14 像素。EfficientAD 特意用受限感受野 PDN 增强局部对应性；AnomalyCLIP 则通过 DPAM 改变局部 token 信息混合。[LR-PD01, LR-DI01, LR-AC01, LR-EF01]

### 3. 正常建模与 nearest-neighbor anomaly scoring

对 query patch 特征 $q$ 和正常 bank $\mathcal M$，检索型方法使用

$$d(q,\mathcal M)=\min_{m\in\mathcal M}\delta(q,m).$$

距离大表示找不到相似的正常证据，未必已经解释“为什么异常”。PatchCore 使用欧氏距离的局部特征路线，AnomalyDINO 使用 cosine distance。PaDiM 则比较同一空间位置的正常分布：

$$s_{ij}=\sqrt{(q_{ij}-\mu_{ij})^T\Sigma_{ij}^{-1}(q_{ij}-\mu_{ij})}.$$

这使“正常内容出现在不同位置”对两类方法有不同含义；不能只看都产生热图就认为接口和机制相同。[LR-PC01, LR-AD01, LR-PD01]

### 4. Image-level 与 pixel-level 指标

- **Image AUROC/AP**：对整张图片的异常分数评估排序；正常与异常图片各是一条样本。
- **Pixel AUROC/AP**：对像素分数和 mask 评价；大面积正常背景、缺陷大小和正例比例会影响解读，尤其 AP 不能脱离正例比例比较。
- **AUPRO**：每个 connected anomaly region 先计算覆盖，再按区域平均，对不同大小缺陷更均衡；必须说明 FPR 积分上限和归一化。[LR-PD02, LR-M202]
- **阈值处 FPR/precision/recall/F1**：回答实际 OK/NG 决策问题。好的排序指标不能保证仅用正常验证数据选出的阈值有效。[LR-MV02, LR-M202]

不能因为某论文 pixel AUROC 高于 image AUROC，就断言它“局部证据在聚合中丢失”：两个指标的样本空间不同。需要对同一缺陷逐阶段追踪，且 AnomalyCLIP 的 image head 并非直接对 anomaly map 取 max。[LR-AC02, LR-H02]

## 二、十篇论文的逐篇阅读卡

### 1. MVTec AD：先把工业异常检测问题定义清楚

**论文**：Paul Bergmann, Michael Fauser, David Sattlegger, Carsten Steger. *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*. CVPR 2019。阅读 CVF 会议版，重点 PDF pp.1–8、Section 3–4、Figure 3、Tables 1–3。[原文](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.pdf)

**问题与贡献**：工业缺陷通常是同类物体上的微小偏离，不能只用自然图像跨类别 outlier detection 代替。数据集用正常训练图、混合测试图与像素级缺陷标注，同时评价检测和定位，包含物体与纹理类别。[LR-MV01]

**重要证据**：原文不仅比较 autoencoder、GAN、预训练特征和传统方法，还给出 normal-only 阈值估计程序。Figure 3 和 Table 3 显示，能产生较好的异常排序不等于在所选阈值下得到准确区域；这是评估与部署之间的差别。[LR-MV02]

**边界与项目启示**：这是一份数据集/基线研究，不能把它的某个旧基线失败当成现代所有模型的缺陷。我们要继承的是正常数据预算、图像/像素任务分离和正常验证阈值原则；课程主实验仍使用 VisA。原文按类别给出的最小缺陷面积等决策假设也需披露，不能当免费信息。

### 2. PaDiM：把“正常”存成逐位置概率分布

**论文**：Thomas Defard, Aleksandr Setkov, Angelique Loesch, Romaric Audigier. *PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization*. ICPR 2020 workshop，proceedings 2021；阅读 arXiv v1（2020-11-17），PDF pp.1–7。[原文](https://arxiv.org/pdf/2011.08785v1)

**方法**：拼接 CNN 多层 patch features，在每个空间位置拟合 multivariate Gaussian；用 Mahalanobis distance 得到 anomaly map，再取最大值作 image score。跨层相关性、随机降维和 map 平滑均是已有设计。[LR-PD01–02]

**已解决与剩余边界**：不需要目标梯度训练，推理不随全部训练样本逐一搜索。原文也做过非对齐图像实验，表现优于其比较对象，但相对原始数据仍下降；这不能被改写为“完全不怕位姿变化”。存储成本依赖网格和协方差维度，而不是一句“Gaussian 比 bank 更轻”就能决定。[LR-PD02]

**我们的推导**：若每个位置只有 K 个向量，样本协方差 rank 至多 K−1，K=1 时原式的 K−1 分母还需要额外处理。正则项可以解决可逆性，却不保证统计估计可靠。这是公式引出的待验证问题，不是我们已经跑出 K=1 失败结果，也不是作者明确报告的对应实验。[LR-H01]

**项目角色**：它提供与无位置检索不同的正常建模对照；是否新增运行，应由诊断问题决定，不必为了增加模型数量先适配。

### 3. PatchCore：覆盖正常 patch，并控制检索成本

**论文**：Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler. *Towards Total Recall in Industrial Anomaly Detection*. CVPR 2022；阅读 CVF 会议版主文 PDF pp.1–8。[原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)

**方法**：局部邻域聚合中层 CNN 特征，用 greedy coreset 减少正常 memory bank，再做 patch nearest-neighbor scoring。原文整图分数还包含邻域重加权，定位由 patch 分数上采样/平滑得到；不能把论文 Eq.7 自动当作任意源码配置的真实行为。[LR-PC01]

**重要实验与局限**：原文已比较 coreset、随机抽样、特征层和 neighbourhood；Section 4.5 / Figure 6 明确研究从 1 到 50 张正常图的 low-shot 条件。因此，“将 PatchCore 用于少样本”本身不是新增贡献。作者在 Limitations 中明确指出预训练特征的可迁移性限制。[LR-PC02–03]

**项目启示**：coreset、局部上下文、多层特征、近邻重加权都属于必须尊重的强已有组件。若后续研究 reference utilization，需要区分 bank 来源、覆盖、压缩和匹配；改变这些因素的收益也可能只来自更大的正常数据预算。

### 4. DRAEM：让重建与分割判别共同学习

**论文**：Vitjan Zavrtanik, Matej Kristan, Danijel Skočaj. *DRAEM – A Discriminatively Trained Reconstruction Embedding for Surface Anomaly Detection*. ICCV 2021；阅读 CVF 会议版 PDF pp.1–8。[原文](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf)

**方法**：从正常图合成异常，重建网络恢复正常内容；判别网络输入原图与重建图，学习分割异常。Perlin mask、外部纹理和随机 blending 产生图像及训练 mask；整图分数来自局部均值平滑后的 map 最大值。它需要训练，不能作为“只加载 frozen backbone 就能用”的方法。[LR-DR01]

**有证据的剩余问题**：作者明确讨论缺失部件：缺失位置露出的背景本来就常见，模型可能只对断口小区域响应，而非整个应有部件区域。另一类偏差是 ambiguous annotation 与视觉缺陷不完全一致，评价分数不总是等价于视觉上更差。[LR-DR02]

**消融与启示**：仅重建或仅判别都不等同完整 DRAEM；纹理、形状、opacity 和 augmentation 已有消融。合成异常、联合重建/分割和学习差异度量不能直接成为我们的创新名称；“缺失内容也是异常”则提示局部外观与完整性关系可能是不同问题。[LR-DR03]

### 5. CutPaste：用局部不规则的代理任务学习表征

**论文**：Chun-Liang Li, Kihyuk Sohn, Jinsung Yoon, Tomas Pfister. *CutPaste: Self-Supervised Learning for Anomaly Detection and Localization*. CVPR 2021；阅读 CVF 会议版 PDF pp.1–8。[原文](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_CutPaste_Self-Supervised_Learning_for_Anomaly_Detection_and_Localization_CVPR_2021_paper.pdf)

**方法**：先区分正常图、CutPaste 图和 scar 形状变体，学习能识别局部不规则的 representation；再用正常 embeddings 拟合 Gaussian density estimator。定位需要 patch representation 版本，不能把整图 classifier 的可视化直接当成同样的密集检测器。[LR-CP01]

**关键区别**：这里合成扰动被作为应区分的代理类别，不是把所有变换后的图都当正常去学习不变性。原文还对比 semantic outlier 和工业缺陷任务：适合前者的变换学习不一定适合后者。[LR-CP02]

**残余边界**：Table 3 的 fine-tuning 并非每类/每层都提高，说明 target adaptation 可以牺牲已有区分能力。不能据此宣称所有合成缺陷都导致过拟合；更稳妥的问题是代理任务与真实异常定义是否一致，以及正常特征拟合是否充分。[LR-CP03]

**项目启示**：若以后考虑合成数据，要披露训练与额外监督，不能和无需 target gradient training 的原版方法混作零成本插件。本轮不运行训练。

### 6. DINOv2：提供特征，不替我们定义工业缺陷

**论文**：Maxime Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR，论文页眉 01/2024；阅读 arXiv v2（2024-02-02），首次公开 2023-04-14。完整作者与本次阅读页码见 source_manifest。[原文](https://arxiv.org/pdf/2304.07193v2)

**方法与贡献**：在 curated LVD-142M 上进行大规模 self-supervised pretraining，结合 image-level DINO、patch-level iBOT 等目标，并把大模型蒸馏成较小模型。其价值是可迁移的 global/local features，而非一个开箱即用的工业异常评分函数。[LR-DI01, LR-DI03]

**与项目直接相关的证据**：PCA 前景划分、物体部件对应、跨图 patch matching 在原文已经展示；AnomalyDINO 在此基础上定义正常 bank 和异常评分。不能把 PCA foreground 或直接换 DINOv2 当成我们第一次提出的机制。[LR-DI02]

**边界**：跨任务迁移和高分辨率 dense prediction 的结果，不证明每个工业缺陷在 embedding 中都可分；也不证明某种 PCA mask 在所有对象上正确。这个工业适用性问题需要 detector 与具体数据来检验，而不是替 DINOv2 虚构一份作者未报告的工业失败实验。[LR-DI03, LR-AD04]

**当前资产关系**：现有 AnomalyDINO 已准备 DINOv2-S/14 权重并做 CPU 结构检查；没有真实特征结果。DINOv2 不单独计数为另一种检测器。

### 7. AnomalyCLIP：用辅助监督学习 object-agnostic prompts

**论文**：Qihang Zhou, Guansong Pang, Yu Tian, Shibo He, Jiming Chen. *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*. ICLR 2024；本综述用 arXiv v8（2024-03-16，ICLR banner），不拿 2026 v12 内容追溯成会议版结论。[原文](https://arxiv.org/pdf/2310.18961v8)

**方法**：学习正常/异常的 object-agnostic prompts，利用辅助数据的 image labels 和 pixel masks 联合优化；冻结 CLIP backbone，同时加入文本 token tuning、DPAM 和多层局部信息。这解决的是原始 CLIP 偏向物体语义的适配问题，不是整个系统没有训练。[LR-AC01]

**评分路径**：整图异常来自 global visual embedding 与文本的相似度；定位来自多层局部图、插值和 Gaussian smoothing。这意味着修改定位图不必然改变原版 image score。[LR-AC02]

**剩余边界**：原文辅助医疗数据对照中，不同目标域有收益也有退化，说明辅助域仍影响迁移；不能把该医疗结果直接当成 VisA 的同一机制证据。所试 prompt 近义词总体稳定，但长度、深度与细节仍有作用，不能凭直觉把“提示词很敏感”设成主瓶颈。[LR-AC03–04]

**项目启示**：严格 zero-shot 的版本若被加上目标正常 reference 或校准，整个系统的信息预算与声明必须改变。它适合与 AnomalyDINO 比较“文本正常性”与“视觉参考正常性”，但不应强迫两者共享同一 bank 接口。

### 8. AnomalyDINO：少量正常参考的 DINOv2 patch 检索

**论文**：Simon Damm, Mike Laszkiewicz, Johannes Lederer, Asja Fischer. *AnomalyDINO: Boosting Patch-Based Few-Shot Anomaly Detection with DINOv2*. WACV 2025；阅读 CVF 主文及对应 supplement 指定章节。[主文](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf)、[补充材料](https://openaccess.thecvf.com/content/WACV2025/supplemental/Damm_AnomalyDINO_Boosting_Patch-Based_WACV_2025_supplemental.pdf)

**方法**：DINOv2 patch cosine nearest-neighbor matching，正常 bank 可含旋转 reference；可选 PCA masking；原始 patch 距离最高 1% 的均值作 image score，定位再上采样和平滑。以上均为既有组件。[LR-AD01]

**明确局限**：只要每个局部 patch 都能匹配正常 bank，错误组合关系也可能被接受；补充材料以 MVTec Cable Swap 举例。缺少完整正常模式的参考图会造成正常变化误报。PCA masking 本身也可能错删目标区域。[LR-AD03–04]

**旋转问题的准确位置**：作者已经比较原版旋转、关闭旋转及 informed/agnostic preprocessing，并报告某些 VisA 类别旋转可能降低检测能力。关闭旋转是需要尊重的已有简单控制，不是尚未被发现的创新。我们准备的匹配来源追踪还没运行，不能把原文现象当作自己的诊断结果。[LR-AD02]

**项目角色**：课程核心 few-shot 路线；可以检查 reference、匹配、mask、map 与 image aggregation 各阶段。是否有跨模型可复用干预，仍需之后诊断。

### 9. EfficientAD：局部与全局分工，同时约束效率

**论文**：Kilian Batzner, Lars Heckler, Rebecca König. *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*. WACV 2024；阅读 CVF 主文方法、实验与 Limitations，PDF pp.3–8。[原文](https://openaccess.thecvf.com/content/WACV2024/papers/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.pdf)

**方法**：轻量 PDN teacher 与 student 处理局部结构异常；autoencoder 处理部分全局逻辑关系，并让额外 student 输出学习其正常重建偏差。hard feature loss 与预训练图上的 penalty 控制学习行为。[LR-EF01]

**与“通用插件”最相关的已有工作**：用独立正常 validation 的 quantiles 将局部/全局 map 归一化后融合，再用最大值作整图分数；原文对 normalization、训练损失和成本都有消融。所以“把局部和全局融合”或“正常分位数归一化”不能直接作为我们的新贡献。[LR-EF02]

**作者明确局限**：精细逻辑异常仍有困难，如细小长度差；此外需要目标训练，尤其 AE 学正常结构。标题里的 millisecond latency 对应原文设备与计时方法，不是我们本机或少样本协议的承诺。[LR-EF03]

**项目角色**：学习局部/全局互补及真实效率评价的重要对照文献；在当前禁止训练的阶段，不因读过论文就列为已准备可运行模型。

### 10. MVTec AD 2：把小缺陷、边界和真实分布变化放回评估

**论文**：Lars Heckler-Kram, Jan-Hendrik Neudeck, Ulla Scheler, Rebecca König, Carsten Steger. *The MVTec AD 2 Dataset: Advanced Scenarios for Unsupervised Anomaly Detection*. IJCV 134, article 175，2026-03-09；首个 preprint 2025-03-27。本综述明确使用 2026 final article，不等同 2025 v1。[原文](https://link.springer.com/content/pdf/10.1007/s11263-026-02743-0.pdf)

**问题与设计**：更复杂的正常变化、透明/反光/重叠物体、微小和边缘缺陷，以及真实改变的光照，使模型不仅要识别局部离群，也要面对训练时未见的成像变化。它还通过私有 GT 的评估服务器限制测试过拟合。[LR-M201]

**评价重点**：PRO 按区域平均，与逐像素 TPR 不同；本文主要采用更严格的 AU-PRO FPR 上限 0.05，也讨论常用 0.30。作者另外用正常验证数据选阈值并报告二值 F1。两种积分区间不能混成同一个排行榜，高 ranking 分数也不保证稳健 threshold。[LR-M202]

**结果与剩余问题**：光照变化对方法影响不同；提高分辨率可以恢复细节，却会提高延迟和显存。该论文还把更可靠的阈值估计、高效高分辨率处理和更多模型覆盖列为后续方向。[LR-M203]

**项目启示**：我们应报告缺陷尺度、图像边界、正常误报、部署阈值和成本，不只选择一张漂亮热图或单一 AUROC。这里的现象来自 MVTec AD 2，不能写成本项目已经完成的 VisA 鲁棒性实验；本轮不扩数据集。

## 三、把十篇连成一条研究脉络

MVTec AD 定义了“正常图学习、异常图检测和定位”的工业问题。PaDiM 与 PatchCore 展示两种不同的正常信息压缩：前者把各位置特征拟合成参数分布，后者保留可检索的正常局部证据。DRAEM 和 CutPaste 则说明，可以用正常图构造代理监督，但任务和合成方式决定学到什么。[LR-MV01, LR-PD01, LR-PC01, LR-DR01, LR-CP01]

DINOv2 改善特征获取，AnomalyDINO 用更强视觉表征简化少样本检索；AnomalyCLIP 从辅助监督中学习跨对象的异常语义。它们改变的不只是模型规模，还改变了正常性来源和目标/辅助数据预算。EfficientAD 将局部结构与全局关系分开建模，提示不能仅靠强局部响应解决所有逻辑问题。[LR-DI01, LR-AD01, LR-AC01, LR-EF01]

MVTec AD 2 再把高分辨率、真实分布变化、低误报部署和算力代价带回讨论。由此更合理的研究问题是“哪个阶段、在哪类缺陷和预算下不够”，而不是“再叠多少个模型”。[LR-M201–203]

完整信息预算、拟合类型和评分路径见 [comparison.csv](comparison.csv)。这里不把不同数据集、辅助监督、shot、分辨率和阈值条件的论文数字排列成新的 SOTA 榜。

## 四、哪些已经做过，哪些只能算待验证机会

| 想法 | 本清单已经存在的对应工作 | 我们需要额外证明什么 |
|---|---|---|
| 多层 patch 特征/局部上下文 | PaDiM、PatchCore、AnomalyCLIP [LR-PD01, LR-PC01, LR-AC01] | 明确当前失败来自何处，具体新增机制超出已有组合 |
| 正常 bank 压缩与代表性选择 | PatchCore greedy coreset [LR-PC01] | 在相同正常预算下，解决哪种被保留/丢弃的有效信息问题 |
| 前景 masking | DINOv2 PCA、AnomalyDINO masking test [LR-DI02, LR-AD04] | 不能只重新加 mask；需证明如何避免真实缺陷被错删 |
| 旋转/关闭旋转、top-score 聚合 | AnomalyDINO 已有控制与讨论 [LR-AD01–02] | 匹配来源追踪可作为诊断贡献，但未运行且未自动构成算法创新 |
| 合成异常与局部代理任务 | DRAEM、CutPaste [LR-DR01, LR-CP01] | 合法预算下的任务差异、泛化、副作用和训练成本 |
| 局部/全局信息融合 | EfficientAD；AnomalyCLIP glocal 优化 [LR-EF01–02, LR-AC01] | 区分训练目标、特征/图融合与独立 image head，不混为同一机制 |
| 正常数据校准与图归一化 | MVTec AD 阈值、EfficientAD quantiles、MVTec AD 2 阈值基线 [LR-MV02, LR-EF02, LR-M202] | 校准是否仅改善部署点，是否改变融合，收益是否超出简单对照 |

**可能值得继续诊断的三个问题，不是已确定主备方向：**

1. **正常证据覆盖与使用**：对 reference-based 方法，分别测正常变化没被观察、bank 压缩遗漏和错误匹配。先对照固定随机参考、合法增加参考、原版 coreset 和关闭旋转；若这些足够，就不再声称需要新模块。[LR-PC01–03, LR-AD02–03]
2. **异常信号的阶段变化**：导出 native scores、空间处理后的 map 与实际 image score；同一缺陷在什么位置变弱，正常 FP 又在哪里增加？先检查原生聚合、max/top-percent、无平滑等简单控制；AnomalyCLIP 独立 global head 单独分析。[LR-AC02, LR-AD01, LR-H02]
3. **排序与部署阈值的差别**：固定模型与样本，仅用正常校准拟合阈值，比较部署 FPR、缺陷 recall 和正常损害。若只是统一严格单调变换，同一评分总体的 ranking 通常不变；不能把调色或缩放当 AUROC 创新。跨类别 pooling、不同分支缩放和 map fusion 需另分析。[LR-MV02, LR-EF02, LR-M202, LR-H03]

扩展阅读进一步收紧了这张表：**MuSc 的 RsCIN 已是跨不同方法家族的插件，SPDL 已做 DINO 引导 CLIP 图细化并跨 CLIP 方法验证，ReMP 已测试模块迁移；SubspaceAD 也报告旋转负作用。** 因而“通用插件”“DINO+CLIP”“关闭旋转”都不能单独作为创新。[LR-MS02, LR-SP01–03, LR-RM03, LR-SA02]

AA-CLIP / AdaptCLIP / TokenCLIP 已覆盖轻量 adapter、上下文与残差、token 自适应语义；LogSAD 已覆盖显式结构与校准；DT20 已研究不可信参考的净化。详见[扩展综述的重叠表](extended_review.md#五哪些创新说法需要收紧)。22 篇也不是穷尽检索，**不能据此宣称任何问题“没人做过”**。选出具体机制后仍需补最近邻文献和固定源码核对。[LR-AA01, LR-AT01, LR-TK01, LR-LG01, LR-CT01]

## 五、通用插件目标怎样保留

“通用”至少有三层：接口可接入、冻结后可迁移、作用于同一失败机制。统一输出格式最多证明第一层。若一个模块依赖正常 reference bank，它就不能在保持严格 target-data-free 预算的同时直接套到 AnomalyCLIP 上；加目标参考后可以研究，但必须换信息预算声明。

D026当前选择AnomalyDINO单宿主、固定bank的query特征重分配最小验证，并用同W score-map控制检验feature层介入的必要性；不要求AnomalyCLIP共同开发或共同失败。仅在AD初步有效并冻结规则后才考虑AC迁移；看过迁移结果再调参，应记为新开发并保留新的独立确认边界。[LR-H02, LR-H06]

扩展方法帮助辨别“通用”的证据强度：MuSc RsCIN 已跨检索/重建等方法，但依赖测试 cohort 与全局特征；SPDL 迁移集中在 CLIP 家族且有额外 DINO / normal bank 预算；SubspaceAD 是不同的正常子空间评分，适合作为未来机制迁移的候选对照，不是现成的共享故障证据。既有插件同样有指标下降和失败案例，后续应比较净收益与正常损害。[LR-MS02–04, LR-SP02–04, LR-SA01–03]

本次不再把旧 5 核心模型池当作执行承诺，也不靠模型数量推断课程得分。

## 六、下一步与未解决问题

当前完成的是基础十篇与扩展十二篇的统一 Literature Review，以及此前的可恢复仓库整理。真实特征、异常匹配来源、检测指标、插件收益与跨模型迁移仍未运行。
最新D026收敛为AnomalyDINO K4/seed17最小验证：固定原生bank、query-only ×2，M0–M4比较native、bilinear-query、AnyUp-query、same-W-score与672原版高分辨率；详见[当前协议与停止规则](direction_selection.md)。LR-H06是条件性假设，仍未验证；后处理回退和参考增强备选暂缓，不恢复旧执行计划。
后续已完成[阶段接口、固定基线与合成CPU检查](../spatial_cpu_prep/README.md)，没有真实推理或候选算法。PR-Net本地未找到全文后按用户指示跳过精读，详见[预览级重叠边界](prnet_overlap.md)，不增加已读论文计数。

- 静态下一步：补完D026的AD/AnyUp权重与许可、RGB/normalize/mask/几何、同W桥及成本规格；源码核对见[固定版本记录](feature_upsampling_review.json)。AC/LOO/L2/L3后置；不下载大权重、不实现候选，保留此前CPU资产。
- GPU执行：D027已完成HPC AD五臂最小验证，D028为当前M2接法开发集NO_GO，回执见[执行记录](../ad_upsampling_d027/README.md)；AC、全量E0、训练与confirmation不在本次范围。
- 仍未决：哪个失败机制在 VisA 上存在、是否共享、简单基线是否足够、插件应依赖何种输入、额外正常预算与实际设备。
- 文献边界：MVTec AD / ReMP / SubspaceAD 首次公开日期未独立核验；部分长文附录未全部读；部分在线入口受限，使用声明版本的本地原文。扩展源码未全部审计，权重可用性的历史快照不等于当前可运行。完整来源、哈希和访问情况见 [source_manifest.json](source_manifest.json) 与[扩展准备边界](extended_review.md#六从文献角色到实验角色仍有一道验证)。

已有报告草稿没有在本轮改写或同步；后续可在这份综述基础上精简为英文 Related Work，不将尚未验证的机制和收益写成既成事实。
