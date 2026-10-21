# 扩展文献：方法、剩余问题与创新重叠

更新：2026-10-21。本页与[基础十篇综述](README.md)共同构成当前 Literature Review，新增 **12 篇独立论文**，总计 **22 篇 primary papers**。PatchCore 已在基础十篇，只补读其 supplement；WinCLIP / WinCLIP+ 作为一个方法家族；DINOv2 是 backbone，不额外算一个 detector。

这里重新阅读了原文的方法、实验及自身局限相关章节，并查看关键图表。页码都是对应 PDF 页码；精确范围、版本、作者列表、哈希见 [source_manifest.json](source_manifest.json)。不声称读完所有长篇附录或完整审查所有模型源码。下述作者结果均未在本项目独立复现；效果 NOT_RUN。

本页将“作者批评前作的问题”“本方法消融中已经解决的问题”“完整方法仍有的问题”分开。后续论文的解释不是前作作者承认的缺陷，相关性也不自动成为因果证据。

## 一、补充模型路线

### 1. ReMP-AD：检索、语义与区域提示的结合

**论文与阅读**：Hongchi Ma, Guanglei Yang, Debin Zhao, Yanli Ji, Wangmeng Zuo. *ReMP-AD: Retrieval-enhanced Multi-modal Prompt Fusion for Few-Shot Industrial Visual Anomaly Detection*. ICCV 2025。重读主文 PDF pp.3–8 与 supplement pp.1–3；查看主文 p.8 消融表。首次公开日期仍未独立核验。[主文](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf)

**实际在做什么**：ICTR 结合 CTB / GPR 改善图文检索，VLPF 用视觉语言先验及区域信息融合。目标域需要 K 张正常参考，MLP 还要在辅助异常数据上训练；冻结 backbone 不等于全流程免训练。整图判断结合 global text score 与 fused map 的最大值，不能把它当作纯粹对 DINO 距离图改个聚合公式。[LR-RM01]

**还有什么问题**：Table 5 中加入 CTB 后，VisA 1-shot image AUROC 从 91.2 降至 90.9，说明优化定位与优化整图检测不总是同向；没有本项目配对重复和置信区间，不能据这一项归因到特定缺陷机制。补充 Table 9 以 VisA 四个指标的 AVG 考察 lambda，所读段落没有给出可直接沿用的独立 validation 选择协议；我们不能照着测试指标调参。[LR-RM02, LR-RM04]

**哪些已经做过**：作者已将 ICTR 接入 PromptAD，也把 VLPF 与 MuSc / APRIL-GAN 组合。因而“把检索与语义融合”“模块能迁移到别的方法”都不是空白；但这些表也不构成统一信息预算下、跨任意 backbone 的通用性证明。[LR-RM03]

**项目边界**：缺官方任务投影权重仍是既有准备记录中的运行障碍，不阻止论文审查。本轮未重新检索或训练补齐。此前静态代码观察不能被升级成实际 FN：例如区域分支的小 connected component 过滤，不等于原生 patch 路径中的异常必然消失。

### 2. APRIL-GAN：先对齐 CLIP 局部特征，再加入正常匹配

**论文与阅读**：Xuhai Chen, Yue Han, Jiangning Zhang. *A Zero-/Few-Shot Anomaly Classification and Segmentation Method for CVPR 2023 VAND Workshop Challenge Tracks 1&2: 1st Place on Zero-shot AD and 4th Place on Few-shot AD*. 阅读 arXiv 2305.17382v3（2023-10-11），PDF pp.2–6，查看 p.4 图表。它是 VAND workshop challenge technical report，不能写成 CVPR 主会方法论文。[原文](https://arxiv.org/pdf/2305.17382v3)

**实际在做什么**：CLIP 保持冻结，用辅助异常图像及 masks，通过 focal / Dice 等监督训练多层线性投影，让局部视觉特征能与正常/异常文本比较。few-shot 再加入目标正常参考 patch 的匹配分数。因此，它兼有辅助监督的语义路径与目标正常记忆路径；不是“完全零训练”的简单 CLIP baseline。[LR-AP01]

**还有什么问题**：作者已观察到 zero-shot 在复杂 macaroni 和 PCB 上会把正常部件判成异常，正常参考能缓解这类误报。说明通用异常文本本身并不能定义某一工业对象所有可接受的局部结构。作者对 segmentation / PRO 差异及辅助训练域影响给出讨论，但不能把这些解释当成已经独立验证的因果机制。[LR-AP02–03]

**创新边界**：线性局部对齐、正常参考相似度、文本分数与视觉分数融合都已有。它适合约束我们与 AnomalyCLIP 的比较：如果只给后者加正常 patch bank，应先与这类已有 few-shot 方案及 AnomalyCLIP+ 比，而不能只比较原版 zero-shot AnomalyCLIP。

### 3. WinCLIP / WinCLIP+：强简单基线不是单个全局 CLIP 分数

**论文与阅读**：Jongheon Jeong, Yang Zou, Taewan Kim, Dongqing Zhang, Avinash Ravichandran, Onkar Dabeer. *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*. CVPR 2023。阅读主文 PDF pp.3–8，查看 p.5；未补读独立 supplement。[原文](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf)

**实际在做什么**：用 state / template 组合构建文本 ensemble，用 window 的 image-level CLS 特征而不是直接假设原生 patch token 与文本已对齐；通过多尺度窗口与 harmonic aggregation 定位。WinCLIP+ 加入三尺度正常 reference association，并与语义信息形成整图判断。两者是同一家族的 zero-/few-shot 变体，不是两份独立迁移证据。[LR-WC01]

**还有什么问题**：无 AD 辅助梯度训练，仍使用 web-pretrained CLIP 与人工文本先验；“异常”的可接受偏离标准必须由文本或正常参考传递。窗口和分辨率也有真实计算开销，Table 8 与相关消融不能被简化成“多尺度永远免费有效”。本次主文阅读没有提供足够依据把任意类别失败都归因于语言缺陷，仍需逐例诊断。[LR-WC01–02]

**创新边界**：多尺度局部证据、prompt ensemble、正常 patch association 与语义融合已经存在。后续如果声称不训练的通用模块，至少要认真面对这种强简单基线。既有 Anomalib 实现是 reimplementation；本次没有核实原作者实现可运行，不能把二者混为“官方复现”。

### 4. MuSc：测试集合本身是信息来源，RsCIN 已是跨方法插件

**论文与阅读**：Xurui Li, Ziming Huang, Feng Xue, Yu Zhou. *MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images*. ICLR 2024；阅读 arXiv 2401.16753v1，PDF pp.3–9、16–18；查看 p.17 Table 11。[原文](https://arxiv.org/pdf/2401.16753v1)

**实际在做什么**：LNAMD 以不同邻域聚合 patch；mutual scoring 利用未标注测试图互相提供正常/异常线索，按距离区间聚合；RsCIN 用全局特征近邻约束重新计算 image scores。它不用目标正常训练集，却使用测试 cohort，属于 transductive inference，不能与逐张独立 query 的 zero-shot 预算混比。[LR-MS01, LR-MS04]

**已经有的通用性**：Appendix A.2.4 Table 11 已将 RsCIN 接到 SPADE、PatchCore、DRAEM、DSR、STPM、RegAD、APRIL-GAN 等方法上。使用固定设置和额外 ViT-L/14@336 global features。这直接否定“做一个图像近邻重评分插件就天然新颖”的假设。[LR-MS02]

**仍存在的问题与负结果**：Table 11 的 DRAEM image AUROC 为 98.0→97.9，AP 为 99.0→99.1，F1 不变；不能因论文概括性措辞就写所有方法、所有指标提升。Appendix A.2.3 说明异常 patch 也可能获得小距离，去掉最低距离区间又会增加 FP，存在取舍。缺少原生 global features 的方法需额外 backbone，cohort 规模也影响时间、内存及结果。[LR-MS02–04]

**对我们最直接的约束**：若插件用图像近邻重评分，应先与 RsCIN 做同 cohort、同全局特征、同预算比较；如果目标是独立 query，就必须说明为何不依赖其他测试图。冻结 confirmation 不能加入开发期 cohort，即使没有读取其标签。

### 5. AA-CLIP：辅助异常监督下的两阶段 residual adapters

**论文与阅读**：Wenxin Ma, Xu Zhang, Qingsong Yao, Fenghe Tang, Chenxu Wu, Yingtai Li, Rui Yan, Zihang Jiang, S. Kevin Zhou. *AA-CLIP: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP*. CVPR 2025。阅读主文 PDF pp.3–5、7–8，查看 p.8；未读独立 supplement。[原文](https://openaccess.thecvf.com/content/CVPR2025/papers/Ma_AA-CLIP_Enhancing_Zero-Shot_Anomaly_Detection_via_Anomaly-Aware_CLIP_CVPR_2025_paper.pdf)

**实际在做什么**：先让文本正常/异常表示解耦，再用视觉 residual adapters 对齐到固定文本 anchors；基础 CLIP 冻结，但 adapter 使用辅助标签和 masks 学习。不是任何 backbone 输出后都可即插即用的免训练操作。[LR-AA01]

**不要误读的实验**：Table 3 中直接 adapter 的退化被 residual 设计改善，这是已经处理的设计问题，不是完整模型仍必然退化。Figure 5 / Table 2 的 2/16/64-shot 主要指辅助训练量，不能当成目标正常参考 2/16/64-shot 与 AnomalyDINO 对齐。[LR-AA02–03]

**剩余边界**：作者在结论明确提到 full-shot 辅助训练的过拟合迹象，提示更大的辅助训练预算不必然更好；但这不能支持“AA-CLIP 在我们 VisA 的某种缺陷上必然失败”。已有 bounded search 未找到可直接下载的官方任务权重，本轮没有补训。小 adapter、异常语义对齐与分阶段学习都是已有工作。

### 6. AdaptCLIP：上下文与参考残差的联合比较

**论文与阅读**：Bin-Bin Gao, Yue Zhou, Jiangtao Yan, Yuezhi Cai, Weixi Zhang, Meng Wang, Jun Liu, Yong Liu, Lei Wang, Chengjie Wang. *AdaptCLIP: Adapting CLIP for Universal Visual Anomaly Detection*. AAAI 2026；首个 arXiv 为 2025-05-15。本次阅读 AAAI final PDF pp.3–7，查看 p.7；没有把 27 页 arXiv 附录算成已读。[原文](https://ojs.aaai.org/index.php/AAAI/article/download/42404/46365)

**实际在做什么**：visual / textual adapters 交替训练；prompt-query adapter 同时用 query 的 contextual features 与经最近邻对齐后的 absolute residual，分别产生定位和整图判断。few-shot 融合三个分支，zero-shot 使用两个；目标免微调建立在辅助域已经训练好的前提上。[LR-AT01]

**哪些问题被解决、哪些仍待查**：Table 5 说明 residual-only 丢上下文，context+residual 能改善它，所以不能把“忽略上下文”列作最终 AdaptCLIP 已证局限。现有证据支持的实际边界是额外 adapter、辅助监督、目标参考与域协议依赖；它的 universal 指跨域任务适用，并不意味着能直接插进 AnomalyDINO 或 CNN detector。我们还没有其 VisA 原生失败分解。[LR-AT01–02]

**创新边界与公平性**：论文的 AnomalyCLIP+ 已使用 WinCLIP 风格的 patch association。添加参考匹配不是空白；医疗场景使用异常 prompt cases 时，信息预算也不再是仅正常 few-shot。既有官方 Hugging Face 链接曾返回 gated/401，是当时下载可用性快照，本轮未重新认证，不能当作永远不可得或已经准备完成。[LR-AT03]

### 7. SubspaceAD：正常子空间，而非必须做最近邻检索

**论文与阅读**：Camile Lendering, Erkut Akdag, Egor Bondarev. *SubspaceAD: Training-Free Few-Shot Anomaly Detection via Subspace Modeling*. CVPR 2026。主文 PDF pp.3–8，另读 supplement pp.1–4，查看主文 p.8 与 supplement pp.3–4。首次公开日期未独立核验。[主文](https://openaccess.thecvf.com/content/CVPR2026/papers/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.pdf)、[补充](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Lendering_SubspaceAD_Training-Free_Few-Shot_CVPR_2026_supplemental.pdf)

**实际在做什么**：对 DINOv2-G 多层特征，用每张正常 reference 的原图及 30 个增强视图拟合 PCA 正常子空间；用投影重建残差平方评分，top 1% / TVaR 得到整图分数。无梯度训练不等于没有正常统计拟合，也不等于只有 K 份未经增强的信息。[LR-SA01]

**旋转的已有负结果**：作者默认排除 orientation-sensitive 的 Transistor。Supplement G Table 11 强制给它旋转时，1-shot image AUROC 96.6→89.2、pixel PRO 64.9→61.1。因此“旋转扩大正常空间会有副作用”在 AnomalyDINO 的检索路线之外，子空间路线也已经有论文证据。不能再把观察到旋转有害本身作为新方法贡献。[LR-SA02]

**仍存在的问题**：Supplement F 展示局部正常子空间难以编码全局布局和缺件关系，背景杂乱与较大正常变化也可造成 FP；保留方差比例并非在所有数据/指标上越高越好。它说明“更宽的正常空间”与“保留异常可辨性”有取舍，但尚未证明我们的其他模型共享同一失败机制。[LR-SA03–04]

**比较边界**：官方默认 DINOv2-G、多层、672px 与已有 DINOv2-S/14 准备不同，不能把整方法差异归因到 PCA。补充材料也提醒 A40 / H100 end-to-end 时间不同；同设备 score-head 与整条 encoder 流程的成本要分开。它是有价值的不同评分机制对照，不是因为读过就承诺马上下载大权重并运行。

## 二、约束创新与失败机制的五篇文献

### 8. TokenCLIP：token 级语义自适应已经有人做

**论文与阅读**：Qihang Zhou, Binbin Gao, Guansong Pang, Xin Wang, Jiming Chen, Shibo He. *TokenCLIP: Token-wise Prompt Learning for Zero-shot Anomaly Detection*. 阅读 arXiv 2510.21171v4（2026-02-27），PDF pp.4–7、10–11、18，查看 Appendix H Figure 11；会议归属本轮未独立核验。[原文](https://arxiv.org/pdf/2510.21171v4)

**实际在做什么**：全局与局部 prompt 分工，建立多个正交文本子空间，用 optimal transport 动态分配 token，再 top-k 稀疏化，使不同局部区域可对应不同语义。需要辅助异常监督；不是在所有 detector score map 后放一个通用算子。[LR-TK01]

**自身剩余问题**：Appendix H 展示 spot-level FP 与局部 subspace assignment 的不一致同时出现，作者认为这种空间变化可能造成误报；这是有图支持的相关诊断，不能扩大为已证唯一原因。多子空间 / OT 也增加开销。[LR-TK02–03]

**对前作与创新的边界**：其动机中对共享文本空间的批评，是后续论文的诊断，不是 AnomalyCLIP 原作者承认的全部剩余局限。“每个 token 自适应选 prompt”“用多子空间缓解局部语义混合”已经有明确近邻；以后若走局部语义路线，要比较具体分配机制、训练预算与空间稳定性。

### 9. LogSAD：逻辑结构、规则与校准都不是免费的信息

**论文与阅读**：Jinjin Zhang, Guodong Wang, Yizhou Jin, Di Huang. *Towards Training-free Anomaly Detection with Vision and Language Foundation Models*. CVPR 2025，阅读 arXiv 2503.18325v1，PDF pp.3–5、8、11–12，查看 supplement Figure 6。[原文](https://arxiv.org/pdf/2503.18325v1)

**实际在做什么**：结合 CLIP / DINO / SAM；GPT-4V 离线从 canonical normals 和提供的逻辑约束中生成规则提案；通过 patch matching、interest / composition matching 与 Hungarian assignment 比较正常结构。再利用正常 validation 的 z-score / sigmoid 与分数融合。training-free 不等于没有额外大模型、人工约束、样本选择或正常校准预算。[LR-LG01, LR-LG03]

**明确失败**：supplement §9 Figure 6 展示 nut / washer 的语义误分类、没有覆盖的空间规则，以及反光引起的 segmentation / count 错误。局部 patch 匹配对逻辑错误的不足，在这里通过显式结构缓解了，却仍受对象识别与规则覆盖支配。[LR-LG02]

**创新边界**：补结构、正常 z-score 校准、局部与逻辑分数融合已有。后续若要修复“正常部件错误组合”，必须先证明本项目 VisA 中确有对应错误，且在相同信息预算下比简单位置/计数控制更好。不能把 LOCO 的逻辑失败或额外规则，直接移作 VisA 已有实验结论。

### 10. SPDL：最接近“DINO 引导 CLIP 后处理插件”的已有工作

**论文与阅读**：Hanhoon Park. *Semantic-Preserving Dense Localization via DINO-Guided Refinement of CLIP Anomaly Maps*. Electronics 2026, 15(15), 3309，2026-07-27。阅读 publisher PDF pp.5–7、13、18、27–28，查看 Appendix E Figure A3。[原文](https://mdpi-res.com/d_attachment/electronics/electronics-15-03309/article_deploy/electronics-15-03309.pdf)

**实际在做什么**：DINO 特征形成 top-k cosine affinity graph，传播 CLIP anomaly map；再用 CLIP 语义响应作门控，加入正常 DINO memory residual。图像归一化用于 gating，与最终评分归一化不能混为一件事。它已经把几种看起来很自然的模块组合起来：特征图、空间传播、语义门、正常残差。[LR-SP01]

**不止单模型展示**：§4.6 Table 6 在 vanilla CLIP 和 AnomalyCLIP 上、跨 MVTec AD / BTAD / MPDD 检查迁移；VisA 另有 AA-CLIP 实验，但不能把它写成 AnomalyCLIP 在 VisA 的 Table 6 证据。BTAD AnomalyCLIP 从 affinity 版本到最终版本，pixel AP 48.09→47.30，增加 residual 并非所有指标都更好。[LR-SP02]

**完整方法仍有的失败**：Figure A3 展示小缺陷被周围正常 patch 稀释、图边跨过真实缺陷边界、响应沿视觉相似的物体边缘泄漏。DINO affinity 表示视觉/结构相似，不等于是否属于同一缺陷。传播可以平滑 map，但不能保证恢复精确边界，也不能凭空恢复初始 CLIP 完全缺失的异常语义。[LR-SP03]

**成本与创新边界**：作者说明当前实现仍构建 dense N×N similarities / propagation，因此概念上的 top-k 不能被算作已经获得线性稀疏复杂度。还需额外 DINO 与正常参考预算。“DINO graph + CLIP semantics + memory residual”已高度重叠；如果再研究边界保护，必须与 SPDL 的门控、普通平滑、无传播，以及其负例正面对照。[LR-SP04]

### 11. RobustFSAD：这是对抗防御，不是普通分数校准

**论文与阅读**：Akib Mohammed Khan, Bartosz Krawczyk. *Adversarially Robust Few-Shot Anomaly Detection with Vision Foundation Models*. 阅读 arXiv 2510.13643v2（2026-08-08），PDF pp.6–8、10、13–14，查看 Table 5。会议状态本轮未独立核验。旧线索文件名 `calibration` 不应决定我们如何描述论文。[原文](https://arxiv.org/pdf/2510.13643v2)

**实际在做什么**：DistanceProbe 提供可攻击的近似检索评分，防御端用 PatchShift 的位移/中值与过滤，再用 FeaturePurifier 学习净化扰动特征。backbone 冻结，但小 MLP purifier 仍要拟合；不是完全免训练后处理。[LR-RB01]

**必须拆开的预算**：额外 50 normal 是 attacker 的训练预算，defender 的 purifier 使用 K support 及其扰动；攻击使用 GT masks 的 threat model，也不能直接记成防御训练获得 masks。分开角色后才可以评价威胁强度和防御公平性。[LR-RB02]

**剩余边界**：adaptive EOT-BPDA 下仍有下降；MPDD / DINO 上的证据不代表已经验证 CLIP、MAE、自然光照变化或物理攻击。Table 5 中 FP→PS+FP 可提高 PRO，却降低 image AUROC，例如 MVTec 78.4→76.2，不能只选定位指标声称全面改善。[LR-RB03]

**创新边界**：扰动/位移集成与特征净化已做过。但我们的自然图像 FP/FN 不是对抗攻击，不能借用其数字替代自己的失败机制。若未来做稳定性插件，要先明确实际威胁模型，以及额外拟合是否满足项目预算。

### 12. Contamination-aware DINOv2：更多参考的前提是可信度

**论文与阅读**：Hannaneh Kalantary, Javad Khoramdel. *When More References Hurt: Contamination-Aware DINOv2 Memory Banks for Few-Shot Steel Defect Detection*. 阅读 arXiv 2608.22082v2（2026-08-25），PDF pp.3–5、7–10，查看 p.9 Table 6。是未独立确认会议发表的 preprint。[原文](https://arxiv.org/pdf/2608.22082v2)

**版本处理**：与此前 v1 的 extracted text 比较，只观察到 arXiv watermark / 日期行变化，正文提取文本相同；这不意味着 PDF 字节或排版一致。主引用升级为 v2，v1 只留版本对照，不重复计数。

**实际在做什么**：DT20 使用 2 张可信正常 seed 与 8 张未验证候选；按到 seed 的距离去掉最远 20% patch，再用 coreset 固定最终 bank 51,200 个特征。这里候选图片可能真有缺陷，不等同“已确认正常图里面有背景或重复”。作者的 oracle/masks 只作分析和评估，不是算法可以免费使用的过滤标签。[LR-CT01]

**效果与剩余问题**：held-out 只覆盖 folds 1–2，DT20 / oracle 各有 5 个完成 cells，其他设置 6 个，不能把不同 n 的平均数当等量配对胜利。DT20 相对 naive 的 5 个配对 cells 有改善，但已完成的 clean-8 平均更强。trim 也会丢掉稀有正常 patch，20% 在单个开发 fold 选择，单一 steel 数据与 DINO backbone 限制外推。[LR-CT02–03]

**创新边界**：污染参考净化、seed-distance trimming 与固定容量对照已有。没有证据说我们的冻结 VisA 正常参考受到缺陷污染；不能因为这篇标题贴切就把污染当项目主问题。只有未来允许未验证候选参考时，才值得单独建立对应协议。

## 三、PatchCore 补充阅读：早期工作已经区分过失败阶段

本次补读 PatchCore supplement C.4、Figures S1/S2（PDF pp.1–3，查看 p.3）。作者区分高正常变化造成的 FP、已定位异常但整图权重不足的 FN、裁剪丢失、微小异常的尺度问题。说明“定位到了但整图没报出”与“局部特征从未区分异常”早有分析，不应被合并成泛泛的低分原因。[补充原文](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf) [LR-PC04]

图中的 F1-optimal threshold 是事后诊断工具，不是仅正常校准的可部署阈值。我们仍可贡献更可复核的逐阶段追踪或跨方法比较，但必须有新数据和明确测量，不能只复述这套分类。

## 四、跨路线比较：共同现象不等于同一个机制

| 现象 / 阶段 | 原文中哪些工作已有证据 | 现在不能推断什么 |
|---|---|---|
| 正常覆盖与正常空间过宽的取舍 | AnomalyDINO 参考多样性/旋转；SubspaceAD 旋转；DT20 候选污染 [LR-AD02–03, LR-SA02–03, LR-CT01–03] | 缺覆盖、增强引入无效不变性、真实污染不是同一个问题，不能共用一个未经验证的过滤器 |
| 局部语义与正常细节混淆 | APRIL complex components；TokenCLIP assignment FP；LogSAD 对象误识别 [LR-AP02, LR-TK02, LR-LG02] | 不能说所有 FP 都是背景，也不能用前景 mask 保证解决 |
| 图/空间处理破坏细节 | SPDL 小缺陷稀释与边界泄漏 [LR-SP03] | 还没证明 AnomalyCLIP / AnomalyDINO 的原生平滑在同一批图上发生同机制 |
| 局部正确、image score 不足 | PatchCore supplement；ReMP 与 RobustFSAD 的定位/整图消融取舍 [LR-PC04, LR-RM02, LR-RB03] | 指标方向不一致本身不能定位因果；不同 image heads 不能套同一 max 解释 |
| 独立 patch 不描述关系 | AnomalyDINO cable-swap；SubspaceAD 逻辑失败；LogSAD 显式 composition [LR-AD03, LR-SA03, LR-LG01–02] | 不能假定 VisA 主要由逻辑异常构成，或正常 K 张图足以学习所有规则 |
| 分数校准 / 测试邻域使用 | EfficientAD quantiles；LogSAD z-score；MuSc RsCIN [LR-EF02, LR-LG01, LR-MS01–04] | 校准、跨图重评分、图像内传播改变的对象不同；信息预算和排名性质不可混写 |

**证据层级**：上表左列是我们整理的诊断分类，右边证据只支持对应作者设置中的现象。相同外观错误是否共享原因、某个干预是否能迁移到不同评分机制，仍是 `OUR_HYPOTHESIS / UNVERIFIED`；没有本项目 `OUR_EXPERIMENT`。

## 五、哪些创新说法需要收紧

| 拟议说法 | 已有直接重叠 | 还可能研究的更具体问题（不是已成立创新） |
|---|---|---|
| “通用后处理插件” | MuSc RsCIN 已跨检索、重建、蒸馏和 CLIP 方法；ReMP 模块迁移；SPDL 跨 CLIP [LR-MS02, LR-RM03, LR-SP02] | 在冻结参数、明确额外输入下，是否能处理既有插件负例，且迁移到机制不同的方法 |
| “DINO 引导 CLIP map” | SPDL [LR-SP01–04] | 如何在不丢缺陷、不泄漏边界的情况下有可测净收益；必须与其语义门控对照 |
| “自适应 prompt / 轻量 adapter” | AA-CLIP、AdaptCLIP、TokenCLIP [LR-AA01, LR-AT01, LR-TK01] | 新的必要性、不同监督预算与残余失败，不是改模块名字或再叠一个 MLP |
| “正常 reference + 语义” | WinCLIP+、APRIL-GAN、ReMP、AdaptCLIP [LR-WC01, LR-AP01, LR-RM01, LR-AT01] | 在同 K、同 auxiliary data 下，相对已有 association / residual 的差异 |
| “选择关闭旋转更好” | AnomalyDINO 与 SubspaceAD [LR-AD02, LR-SA02] | 可审计地追踪有害匹配来源；若提出自动决策，需合法开发信号和冻结后的迁移证据 |
| “删除不可靠正常 patch” | PatchCore coreset 与 DT20 的不同目的 [LR-PC01, LR-CT01–03] | 如何区分稀有正常和异常污染；如果参考已经认证正常，必须先证明问题真实存在 |
| “结构推理 / 正常校准” | LogSAD、EfficientAD [LR-LG01–03, LR-EF02] | 在不额外给规则/模型/异常标签的预算下，何种结构信息可可靠获得 |

当前较有价值的研究空间，是**能精确定位并被简单控制证伪的问题**：例如有害 reference 的来源是否跨检索与子空间重复、空间处理对微小缺陷的保留与正常误报是否可同时改善、map 与独立 image head 是否需要不同干预。它们暂时是诊断问题，文献没有替我们证明问题存在，更没有证明通用插件必要。

## 六、从文献角色到实验角色，仍有一道验证

| 对象 | 本次在综述中的角色 | 截至本次的准备 / 限制 |
|---|---|---|
| AnomalyDINO / AnomalyCLIP | 课程核心、评分路径不同的起点 | 保留原 CPU 准备；真实推理 NOT_RUN |
| PatchCore | CNN 检索强基线、失败阶段分析 | 已有文献与实现线索，不等于完成本项目 VisA 运行 |
| ReMP-AD | 多模态检索与模块迁移 | 原官方投影缺失记录保留，不自行补训 |
| WinCLIP+ / APRIL-GAN | 正常 association + 语义的既有强对照 | 前者既有 Anomalib 是重实现；后者官方链接曾可访问但未下载验证 |
| MuSc | cohort 路线与 RsCIN 插件近邻 | 需单独声明 transductive/test-cohort/global-feature 预算 |
| SubspaceAD | 检索之外的正常子空间评分对照 | 默认 G backbone / 大分辨率未准备，不自动下载 |
| AA-CLIP / AdaptCLIP | 辅助监督 adapters 近邻 | 官方任务权重未找到 / gated 的既有快照，不能称可运行 |
| TokenCLIP / LogSAD / SPDL / RobustFSAD / DT20 | 创新重叠、失败机制及适用边界 | 定向原文审查；未完成完整源码/权重/运行审计 |

既有固定源码记录见[归档 code_sources.json](../../archive/20261021-before-course-review/research/outputs/model_screening_20261021/code_sources.json)，其 28 个缓存文件本轮只复验 SHA256；新回执见 [extension_validation.json](extension_validation.json)。这证明缓存内容未变，不证明其当前下载链接、运行环境或效果。

本次不恢复旧“五核心模型”执行计划，也不以模型数量推断得分。下一阶段仍应先对齐原版评分和合法信息预算，再由最小诊断决定是否需要插件、需要哪些迁移对象。GPU 推理等用户明确命令；不训练、不解码 confirmation、不同步报告。
