# 最近邻相关工作与重叠审查

截至2026-10-20。六篇纳入；不是完整SOTA排行。以下均读取原文及与机制有关附录；只有核心三仓固定源码审查，相关工作的代码/结果未独立复现。URL和文件SHA见 `source_manifest.json`，逐项claim见ledger。

|工作、作者与版本|阅读位置/设置|已覆盖的机制|与本轮诊断的差异及边界|
|---|---|---|---|
|**Towards Total Recall in Industrial Anomaly Detection**, Karsten Roth, Latha Pemula, Joaquin Zepeda, Bernhard Schölkopf, Thomas Brox, Peter Gehler, CVPR2022 pp14318–14328；[会议正文](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf)+[supp](https://openaccess.thecvf.com/content/CVPR2022/supplemental/Roth_Towards_Total_Recall_CVPR_2022_supplemental.pdf)|§3 pp3–5; supp C.3–4 pp1–3；MVTec normal bank|local-neighborhood特征、多层聚合、greedy coreset、reweighted max、sigma4；已分析可定位但整图漏检与crop|RW01–02；普通coreset/聚合/分辨率不是新颖点；supp F1-optimal不符合本项目阈值选择|
|**TokenCLIP: Token-wise Prompt Learning for Zero-shot Anomaly Detection**, Qihang Zhou, Bin-Bin Gao, Guansong Pang, Xin Wang, Jiming Chen, Shibo He；[v4 2026-02-27](https://arxiv.org/pdf/2510.21171)，首次2025-10-24；venue未由原件确认|§3 dynamic OT/orthogonality/topK；§4.1 518px；App H p18 Fig11；MVTec→VisA辅助监督|token-wise textual subspace specialization；自身局部assignment不连续仍与spot FP相关|RW03–04；这是后作对AC类方法的诊断，不能追溯冒充2024作者承认；不是few-shot reference方法，spot现象不等于与AD共因|
|**Towards Training-free Anomaly Detection with Vision and Language Foundation Models** (LogSAD), Jinjin Zhang, Guodong Wang, Yizhou Jin, Di Huang；[v1 2025-03-24](https://arxiv.org/pdf/2503.18325)；CVPR2025公开会议入口亦检索到|§3 pp3–5 patch/interest/composition；§3.3正常validation z-score+sigmoid+max；§4 Table4 VisA；§5结论限制|CLIP+DINOv2+SAM，GPT4V辅助规则生成，composition matching，normal-only校准已有|RW05；target normals和规则知识都计预算，SAM/GPT并非免费接口；LOCO核心实验不能证明VisA所有FN是逻辑异常|
|**Semantic-Preserving Dense Localization via DINO-Guided Refinement of CLIP Anomaly Maps** (SPDL), Hanhoon Park；Electronics2026 15(15)3309；[出版社PDF](https://mdpi-res.com/d_attachment/electronics/electronics-15-03309/article_deploy/electronics-15-03309.pdf)；首次发表2026-07-27|§3 pp5–7 graph/residual；§4.6 p13 Table6；§5 p18；App E pp27–28 FigA3；App D成本|DINO graph传播CLIP map、CLIP-gated normal-memory residual；AnomalyCLIP在MVTec/BTAD/MPDD报告结果；tiny dilution/edge leakage是自身限制|RW06–07；直接排除“DINO图传播+CLIP gating”作为我们的泛化创新；VisA Table5是AA-CLIP，不能冒充AC-VisA；normal memory图数/选择预算未充分给出，20k features是成本表设置；未找到该新框架官方repo链接，不写代码已核验|
|**Adversarially Robust Few-Shot Anomaly Detection with Vision Foundation Models**, Akib Mohammed Khan, Bartosz Krawczyk；[v2 2026-08-08](https://arxiv.org/pdf/2510.13643)；首次2025-10-15，landing称BMVC2026 accepted|§3–5 DistanceProbe/PatchShift/FeaturePurifier；§5.2 p10额外50 normals；§6 p14限制|8shift+median和learned purifier/attack surrogate，PGD威胁模型|RW08；v2已不是包里模糊“labelled calibration”线索；50额外正常图+多次前向应计费；不把对抗安全当自然光照鲁棒性|
|**When More References Hurt: Contamination-Aware DINOv2 Memory Banks for Few-Shot Steel Defect Detection**, Hannaneh Kalantary, Javad Khoramdel；[v1 2026-08-22](https://arxiv.org/pdf/2608.22082v1)；PDF页首另标Aug25；venue未确认|§3–7 pp3–10，Table3等patch预算、Table6未完整heldout|clean-seed距离过滤20%+coreset；unverified bank contamination诊断|RW09；Severstal且多于K的候选pool，不能直接作为VisA certified normal bank原因；作者承认clean-only在已有heldout均值更好，不能将purification卖成普遍获胜|

## 对候选方向的novelty约束

1. C1增强语义风险：AnomalyDINO informed/agnostic及Fig13已给动机。只关闭旋转是强基线，不是新算法。可研究的缺口暂为“在合法正常预算内是否能识别何时增强有害”；H01没有实证，尤其正常图无法唯一确定生产方允许的异常定义。若得不到额外区分，停止创新主张。
2. C2信号阶段/整图路由：PatchCore早有located-but-missed分析；AnomalyDINO已有tail聚合；SPDL已有graph refinement。我们只先定位各模型丢失阶段，再决定是否有超越simple max/top1%的必要；H02不能先命名为通用模块。
3. C3覆盖/利用：PatchCore coreset、ReMP ICTR、近期contamination trim高度相邻。新意不能只叫memory refinement。需要同K/同bank容量/同pool观察预算把缺失覆盖和错误利用区分；H03未完成。

## 有目标扩展检索的排除/后续清单

2026检索还返回ArcAD（few anomaly supervised cold-start）、Beyond Normal References（normal+anomaly references）、medical centroid/self-calibration（BMAD）、时间序列TTA和视频低光retrieval。只把这些作为检索线索，不用摘要作方法/局限证据；因额外异常监督/数据域/任务不匹配，本轮不扩大复现范围。
检索亦返回AnoCalib和decoupled structural/logical calibration的出版社条目，尚未读全文，不能据此宣称我们已有novelty clearance。若后续选择calibration而非当前诊断，必须补读。课程推荐PaDiM/DRAEM/CutPaste/EfficientAD/MVTecAD2/DINOv2等仍需后续报告Related Work覆盖。

全文读到的相关数字只用于其内部消融；不同supervision、resolution、数据分割之间不拼排行榜。没有本文实验提升或SOTA结论。
