# 从课程报告到 CVPR：研究路线与首轮可行性检查

范围依据：2026-10-24 用户要求在满足课程报告的基础上向 CVPR 发展，并确认开始。本文维护目标、研究问题、证据要求与推进条件；实际进度、负责人、分支和下一步只维护在 [TASKPLAN](../TASKPLAN.md)。课程原要求见 [COURSE_REQUIREMENTS](COURSE_REQUIREMENTS.md)，所有既有实验从[结果索引](../research/outputs/README.md)进入。

本文交付路线、文献重叠核查、既有分数与正常几何的 CPU 复算，以及校准预算检查。CVPR 是研究目标，不是已形成的贡献或录用承诺；尚未选定投稿年份。新方法实验仍须单独冻结协议与资源安排。

## 1. 一个项目，分阶段验收

| 阶段 | 要回答的问题 | 验收产物 | 后续关系 |
|---|---|---|---|
| C：课程交付 | 三个 Part 是否完整、比较是否公平、结果能否复现和解释？ | 核验后的基线、至少一项有依据的改进及消融/失败分析、报告、代码与 Demo；外部提交单独核验 | 按课程和已约定的十二类范围完成，不等待研究成功 |
| R：研究可行性 | 是否存在可重复、已有方法未充分解决的具体问题？ | 一页研究命题、最接近工作表、能区分竞争解释的关键实验和反证 | 不通过就保留负结果并调整问题，不阻塞课程 |
| P：论文证据 | 新见解或方法能否在严格比较和独立数据上成立？ | 固定方法与预算、强对照、独立确认、适用范围/成本/失败边界及可复现产物 | 根据证据成熟度决定投稿；完整矩阵本身不等于论文贡献 |

课程报告可复用研究中的受控诊断，但不能把 development 上的选择过程写成独立验证。论文可复用课程基础设施与真实负结果；新增贡献须另外论证。

## 2. 课程交付的验收清单

下表给出验收条件和资料位置，不复制任务运行状态。十二类是本组已选择的扩展范围；课程规定的共同六类与本组扩展必须明确区分。

| 范围 | 验收内容 | 可复用证据与验收入口 |
|---|---|---|
| Part 1（必做） | 配准/手工差分、normal-only convolutional AE；披露训练、验证、校准数据及 no-alignment 对照 | [六类报告素材](../research/outputs/course_p1p2/REPORT_READY.md)、[必做清单](REQUIRED_P1_P2.md) |
| Part 2（必做） | AnomalyDINO/DINOv2，K=1/2/4/8、每个至少三次参考抽样、mean±std；AnomalyCLIP 作为已选 Alternative，解释辅助监督和几何差异 | [六类验收](../research/outputs/course_p1p2/completion_receipt.json)、[方法与预算](../research/outputs/course_p1p2/REPORT_METHODS.md) |
| 十二类扩展（本组承诺） | 新六类完整矩阵、旧六类复用 lineage、旧/新/十二类汇总、指标与效率独立复核 | [新增基线入口](../research/outputs/course_p1p2_visa12_v1/README.md)、[数据审计](../research/course/visa12_v1/README.md)；启动或恢复回执不能代替完成回执 |
| Part 3（必做） | 具体失败模式、至少一项已实现改进、受控消融和解释；没有指标收益时如实分析 | [A–F 结果](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)、[裁块研究](../research/outputs/p3_crop_boundary_v1/README.md)；旧 NO_GO 不因写作而改判 |
| 指标与案例（必做） | Image AUROC/AP/FPR，Pixel AUROC/AP/AUPRO及积分上限，参考抽样波动、成本、至少20个分类整理的FP/FN | [六类报告素材](../research/outputs/course_p1p2/REPORT_READY.md)提供可复用表图；十二类解释须对应新交付的完整分母与样本 |
| 报告与复现（必交） | 6–8页CVPR正文、引用与公开代码准备、数据/权重/运行说明、Demo及规定打包 | [课程交付要求](COURSE_REQUIREMENTS.md#最终交付原件-p-2)；保留原报告，在已授权独立写作副本整合 |
| 公开与提交（单独验收） | 公共GitHub、arXiv、Canvas与Demo交付各有实际回执 | 仓库准备/本地稿/编译通过均不等于公开或已提交；日期与办理流程以正式通知核对，本文不新增截止日承诺 |

ReMP-AD 与最新论文对照属于研究比较范围，不能擅自升级为课程原件的额外必做条款。课程写作继续遵循已约定的基线核验条件；若基线尚缺交付，先列明缺项，不用研究诊断填补正式主表。

## 3. 首个研究问题与现有证据

**RQ1：few-shot 工业异常检测中，局部裁块的检出收益来自更多空间细节、改变的匹配上下文/坐标，还是分数读出与校准？为什么这些收益在位移后可能伴随误报和边缘定位损失？**

这是 `OUR_HYPOTHESIS / UNVERIFIED` 的研究问题，不是预设算法。第一步区分机制与工程操作点；只有在强简单对照后仍存在明确问题，才设计最小干预。

已有 `OUR_EXPERIMENT` 的线索集中在[裁块结果 §1](../research/outputs/p3_crop_boundary_v1/README.md#1-先理解结果与局限)：

- 六类×三seed×四条件的既有报告中，AD-P→HiFusion 的 macro Recall 为79.319→87.389%，FPR为5.972→9.611%。检出收益伴随误报代价。
- 测试标签参与的5% FPR上限诊断中，LoFusion Recall为87.861%，HiFusion为87.764%；不能据此主张高频细节解释了全部收益。**上限相同不等于实际FPR相同**，也不证明两者统计等价或低细节普遍更好。
- B1边界接管的完整评价未通过既定门槛；B2正常development几何结果不能替代真实正常coverage、移动crop检测或独立确认。

上述数字来自同一已暴露development cohort。测试标签下的ROC诊断只用于分析可分性；不能把其阈值用于部署，也不能与normal-only固定阈值结果混成同一成绩。

## 4. 最接近工作：初步重叠检查

文献表按2026-10-24核查的原始来源填写；条目属于 `AUTHOR_RESULT / VERIFIED（来源支持）`，不代表独立实验复现。原文节选与全文精读分开；arXiv方法版本未逐项对照会议最终版。此次定向核查不修改早期冻结文献台账，也不是完整novelty search。

| 工作 / 发表状态 | 原始来源与实际阅读范围 | 对本问题的约束 | 复现与信息预算边界 |
|---|---|---|---|
| DCP-SFR：Defect Cue-Preserved Structural Feature Refinement for Few-Shot Anomaly Detection / CVPR 2026 main | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Defect_Cue-Preserved_Structural_Feature_Refinement_for_Few-Shot_Anomaly_Detection_CVPR_2026_paper.html)，正式条目与摘要；方法未读 | defect cue fading、cue amplification、结构/边界细化已被提出；“保留细微缺陷”不是空白 | 本轮未确认官方代码、权重或训练权限；不等于代码不存在，不据摘要排除其他重叠 |
| RAID：Retrieval-Augmented Anomaly Detection / CVPR 2026 main | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Cai_RAID_Retrieval-Augmented_Anomaly_Detection_CVPR_2026_paper.html)；[arXiv v1](https://arxiv.org/html/2602.19611v1) §3.2–3.5及§4.4检索消融 | 层级检索缩小匹配集合，query和prototype引导cost过滤；局部匹配范围变化必须与它区分 | §3.5使用合成异常及mask训练，不能归为training-free；[官方代码](https://github.com/Mingxiu-Cai/RAID)可访问但未固定commit/安装/运行 |
| CostFilter-AD：Enhancing Anomaly Detection through Matching Cost Filtering / ICML 2025 | [PMLR](https://proceedings.mlr.press/v267/zhang25e.html)；[arXiv v4](https://arxiv.org/html/2505.01476v4) §3.1–3.5、§4.5 | query–normal全空间cost volume、引导过滤和baseline融合已有先例；§4.5的细节不足限制不能证明我们crop收益的原因 | filter使用合成异常监督；加权融合不是FPR校准保证；[官方代码](https://github.com/ZHE-SAPI/CostFilter-AD)未跑通或核对权重 |
| ReMP-AD：Retrieval-enhanced Multi-modal Prompt Fusion / ICCV 2025 main | [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.html)；[原PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf) §3.1/3.3、Fig.2/Algorithm1的搜索文本节选，未完整阅览或核看原图 | query/reference权重、prototype retrieval与region特征融合覆盖参考去噪和局部对比；不能把权重解释为概率校准 | [作者代码](https://github.com/cshcma/ReMP-AD)可访问；投影权重、训练数据和同条件复现未核验 |
| UniVAD：A Training-free Unified Model / CVPR 2025 main | [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.html)；[arXiv v1](https://arxiv.org/html/2412.03342v1)摘要及§3.3 CAPM | component约束改变可参与匹配的reference patches，适合作为局部匹配范围的近邻对照；component不等于固定crop | [官方代码](https://github.com/FantasticGNU/UniVAD)未运行；分割依赖、模型成本、分辨率与支持预算待对齐 |
| UniVAD v2：Support-Conditioned Boundary Construction / arXiv预印本，未确认录用 | [版本记录](https://arxiv.org/abs/2606.29714)，首次提交2026-06-29；[v1全文](https://arxiv.org/html/2606.29714v1) §III-A/B、III-C开头、III-F、V，未读完OTRM推导 | retrieval与OT关系建模、episode-conditioned融合、可选abnormal support改变boundary；这些宽泛概念已有重叠 | §III-F包含正常/异常patch训练；1N-shot推理不等于normal-only训练，1N+1A不与normal-only target混比；v2代码/权重未确认，不能借v1代码证明可复现 |

### 4.1 校准与分布变化的补充核查

以下6项补充核查的版本、实际阅读范围、假设与访问限制保存在[来源记录](../research/outputs/cvpr_feasibility_v1/calibration_literature_sources.json)。未运行作者实现；IEEE一项来自原始网站的搜索索引节选，全文直接请求返回418，不将其列为全文精读。

| 工作 / 状态 | 原始来源与阅读范围 | 与当前问题的重叠及权限区别 |
|---|---|---|
| Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection / arXiv预印本 | [v1，2026-08-15](https://arxiv.org/html/2608.15090v1)，§3.1–3.5、§4.5/Table6 | 已研究normal-only order-statistic阈值、有限样本规划及paired-minus-crossed空间评价。评分流程先固定，校准normal需iid且与未来normal同分布；§3.4明确不覆盖domain shift或batch dependence |
| Testing for outliers with conformal p-values / Annals of Statistics 2023 | [正式发表](https://doi.org/10.1214/22-AOS2244)，阅读[arXiv v3](https://arxiv.org/html/2104.08279v3) §1.1–1.2、§2开头、§3定义/调整节选 | 区分marginal与calibration-conditional validity，讨论共享校准导致的依赖；FDR控制不能改写成逐图FPR保证 |
| Conformal Prediction Under Covariate Shift / NeurIPS2019 | [正式页面](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)，阅读[arXiv v3](https://arxiv.org/html/1904.06019v3) §2–2.1、Corollary1、§2.2开头 | 加权校准已有理论；精确保证依赖真实density ratio、支持条件及不变的P(Y\|X)。估计权重需要额外target数据，不能自动继承oracle保证；原文主要是预测集合 |
| Conformal prediction beyond exchangeability / Annals of Statistics2023 | [正式PDF](https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-2/Conformal-prediction-beyond-exchangeability/10.1214/23-AOS2276.pdf)，阅读[arXiv v5](https://arxiv.org/html/2202.13415v5) §1.1–1.2、§4.5节选 | coverage损失依赖交换前后分布差异；不能解释为任意未知shift下仍保持原FPR |
| RoDA / arXiv预印本，未确认录用 | [v1，2025-03-19](https://arxiv.org/html/2503.14910v1)，§3.1–3.4、Algorithm1、§4.4/Table5 | memory-based AD的分布对齐已有工作；默认20% target用于无标签适配，80%用于评价。不同于当前无target adaptation预算，也没有冻结报警阈值的FPR保证 |
| Beyond Benchmark Scores: An Analysis of Resolution, Spatial Structure, Illumination, and Seed Sensitivity in Training-Free Industrial Anomaly Localization on MVTec AD 2 / IEEE Access2026 | [IEEE原始记录](https://ieeexplore.ieee.org/abstract/document/11701006/)，DOI 10.1109/ACCESS.2026.3735579；摘要、§III-I/J/K及结果A/B的索引节选 | 已分开考察固定表征、分辨率/空间结构、聚合、normal-only校准与光照；不声称illumination shift下coverage保证。与宽泛机制诊断设计高度重叠，具体Hi/Lo控制差异仍需完整原文核查 |

**当前不主张的新颖性：** normal-only阈值、降低alpha、分开报告排序与报警、加权适配或分辨率消融。暂将问题收窄为：**在冻结normal-only校准、禁止target adaptation的条件下，crop的上下文/坐标/匹配改变，能否改善排序并减少正常扰动导致的报警变化，同时保持缺陷召回？** 这是 `OUR_HYPOTHESIS / UNVERIFIED`，不是已认证的gap。既有Hi/Lo现象是起点，仍须通过近邻工作、同信息/同预算控制和独立确认。

术语分开使用：nuisance invariance检查配对扰动前后的分数/地图；ranking检查AUROC/AP；alarm-threshold calibration确定正常误报预算下的阈值；probability calibration才涉及缺陷概率。仅正常样本不能直接识别未知异常发生率及分布，conformal p-value不是缺陷概率。

进一步核对[IEEE原始索引正文](https://xplorestaging.ieee.org/document/11701006/)后，重叠还包括§IV-B的448-pixel crop/224-stride twofold tiling、§III-D/VI-C的位置匹配与固定96-reference的radius-one诊断，以及聚合/阈值、光照和seed控制。因此，切块或位置候选约束本身不能作为差异。Crossref提供的正式PDF也返回418，网页正文未成功载入；实际阅读仍是分散索引正文，未看PDF图表，Hi/Lo等控制的缺席尚未确认。获取尝试、已读范围和未知项见[近邻复核记录](../research/outputs/cvpr_feasibility_v1/nearest_work_review.json)。

## 5. 竞争解释与最小对照

三类解释可以同时存在。“机制未得到支持”和“简单方法已经足够、无需复杂新方法”是不同结论。

| 假设 | 可判定的预测 | 关键对照 | 反证与研究边界 |
|---|---|---|---|
| H-detail：新增输入细节主导收益 | 在相同位置/几何/读出/预算下，高细节crop应持续优于低细节crop，尤其是预先定义的小区域 | 同位置Hi/Lo；保留whole、AD-P、既有多尺度A；另检查同预算全图高分辨率对照的可行性 | Hi/Lo在关键条件无可靠差异时，细节主导解释缺乏支持，但单一均值相近不证明等效。全图高分辨率复现收益可能支持细节解释，只削弱crop机制的必要性 |
| H-context：局部上下文/坐标改变影响检索 | 控制细节后，预声明的坐标/上下文干预仍产生可重复的对应质量与错误位置变化 | 同细节下fixed/moving配对，之后按需扩Hi/Lo；固定reference、视图/算力与读出，记录采样、可见范围、padding及回退 | 预测的上下文/坐标效应无法稳定复现时，收窄该机制；若收益仅由额外视图/算力解释，撤销独立坐标机制主张。低细节也有效并不反驳context |
| H-calibration：排序收益难以转为固定阈值收益 | 在冻结预测上，排序/ROC与normal-only固定阈值的结论分离，正常分数随扰动发生漂移 | 固定score，比较既有排序诊断和原clean-normal校准；记录逐条件FPR、Recall和阈值，独立保留读出对照 | 排序退化说明不能用单一阈值解释全部错误，但不排除同时存在校准问题。强简单校准若解决差距，则支持校准解释并削弱复杂新方法的必要性 |

### 5.1 本轮 CPU 分析范围

仅复算已记录的whole/Hi/Lo/AD-P逐图分数及既有5% cap、clean50 2%校准诊断；不搜索最佳alpha、融合权重或类别例外。先检查键集合、分母、重复seed/condition、输入哈希和冻结公式，再汇总。任何新发现仍属于development分析。

本轮独立标准库脚本为 [audit_cvpr_feasibility.py](../scripts/research/audit_cvpr_feasibility.py)，数值与输入哈希见 [CPU回执](../research/outputs/cvpr_feasibility_v1/cached_score_audit.json)。它不调用原评估实现，从冻结compact逐图score重算混淆矩阵和AUROC，对全部unique阈值整体处理ties来枚举oracle；仅像素表做重聚合，不从热图重算像素指标。本轮没有重跑任何bootstrap，不新增图像或像素置信区间。

审计核对61份输入publication哈希及1,296个配置行（432原阈值、288 oracle、576 normal-only）；原阈值数值最大绝对误差2.22e-16。960张唯一测试图跨3seed×4条件产生每方法11,520次判断。下表是72个class×seed×condition cell等权macro；shift为18个cell，单位为%。不是汇总FP除以汇总normal，也不是11,520个独立样本。

| 既有比较（Recall / FPR） | AD-P | whole同读出 | HiFusion | LoFusion |
|---|---|---|---|---|
| clean50原固定阈值，全条件 | 79.319 / 5.972 | 80.736 / 5.731 | 87.389 / 9.611 | 87.667 / 9.676 |
| 测试标签oracle，5%上限，全条件 | 82.542 / 4.019 | 84.028 / 3.926 | 87.764 / 3.648 | 87.861 / 3.875 |
| clean50原固定阈值，shift | 79.833 / 6.278 | 81.556 / 6.000 | 88.889 / 18.056 | 88.278 / 16.333 |
| 测试标签oracle，5%上限，shift | 80.833 / 4.167 | 81.778 / 3.833 | 82.778 / 3.037 | 85.111 / 3.889 |

可支持的限定结论：

- 5% cap下HF对AD-P为53胜/10平/9负；`capsules/shift`三seed差为−20/−18/−23pp，包含排序退化，不能将所有问题归为阈值漂移。
- HF−LF全条件cap召回为−0.097pp；像素CSV重聚合则为HF−LF Pixel AP +0.377pp、AUPRO@.05 +1.031pp。定位与图像检出分别解释；没有新像素区间，不作等效/显著性结论。
- 重放原先已经声明的clean50 alpha=2%规则后，HF全条件Recall/FPR为80.639/4.347%，shift为81.667/9.056%。收紧阈值吃掉多数召回收益，且shift误报仍高于AD-P原阈值的6.278%；这不是搜索或推荐新的最优alpha。

复现只写新路径；已有输出会拒绝覆盖，不修改冻结证据。示例在仓库根目录运行（标准库CPU）：

```sh
mkdir -p cache/cvpr_feasibility_replay
python3 scripts/research/audit_cvpr_feasibility.py --root . --output cache/cvpr_feasibility_replay/audit.json
```

### 5.2 机制辨别的顺序

先复用现有数据做 **AD-P vs whole同读出 → H vs L及HF vs LF → 排序与正常固定阈值** 三个控制；已完成的复算只支持上述限定结论。whole/crop同时改变上下文、目标放大和token分配，不能直接当作纯context因果证据。必要时再设计同预算whole高分辨率或保持中心采样尺度、仅改变周围可见上下文的控制。

高/低细节×固定/移动crop的2×2只作为前述检查后的条件性实验；不一次混入全部因素，也不预设统一修复方法。

**源码核查后的干预拆分（CODE_OBSERVATION）：** [crop6 producer](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/run.py)的`make_banks/maps_from_query`规定W bank为32,768条，Hi/Lo各131,072条；crop/rotation tokens被flatten到各自全局池。[matching](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/pilot_core.py)是精确max-cosine，不按crop编号或相同坐标限制候选。因此我们的crop与近邻的same-position matching并不等价，也不能从此差别直接主张创新。

| 比较/干预 | 实际控制与仍有的混杂 | 可判定范围 |
|---|---|---|
| 既有Hi/Lo | 同窗口、视图数与bank条目数；query和reference同时改变重采样流程，包含插值、aliasing和边界效应 | 可分析该重采样联合干预；不是纯频率或纯context因果实验，相近均值不证明等价 |
| 既有W→Lo | Lo没有重新取得更多原始细节，但目标放大、4倍query token/4倍bank、上下文和位置编码都变化 | 是系统比较；不能只把收益归因于context |
| 冻结features后的bank重复/重排 | 相同embeddings、精确max、无随机截断或索引后处理 | 分数应不变，计算/显存可能变化；是实现零效应对照 |
| 同一parent pool的nested distinct subsets | query/features固定，仅reference候选覆盖变化；记录每图/rotation/crop/坐标身份 | superset使固定query距离不增，但独立校准后FPR/Recall/AUROC不保证单调；不同来源bank即使同条目数也不隔离context |
| 固定features下的空间候选规则 | 记录每个query的候选数与组成，区分原图/crop内/rotation后坐标 | 只解释具体检索规则，不能解释backbone位置编码；不得借此重启已停止RHPM/RDR |
| 新的backbone context干预 | 必须明确保持目标像素、采样网格、位置与检索池，具体改变哪部分周围信息；还需说明替换/遮挡引入的分布变化 | 冻结features不能回答，须另定编码实验；当前仅设计，不启动模型 |

同条目数不代表同预算：分别记录编码、query数Q、bank数N、维度D、约QND距离计算、拼图和融合。下一项真实机制比较应从固定features的检索控制开始；旧map/score不能逆推出embedding或重建候选匹配证据。上述是解释和准备顺序，尚非参数齐全的GPU协议。

[初次本地缓存检查](../research/outputs/cvpr_feasibility_v1/feature_cache_availability.json)只覆盖三个工作目录，当时尚未查询远端。追加追踪见下节；旧回执保持原样，不把其历史搜索边界写成当前资产结论。

#### 5.2.1 缓存追踪与检索/重采样实验准备

[本地发现记录](../research/outputs/cvpr_feasibility_v1/feature_cache_local_discovery.json)检查9个项目目录、313个NPY/NPZ文件头及4个相关归档，没有找到384维完整crop6特征。4个symlink均指向项目内原RGB。[远端发现记录](../research/outputs/cvpr_feasibility_v1/feature_cache_remote_discovery.json)只读检查有来源依据的TAI crop6/pilot目录、kliang-server项目缓存和共享交接副本，发现以下资产：

| 资产 | 实际可得性与资格 |
|---|---|
| crop6 H/L query/reference | 搜索范围内未找到完整持久化特征；原producer在内存中匹配后只保存maps、scores及hash。parity只有12张whole特征，pilot为4张，不足以替代H/L |
| 旧AF whole448 / whole672 | 各5,008/5,008条预期身份有NPZ与sidecar：4,440 query-condition及568 reference-angle；特征shape分别为1024×384、2304×384，FP32 |
| 旧AF bank | 18组，448为32,768×384、672为73,728×384；不是H/L的131,072条pool |
| P1/P2 common448 / native_ad448 | 各2,128/2,128条clean身份有对应缓存；可追溯whole来源，不能代替crop features |

13份远端源码/manifest hash与本地冻结来源一致。**内容核验只做了一份正常样本**：`candle/Normal/0211`的AF448 NPZ为1,574,398 bytes，完整SHA256与冻结source inventory一致；其余匹配特征文件仅核验header/sidecar，不能称为全量内容验证。缓存中的`features`是显式L2 normalization前输出，旧bank源码另做归一化。旧AF在448 canvas上施加stress，crop6在原图上施加后再生成views；672是whole重采样，也不是LoCrop。现有AF资产可用于另立whole对照，但本轮不据此替换研究问题或读取其异常结果。未发现只限定于记录的搜索范围，不断言其他机器/未知归档绝无原特征。

机器规格为[feature_control_protocol.json](../research/outputs/cvpr_feasibility_v1/feature_control_protocol.json)，由[CPU准备脚本](../scripts/research/prepare_crop_feature_controls.py)生成。独立保存是为了绑定逐图身份、源文件hash及每组subset索引hash；状态是`PREPARATION_ONLY_REAL_EXPERIMENT_NOT_RUN`，不是正式执行授权或效果结果。

| 因素 | 固定设计 |
|---|---|
| 数据 | 原六类，clean normal-fit50+threshold50；共600张query、71张去重reference；K4、reference seeds17/29/43。只准备正常数据，未解码真实特征或图像/GT |
| 重采样 | query H/L × reference H/L，HH、HL、LH、LL；比较两侧简单效应及`HH−HL−LH+LL`交互，不只比较两个对角臂 |
| 检索库容量 | 每对H/L组合取32,768 / 65,536 / 131,072条，共12主臂。每reference×rotation×crop层分别取256/512/1024个token，共128层；不同预算取同一层内有序prefix，H/L共享完全相同的token ID |
| 抽样 | SHA256固定优先级，subset seed20261024，只设一个选择流；不依据feature值或结果挑token。distinct指token身份，不把相同浮点向量去重；三个reference seed不是三个subset抽样重复 |
| 零效应控制 | 同bank重排；32,768条bank重复4份。精确max-cosine的分数应在数值容差内不变，计算与内存不会不变 |
| 读出与校准 | 先看未融合crop分支，沿用shared clean keep→stitch→sigma4；top2007与max，各臂fit50 median/IQR再取两者zscore之max。按class×reference seed×arm独立fit和rank49 strict阈值，共用相同normal IDs；不以校准样本报警率声称泛化FPR |

扩大nested bank只保证同一query的原始距离不增；重新拟合/校准后的排序和报警没有单调保证。H/L交叉比较识别重采样流程两侧及其交互，不能称为纯频率、纯context，或解释全部W→crop收益。当前不作equivalence判断，不输出正常数据无法支持的Recall/AUROC/缺陷定位结论。源文件hash与ID去重通过也不认证近重复/拍摄来源组独立。

脚本提供双向分块的NumPy FP32 exhaustive matcher原语及bundle preflight，CLI只生成计划/检查缓存，**没有encoder、真实矩阵runner、地图读出或评价执行入口**。preflight默认只查header；显式`--verify-values`才在256 MiB默认上限内核对文件hash、finite/unit norm与binary keep。预算不足、缺H/L/keep、来源变化均保持NOT_READY；NOT_READY的CLI返回2。即使全部数组检查通过，也仅为`ARRAY_CONTRACT_PASS_LINEAGE_PENDING`，原始来源、view/坐标/keep与历史parity仍需独立认证。不能用自己填写的manifest/hash证明是原始缓存。

[20项CPU检查回执](../research/outputs/cvpr_feasibility_v1/feature_control_test_receipt.json)涵盖独立FP64 oracle、重复/重排零效应、nested单调性、分层索引、身份/内容hash绑定、缺项与文件安全检查；只用小型合成向量和临时文件。科学设计与实现分别复核，最终来源和检查摘要见[准备回执](../research/outputs/cvpr_feasibility_v1/feature_control_preparation_receipt.json)。

成本约束明确保留：最大bank单臂192 MiB；未优化的12臂正常矩阵约`2.598×10^15` MAC，不能因为不用GPU就默认启动。若未来另行授权重新编码，仅H/L正常资产需9,344个encoder view，FP32 payload约14.70 GB（13.69 GiB），尚不含maps、provenance和临时空间；这是静态工作量，未估算运行小时。必须先认证clean keep、冻结exporter/runtime和资源预算；新编码不能冒充找回旧特征。真实异常评价仍另定输入及结果协议，本轮没有扩大至stress/新类别/confirmation。

复现只写新路径；NumPy版本记录为2.4.6，无需模型依赖：

```sh
python3 scripts/research/prepare_crop_feature_controls.py plan --output /absolute/fresh-plan.json
python3 scripts/research/test_crop_feature_controls.py --receipt /absolute/fresh-tests.json
python3 scripts/research/prepare_crop_feature_controls.py preflight --bundle /absolute/recovered/bundle.json --output /absolute/fresh-check.json
```


#### 5.2.2 正常特征导出与12臂执行

本轮用户另行授权在CPU检查后共享GPU执行，旧准备协议与旧NOT_RUN回执保留其历史身份。[export execution](../research/outputs/feature_controls_normal_v1/export_execution.json)独立绑定新producer/runtime、源文件、GPU UUID、共享授权和阶段限时；新编码统一标为`separately_authorized_new_encoding`，不能称为找回旧H/L缓存。实际状态只维护在TASKPLAN，阶段事实以新回执为准。

[exporter](../scripts/research/export_crop_features.py)分为`preflight`、`parity`、`export`三个独立进程。CPU检查671张正常RGB及600张clean keep身份/内容、权重与198份vendor源码；12张whole归一化特征须在绝对误差2e-5内复现，之后才导出H/L。输出未压缩FP32数组、逐view hash、native/canvas crop坐标、rotation逆变换、keep来源与file/payload hash。编码使用冻结DINOv2 ViT-S/14，FP32无AMP/TF32；batch4、allocator最多6GiB、2 CPU threads。preflight/parity/export限时分别1800/900/7200秒，失败保存回执及partial输出，不自动继续/重跑。

[历史来源seal](../research/outputs/feature_controls_normal_v1/history_source_seal.json)在新编码前固定每类首个fit/threshold正常ID、3seeds、H/L共72maps。[CPU提取器](../scripts/research/prepare_crop_feature_history.py)先认证TAI全部18组rawmap容器hash，再只解码这些正常行；[提取回执](../research/outputs/feature_controls_normal_v1/history_preparation_receipt.json)记录完整性与转移。kliang共享rawmap仅3/18完整，不能代替原始来源，原副本保持不动。

12臂runner沿用§5.2.1的token身份、分层nested subsets、exact max-cosine、未融合stitch读出与分臂校准；完整容量HH/LL须对72张旧正常map通过绝对误差2e-5 gate。真实后端另以各class×seed×bank H/L首张fit正常图的固定64个query tokens，比较N32768原bank、reverse与4份重复bank，共36组；误差不得超过2e-6。这些小型零效应控制不增加主矩阵臂数。后续完整矩阵应有21600个query×seed×arm标量行及216个校准组；只解释正常响应、重采样和候选覆盖，不输出Recall/AUROC或泛化FPR。执行模板见[runner execution template](../research/outputs/feature_controls_normal_v1/runner_execution_template.json)：query/bank chunks为1024/16384，similarity块64MiB，host工作集估算上限2GiB，parity/完整矩阵分别限时1800/14400秒。成功export及parity的实际hash必须逐阶段填入新execution文件后才能执行，不能用模板冒充运行回执。

[29项CPU检查](../research/outputs/feature_controls_normal_v1/cpu_test_receipt.json)与[独立代码复核](../research/outputs/feature_controls_normal_v1/independent_code_review.json)通过；[export receipt](../research/outputs/feature_controls_normal_v1/export_receipt.json)认证671张图/9344views/14,696,841,216 bytes特征payload，耗时409.91秒，torch峰值allocated200,688,128 bytes。[whole parity](../research/outputs/feature_controls_normal_v1/whole_parity_receipt.json)的12张最大特征误差4.2915e-6；[runner parity](../research/outputs/feature_controls_normal_v1/runner_parity_receipt.json)的72张最大map/top/max误差分别2.4438e-6/3.7793e-7/6.8545e-7；[36组真实null](../research/outputs/feature_controls_normal_v1/real_null_checks.json)的reverse/duplicate4误差均0。全部未放宽预设容差。可用的118个旧reference branch hash与新编码均不逐字节相同，另24项历史hash不可得，详见[逐项对照](../research/outputs/feature_controls_normal_v1/historical_reference_hash_comparison.json)；数值parity通过不把新编码改称旧缓存恢复。这些是执行资格检查，不是方法收益结果。 [独立CPU结果审核器](../scripts/research/audit_crop_feature_controls.py)已通过18项手算/合成自检与另一个代理复核，完整[调用规格](../research/outputs/feature_controls_normal_v1/result_audit_execution.json)已准备；准备阶段曾为NOT_RUN；完成后的真实结果审计见§5.2.3。审核器不导入生产算法，独立核正常标量身份、容量单调、校准分位数与strict阈值、配对差值及来源绑定；不把hash核对声称为独立重算features或逐token距离。

[资源检查](../research/outputs/feature_controls_normal_v1/resource_preflight.json)选用kliang-server A6000，已有其他计算进程，运行时间须披露并发，不能作独占效率benchmark。只读使用shared source；所有新feature/maps/logs留在独立`runs/cvpr_feature_controls_normal_v1_20261024`目录，大数组不进入Git。阶段失败不放宽容差、扩类、加入异常或改动旧报告。另由外层`timeout`只约束本任务新进程组（阶段上限加60秒，TERM后30秒KILL），不对其他PID执行操作。

#### 5.2.3 同特征强简单对照与两个研究关口

原12臂正常矩阵的[完成回执](../research/outputs/feature_controls_normal_v1/normal_matrix_receipt.json)包含21,600条评分、216校准组，耗时1,245.88秒；[独立CPU审核](../research/outputs/feature_controls_normal_v1/independent_normal_results_audit.json)通过身份/hash、28,800项容量单调比较、校准与配对差值重算。原矩阵及正在运行的其他任务保持原样。

[正常排序诊断](../research/outputs/feature_controls_normal_v1/normal_rank_audit.json)用原threshold50描述配对排序，不能将每组固定1/50的校准报警数当作泛化FPR。完整N下HH/LL的mean Spearman分别为top .879258、max .731503、原融合 .787158；融合在18个class×reference-seed组中有4,212/22,050对次序交换，6/18组的最极端正常图身份改变。原融合的N131072/N32768平均相关在四种H/L组合为.921707–.934347。相同图跨seed复用，以上分母不是独立统计样本。432个raw readout的正仿射校准零效应检查通过：21,600次报警比较、全部排序均不变。这仅否定“所有差异都由严格递增的单标量重标定解释”，不说明哪个排序更好，不排除其他简单readout或已有算法。

新的[机器协议](../research/outputs/feature_method_controls_normal_v1/protocol.json)独立冻结以下六种scoring/readout。使用同一正常特征bundle、K4、参考seeds17/29/43、600张fit/threshold query、128个reference×angle×crop分层单元内的nested token IDs和12臂；没有新编码、异常/GT、stress或新类别访问。方法参数在读取新方法分数前固定，未在threshold数据上选择。

| 方法 | 控制目的与适配边界 |
|---|---|
| `nn_cos_stitch` | 原cosine NN + keep/stitch/sigma4/top2007/max；全21,600条top/max须在2e-5内复现旧矩阵 |
| `nn_l2_stitch` | 相同最近邻ID，距离改为单位球面L2 `sqrt(2*d_cos)`；保留共同地图读出，隔离度量变换 |
| `ldknn_l2_selected` | k=9、alpha=1；matched token的密度仅在当前检索子集计算，按ID排除自身，保留其他重复向量 |
| `ldknn_l2_parent` | 相同公式，density在完整131,072 parent中计算；明确小N臂多用了离线parent信息/成本。完整N两LD版本必须完全相同 |
| `nn_l2_tokenmax` | 原4096个query crop tokens的最大L2距离，不经过keep/stitch；作为Eq7匹配读出对照 |
| `patchcore_eq7_l2_tokenmax` | 论文Eq7，只对最异常query token的image score重加权；邻域为matched token自身+8个其他token，b=9为本研究预设，不称作者默认 |

这是同DINO特征的受控scoring适配，不是完整PatchCore/REB复现：保留原nested分层抽样而未加入PatchCore coreset；作者FAISS代码的squared-L2、LDKNN avgpool读出等与这里不同。单位球面L2不是存储FP32向量的精确范数距离。LD负分数不截断，但共同keep的背景0及平滑仍会影响map读出；另存raw LD max作诊断。来源commit、公式及差异均在机器协议。PatchCore论文[Eq7](https://arxiv.org/html/2106.08265v2#S3.S3)与REB论文[§3.3–3.4](https://arxiv.org/html/2308.12577v2#S3.S3)分别核对，不能将作者预测路径和论文公式混写。

每个method×arm×class×seed独立用原fit50估计median/IQR，再用原threshold50 rank49 strict阈值；scalar读出只重复相同scalar以复用接口，不额外融合。保存129,600方法行及1,296校准组。简单对照包括top-only、max-only、原max-z融合、正仿射零效应及配对rank检查；未实际运行empirical-CDF，非严格单调压平产生ties不视为检测改善。校准IQR退化应失败并保留记录，不自动换阈值或删样本。

[runner](../scripts/research/run_feature_method_controls.py)先验证源码/协议/旧回执链，再以合成特征核CPU/CUDA k9、self、duplicates、signed score及Eq7；通过后才读真实features。exact分块计算，query/bank chunks1024/16384，dot块64MiB、GPU allocated上限6GiB、共享卡、最多4小时，失败无自动重试。density按真实命中的reference ID精确惰性缓存，结果不近似；同时记录density支持集和计算数量。所有新大产物进入独立run，不覆写原矩阵。

[独立结果审核器](../scripts/research/audit_feature_method_controls.py)不导入生产算法，复算原/新校准与方法配对，并核对校准ID哈希、保存PC权重的范围及其与raw score的乘法关系、full-N两LD保存结果一致性、baseline scalar parity和完整产物绑定；21项手算/损坏fixture、常数/ties与旧矩阵校准兼容检查均通过，见[自检](../research/outputs/feature_method_controls_normal_v1/method_auditor_selftest.json)和[独立复核](../research/outputs/feature_method_controls_normal_v1/method_auditor_code_review.json)。审核只重算保存的标量，不独立重算feature/邻域/像素地图；执行命令见[CPU审核规格](../research/outputs/feature_method_controls_normal_v1/audit_execution.json)。

两个关口分别判断：(1) 是否存在严格递增标量校准无法消除的配对排序变化；(2) 固定的已有评分方法是否消除/减少这些变化。第二关只比较正常残差，不将“更稳定”或“更少校准报警”写成更好的缺陷检测；召回、独立FPR、跨域与新颖性仍需另一阶段的明确证据。原六类均为development，不能因为加了对照就变成独立确认。协议未预设研究GO所需的残差效应量或类别一致性门槛，因此这些是解释检查，不能在看到结果后把任意非零残差或均值变化定为CVPR方向过关。逆序减少须同时检查ties及可比较图对；normal-only结果不能用于选择“检测最优”的方法。

本轮结果（`OUR_EXPERIMENT / VERIFIED`）：[方法矩阵完成回执](../research/outputs/feature_method_controls_normal_v1/method_matrix_receipt.json)记录129,600条方法评分、1,296校准组和6,907.39秒共享GPU耗时。Torch峰值allocated为548,689,920 bytes、reserved为620,756,992 bytes；不是独占效率比较。21,600条cosine baseline的top/max均逐值复现旧矩阵，误差0；完整N下7,200条两种LD标量相等。[独立CPU审核](../research/outputs/feature_method_controls_normal_v1/method_results_audit.json)通过来源/产物hash、全部校准、strict边界和配对重算；没有边界分歧或退化IQR。审核没有独立重算真实feature邻域或像素地图，资格门与结果审核的范围分别保留。

下表是HH/LL配对正常排序的mean Spearman；三个容量列对应检索token数，越接近1只表示正常排序越相似。每格18个class×reference-seed组，每组50张threshold正常图；共300个不同图像ID，跨seed重复使用。完整N的两种LD按设计相同。右列的分母22,050是重复组内图对总数，不是独立样本量。

| 评分/读出 | 32,768 | 65,536 | 131,072 | 完整N严格逆序图对 |
|---|---:|---:|---:|---:|
| Cosine NN + 共同地图融合 | 0.803415 | 0.793672 | 0.787158 | 4,212/22,050 |
| 单位球面L2 NN + 共同地图融合 | 0.817180 | 0.811407 | 0.811178 | 3,985/22,050 |
| LDKNN：当前库density | 0.707382 | 0.723089 | 0.725031 | 4,928/22,050 |
| LDKNN：完整parent density | 0.715331 | 0.745552 | 0.725031 | 4,928/22,050 |
| 未重权L2 token-max | 0.667211 | 0.657831 | 0.647208 | 5,739/22,050 |
| PatchCore Eq7适配 + token-max | 0.665290 | 0.656620 | 0.645181 | 5,752/22,050 |

[结果图](../research/outputs/feature_method_controls_normal_v1/normal_rank_stability.png)分别画共同地图读出与匹配的raw-token读出；左右两组不能用来归因Eq7效果。完整N下，L2变换相对cosine将逆序从4,212降到3,985，18组中16组减少、2组增加。LD相对匹配的L2 stitch基线增加943对逆序，3组减少、15组增加；Eq7相对未重权token-max增加13对，8组减少、1组相同、9组增加。LD的六个类别合计逆序delta均为正，但capsules、pipe_fryum有seed例外；PC方向混合。它们都没有消除现象；这不是检测优劣或完整作者算法失败的结论。

简单读出是不可忽略的解释：相同完整库下，原cosine的top-only / max-only / max-z融合相关分别为.879258 / .731503 / .787158，L2对应.885560 / .760400 / .811178。因而只展示融合分数的变化、再把top-only的稳定性提升命名为新机制，会混入读出选择。单标量正仿射零效应在所有129,600条新方法评分上再次成立；它不能排除多读出融合内的校准作用。

容量控制（同H/L组合，N131072对N32768）也保留差异：

| 评分/读出 | HH相关 | HL相关 | LH相关 | LL相关 |
|---|---:|---:|---:|---:|
| Cosine NN + 共同地图融合 | 0.929161 | 0.934347 | 0.928067 | 0.921707 |
| 单位球面L2 NN + 共同地图融合 | 0.939587 | 0.936369 | 0.936977 | 0.929599 |
| LDKNN：当前库density | 0.792722 | 0.809433 | 0.827456 | 0.794312 |
| LDKNN：完整parent density | 0.821438 | 0.859405 | 0.851823 | 0.830620 |
| 未重权L2 token-max | 0.825685 | 0.815516 | 0.802049 | 0.829233 |
| PatchCore Eq7适配 + token-max | 0.829073 | 0.821048 | 0.806541 | 0.829153 |

容量对照中LDselected在72/72组增加逆序，LDparent在70/72组增加；PC逆序总数在四种组合分别减少46/53/51/15对，但各组方向混合，LL的平均Spearman还略降。不同指标和类别的结果都保留，不据均值挑选方法。

固定完整库时，query重采样的cosine相关为.793213/.802577，bank重采样为.904484/.898071；L2对应.808286/.821128与.913934/.904506；LD对应.744148/.757375与.820942/.811359。因此不能把重采样结果只归为候选数量。详细的[各类/seed配对](../research/outputs/feature_method_controls_normal_v1/method_results_audit_arm_pair_details.csv)、[同臂方法配对](../research/outputs/feature_method_controls_normal_v1/method_results_audit_same_arm_method_details.csv)和[匹配基线差值](../research/outputs/feature_method_controls_normal_v1/method_results_audit_residual_delta_details.csv)保留全部19种对照与3种读出。6,156组对照均有严格逆序、Spearman均有定义；仅LDselected的fryum/seed43/QL_BH_N65536/max存在一对相等分数，在两条arm对照中重复出现，不影响上述score表。

本轮判断：第一关支持“严格递增单标量校准不足以解释全部排序变化”；第二关只支持“所测试的固定评分适配未消除这些正常排序残差”。尚不能判定研究GO，更不能认定CVPR创新性。更多正常参考带来的排序变化可能是合理的信息更新，H/L也改变可见信息；排序不变性本身不是检测目标。后续应先冻结一个具体机制预测，检验这些变化是否对应真实误报/漏检，以及修正时是否保留缺陷信号，再决定是否提出方法。完整作者实现/coreset、异常检测相关性、独立正常FPR与冻结后的确认仍是缺项；不能凭当前正常结果选“最好检测方法”或自动扩参。[结果交付复核](../research/outputs/feature_method_controls_normal_v1/result_review_receipt.json)保存CSV重汇总、图点复算、hash及图像QA范围；代理复核不代表B人工验收。

#### 5.2.4 排序与真实错误及小缺陷保护

2026-10-25已完成用户要求的真实错误桥接及唯一固定读出对照。**Hi/Lo排序变化确实对应双向误报/漏检；正常排序更稳定的HiFusion top-only并未转化为更好的检测，五项保护条件全部失败，保留NO_GO。** 这不否定所有未来方法，但停止本版本，不扫top-k、alpha、类别专属规则或另选Lo候选。

[冻结协议](../research/outputs/rank_error_bridge_v1/protocol.json)在读取新top-only测试表现前固定：原六类、K4、三seed、四条件，原50 fit+50 clean threshold、rank49 strict；原top2007均值代替max-z图像融合，HF地图及像素阈值保持。已有异常全为development；这不是独立确认或新的检索方法。完整库HiCrop/LoCrop与12臂的对应有同协议及72条正常map/12张原图的数值parity支持，不冒充全部600正常图或异常集合的feature parity。其他容量及cross-HL、LDKNN/PatchCore异常比较仍NOT_RUN。

**排序如何对应真实错误。** 对每张测试图计算50个相同校准ID中严格低于它的数量r，原报警严格等价于r≥49（含ties）。[57,600条逐图配对](../research/outputs/rank_error_bridge_v1/results/paired_images.csv.gz)保存r、score/threshold、报警和label，以及发生报警翻转时进入/退出的校准图ID；这些是代数上的顺序变化证据，不是物理原因证明。[36,000条异常—正常排序记录](../research/outputs/rank_error_bridge_v1/results/anomaly_normal_orderings.csv.gz)保留lose/tie/win九种转移，补足只看正常—正常Spearman的限制。

| 配对方向，全四条件 | 消除FP / 新增FP | 找回异常 / 新增FN | 小组件报告命中丢失 / 恢复 |
|---|---:|---:|---:|
| LoCrop → HiCrop（机制主比较） | 167 / 133 | 220 / 242 | 1,179 / 768 |
| LoFusion → HiFusion（端到端） | 95 / 107 | 119 / 139 | 301 / 526 |
| HiFusion → HF top-only（唯一新对照） | 45 / 242 | 212 / 274 | 244 / 2 |

计数包含同图三seed、四condition重复；不是独立图像数，也不是macro FPR。各类正常图分母不同，原始FP计数变化与等权class macro可能方向不同。组件报告命中为image alarm AND 原pixel-threshold下GT组件交集；any-hit不表示完整分割。Hi/Lo的地图也改变，只有HF top-only能以固定地图隔离图像读出/门控的影响。

| 指标，全四条件 | 原HiFusion | HF top-only |
|---|---:|---:|
| Image AUROC / AP（macro，%） | 97.04 / 98.20 | 96.44 / 97.89 |
| Recall / FPR（macro，%） | 87.39 / 9.61 | 86.53 / 15.00 |
| FP / FN（重复判断次数） | 407 / 908 | 604 / 970 |
| 含小缺陷图像Recall（pooled，%） | 83.48 | 81.41 |
| 仅含小缺陷图像Recall（pooled，%） | 76.63 | 72.52 |
| 图像门控后小组件any-hit（pooled，%） | 58.67 | 57.41 |

小缺陷继承变换后448 GT、8连通、面积≤196 pixels定义。top-only新增242次含小缺陷图像漏检，涉及64张不同原图；其中137次来自pipe_fryum。244次原已报告小组件命中丢失，只有2次恢复；**这244次的地图命中像素数完全未变，损失来自图像报警门控**。新增误报242次中，fryum/chewinggum分别94/73次；不能按这些开发结果手调类别参数。[逐类全量表](../research/outputs/rank_error_bridge_v1/results/class_error_changes.csv)、[全部组件损失/恢复](../research/outputs/rank_error_bridge_v1/results/small_component_changes.csv.gz)及[确定性案例索引](../research/outputs/rank_error_bridge_v1/results/case_examples.csv)保存精确image/seed/condition/组件身份。比如pipe_fryum/Anomaly/001.JPG、seed29、clean，由r50降到r44，原报警变为漏检；案例按冻结条件顺序、图像ID和seed选第一条，不据其效果另选方法。

每一条件的macro FPR均上升、Recall点估计均下降。[配对区间](../research/outputs/rank_error_bridge_v1/results/paired_intervals.csv)使用2000次class/label分层原图bootstrap，跨seed/condition共享抽样：全条件FPR差+5.39pp，95%区间[+4.19,+6.74]pp；Recall差−0.86pp，区间[−2.01,+0.25]pp；含小缺陷图像Recall差−2.07pp，区间[−3.93,−0.28]pp。所有区间条件于既有开发集、冻结校准和已选规则，不覆盖采集组/开发选择，也不构成泛化或非劣保证。没有可见mask全消失的异常图；native component disappearance记录亦为0。

![固定读出对照的真实错误和小缺陷代价](../research/outputs/rank_error_bridge_v1/results/rank_error_tradeoffs.png)

**核验与复现。** [CPU提取回执](../research/outputs/rank_error_bridge_v1/map_extract/receipt.json)验证18组32.08GB原map容器、140项源哈希，352.49秒单线程，13,320读出/24,384组件，79,920旧strict决策完全一致、scalar误差0；零GPU/encoder。可移植[读出](../research/outputs/rank_error_bridge_v1/map_extract/readouts.json.gz)与[组件](../research/outputs/rank_error_bridge_v1/map_extract/components.json.gz)共约2MB，无原图/map权重。[结果回执](../research/outputs/rank_error_bridge_v1/results/receipt.json)和[独立审核](../research/outputs/rank_error_bridge_v1/independent_audit.json)通过504 cells、35汇总、全部配对/排序/组件变化，并复现旧432 image cells和360 small-component cells。独立审核不导入生产分析器；不重新构建原maps/GT，bootstrap仅核配置/范围，不冒充独立重抽样。

```sh
python3 scripts/research/analyze_rank_errors.py --root . --extracted research/outputs/rank_error_bridge_v1/map_extract --out cache/rank_error_replay
python3 scripts/research/audit_rank_errors.py --root . --extracted research/outputs/rank_error_bridge_v1/map_extract --results cache/rank_error_replay --output cache/rank_error_replay_audit.json
uv run --with matplotlib==3.11.2 --with numpy==2.4.6 python scripts/research/plot_rank_errors.py cache/rank_error_replay
```

本轮研究判断：不能把正常排序稳定性作为检测改进的代理目标；简单删除max读出没有解决问题。后续若继续立项，需要直接区分正常局部高响应与真实小缺陷，并保留image gate后的区域证据；该问题仍待新协议验证，本轮不由负结果自动生成更多候选。

### 5.3 后续机制实验的设计约束

- 首轮只在已暴露development上做机制辨别，先支持一个主解释；不直接启动十二类×多模型×多候选的搜索。
- 已有whole/AD-P、A及Hi/Lo是必要强对照。需要新编码的同预算全图与fixed/moving factorial保持 `PLANNED / NOT_RUN`，不能由旧score拼接冒充新预测。
- 固定K4、seeds17/29/43、backbone/权重、参考与normal-fit/threshold IDs、地图读出、平滑与评价；使用[共同协议](P3_VISA12_COMPARISON_PROTOCOL.md)的预算与主指标。成本对照先明确token/视图数和实测时延，未匹配前不宣称同预算。
- moving规则必须先通过真实正常coverage与坐标定义检查；全grid clamp可能取消移动，逐窗clamp/padding会改变方法。固定完整规则、退化/拒绝与回退条件后再生成新预测。
- Hi/Lo与fixed/moving之间的插值、可见内容、边界及参考构造可能仍有混杂。保存变换映射；共同可见区域诊断与完整端到端结果分开报告，不能删掉难例来制造“因果隔离”。
- ground-truth只用于冻结预测后的评价与既有development机制分析；不能用于推理时选crop、设阈值或挑reference。synthetic shift不是自然域迁移的替代证据。

### 5.4 已有正常几何的独立检查

复用另一工作树中已经提交的moving v1/v2，不建立第三套坐标方案。审计来源checkout为[fa553a7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/commit/fa553a74405b9e4d38bf204ff22a0af4aca1bab7)，几何与标注来自其历史提交89b42f6；逐文件SHA见[几何CPU回执](../research/outputs/cvpr_feasibility_v1/normal_geometry_audit.json)。未将该分支后续实验结果并入本研究。

| 检查 | 独立复算结果与边界 |
|---|---|
| 输入与标注 | chewinggum的62张正常RGB全部匹配B2协议和annotation双哈希：25 fit、25已暴露internal validation、12 distinct reference。外框是Codex `MODEL_VISUALLY_REVIEWED` 保守产品envelope，排除投影阴影；不是human/official GT或像素轮廓，不代表其他类别的几何资格 |
| 坐标与覆盖 | v1/v2各496行、24cells重算一致，最大coverage误差0。复用记录center，只读JPEG尺寸头，不重跑locator或重审视觉标注；半开框、native rounding、448画布14px erosion、位移后的可见外框分母分别保留 |
| v1 | 16个cell失败，维持原NO_GO |
| v2 | fit-only半范围188.482171127/156.062972735，`ceil(h−128)=(61,29)`。1个cell失败：reference/shift/moving拒绝1/12=8.333%超过原5%门槛，维持NO_GO；其余拒绝也保留在原回执，不删难例 |
| reference中心 | 两版记录中的12张clean/moving中心按seed重算median，与旧B2的3组中心完全一致；补齐旧compact记录的交叉核验，不是新定位结果 |
| 代码条件性差异 | preflight把locator质量拒绝原因传给static和moving，runner的static清空该原因。当前62张记录的质量拒绝为空，数字不受影响；未来两者策略不等价，需在新版本解决，不能改写冻结源码 |

规则是4个256/448 tile、无clamp/新增输入padding；query拒绝或OOB走whole-only，clean reference拒绝阻止建库。safe-support内融合`0.5W+0.5crop`可能低于W，support外保留归一化whole；**whole fallback覆盖为1只表示图像区域可用，不保证检出或边缘召回**。连续仿射坐标round-trip不意味着bilinear resize或Gaussian可逆。

复现脚本为[audit_normal_geometry.py](../scripts/research/audit_normal_geometry.py)，使用独立矩形面积扫描而非原mask实现。需要单独提供包含上述固定commit的source checkout和原正常RGB；本分支不复制图像或合并他人实验。输出必须是源目录以外的新路径：

```sh
python3 scripts/research/audit_normal_geometry.py --source-root /absolute/pinned-source --normal-root /absolute/normal-rgb --output /absolute/fresh-audit.json
```

#### 5.4.1 出界归因与外框复核

[解析脚本](../scripts/research/diagnose_normal_oob.py)和[出界回执](../research/outputs/cvpr_feasibility_v1/normal_oob_diagnosis.json)进一步检查全部496条v2正常记录。62张原图均为1342×1118，原窗口规则给出448画布上的可接受中心范围：`x∈[188.856930,259.143070)`、`y∈[156.828265,291.171735)`。边界由有理数与ties-to-even推导；全部实际记录另与源代码浮点公式逐行核对，不能据此保证任意边界附近浮点输入绝无ULP翻转。

| 图像 / 角色 | 原v2出界观察 | 超出量（native pixels） |
|---|---|---|
| 032 / fit | clean、dim；bright；shift | bottom 27；26；7 |
| 271 / reference | shift | right 12 |
| 406 / internal validation | clean、dim；bright | bottom 15；14；shift向上移动后恢复接受 |

共8条观察、3张图。将每图clean记录center加上精确native-rounded位移、亮度条件保持clean center，假设**没有额外locator漂移**，这8条OOB成员仍完全相同。271的clean横向余量仅8.205741 canvas px，而stress为+12.017884 px；实际额外横向漂移仅0.001290 px，理想和实际都越界12 native px。当前拒绝无须用扰动诱发的附加漂移解释；clean中心的绝对定位误差未验证。v1→v2扩大间距提高safe-support宽高，也收窄可接受中心域；这是该固定对称grid的取舍，不证明所有裁块都不可行。

![正常中心和允许区域的解析诊断](../research/outputs/cvpr_feasibility_v1/normal_oob_diagnosis.png)

图中圆点是记录clean中心，三角是shift中心；右图对比271的理想与记录位移。区域表示允许的**中心位置**，不是产品mask。绘图只用回执数字，源码为[plot_normal_oob.py](../scripts/research/plot_normal_oob.py)。

独立Codex代理实际查看8张既有sheet和5张原图，得到[逐图视觉记录](../research/outputs/cvpr_feasibility_v1/envelope_visual_review.json)：**338上部产品本体明确漏在框外；401疑似小幅漏包；271右下边界过紧、不能认证；其余59张仅“未见明显粗漏”**。主代理另查看338/401原图及对应sheet作交叉核对。不能把这次model review称为人工gold、像素轮廓或99%覆盖验收；没有修改旧框或推导新的真实产品coverage。视觉代理读取源TASKPLAN时接触过后续状态摘要文字，已登记暴露；未读取后续结果文件、异常图或threshold图，本轮不称盲审或独立确认。

因此，原外框仅可保留为历史几何代理。**旧数值复算PASS仍成立，保守外框语义资格未通过，moving v1/v2的NO_GO仍成立。** 修正框也不会自动消除已由记录center决定的OOB。

```sh
python3 scripts/research/diagnose_normal_oob.py --prior-audit research/outputs/cvpr_feasibility_v1/normal_geometry_audit.json --source-root /absolute/pinned-source --normal-root /absolute/normal-rgb --output /absolute/fresh-oob.json
uv run --with matplotlib==3.11.2 python scripts/research/plot_normal_oob.py --diagnosis /absolute/fresh-oob.json --output /absolute/fresh-oob.png
```

### 5.5 校准预算与必要零效应对照

设独立正常校准数为n，阈值为第`k=ceil((n+1)(1−alpha))`个升序分数，报警严格使用`>`。连续iid分数下，marginal tail为`(n+1−k)/(n+1)`；对校准集重复抽样，真实条件FPR不超过alpha的概率为`P(Binomial(n,alpha)≥n−k+1)`。两者不是同一保证；ties使strict规则保守。公式依据[order-statistic原文§3.4](https://arxiv.org/html/2608.15090v1#S3.SS4)及上述conformal工作。

| n=50的固定规则 | marginal tail（连续同分布） | 对重复校准集，真实FPR≤5%的概率 |
|---|---|---|
| nominal alpha=5%，k=49 | 3.9216% | 72.0568% |
| sample maximum，k=50 | 1.9608% | 92.3055% |

若要求95% calibration confidence，50张采用sample maximum时的FPR上界为5.8155%；要用这种有限观测阈值保证5%/1%目标，最少需59/299张iid normal。永不报警的无限阈值是平凡例外。n=50、alpha=1%给k=51，应显式无限阈值，不能偷偷截成样本最大值。这些是数学预算检查，**不扩大当前50-threshold预算，也不认证已反复用于研究选择的development系统**；任意shift、依赖、多个类别同时成立均不由此保证。

标准库[audit_calibration_budget.py](../scripts/research/audit_calibration_budget.py)与[回执](../research/outputs/cvpr_feasibility_v1/calibration_budget_audit.json)不读取任何真实分数。它复核binomial/closed-form及7,245项有ties/全等/正仿射的精确有理数检查。逐类统一的正仿射scalar normalization，再在同一正常集校准，报警与逐类ranking必须不变；可作为实现零效应对照，不能算改进。分支融合前归一化、逐位置或逐图规则会改变排序，不属于此不变性。

必要简单对照按顺序保留：raw score + split conformal；scalar affine零效应检查；固定地图上的预声明aggregation；有具体空间假设时才考虑fit-normal pooled与per-location normalization。后两项尚未冻结参数或运行，不能用测试表现挑top-k或scale floor。

```sh
python3 scripts/research/audit_calibration_budget.py --output /absolute/fresh-calibration-audit.json
```

### 5.6 CPU资格规格与下一步依赖

[cpu_qualification_protocol.json](../research/outputs/cvpr_feasibility_v1/cpu_qualification_protocol.json)固定本轮审计的输入哈希、角色、检查和失败边界，因需要机器复现而独立保存。它是**回顾性审计规格**，不是事前注册或可执行GPU方法协议。正常几何复算通过与方法NO_GO同时成立。

后续出界归因和视觉复核已见§5.4.1；以原资格规格为基准的追加证据与取舍记录见[followup回执](../research/outputs/cvpr_feasibility_v1/followup_review_receipt.json)，不回写旧回执。**本研究不再把当前moving-v2作为待晋级的CVPR主候选**：固定记录clean中心和原grid，仅消除扰动诱发的附加定位漂移仍不能消除这8条OOB；已有外框也不足以认证产品覆盖。不放宽旧门槛或接着扫描offset。课程可如实使用这项几何取舍和失败分析。静态Hi/Lo保留为待解释现象，按§5.2先分离检索池和重采样因素；未来另立坐标方法须有独立理由与新冻结协议，不能由此自动恢复。IEEE全文/实现未取得，新颖性仍未关闭；其他任务运行由原任务管理，本轮不干预。

其他分支的50-fit+203-threshold EA校准计划使用额外153张历史AE normal，属于另一预算。本审计不借用其数据、不读取后续异常结果，不把它当作K4+100条件的证据；实时运行由原任务管理。

### 5.7 方法实验冻结前必须填齐的字段

候选ID、唯一主假设、每个arm的完整输入/坐标/公式、数据与历史暴露版本、参考/正常预算、源码与权重哈希、主比较、效应量与精度判据、失败及排除规则、完整矩阵、预计成本和资源安排。字段未齐时保持设计状态，不称为“已冻结可执行协议”。最终执行规格追加到[既有共同协议](P3_VISA12_COMPARISON_PROTOCOL.md)，普通解释和取舍仍集中在本页。

## 6. 独立确认与数据预算

1. **旧六类960张图属于development。** 条件变换和三次reference选择是重复观测；重新分组、改文件名或换seed不能恢复独立性。
2. **新增类别不自动等于未见数据。** `pcb1/macaroni1`有历史pilot；按[history_review](../research/course/visa12_v1/history_review.json)核对样本ID/hash、被谁在何时用于何种决策。其余样本也只可写“已审查来源未见记录”，不能声称绝对未使用。
3. **先确定确认用途，再读取确认表现。** 记录dataset版本、image/hash、官方split、source/near-duplicate group及未知项、暴露等级和证据。读取基线测试表现来选研究方案，同样是选择信息；课程需要报告该表现时，将受影响数据记为development并另找确认来源。
4. **角色预算分别披露。** P1/P2 AD为K reference+100 normal calibration；AE另计fit/64 validation；P3是K4+50 fit+50 threshold，独立列适配与选择成本。AnomalyCLIP及其他方法的辅助监督、额外数据和test-time信息另列。
5. **来源分组资格仍需解决。** 精确文件/RGB重复通过不认证近重复或拍摄组独立；UNKNOWN不填成每图独立。候选正式泛化验证依赖来源/近重复检查，不能用本路线图解除原协议门槛。
6. **跨数据集选择需审查训练污染。** 比如AnomalyCLIP已使用MVTec辅助监督，不能直接把同来源异常评价称为对它的未见域确认。MVTec AD 2仍只做已约定的接入准备；正式验证/官方提交须另定协议。

确认结果按预声明的主比较解释：多reference seed、逐类结果、配对区间、FP/FN、定位与成本并列；同图的seed/条件不当独立样本。按[共同协议 §6](P3_VISA12_COMPARISON_PROTOCOL.md#6-指标统计和可支持的结论)选择重采样单位并说明来源组未知的局限。

## 7. 继续、收窄与停止条件

| 检查点 | 继续的依据 | 不通过时 |
|---|---|---|
| G0 数据与实现 | 分区/暴露、数值、几何和预算可追溯；关键输入/规则固定 | 留在CPU准备，补缺项；不用确认标签修流程 |
| G1 现象 | 现象在配对样本、多个reference seed和相关类别上重复，并量化不确定性 | 收窄适用范围或放弃该问题；不由单个热图外推 |
| G2 解释与重叠 | 关键反证支持某一解释；最接近工作与简单对照不能充分解释剩余问题 | 若简单法足够，保留为课程结果；若已有工作解决，换问题或收窄贡献 |
| G3 研究收益 | 相对公平强对照达到事前声明的主效应与精度要求，完整量化代价；判定见§7.1 | 分开记录有代价收益、证据不足或未达目标；不由替换失败推断没有研究价值 |
| G3-R baseline替换 | 通过独立的召回、小缺陷、误报和成本保护合同 | 保留原baseline；研究收益或机制成立均不能自动授权替换 |
| G4 独立确认 | 方法/超参冻结后，未参与选择的数据仍支持主张 | 撤销泛化主张，保留已完成课程交付 |

G1/G2属于现象与机制证据，G3属于研究收益，G3-R属于系统替换，G4属于泛化；分别判定，不能相互代替。未来实验采用下列框架；已有冻结协议的判定优先，不能追溯改写。

### 7.1 研究价值、机制证据与baseline替换分开判定

2026-10-25用户确认采用三轴评价。这里的“研究价值”指值得进一步确认的可检验收益或见解，不等于论文录用，也不要求所有指标/类别/seed同时严格上升。数据泄漏、错误实现、不公平预算或事后选参属于资格失败，不能用平均收益抵消。

| 评价轴 | 事前冻结与完整报告 | 判定与可支持的结论 |
|---|---|---|
| 研究收益（G3） | 唯一主要指标、主baseline、最小有意义效应δ、允许代价ε及理由；同数据/特征/几何/正常预算控制；配对差与区间、逐类/seed/条件、FP/FN、小缺陷及成本 | `SUPPORTED`：主效应和精度均达标，代价在预设范围内，仅支持预声明范围；`TRADEOFF_ONLY`：主要收益有证据但超出代价范围，不通过联合目标且不能替换；`INCONCLUSIVE`：区间不能区分有意义收益与无收益/不可接受损失；`NOT_SUPPORTED`：充分精度下仍未达预设最小收益或被更简单对照支配 |
| 机制证据（G2） | 同信息/同预算强简单对照，破坏所主张关系的负控制，预声明关键对比与多重比较处理 | `SUPPORTED / INCONCLUSIVE / NOT_SUPPORTED`单独报告。简单法同样好时，复杂机制的必要性未建立；区间宽不能宣称等效；某个破坏控制不下降也须结合检验能力解释 |
| baseline替换（G3-R） | 使用场景、当前baseline、normal-only阈值规则、Recall/小缺陷/FPR/资源保护合同及独立确认要求 | 只有全部替换条款通过才记`ELIGIBLE_FOR_REPLACEMENT`，仍非自动部署；任何保护失败记`NOT_ELIGIBLE`，证据缺失记`UNDETERMINED`。不要求所有指标提升，但不得隐去已约定的保护项 |

`INVALID`单列用于输入、实现或评价资格失败，不冒充方法负结果。诊断揭示可重复机制或否定某一解释，可以形成研究见解；不能因此把方法的`NOT_SUPPORTED`变为性能成功。原版本的`NO_GO`标签和停止动作始终保留。

### 7.2 未来实验的效应量与统计合同

1. **先定主张再定数值。** 降误报候选可选择normal-only固定工作点的macro FPR下降作为主指标，并设Recall/小缺陷非劣界；排序候选可选择I-AUROC或Pixel AP等一个主要指标。多个共同主指标须预声明联合规则或多重比较控制，不能从结果中选赢家。纯二值gate不改变原连续分数时，不以原AUROC/AP宣称其增益。
2. **δ和ε不是顶会通用门槛。** 在读取候选评价结果前，由错误代价、实际可减少的错误数、既有baseline波动及可用样本精度确定，写明绝对百分点与计数分母；相对改善另列。每项δ/ε必须有数值、单位、方向和理由，不填写就不能开始新的确认性评价。正常校准预算和阈值顺位同时冻结；测试标签最佳F1或固定测试Recall得到的阈值只能作明确标注的oracle诊断，不能替代部署工作点。
3. **默认新确认实验用配对95%区间。** 将主效应统一为正值表示收益，事前规定其置信区间下界达到δ才支持有意义改善；受保护指标统一为正值表示退化，区间上界不超过ε才支持非劣。点估计通过而区间未通过记`INCONCLUSIVE`，不把“不显著”当作无退化。多重比较时使用预声明的调整后区间；已有实验的置信水平与算法不受本默认规则影响。
4. **按独立来源重采样。** 同一原图的seed/扰动必须成组保留；已知拍摄或近重复组按组处理，未知来源披露局限。报告reference抽样mean±std，不能把多个seed/条件当作独立扩样。精度不足先给预算与可识别效应分析，不靠无限加seed或事后扫参“做显著”。
5. **完整呈现取舍。** 主表同时列总体/宏平均与每条件指标、FP/FN计数、逐类/seed差、含小缺陷图像新增漏检及原小区域hit/coverage损失。报告绝对/相对误报变化、受益与受损原图身份、运行/拟合成本和支持库规模；同图多次判断不冒充独立图像。raw map与最终gated mask分开。性能收益若伴随明显成本增长须按预设成本上限判断。
6. **通用主张另过G4。** development收益只支持继续研究。方法、超参、δ/ε和确认样本身份冻结后，才在未参与方案/门槛选择的数据上检验；两个数据集都已被用来选方法时，不能仅因“跨数据集”就称独立确认。允许代价不等于允许事后挑类别或把失败子集排除。

未来实验的最小冻结字段为：`primary_metric / comparator / delta_min / harm_metrics_and_epsilon / aggregation / operating_point / pairing_unit / interval_and_multiplicity / confirmation_ids / cost_cap / decision_rules / freeze_commit_and_time`。这些字段补充§5.7，不创建另一份实时状态入口。默认框架只有在这些字段齐备后才能形成可执行的新门槛；本次不凭文献的分数差臆定一个数值。

### 7.3 当前ContextNormal按原协议完成，不追溯改判

用户明确要求当前ContextNormal继续按原协议完成。本次仅修改研究计划，不更改runner、评价器、执行预算、输入、臂、参数、预测或结果；不启动、重启或追加实验。当前执行与资源状态仍由原任务维护，本文不复制其PID或阶段进度。

锁定本次文档核对的[原方法协议](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/90cb3b9d30019f57f821459e971080c33f01ab58/research/outputs/context_normal_v1/experiment_protocol.json)：SHA256 `0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f`。已记录的CUDA来源/数值一致性修正不因本次文档而撤销，也不用于改变科学门槛。原协议、源码修正与运行回执仍为执行依据。

- 原四臂HF、CenterNormal、ContextNormal-v1、ShuffledPair，六类/3seed/四条件与完整矩阵保持。
- 原screen仍要求总体FP严格下降、每条件macro FPR不升、每条件macro Recall不降、含小缺陷图像零新增FN、原small-component hit不丢失且coverage不降；任一保护失败仍按原协议`NO_GO`并停止，不调q95、donor数、环宽或按类别挽救。
- 原机制比较、配对bootstrap与两项97.5%区间判据保持；本节的新95%默认值不覆盖本轮。四臂不能事后挑赢家，简单中心匹配或打乱配对的结果按原解释边界报告。
- 结果交付首先给出**原协议判定**，再描述收益、代价、机制证据和不确定性。可以注明“替换失败但观察到值得研究的现象”，不得用新轴标签追认本轮确认性成功、覆盖原receipt或继续被停止的阶段。
- 若后续需要容许非零召回代价，须在新版本中事前冻结ε及理由，并用适当独立确认验证；当前旧六类不能通过改标签重新成为holdout。旧EA及其他历史`NO_GO`同样不改判。

### 7.4 文献用于校准研究预期，不用于事后降低门槛

`AUTHOR_RESULT`（2026-10-25核对，非独立复现）：[PNI，ICCV2023，作者v3表1及§4.2](https://arxiv.org/html/2211.12634v3)报告PatchCore→PNI的MVTec I-AUROC为99.10→99.56；[INP-Former，CVPR2025，表2/3](https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf)报告多类别VisA相对Dinomaly的I-AUROC上升但Pixel AP下降。核对范围是相关表格文字与实验说明，不代表全文图表审读或作者实现复现。PNI的FP/FN分析使用最佳F1阈值，不能与本项目normal-only校准直接比较。

[CVPR2025审稿指南](https://cvpr.thecvf.com/Conferences/2025/ReviewerGuidelines)要求结合技术正确性、贡献、新颖性与影响判断，不把未超越SOTA本身视为拒稿理由。这支持区分研究贡献与替换合同，不构成“提升多少即可录用”的阈值。已发表样本不能用于估计录用概率，也不能证明ContextNormal已具备新颖性。


## 8. 交付顺序与复核职责

| 顺序 | 交付物 | 依赖 / 责任 |
|---|---|---|
| 首轮准备 | 本路线、初步文献重叠表、既有score的CPU审计与复现命令 | A统筹；独立复核来源、数值及结论边界 |
| 课程闭环 | 完整十二类基线交付及复核、课程报告整合、代码/Demo准备 | B交付数据/基线，A复核与写作；不等待新研究方法 |
| 研究立项检查 | 一个主假设、最小反证矩阵、确认数据用途和预算、停止规则 | A设计，B复核；只推进一条主线 |
| 正式机制/方法实验 | 冻结协议后的完整矩阵与失败日志 | 数据/实现资格、明确资源和新的运行安排齐备后执行 |
| 论文级扩展 | 按主张补强方法、跨数据集/模型或自然变化验证，形成可复现论文证据 | G1–G3支持后安排；不预先承诺通用插件或特定投稿期限 |

首轮可行性阶段建议按约两周的工作量规划，属于排期建议，不是 GPU 授权或成功承诺；实际排期与剩余任务只更新TASKPLAN。所有阶段复用现有证据入口，新的CPU审计只保存脚本和机器回执，不另建同义计划/总结文档。
