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

#### 5.2.5 局部高响应与已命中小缺陷保护

`OUR_EXPERIMENT / development`：[本轮协议](../research/outputs/local_response_diagnosis_v1/protocol.json)在新空间描述和新gate结果前冻结（SHA256 `d5391a5d…`）。复用六类、K4、3 seeds、4 conditions、每类50 fit +50 threshold；960张测试原图对应11,520次判断，没有新encoder forward/GPU。64张原图/242次top-only新增small-FN是上一轮选择的失败子集，不是独立holdout。

**64张图中究竟丢掉了什么。** [逐次记录](../research/outputs/local_response_diagnosis_v1/gate_results/prior_failure_observations.csv)区分图像检出与像素定位：224次原HF确实命中小GT组件，top-only共丢244次已报告的小组件hit；4次只命中同图大缺陷，14次有HF热点但完全没有命中GT。后18次不能说成“丢掉了已定位的小缺陷”。242次中237次来自只有小缺陷的图，5次来自大小缺陷混合图。原图层面55张在所选失败观测中始终有small-hit、8张始终无small-hit、1张两种都有。全部242次由max主导是选样逻辑强制产生的，不是独立的机制证据。

**本轮唯一冻结对照仍然NO_GO。** 冻结规则为 `G_new = G_HF AND [max(HF) > theta_pixel]`，不拟合新参数。[完整结果](../research/outputs/local_response_diagnosis_v1/gate_results/summary.csv)与[独立审核](../research/outputs/local_response_diagnosis_v1/gate_independent_audit.json)覆盖全部测试图：

| 全四条件 | 原HiFusion | Pixel-supported | 变化 |
|---|---:|---:|---:|
| 宏平均图像FPR | 9.61% | 5.57% | −4.04pp；减少163次FP |
| 宏平均图像Recall | 87.39% | 84.78% | −2.61pp；新增188次FN |
| 含小缺陷图像Recall（合并计数） | 83.48% | 81.02% | −2.47pp；新增100次small-image FN |
| 报警后small-component hits | 11,306 | 11,306 | 0损失；coverage也不变 |

这条规则保留了上述242次失败观测对应的原HF报警，却在其他观测中增加188次漏检，不能只用该子集宣称成功。100次新增small-FN涉及52张原图，其中19次/13张原图仍来自旧64图，只是发生在别的seed/condition；因此连“64张图全部保住”也不成立。[全部撤销身份](../research/outputs/local_response_diagnosis_v1/gate_results/revoked_alarm_ids.csv)保留了这种交叉。四种条件均降低FPR，也均降低Recall；原图ID分层bootstrap 2,000次的全四条件差值区间分别为FPR [−4.78, −3.34]pp、Recall [−3.24, −2.03]pp、small-image Recall [−3.23, −1.76]pp。区间条件于旧校准与已暴露development，未解决来源组未知；独立审核复算全部逐图/汇总计数，未重新抽样bootstrap。

`G_new B_HF = G_HF B_HF`逐点恒等，因此原最终二值像素图、已报告组件hit/coverage不变，**二值像素误报同样不变**。图像级收益仅来自取消像素图为空的报警；被取消的188次异常报警同样是pixel-empty。此性质不等于保住所有已检出的异常图像，也不能作为定位性能提升。固定五项门槛中Recall保护和零新增small-FN失败，结论为 **NO_GO，不替换HiFusion**；不定义新AUROC/AP。

正常FP与真实小缺陷的空间比较采用相同定义的HF超阈值8连通预测blob；12项描述和方向预先固定，GT仅用于提取后的匹配。W/H/L共享backbone与参考，HF又由W/H构成，跨分支支持不等于独立投票；GT重叠选组也更容易选中大blob。完整描述、空组及all64/selected242分别保留，不据本轮测试标签选特征、翻转方向或调阈值。

**空间差异存在，但困难小缺陷与正常热点仍有重叠。** [完整比较](../research/outputs/local_response_diagnosis_v1/blob_comparison/feature_contrasts.csv)包含全部12特征、96个class/condition/seed范围和三个预定异常子集，共3,456项固定方向描述性AUC（越大越倾向命中小GT，未翻转方向）。图中先对每图/seed/condition的合格blob取中位数，再对各condition的pooled-seed AUC等权平均；不是新检测器的AUROC。

- 全部命中小GT的区域往往面积更大、峰值更强：六类面积AUC的条件均值为0.778–0.934。但在选中的242次失败中，candle的面积AUC从0.893降到0.549，fryum从0.862降到0.425；fryum的峰值AUC从0.825降到0.530。不能据总体较高的分离度直接删除弱小热点；单条件也会退化，例如capsules/shift的面积AUC在全匹配组仅0.559、失败子集仅0.389。
- 局部环带对比度没有跨类别统一方向：失败子集中pipe_fryum为0.900，capsules为0.212，fryum为0.314。H支持在pipe_fryum为0.810、fryum为0.357；W支持在capsules为0.146、cashew为0.604。更强的“多分支支持”并不统一意味着真实缺陷。
- 到**图像边界**的距离在capsules上分离较强（失败子集0.998），但pipe_fryum为0.425、cashew为0.458；这不是产品轮廓距离。图像边界14px占比除capsules外均为0.5，不能据此泛化“去边缘误报”。
- 低样本范围保持可见：失败子集candle仅3/4条件有合格记录，chewinggum仅1/4，且仅1次失败观测；其AUC=0或1不代表稳健的完美区分。逐seed及每个有效样本数均保留。

![全部预定描述在选中困难案例上的差异](../research/outputs/local_response_diagnosis_v1/figures/selected_failures_descriptor_contrasts.png)

[全命中小GT组](../research/outputs/local_response_diagnosis_v1/figures/all_descriptor_contrasts.png)与[64图全部HF阳性small观测](../research/outputs/local_response_diagnosis_v1/figures/failure64_descriptor_contrasts.png)同时提供，不能只展示前者的较高AUC。[覆盖统计](../research/outputs/local_response_diagnosis_v1/blob_comparison/group_coverage.csv)显示：407次正常FP中163次pixel-empty，剩244次提供311个blob；3,386次含small的原HF图像TP中644次没有blob与small GT相交，其中100次pixel-empty。3,122个与小GT相交的blob中，只有1,406个峰值位于小GT内，823个还同时碰到大GT；“区域相交”不等于响应由小缺陷引起。所选242次中有224个匹配small的blob，191个峰值位于small内，1个同时碰到大GT。

**逐图观察。** [全部88例的模型视觉记录](../research/outputs/local_response_diagnosis_v1/visual_review.json)覆盖64张失败原图的固定代表，以及来自14张正常原图的24次固定误报观测，共22页；不是人工gold，也不以这些固定正常病例估计总体频率。原图、GT、HF、阈值图与zoom按同一变换对齐，未见明显整幅错位。

| 已核对案例 | 可观察到的区别与限制 |
|---|---|
| pipe_fryum异常021/030/033/034，[第11页](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_11.png) | 小缺口或深色点附近存在紧凑热点；有的仅部分盖住GT。峰值只约像素阈值的1.047–1.205倍，不能把接近阈值的局部响应一概当噪声 |
| pipe_fryum正常006/228/013，[第22页](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_22.png) | 产品表面纹理和近产品边缘区域同样可产生小热点；013 clean为pixel-empty，shift后出现小区域。图像边界、产品轮廓和表面纹理必须区分 |
| capsules正常303/062，[第18页](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_18.png) | 303热点靠近胶囊旁背景中的深色斑，062 shift热点延伸到图像边缘附近；官方正常标签仍按原协议使用，不能凭外观重标或断言物理成因 |
| capsules030、cashew055/066、fryum094 | 热点与small GT旁移或分离，支持“图像报警但未定位小缺陷”的分类；仅压低这些图的峰值也不能证明恢复了真正定位 |
| capsules086/087/088/093、fryum090/092、pipe073/074 | 细长/碎片GT仅部分覆盖，或只命中大组件；单个像素any-hit不能称完整分割 |

这次结果支持继续区分“正常结构上的高响应”与“小缺陷证据”，但尚未得到同时降低误报且保护图像召回的可采用规则。保留原HiFusion；空间特征仅作诊断，未拟合分类器、选择新阈值或启动第二候选。上述类别差异和尾部重叠必须在未来候选冻结及独立数据上检验，不能作为CVPR研究GO。

**验证与产物。** [提取回执](../research/outputs/local_response_diagnosis_v1/map_extract/receipt.json)记录13,320图像行、11,737 blob、11,520 GT匹配行，原79,920项严格决策一致，原读出/标量最大误差0；[独立审核](../research/outputs/local_response_diagnosis_v1/independent_audit.json)重算全部描述汇总和逐图门控，核对GT交集与旧组件命中像素。审核从已认证导出复算，未独立重建原地图上的全部12特征或重抽样bootstrap。

首轮发现OpenCV创建152线程后停止，保留[失败记录](../research/outputs/local_response_diagnosis_v1/execution_attempts/failed01/resource_failure.json)。只修资源设置并通过12项提取器测试后在新目录重跑；成功轮startup/首次geometry/atlas后三次Linux实际线程数均1。两次执行合计1,928.514秒，低于7,200秒预算；新GPU/encoder均0。数值核验通过与方法NO_GO分别记录。

全部数值导出和图册manifest保存在本轮`map_extract/`，仅三个示例页进入Git；完整22页（30.8MB）保留在`cache/local_response_diagnosis_v1/extraction/atlas/`，浏览入口为`cache/local_response_diagnosis_v1/atlas.html`，TAI原运行目录保留完整副本。见[可移植子集说明](../research/outputs/local_response_diagnosis_v1/map_extract/portable_subset.json)；其余图片未被删除，完整审核需提供全量extraction目录。


<details>
<summary>本轮复现与工具用途</summary>

`extract_local_responses.py` 是冻结空间特征与图册的复现入口，和原 `extract_rank_error_maps.py` 同目录使用，依赖 numpy/scipy/Pillow/OpenCV/matplotlib；输入为协议绑定的TAI原maps/GT/RGB及八项前轮结果。不能以本地compact文件冒充原地图重算。提取只允许新输出目录，保留source与旧失败产物。

```sh
python scripts/research/extract_local_responses.py --root /mnt/data/kaigeliang/p3_native_crop6_v1_20261023 --inputs-root /absolute/staged/project --protocol /absolute/staged/project/research/outputs/local_response_diagnosis_v1/protocol.json --out /absolute/fresh-extraction
python scripts/research/compare_local_responses.py --root . --extracted /absolute/fresh-extraction --out /absolute/fresh-comparison
python scripts/research/analyze_pixel_supported_gate.py --run --out /absolute/fresh-gate
python scripts/research/audit_local_responses.py --root . --extracted /absolute/fresh-extraction --comparison /absolute/fresh-comparison --gate /absolute/fresh-gate --output /absolute/fresh-audit.json
# 下载已经封存的完整产物（新目标目录），不重新推理
rsync -a TAI:/mnt/data/kaigeliang/local_response_diagnosis_v1_20261025_retry02/extraction/ /absolute/fresh-complete-extraction/
```

提取器测试验证连通性、严格阈值、环带与无效值、GT隔离、峰值和擦边命中、展示坐标及线程约束；gate测试验证像素恒等与图像Recall仍可下降。比较器与独立标准库审核器分离保留，用于重新计算全部描述与错误身份。`plot_local_responses.py <study-root>` 只读完整汇总作图，不选特征或方向；study-root须有protocol、gate_results及blob_comparison。

</details>

#### 5.2.6 新候选：用正常对应区域验证报警

`OUR_HYPOTHESIS / UNVERIFIED`，候选记为 **ContextNormal-v1**。本节是设计，不是已运行方法或完整执行冻结。主问题是：**在少量reference没有覆盖正常外观时，能否用另一正常图中相似的周围结构解释热点，同时识别“周围相似、中心却不相容”的真实缺陷？** 不把面积、峰值、图像边缘距离或分支投票作为删除条件；这些量在§5.2.5的困难小缺陷上没有稳定方向。

核心区别是保存可追溯的正常对应：query周围结构 → normal图中的对应位置 → **该同一位置的中心**。中心不能再去另一处找更有利的最近邻。正常纹理/产品边缘有可能在正常图中找到相容中心；裂纹、孔洞或缺口即使周围正常，中心也可能不相容。后一句是待检验预测；DINO特征可能忽略微小缺陷，正常支持并不证明无缺陷。

```mermaid
flowchart LR
  A[原HiFusion报警] --> B{有超阈值像素区域?}
  B -- 否 --> K[保留原报警]
  B -- 是 --> C[提取全部报警见证位置的周围特征]
  C --> D[仅按周围结构检索两张正常图]
  D --> E[核对同一对应位置的中心外观]
  E --> F{所有位置都得到两张图的支持?}
  F -- 否或缺失 --> K
  F -- 是 --> G[候选撤销报警并记录全部对应]
```

**固定一个最小实现，不扫参。** 以下参数是为机制pilot事先选择的工作规格，不是从新预测成绩选出的最优值。原六类/K4/seeds17、29、43/四条件/50 fit+50 threshold身份与HF完全继承；只使用既有H分支特征做验证，不增加encoder、合成缺陷、学习网络或类别例外。将原50 fit图同时用作test-time支持库，必须如实标为 **K4基线 +50正常支持图 +50阈值图**；总图像预算未增，但正常图的用途和检索容量改变了，不能简称纯4-shot改进。

| 部件 | 设计定义 |
|---|---|
| 中心与周围 | H的每个32×32 tile上，中心向量为原384维L2-normalized token。周围为5×5外框减去3×3中心区域，16个token；四组各4个：top=`dy=-2, dx=-2..1`；right=`dx=2, dy=-2..1`；bottom=`dy=2, dx=-1..2`；left=`dx=-2, dy=-1..2`。每组均值L2归一化，四组拼接并除2，得1536维单位向量。角点恰出现一次，不跨tile拼环、不裁半环；任一组零范数、非有限或越界即无支持 |
| 支持库 | 每类50张clean normal-fit原图，每张4个H tile，只收完整环的28×28中心；共156,800项，保留原图ID/hash、tile、row/col、原图坐标、中心与周围的一一对应。不给fit图补旋转/扰动，不读异常或threshold图构库；已知相同源/内容副本不能算两个donor，来源组未知仍披露 |
| 检索 | 对每个query中心q，先在每张支持原图内按周围cosine distance找argmin，再在已知同源/副本排除组内只留最小者，最后取距离最小的2组。未知来源暂以原图ID作排除键，不称独立采集组。ties按image ID、tile、row、col固定打破。全部选择仅看周围；中心检查失败后不能重选位置或搜第三组。少于2个可用排除组时推理保留HF、拟合资格失败。距离均为`max(0,1-dot)` |
| 中心核对 | 对两个已选donor j分别计算周围距离`d_ctx(q,j)`和同位置中心距离`d_ctr(q,j)`。定义`C(q)=max_j d_ctx`、`R(q)=max_j d_ctr`；仅当`C≤t_ctx AND R≤t_ctr`时该位置有支持。两张图必须都通过，不取更有利的一票；不再追加含糊的“置信度”分数 |
| 正常拟合 | 逐一把fit原图所在已知排除组全部移出支持库，对其全部合格中心计算C/R。同一query中心须两个donor有效且C/R均有限，才同时进入两个拟合序列；不分别删值，记录每图无效数/原因，非有限输入/计算属资格失败。每图分别对这同一批中心的C/R取固定q95，再对50张图的结果取q95，分别得`t_ctx/t_ctr`；统一使用升序第`ceil(.95*n)`项，不插值。任一图没有合格记录即资格失败，不能删掉该图继续。这样每图等权；每次记录剩余原图/组数，49图仅在query排除组为单图时成立；部署名义50图，组去重与拟合差异必须披露。界限每类拟合一次，跨reference seed和condition共享 |
| 阈值语义 | q95只定义normal compatibility，不是缺陷概率、95%安全或conformal保证。LOIO样本相关且图库大小有差异；50 threshold图只保留旧HF报警阈值，不拿来挑支持界限、参数或目标FPR。所有测试条件共享clean拟合结果 |

这里排除的是**特征网格的中心位置**。ViT周围token已通过self-attention看过中心RGB，不能写成“真正遮住中心”“中心盲检索”或上下文因果实验。若以后需要隔离中心可见性，应另设同采样几何的编码干预；不借本设计启动新GPU。

**报警见证与保留规则。** 不能只验证一个blob峰值。对原HF阳性图，先要求原pixel-positive集合非空，否则直接保持HF；这避免重演上一轮pixel-empty图像的100次small-FN。见证像素集合为：全部HF像素阈值以上的位置，联合HF最大的2,007个像素及第2,007位的所有ties。max已经包含在内；集合和threshold都不使用GT。

见证像素按pixel-center经已冻结crop几何映射到H的名义token cell，收集覆盖该像素的**全部重叠tile**的cell并去重；cell用半开边界和floor定义。它只是对应坐标，不声称是Gaussian平滑或ViT的精确因果足迹。映射须先做整数/边界/重叠CPU核对；无法映射、任一所需cell无完整环或任何一个cell无支持，整图都保留原报警。不要因为遇到难例而跳过tile、保留半环或仅取最好donor。只有全部见证cell都有两张normal原图支持，才置撤销标记`V=1`。

最终只增加一个可撤回的决策层：`G_new=G_HF AND NOT V`；HF连续分数/热图/像素阈值保存原值，另存V与匹配证据，不把二值gate冒充新连续AUROC/AP。实际呈现的最终像素结果仍为`G_new * B_HF`：撤销pixel-positive报警会删除其整幅最终mask，必须计入小组件hit/coverage损失和二值背景FPR，不能拿未门控热图不变来声称定位受保护。未知、缺失和无支持仅表示**保留原决策**，不是人工拒判或新TP。

对于此veto-only候选，`FP_new≤FP_HF`、`TP_new≤TP_HF`是代数性质；它不能救回任何旧FN。真正困难的目标是减少FP时不撤销TP，normal-only拟合无法给出未知异常召回保证。若要绝对保证所有原TP保留而又不知道标签，最一般的做法只能不撤销任何报警；本设计提供的是可检验风险约束，不是保证。

**四臂足以先反证，不启动大矩阵。** 所有新增臂共享同一50图支持库、两donor规则、normal拟合流程、坐标/回退和HF gate；各臂仅用fit数据按同一q95公式拟合自己的距离界限，不用测试FPR对齐。

| 臂 | 唯一差异 | 能回答什么 |
|---|---|---|
| HF | 原系统，原分数与阈值 | 固定主对照，不重判旧NO_GO |
| CenterNormal | 每图按中心距离找对应、按同一排除组规则取最小2个；只验证两者中心距离，忽略周围条件；仍要求同一完整环候选域及相同见证位置资格 | 同50图额外memory的简单中心匹配是否已足够；不能把扩大正常覆盖的收益归给上下文 |
| ContextNormal-v1 | 先周围检索，再核对同位置中心 | 唯一拟议候选，不从三个新臂中挑赢家 |
| ShuffledPair | 周围描述/检索位置不变，在每张支持原图内对完整中心列表做固定随机排列，破坏中心与周围对应；保留同原图donor身份与边际中心分布 | 是否真的依赖“同一个位置”的配对；相同表现则撤销对应机制主张 |

ShuffledPair按class/image ID排序，使用独立固定seed20261025的显式PCG64置换；保存所有置换数组/hash和库版本，不在query之间重抽。fit与query对同一支持图使用同一置换。不得追加面积、边缘、W/H投票或按类别切换规则来挽救不通过的主候选。已有PatchCore/LDKNN等仍是后续论文必要强对照；这四臂仅是第一轮机制反证，不能代替原作者设定的完整基准比较。

**评价与停止条件。** 第一步只做正常数据的坐标/配对/LOIO隔离和资源检查；通过并补齐源码、cache、映射与预算冻结后，才在旧六类全部960图×3seed×4condition上一次性评价四臂，HF可认证复用。不能只跑64图或仅提交修好的例子；新特征缺失时不以旧heatmap反推向量。先封存预测与撤销清单，再由独立评价器读取GT。

- 主screen要求总体FP严格减少、每条件macro FPR不升；同时每条件macro Recall不降、**全部含小缺陷图像零新增FN**、原已报告small-component hit零丢失且coverage不降。像素指标报告raw map与gated结果的区别。任一保护项失败即此版本NO_GO，不调q95、donor数或环宽续跑。
- 特别列三层交叉身份：旧242次失败观测、旧64张原图的全部seed/condition、全体小缺陷；另列small-only/mixed、原pixel-empty/pixel-positive、small-hit/off-GT/large-only、每类/seed/条件。总Recall不降可排除大缺陷代价，不能只报告small子集。
- 报告每类支持率、回退原因、实际撤销数、撤销正常/异常原图数，以及两normal对应的原图和局部RGB。匹配可视化是模型核查，不是human gold。任一近重复/采集组UNKNOWN保留；两不同ID并不保证独立证据。
- 以同一原图跨seed/condition配对bootstrap 2,000次，沿用seed20261023与class/label分层，披露来源组未知和development选择。零观察到损失不等于总体风险为零；不把不显著差异解释为非劣保证。
- 若CenterNormal已达到同样保护与误报收益，优先简单解释；若ShuffledPair与候选不能区分，保留机制未支持。强机制证据的预定主效应为全四条件等权class/seed/condition macro FPR差，候选分别减CenterNormal、ShuffledPair。两项比较分别取同一配对bootstrap的97.5%双侧百分位区间（两个比较的Bonferroni名义5%族水平；条件于已暴露development，不能认证选择后泛化），要求上界均<0、每条件差的方向一致、候选不付出更大TP损失且先过保护门槛。这是严格的充分/Pareto门槛；控制若减少更多FP却损失更多TP，候选未过此门槛也只能记INCONCLUSIVE，不能说上下文已被反证。低样本情形不靠挑类宣称成功。

**与已有工作的边界。** [PNI，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Bae_PNI__Industrial_Anomaly_Detection_using_Position_and_Neighborhood_Information_ICCV_2023_paper.html)的[arXiv v3 §3.2式(7)](https://arxiv.org/html/2211.12634v3)已明确排除中心feature，利用邻域MLP预测正常中心的coreset类别，再以邻域/位置先验筛选匹配。因此“排除中心、用周围判断正常中心”也不是空白。此次定向核查另读[RegAD §4.1–4.3](https://arxiv.org/html/2207.07361)的正常参考配准与位置Gaussian、[WinCLIP+ §4.3式(4)](https://arxiv.org/html/2303.14814)的多尺度正常reference检索、[UniAD §3.2–3.3](https://arxiv.org/html/2206.03687)的neighbor-masked正常特征重建；实际阅读/代码核验边界见[准备回执](../research/outputs/cvpr_feasibility_v1/context_normal_preparation.json)，未运行作者实现或完成穷尽novelty search。§4列出的RAID、CostFilter-AD等也覆盖对应/匹配约束。本设计暂可测试的区别是显式normal对应、无新网络训练、报警撤销记录和全部小缺陷保护，**这些组合尚未构成已核验的创新性**。同一图库中仅缩小NN候选集合时最小距离只会不减，不能单凭“更严格匹配”解释降误报；本候选的实际变化还包括额外fit-normal支持和正常兼容性阈值，必须由上述控制拆开。

**执行缺口。** [资产检查](../research/outputs/cvpr_feasibility_v1/context_normal_preparation.json)在kliang-server确认正常H/L bundle的元数据哈希、1,342个声明数组存在及总计14.697GB，覆盖300 fit、300 threshold和71 reference；本轮没有重新hash全部向量payload。它支持准备对应检索，但没有clean test或stress H/L条目。本轮已冻结四臂runner、完整测试导出manifest及评价接口，并通过真实正常坐标与合成见证投影检查；完整测试/扰动H特征、真实HF见证投影、完整拟合与部署耗时仍未取得。现有heatmap/最近邻距离不足以恢复原token或对应索引；compact blob只有peak/bbox，没有完整阳性像素集合，须从冻结原maps重建见证位置，不能用bbox填充近似。

按完整50图、每图3,136个有效中心估算，每类context+center float32 payload约1.204GB（不含额外数组）；单类全LOIO的context点积约37.0万亿MAC，六类约222.1万亿MAC，尚不含其他控制、I/O与评价。实际已知组排除可能降低计算数。这是解析计算量，**不是实测耗时或GPU小时**；查询只为报警见证cell分块检索并可跨HF seeds复用，不分配全query×bank矩阵。

**正常CPU接口检查已完成。** [执行前协议](../research/outputs/context_normal_v1/cpu_interface/protocol.json)（SHA256 `6d84f4d9…`）固定六类每类按fit ID排序前2张作query、接着2张作donor；每query四tile各取`row,col∈{2,11,20,29}`共64中心，总768。24张normal H的file/payload SHA均复核，执行源码及输入在运行前提交封存。采用1200秒producer +600秒独立审核的合计1800秒上限，实际Linux单线程、2GiB address-space/RSS限制；没有自动重试。

[运行回执](../research/outputs/context_normal_v1/cpu_interface/output/receipt.json)和[独立审核](../research/outputs/context_normal_v1/cpu_interface/independent_audit.json)均PASS：768查询×3新臂=2,304条、4,608个donor身份/同位置中心配对、全部300fit置换及native/canvas坐标一致，最大距离误差0。producer 25.573秒、审核9.015秒，合计34.589秒；producer峰RSS187,162,624B（约178.5MiB），审核133,787,648B，所有实际线程观测为1。数值实现明确float32 sector mean → float64 norm/division → float32 descriptor，再用float32 GEMM；两实现独立描述与选择逻辑，但共享NumPy GEMM原语。

这是真实正常H与坐标/检索接口资格，**不是方法GO或完整50图库资格**。真实HF maps、异常特征、q95拟合、完整测试预测、encoder/GPU均0；HF witness映射、空集合回退和最终gate只做合成回归，不能冒充已验证真实误报收益。完整原始运行/审计日志与launcher保存在`cache/context_normal_cpu_interface_20261025_v1/`及远端`/data/disk1/home/kgliang033/runs/context_normal_cpu_interface_20261025_v1/`；本节只链接一份可移植数值证据，不新增并列阶段文档。完整LOIO与测试检索仍须独立明确资源预算，真实方法收益与跨数据集确认保持NOT_RUN。

**四臂执行准备已封存，完整实验仍NOT_RUN。** [实验协议](../research/outputs/context_normal_v1/experiment_protocol.json)的SHA256为`0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f`，在计划检查前提交；绑定76份baseline元数据、1,260个fit/test RGB身份、正常bundle、源码与旧像素阈值。当前GPU授权为false；[fit](../research/outputs/context_normal_v1/fit_execution_template.json)与[predict](../research/outputs/context_normal_v1/predict_execution_template.json)执行模板均disabled、完整运行的wall/RSS预算留空，不能用接口检查的35秒推算全库耗时。

| 入口与阶段 | 已做的CPU检查 / 下一阶段条件 |
|---|---|
| [run_context_normal.py](../scripts/research/run_context_normal.py) `plan → fit → predict` | [plan回执](../research/outputs/context_normal_v1/runner_plan/receipt.json)为PREPARED_NOT_RUN：960原图×4condition×3seed×4arm=46,080决策。fit仅300正常fit图，逐组排除；predict必须完整测试H、完整fit回执及单独封存的CPU执行预算。没有缺失feature兜底重编码；缺完整输入即停止。正常内容不支持或几何不完整则按方法保留HF |
| [export_context_normal_features.py](../scripts/research/export_context_normal_features.py) `plan → preflight → parity → export` | [plan回执](../research/outputs/context_normal_v1/export_plan/receipt.json)为PLAN_COMPLETE_NOT_PREFLIGHT。全部960测试ID×4condition，共3,840个`[4,32,32,384]` float32 H数组；payload 24,159,191,040B，含NPY头24,159,682,560B，另加元数据。未来测试15,360视图，加12正常图的48视图数值parity，共15,408次编码；三seed复用，不训练backbone。该plan阶段未做RGB变换；后续全量CPU preflight已完成（见下），当时encoder未启动；后续正常parity与完整测试H导出状态见本节末 |
| [evaluate_context_normal.py](../scripts/research/evaluate_context_normal.py) `--check-seal / --run [--bootstrap]` | 先验全部决策、HF不变、witness/V代数、匹配及feature来源，再读取GT。输出图像FP/FN、small/only-small、组件hit/coverage、raw/gated背景pixel FPR及旧242/64/全small交叉。`--bootstrap`显式开启预定2,000次配对重采样；未算CI时机制状态为NOT_ASSESSED_CI_STAGE_REQUIRED，不以point screen代替机制通过 |

runner在读取真实测试前验证`PREFLIGHT_PASS → PASS_PARITY → EXPORT_COMPLETE → bundle`来源链，正常数值parity固定每类前2张fit、atol2e-5/rtol0，export runtime必须与通过parity的runtime相同。fit/predict目录保存执行文件原字节及哈希，包括资源限制和三条导出回执路径/hash；评价器验证封存文件，但不再次重放外部导出回执链、不重新遍历32GB原heatmap，仅核对producer/map身份、旧HF分数及既有GT组件侧车。这是独立评价的具体边界，不能写成原maps已独立重建。

[准备检查回执](../research/outputs/context_normal_v1/preparation_receipt.json)记录64项CPU合成回归与独立源码/配置复核。包括空像素报警、重叠tile与边界、同组排除、固定shuffle、来源链不一致拒绝、阈值ties、撤销TP仍判NO_GO、背景像素计数与小组件损失。正常H接口PASS与这些合成回归合起来仍不能证明降低真实误报或保护未知小缺陷。

安全复查仅执行元数据计划；在仓库根、具备NumPy的Python环境运行，输出目录须不存在：

```sh
python -B scripts/research/run_context_normal.py --stage plan \
  --protocol research/outputs/context_normal_v1/experiment_protocol.json \
  --protocol-sha256 0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f \
  --baseline-root research/outputs/p3_crop_boundary_v1/evidence/crop6_v1 \
  --output /tmp/context-normal-runner-plan-recheck
python -B scripts/research/export_context_normal_features.py --stage plan \
  --protocol research/outputs/context_normal_v1/experiment_protocol.json \
  --protocol-sha256 0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f \
  --repo-root . --source-root /mnt/data/kaigeliang/p3_native_crop6_v1_20261023 \
  --output /tmp/context-normal-export-plan-recheck
```

**全量CPU preflight与跨主机对齐已完成。** [结果与预算回执](../research/outputs/context_normal_v1/full_cpu_preflight/receipt.json)为FULL_CPU_PREFLIGHT_PASS / FIT_BUDGET_PREPARED；[执行协议](../research/outputs/context_normal_v1/full_cpu_preflight/protocol.json)（SHA `1287966a…`）继承上轮科学设定，仅固定本轮输入位置、CPU检查范围和预算。正常H在kgliang-server原缓存上校验；TAI保留原RGB/权重/源码，只在新目录复制12份parity H与4份元数据，共78,216,278B，全部字节匹配。没有搬迁或覆写原库，TAI这份副本不冒充完整fit cache。

| CPU检查 | 实测结果 |
|---|---|
| kgliang-server完整正常H资格 | 300份、1,887,475,200B；file/payload SHA、shape/dtype、finite与unit norm全部通过，最大记录norm误差`1.226e-7`；约18.6秒，单线程 |
| TAI正常原图与缓存输入对齐 | 300 RGB身份、1,200个clean crop view hash及全部native/canvas几何与原缓存记录一致；约12.5秒。跨主机join无缺失/重复 |
| TAI全量导出CPU preflight | 960测试原图×4condition=3,840条、15,360个crop view hash，加12正常parity输入与198份encoder源码/权重绑定；PREFLIGHT_PASS，约337.5秒，峰RSS约185MiB，实际1线程 |
| 基线位置与传输 | TAI实际76份baseline元数据SHA一致，18份rawmaps均存在，共32,080,529,664B；本轮仅stat原maps，未重新遍历payload。两机36份结果文件取回后逐一核SHA；GPU/encoder/GT读取均0 |

独立审核指出旧监控在父进程中断时可能留下子进程，本轮真实任务启动前以[wrapper amendment](../research/outputs/context_normal_v1/full_cpu_preflight/wrapper_amendment.json)修正；原协议与未执行的旧wrapper保持。success、timeout、SIGTERM三项小进程检查均确认子进程已回收；最终合规同时检查0.25秒RSS采样和child `ru_maxrss`。四个真实CPU阶段均exit0、实际单线程、nice10、无超限且子进程已退出。两端NumPy1.26.4、Pillow11.0.0、OpenCV4.10.0已外部严格断言；TAI使用新建独立CPU环境，没有修改既有环境。

**完整正常库拟合预算与运行。** [fit_budget.json](../research/outputs/context_normal_v1/full_cpu_preflight/fit_budget.json)按kgliang-server（AMD EPYC 7763、可见12逻辑CPU）的实测制定：六类各首张fit图、32个固定中心、完整50图支持库排除query后49图，三臂各重复2次，共36条计时；18组repeat匹配digest完全一致。采样479.3秒，描述构造合计444.1秒，峰RSS1.227GiB。正常拟合跨seed/condition共享，完整规模是300图×3,136中心×3新臂=2,822,400个距离查询，不再乘3seed或4condition。

按各class/arm的32-query计时乘`50×3136/32=4900`，加每类一次描述构造，min/mean/max-repeat外推为23.36/23.78/24.20小时。小调用重复支付bank校验、索引/复制等setup开销，完整3136-query调用能摊薄这些开销；该估算偏保守、只有每类一张图和两次重复，**不是准确ETA或保证上界**。共享主机负载变化也会影响耗时。

预算固定为kgliang-server、1线程、nice10、仅1个拟合作业、4GiB RSS、6GiB address-space、36小时停止上限；启动前要求可用RAM≥8GiB、可用磁盘≥4GiB，输出预留1GiB。36h取`1.4×max-repeat外推+0.5h`向上取整到6h倍数。完整query的临时匹配字典会更大，内存余量同样不保证成功；超限/中断保留部分输出，不自动重试。准备阶段预算文件保持`authorized=false`；后续用户显式启动授权由独立执行文件记录，见下段。

独立复核已重算300正常图的跨主机身份、3840测试条件、12parity、36条计时与预算公式。此审核只重算已取回metadata/认证回执，不声称再次读取远端全部RGB/H。原始结果在两机的`context_normal_full_preflight_20261025_v1/`新目录与本地`cache/context_normal_full_preflight_20261025_v1/`；Git保留可移植压缩记录，解压原字节SHA见[映射](../research/outputs/context_normal_v1/full_cpu_preflight/portable_artifacts.json)。源包、CPU环境与12-H副本供复现保留，本轮临时传输副本清理后不另建状态文档。

**CPU完整拟合启动记录（后续GPU迁移见下）。** 用户于2026-10-25明确要求按上述预算启动，并允许GPU。[新执行文件](../research/outputs/context_normal_v1/full_fit/execution.json)单独置authorized=true（SHA `bfa4a8fe…`），保留原停用预算和科学协议；独立审核确认只有权限/说明改变，数据、方法与资源均未变。当时冻结runner仅支持NumPy CPU，启动沿用了CPU预算；后续用户明确要求GPU加速，新增执行后端而不修改该冻结版本。

[启动回执](../research/outputs/context_normal_v1/full_fit/launch.json)：北京时间2026-10-25 15:44在kgliang-server启动，wrapper PID 1019403、worker PID 1019404；单线程/nice10、4GiB RSS/6GiB地址空间，36h停止预算对应北京时间2026-10-27 03:44（不是承诺完成时间），不自动重试。启动前重新核验76份元数据与300份H文件共1.887GB，内存/磁盘通过门槛、无重复fit任务。[进程核验](../research/outputs/context_normal_v1/full_fit/startup_verification.json)确认UID/命令、实际1线程、nice10、CUDA_VISIBLE_DEVICES为空、执行文件原字节封存；首个观测CPU已累计约54秒、RSS约1.18GiB，无failure回执或日志报错。完整类别/q95结果尚未完成，不能将进程启动写为FIT_COMPLETE。

第一次调度被新鲜度断言拦截：服务器时间显示旧预检已过期，未创建锁或拟合进程；[拦截记录](../research/outputs/context_normal_v1/full_fit/dispatch_guard_stop.json)保留。随后在同次操作中重新做全部校验并启动，此为调度前刷新，不是失败拟合的自动重试。原始旧预检留在远端与本地cache。

**CUDA拟合迁移。** 用户明确要求GPU加速后，新增 `context_normal_gpu.py` 与 `run_context_normal_gpu.py`：完整bank驻留GPU、FP32穷举、TF32关闭，ContextNormal/ShuffledPair复用相同context检索；32-query边界内的近并列cell/group以原CPU GEMM回放。保持原科学协议、300正常图、LOIO、两不同group donor、固定shuffle和nested q95。[真实资格回执](../research/outputs/context_normal_v1/gpu_fit/qualification/receipt.json)及[逐项对照](../research/outputs/context_normal_v1/gpu_fit/qualification/parity.json)覆盖六类各32个空间采样query，另含candle全部3136query；三臂匹配身份/valid/reasons全相同，最大C/R误差1.85e-6（门槛2e-5）。完整图CPU164.34秒、GPU16.05秒，约10.24倍；全量外推与6h/8GiB RSS/8GiB CUDA allocator上限见[预算](../research/outputs/context_normal_v1/gpu_fit/budget.json)。资格阶段580.74秒、峰RSS2.01GiB、GPU reserved2.47GiB；存在无关同卡进程，不能作为isolated效率结论。5项真实CUDA合成测试、16项CPU评价器测试及[独立源码复核](../research/outputs/context_normal_v1/gpu_fit/source_review.json)通过。GPU实现是实测数值兼容后端，不声称全输入逐bit相等，也未独立逐条核验每个donor距离。

评价器仅新增已认证CUDA fit来源支持；原协议绑定的evaluator源码仍受保护。后续评价须显式传入 `--source-amendment` 与对应SHA，使用[源码修正绑定](../research/outputs/context_normal_v1/gpu_fit/evaluator_amendment.json)关联原protocol/原evaluator与新evaluator；默认仍拒绝变更源码。[GPU启动](../research/outputs/context_normal_v1/gpu_fit/fit_launch.json)固定源码commit `7799147`，北京时间16:16启动、worker PID 1020837；[迁移回执](../research/outputs/context_normal_v1/gpu_fit/migration_receipt.json)已确认首4/300张完成、旧CPU worker 1019404退出且被wrapper回收。旧CPU累计约33.7分钟后按用户请求主动切换，资源回执中的中断状态保留，归类为INTENTIONAL_MIGRATION_NOT_METHOD_FAILURE；未杀他人进程、未改冻结源码/原输出。正式GPU fit上限北京时间22:16，粗估全量1.44–2.36小时（非保证）；全量阈值结果尚未验收。

**三类并行升级。** 用户要求提高实际算力利用后，新增长期入口 `run_context_normal_parallel.py`，原CUDA检索后端不变；以独立subprocess并行执行chewinggum/fryum/pipe_fryum，每worker保留完整六类manifest生成的shuffle流，再选择本类50图做LOIO。父进程不初始化CUDA，核验worker身份与50份H、全六类/300份H覆盖；每worker1个CPU计算线程/nice0、8GiB RSS/8GiB CUDA allocator，parent+workers整体16GiB RSS、6h上限，异常只回收自身children并保留partial输出。[三路probe](../research/outputs/context_normal_v1/parallel_fit/probe/receipt.json)用每类前2张完整query、全支持库执行，18项32-query CPU三臂parity通过、最大误差1.31e-6；153.15秒包含描述构造、完整检索和CPU对照，峰整体RSS5.65GiB，单图检索18.9–23.8秒。它是共享主机吞吐检查，不能当isolated或线性加速结论。Linux3项验证覆盖类成员/LOIO/q95及真实子进程TERM/KILL回收；[源码独立复核](../research/outputs/context_normal_v1/parallel_fit/source_review.json)通过。

[正式启动](../research/outputs/context_normal_v1/parallel_fit/fit_launch.json)固定commit `432c8fa`，北京时间17:07启动三worker；先将旧run已完整写出的candle/capsules/cashew三类150张结果、execution与progress做[哈希快照](../research/outputs/context_normal_v1/parallel_fit/reuse_snapshot/origin.json)。producer重新验证源execution/runtime/qualification、完整50条progress/ID、全部正常H和nested q95，明确复用的是partial-run中完整类别，不冒充旧run完成。三worker首图通过后，[迁移回执](../research/outputs/context_normal_v1/parallel_fit/migration_receipt.json)确认旧串行GPU worker 1020837退出；其原159张进度中的后三类未完成部分不作为完整fit复用，原输出/中断回执保持。新任务最新核验161/300、单图约18–21秒、每worker约1个CPU核、合计GPU显存7.7GiB；无报错，完整阈值仍未完成。并发额外的probe/重复partial成本单独保留，不宣称方法有效。

后续评价使用[并行版evaluator amendment](../research/outputs/context_normal_v1/parallel_fit/evaluator_amendment.json)；旧GPU amendment保持原字节。17项评价器测试由独立review重复通过；[评价器审核](../research/outputs/context_normal_v1/parallel_fit/evaluator_review.json)明确边界：producer验证parallel probe及复用pins/H/q95，evaluator验证封存scheduler、六类partition、worker来源和normal-only字段，未独立重放整个parallel-probe与旧run复用来源链。GPU后端的数值兼容结论和科学协议不变；无空转负载、未操作其他用户进程或用户另一训练任务。

**完整正常库拟合验收。** 三类并行阶段约北京时间17:26完成，wall 1150.30秒、峰parent+workers RSS5.67GiB；最终六类300图、900条逐图臂记录完整，无failure、所有worker退出。[完成摘要](../research/outputs/context_normal_v1/parallel_fit/completion_summary.json)与[独立审核](../research/outputs/context_normal_v1/parallel_fit/final_audit.json)核验300份PCG64 permutation、30个外层q95标量、56次artifact哈希、复用/新child与聚合一致、300个H保存SHA及资格链。未重新读取正常H payload或重算原始检索/inner q95，不是检测效果验收。原字节结果保存在[压缩归档及逐文件manifest](../research/outputs/context_normal_v1/parallel_fit/completed_fit_manifest.json)，远端canonical根保持。

**测试H导出执行桥。** 保留原科学protocol、exporter/helper、logical source URI与plan SHA，新增 `run_context_normal_export.py` 读取[独立执行授权](../research/outputs/context_normal_v1/test_export/execution.json)，只覆盖effective GPU权限/资源/runtime。TAI上的972张固定test/parity RGB、冻结权重/源码共1170文件258,838,545B按原内容SHA复制到KG新inputs目录；[传输核验](../research/outputs/context_normal_v1/test_export/input_transfer_verified.json)通过。Controller先以canonical URI重建原plan，再显式映射physical I/O root与KG原normal bundle；逻辑/物理路径和controller/execution身份同时记录于receipt与bundle lineage，不伪装为从原TAI路径读取。原PREFLIGHT_PASS回执保持字节；reauthenticate重核原文件/源码/12H，实际parity/export再逐图重算view hash。GPU0共享已获用户授权，batch4、CPU1、6GiB allocated上限，parity600秒/export7200秒；固定48+15360 encoder views。5项CPU测试与[独立source审核](../research/outputs/context_normal_v1/test_export/source_review.json)通过，[真实正常parity](../research/outputs/context_normal_v1/test_export/parity_summary.json)已完成：12图/48views，最大绝对误差0、payload SHA全部与baseline相同，9.42秒、峰GPU allocated200,688,128B；[独立审计](../research/outputs/context_normal_v1/test_export/parity_audit.json)核验原RGB/12H及来源链，未重复GPU编码。预测前还须单独认证新增controller执行链，不能把旧runner忽略附加字段称为完整新链审核。

**完整测试H导出与验收完成。** KG GPU0导出3840数组/15360views，817.48秒，24,159,682,560B NPY，峰allocated200,688,128B，无failure/Traceback。[完成摘要](../research/outputs/context_normal_v1/test_export/completion_summary.json)绑定原receipt、bundle及可移植metadata archive；[独立审核](../research/outputs/context_normal_v1/test_export/completion_audit.json)重新读取全部数组，核对文件/载荷SHA、shape/dtype/order、finite/unit norm、原3840 cohort及controller/execution/plan/preflight/parity链。最大norm误差1.3043e-7。原protocol GPU=false保持字节，实际授权来自独立execution/controller；原数据与运行输入保留。

**四臂预测执行准备。** 用户要求继续预测评价后新增 [GPU预测适配器](../scripts/research/run_context_normal_predict.py)，原runner/core、科学协议和已拟合阈值保持。为避免32GB热图的慢速跨机传输，CPU prepare在TAI调用原baseline_group/hf_map_and_score/witness_cells，重新核对原rawmaps字节、score/decision及正常pixel rank49，封存全部11520条原HF观察（含阴性）与每条map SHA/witness；不读GT。KG只使用封存的HF观察与完整H执行三臂检索，HF作为原始对照，输出3840query/46080决策。CUDA使用已有FP32检索后端；距冻结支持阈值4e-5内的query按原32-query块重放CPU，三臂共享检索。独立GPU资格须先在每类前2正常图各32token、无组排除（匹配预测语义）验证36组donor/valid/reasons、距离及支持布尔值。

[独立源码审核](../research/outputs/context_normal_v1/prediction/source_review.json)及4项adapter/17项evaluator CPU测试通过；合成全矩阵与原CPU loop的46080决策/6912匹配记录完全相同，7项缺失/重复/篡改缓存拒绝通过。此为实现检查，不是检测效果。评价器以[显式source amendment](../research/outputs/context_normal_v1/prediction/evaluator_amendment.json)认证新GPU资格与CPU准备链，逐条要求预测witness/mapSHA等于准备记录，完整封存后才读GT；原metric、门槛、旧HF重放与bootstrap不变。[CPU准备独立验收](../research/outputs/context_normal_v1/prediction/prepared_summary.json)通过：11520条原HF观察，239.38秒；另独立重读6份rawmaps/10.69GB、复算300正常map与6个rank49、抽取12个测试观察完整HF map/witness相等，不读GT。[真实正常GPU资格](../research/outputs/context_normal_v1/prediction/qualification_summary.json)通过：36组donor/valid/reasons/support一致，最大误差1.5497e-6，532.37秒、峰RSS1.87GiB/reserved2.47GiB；未更改容差。完整预测评价结果见下；跨数据集确认未运行，旧NO_GO不变。首次独立调度脚本因shell引号损坏在启动预测前报SyntaxError；修复脚本并检查语法后启动，错误日志保留，模型/输入/预算不变。


**四臂真实结果：全部输出不变，NO_GO。** [完整结果摘要](../research/outputs/context_normal_v1/prediction/completion_summary.json)与[汇总表](../research/outputs/context_normal_v1/prediction/results/summary.csv)覆盖960原图×4条件×3seed、46080四臂决策和59826匹配记录。GPU预测893.67秒、峰RSS2.08GiB/reserved2.47GiB，完整GT-free封存检查通过后才评价，CPU评价及固定2000次bootstrap约52秒；正式三个阶段均exit0，没有model failure。本次四臂预测无新encoder forward。

| 全四条件/三seed | HF | CenterNormal | ContextNormal | ShuffledPair |
|---|---:|---:|---:|---:|
| FP / FN（观察次数） | 407 / 908 | 407 / 908 | 407 / 908 | 407 / 908 |
| 宏平均FPR | 9.6111% | 9.6111% | 9.6111% | 9.6111% |
| 宏平均召回 | 87.3889% | 87.3889% | 87.3889% | 87.3889% |
| 含小缺陷图像召回 | 83.4813% | 83.4813% | 83.4813% | 83.4813% |
| 减少FP / 新增小缺陷FN | — | 0 / 0 | 0 / 0 | 0 / 0 |

所有图像决策和小组件命中/覆盖均未改变；三新臂都只在“总FP必须严格减少”这一保护筛选条件失败。相对HF及两个主对照的宏FPR差值区间均[0,0]，机制状态为INCONCLUSIVE_MECHANISM_NOT_ESTABLISHED，不宣称上下文假设被普遍证伪，也不支持有效性或跨数据集泛化。

[独立预测审核](../research/outputs/context_normal_v1/prediction/prediction_audit.json)重读4140份特征共26.05GB，依据保存的donor距离/冻结q95重算59826个支持判断与46080决策；未重跑穷举NN距离。[独立评价审核](../research/outputs/context_normal_v1/prediction/evaluation_audit.json)从经SHA核验的组件侧车重算288 cells、20汇总和34560配对变化，未重新提取GT mask。零变化确实来自门槛未触发：6699个原HF报警中，815可进入正常支持判断，5533因incomplete_ring、351因空像素报警保留；407个FP只有48个可进入判断，且均为candle。实际完成336个query条件、每臂19942个cell检索且全部valid；CenterNormal/ContextNormal/ShuffledPair分别有3541/2322/2826个支持cell，但没有任何观察的全部witness都获支持，因此三臂均0撤销。召回保持来自原输出未变；不能把它解释为已实现有效的误报—召回取舍。所有类别都是已暴露development；冻结v1到此保留负结果，不按这些测试表现回写阈值或自动扩跑。

### 5.2.7 多尺度区域检验：资格协议与 CPU 准备

2026-10-26，`OUR_EXPERIMENT / VERIFIED`：完整10臂CPU预测与评价已完成，固定v1为 **NO_GO**，机制门和小缺陷保护门均未通过。先冻结协议与CPU预检，后按用户授权完成测试；无GPU、encoder或训练。本节为本轮唯一说明入口，[机器协议](../research/outputs/multiscale_region_v1/protocol.json)在真实新读出前封存。旧 ContextNormal、EA、RHPM/RDR/DPM、已撤回部件代理均不改判、不重启。

**问题与依据。** 固定 HF 热图的 top-only 丢失244次已报告小组件命中，说明图像读出可以损伤已有局部证据；它不能解释原HF的全部漏检。多尺度A/HF曾改善定位，正常热点校正、RDR及JOINT203又说明新分支/归一化可能抬高有效阈值。当前只检查“连续区域及其尺度是否提供超出非空间top-k的判别信息”，不假定语义、正常上下文或合成训练有效。

**冻结的主方案 REGION。** 输入是原 `rawmaps.npy` 中W/H按原fit参数生成的float32 HF 448×448地图，keep/stitch/sigma4不变。方窗边长为 **1/7/14/28/56**，来自singleton及14像素patch间距的半/一/二/四倍，不依据GT选尺度；这些是已插值/平滑地图像素，不是独立token或新图像细节。所有有效stride1窗口、无padding、无边界删除。float64积分图计算每窗均值，各尺度取最大值；按原clean fit50图的尺度最大值median/IQR标准化，再跨尺度取max。IQR退化直接停止，不补floor、不删尺度。主方案输出得分及其argmax矩形，平局按尺度顺序、row-major决定。

| 臂 | 作用与固定定义 |
|---|---|
| HF | 原max-z(top2007,max)及原阈值，完整复现锚 |
| MAX / TOP2007 | 相同地图与正常预算的两个强简单读出 |
| BOX7 / BOX14 / BOX28 / BOX56 | 四个单尺度区域均值最大值；全部报告，不挑赢家重命名 |
| MULTITOP | k=1/49/196/784/3136的非连续top-k均值，各k独立fit标准化后max，整体校准；隔离自适应数量与空间邻接 |
| REGION | 唯一主候选，五尺度连续区域检验 |
| SHUFFLED_REGION | 一份PCG64(seed20261026)像素置换用于全部图/类/seed/条件，独立fit与校准，保留分数多重集合、打破空间结构；仅机制对照 |

总计10臂。未经尺度归一化的“多尺度区域均值再max”因含singleton必然等于原map-max，作为数学零效应检查，不充作新臂。空间打乱还改变平滑性，不能把差异独自解释成语义因果证据。

**正常划分与最终报警。** 原六类、K4、seeds17/29/43，原fit50和threshold50不变；每class/seed/arm在完整扫描分数上取第49顺位，strict `>`，与 `(1+#cal>=query)/51 <= .05`等价。阈值跨clean/dim/bright/shift固定，不逐尺度设阈值后直接OR。有效无ties尾概率为2/51，最小p为1/51，不能以50图宣称非平凡1%控制。本轮正常校准已用于历次开发，**不能宣称它认证了新的部署误报保证**；形式保证仍需评分器固定、未参与选择的校准数据及交换性等假设，不能覆盖任意shift或小缺陷召回。

**定位边界。** REGION的图像分数与报警证据矩形使用同一尺度/区域统计量，避免另一个不相关的平均分否决该证据。矩形是证据范围，不是缺陷分割。原HF热图和像素阈值不变，独立PixelAP/AUPRO不应变化；后续分别报告原HF像素mask经新图像报警门控后的组件命中/coverage，以及矩形与GT交集的诊断。最小尺度保留不保证重新校准后旧报警全部保留，必须数新增small-FN。

**事前冻结的资格评价。** 全960图×3seed×4condition，共11520测试观测×10臂=115200分数。另有1800正常map描述：900 fit、900 threshold；显式保存9000个threshold臂分数，fit记录保存描述及拟合参数。原计划133200包含未物化的9000 fit臂分数，不能称它们已全部封存。先封存所有预测及witness，再读GT，不能只选旧64张图。小缺陷沿用nearest448、8连通、面积≤196；旧64是development子集，不是holdout。

- 机制门：四条件macro small-containing image的normalized partial-AUROC(FPR≤.05)相对MULTITOP和SHUFFLED_REGION各至少+1pp，配对95%区间下界>0；点值不低于MAX/TOP2007及每个固定BOX。ROC只做诊断，不用测试标签设部署阈值。普通对照匹配/支配时不宣称复杂机制有独立收益。
- 操作点门：相对HF，四条件macro FPR至少下降1pp且配对区间上界<0，宏图像Recall不降，全矩阵零新增含small图像FN、零丢失原已报告small组件hit；每class/condition的seed均值FPR增幅≤2pp、Recall跌幅≤2pp。门槛是本实验的资格标准，不是课程要求或理论保证。
- 2000次配对bootstrap按class和normal/small-containing/other-anomaly分层，以原图ID为单位，共享其全部seed/condition，seed20261026。来源组未知，区间不消除开发选择偏差。失败保留收益/代价，当前版本停止，不扫尺度/k/alpha/类别参数。

**缓存与CPU检查。** 原始热图在TAI `/mnt/data/kaigeliang/p3_native_crop6_v1_20261023`。现有标量/组件侧车不包含区域形状，不能直接替代热图；KG的H特征无须重新导出或传输。CPU预检完整SHA核对18份rawmaps及角色/metadata/原源码链，只数值读取每组50fit+50threshold，共1800正常地图；测试地图仅作文件字节哈希，不产生新测试分数，不读GT。每组按字典序首尾fit图取2张，共36图，在原空间和打乱空间、五尺度下作360次完整FFT卷积独立公式对照及直接窗口复算。同一执行者的双公式检查不冒充独立人审。

保留入口：[数值模块](../scripts/research/region_scan.py)、[CPU预检](../scripts/research/preflight_region_scan.py)、[行为测试](../scripts/research/test_region_scan.py)。本地合成检查命令：`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s scripts/research -p test_region_scan.py -v`。预检CLI为 `preflight_region_scan.py --root <冻结crop6根> --protocol <protocol.json> --expected-protocol-sha256 <实际SHA> --output <不存在的新目录>`，单CPU线程、1800秒、RSS≤2GiB、零torch/CUDA/encoder/训练；失败保留，无自动重试。只在完整CPU结果后记录实际缓存复用资格和资源估算，不以文件存在代替payload验真。

**预检阶段完成（当时尚未评价效果）。** 源码与协议先以`154c47b`封存，协议SHA为`0dc640ba167babc6e4aa8ef14ab3c679f7f1d8cc779fca4501ffcdf35d16c2bb`。[预检回执](../research/outputs/multiscale_region_v1/cpu_preflight/receipt.json)确认18份原rawmaps共32,080,529,664字节完整SHA一致、13,320记录角色完整；1800正常地图、18组×10臂正常校准全部完成且无IQR退化。正常HF原评分/决策及rank49重放通过；36正常图/360次FFT及直接窗口核验通过。本机和TAI各13项行为测试通过。TAI实测173.01秒、峰RSS372,523,008字节（约355.3MiB）、1线程，未导入torch/CuPy，encoder/GPU/训练/新测试预测/GT读取均0。测试热图仅被作为原文件字节做哈希认证。

[第二公式审核](../research/outputs/multiscale_region_v1/calibration_audit.json)不导入producer/core，用排序线性插值重新计算正常拟合与校准：9756项标量差最大0、9000项校准决策相同；另核对singleton/空间置换不变性、连续窗口不超过同数量全局top-k及矩形范围。它没有重新读取远端rawmaps，也不是独立人员审阅。[审核器](../scripts/research/audit_region_scan_preflight.py)可复用。后续另有独立agent代码/seal复核，范围见下方。

**完整执行与核验。** 源码以`96efa6a`和[执行清单](../research/outputs/multiscale_region_v1/execution/execution.json)在新测试评分前封存，本机/TAI/kgliang各18项测试通过，补充2000次合成bootstrap检查确认按原图配对。用户要求直连后，将HKUST切为DIRECT恢复TAI；[全库检查](../research/outputs/multiscale_region_v1/execution/tai_full_cache_audit.json)重验18组32.08GB。冻结方法无改动，原crop6只读。完整[预测回执](../research/outputs/multiscale_region_v1/prediction/receipt.json)封存115200分数后才读取GT；HF分数差0，115200直接窗口检查通过。预测317.07秒、135.45MiB峰RSS；[评价](../research/outputs/multiscale_region_v1/results/receipt.json)3.76秒、约1015.89MiB，均1线程、0GPU/encoder。原173秒预检线性外推21.3分钟被本次实测取代。远端根`/mnt/data/kaigeliang/multiscale_region_full_20261026_96efa6a/`保留源码与日志。

正常预算仍为每类50-fit+50-threshold，bootstrap按原图clean GT分三层并共享全部seed/condition；每条件指标用对应变换GT。**计数勘误：** 预测回执的`reused_normal_scores=18000`包括未物化的fit分数；实际显式分数为115200测试+9000正常校准，共124200，另900 fit-map描述。旧回执不回写，[收尾回执](../research/outputs/multiscale_region_v1/closeout_receipt.json)记录这一披露更正，测试矩阵不受影响。

**全部10臂结果。** 下表FPR/Recall为72个class×seed×condition单元的macro，小缺陷召回为全部含small观测的pooled比例；pAUC是FPR≤.05的面积除以.05。FP/FN及新增/丢失均为重复观测次数，不是独立原图数。[完整汇总](../research/outputs/multiscale_region_v1/results/summary.csv)保留全部条件及指标。

| 臂 | FP / FN | macro FPR | macro Recall | 小缺陷图像Recall | small pAUC | 新small FN / 丢失small组件hit |
|---|---:|---:|---:|---:|---:|---:|
| HF | 407 / 908 | 9.61% | 87.39% | 83.48% | 0.7532 | 0 / 0 |
| MAX | 276 / 1007 | 6.38% | 86.01% | 82.52% | 0.7438 | 100 / 0 |
| TOP2007 | 604 / 970 | 15.00% | 86.53% | 81.41% | 0.7098 | 242 / 244 |
| BOX7 | 290 / 957 | 6.65% | 86.71% | 83.11% | 0.7515 | 87 / 4 |
| BOX14 | 315 / 897 | 7.46% | 87.54% | 83.90% | 0.7599 | 65 / 8 |
| BOX28 | 412 / 911 | 10.07% | 87.35% | 83.06% | 0.7475 | 132 / 79 |
| BOX56 | 521 / 1199 | 12.84% | 83.35% | 76.18% | 0.6726 | 439 / 411 |
| MULTITOP | 439 / 897 | 10.50% | 87.54% | 83.90% | 0.7545 | 17 / 9 |
| REGION | 352 / 908 | 8.30% | 87.39% | 83.65% | 0.7558 | 67 / 19 |
| SHUFFLED_REGION | 588 / 834 | 11.99% | 88.42% | 85.26% | 0.7342 | 79 / 29 |

**主方案判断：误报收益存在，联合资格失败。** REGION纠正96次FP、新增41次FP，净少55次；macro FPR由9.6111%到8.3009%，下降1.3102pp，2000次原图配对bootstrap的95%区间为[-2.0047,-0.6620]pp。宏召回保持87.3889%，但这是纠正106次FN、又新增106次FN相互抵消。新增含小缺陷FN为67次，涉及41张原图：candle19/capsules12/cashew8/chewinggum1/fryum27；其中15次原来具有HF小组件局部命中。丢失19次旧small组件hit，同时新增16次，净少3次，不能用净变化掩盖损失。小缺陷pooled召回虽从83.4813%微升到83.6538%，仍未守住已命中的样本。

四个class/condition保护失败：candle clean/shift的Recall分别下降2.667/3.000pp，capsules shift的FPR上升2.778pp，fryum bright的Recall下降3.333pp。新增small FN在clean/dim/bright/shift分别14/14/21/18次。旧64张原图的全部768次观测，HF→REGION命中565→564、gated small hits627→622；不是只挑之前242次失败观测评价。[错误ID](../research/outputs/multiscale_region_v1/results/error_changes.csv.gz)、[组件变化](../research/outputs/multiscale_region_v1/results/small_component_changes.csv.gz)和[逐类保护](../research/outputs/multiscale_region_v1/results/class_condition_protection.csv)均已保存。

**机制门未通过。** REGION相对MULTITOP的small pAUC仅+0.001321，95%区间[-0.012063,+0.014544]；相对SHUFFLED_REGION为+0.021651，但区间[-0.006526,+0.046439]仍跨0。单一BOX14的0.759916还高于REGION的0.755809。BOX14有较好的平均点值，但也新增65次small FN、丢失8次旧small组件hit，不能事后更名为已合格主方案。结果支持“读出会改变真实错误取舍”，不支持“多尺度空间聚合已提供可靠且独立的优势”。按[冻结门槛结果](../research/outputs/multiscale_region_v1/results/gates.json)，当前v1停止，不扫阈值/尺度、不中途换主臂，不启动新GPU或跨数据集实验。

**审核范围与失败保留。** [独立agent代码/seal复核](../research/outputs/multiscale_region_v1/independent_code_seal_review.json)通过，指出上述normal分数计数披露问题；其完整数值结果审阅被中断，未完成，不能称独立全结果验收。[同作者结果复算](../research/outputs/multiscale_region_v1/result_consistency_audit.json)核对720单元、5002条错误变化、944条组件变化、3个CI及全部门槛，跨主机800条预测差0；评价器另做2160项sklearn指标核验。原HF像素指标因map与像素阈值完全不变而认证复用，没有重算新的分割指标；新图像门控后的组件命中/coverage已重算，witness交集仅诊断。

此前kgliang副本根回执相同但内容不全：66文件缺失、4文件大小不符，800条部分预测后安全停止；[失败回执](../research/outputs/multiscale_region_v1/failed_attempt_kgliang/stop_receipt.json)及原日志/部分分数保留。恢复后先检查全库，再在TAI新目录完成全矩阵；未用部分结果选方法。临时本地bundle/GT解压仅任务工作副本，验真后删除；冻结源码、缓存、失败与结果保留。以上全部仍是旧六类development证据，不是独立泛化或CVPR创新认证。

**方向还是设置：封存结果的事后诊断（2026-10-26）。** 用户要求归因后，仅对已封存score/正常校准/GT侧车做CPU分析；不改冻结门槛、不新增模型评分，不改NO_GO。[诊断回执](../research/outputs/multiscale_region_v1/diagnosis/receipt.json)、[逐图归因](../research/outputs/multiscale_region_v1/diagnosis/revoked_alarm_decomposition.csv)及[可行性界](../research/outputs/multiscale_region_v1/diagnosis/threshold_feasibility.csv)可复核，工具为[diagnose_region_scan.py](../scripts/research/diagnose_region_scan.py)。

- **没有证据表明主要是计算bug。** 原HF精确重放、积分图/直接窗口、校准、seal和指标检查已通过；这不等于实现绝对无错。新方法未重编码，singleton响应完整保留，所以新增67次不能统称为新发生的特征压缩。
- **可精确归因的设计问题是联合校准的取舍。** REGION=max(MAX,BOX7,BOX14,BOX28,BOX56)的标准化分数，因此其正常rank49阈值不低于各单尺度的rank49；18组中11组高于MAX阈值。67次新small-FN中，23次MAX独立报警、36次MAX不报警但至少一个BOX独立报警，共59次被联合边界挡住；另外8次所有单尺度均不报警，而HF依赖原非空间top分支。对应96次纠正FP，17/64/15次落在同样三种情形，说明这个边界同时承担了误报收益。不能直接OR单尺度报警而沿用原误报保证。
- **接近阈值不等于调低即可解决。** 50/67次新small-FN的p=3/51≈5.88%，但52/96次纠正FP也在同一p档。50张校准尾部离散值得关注，但尚未用新正常样本检验其抽样不稳定性，不能据此归咎于校准样本太少。

**固定排序的阈值可行性证据。** 设P为原HF已报警、含small的所有保护观测，单个class/seed阈值跨四条件固定。strict报警s>τ要保住P，必须τ<min(P的分数)，因此每个分数≥该最小值的正常观测都必须报警。这个GT事后oracle放宽了normal-only校准和其他召回约束，是有利于方法的下界，**不能作为部署阈值或新算法成绩**。这里没有扫参或提出新阈值。

| 固定分数与阈值规则 | 保住全部原HF含small报警时，最少FP | 最低macro FPR |
|---|---:|---:|
| HF原分数，class/seed跨条件固定 | 347 | 8.03% |
| REGION，原跨条件固定规则 | 513 | 11.83% |
| BOX14，原跨条件固定规则 | 540 | 12.31% |
| MULTITOP，原跨条件固定规则 | 406 | 9.53% |
| REGION，额外允许每个condition独立oracle阈值 | 418 | 9.625% |

原HF实际407 FP / 9.6111% macro FPR。因此当前REGION排序即使使用标签挑最有利阈值，也无法同时实现零新增small图像漏检和误报下降；额外允许condition单独设阈值仍不够。该结论仅覆盖这些固定分数的单调标量阈值，不排除利用新图像证据、不同表示或条件化规则改变排序。它也不证明HF的oracle改善可被正常校准实际实现。[513次强制误报证据](../research/outputs/multiscale_region_v1/diagnosis/REGION_forced_FP_certificate.json)记录每组保护观测与被其排序强制包含的正常ID；[第二公式复核](../research/outputs/multiscale_region_v1/diagnosis/audit.json)用逐对排序关系核对40个界和202次撤销报警，同作者复核，不冒充独立人审。

**需要区分保护目标与机制价值。** 67次是含small图像报警损失，其中仅15次原HF二值像素map实际命中small组件，共19次组件hit损失；其余52次不能据图像标签声称原模型曾定位到小缺陷。若只保护“原HF已局部命中的small”，REGION的oracle误报下界为273 / 6.22%，固定分数层面尚未被排除，但这不构成可实现收益，更不改写本轮全体含small保护门槛。67次中有34次REGION获胜矩形仍与某个GT相交，27次获胜尺度为singleton；相交仅是诊断，不证明语义识别或像素命中质量。

**研究判断。** 减少正常高响应误报并保护小缺陷的任务仍有价值，BOX14和REGION的平均点值显示读出确有可用信息；当前五尺度max联合校准并未证明强于非空间/单尺度简单法。它存在可解释的设置机制，但已造成固定分数排序与严格目标不相容，不能期待只调一个阈值解决。零新增small图像FN是我们事前选的保护标准，不是所有CVPR文章必须满足的通用规则；即便放宽这条，现有机制对照和开发集局限仍然存在。方窗形状、均值对细长缺陷的影响、backbone分辨率、正常校准样本量是否关键均未受控验证，不能替它们作失败归因。下一项有价值的工作应先明确保护的是图像报警还是已定位的局部证据，并证明有新增信息能改善这些强制误报/漏检对的排序；不依据本诊断自动启动训练、语义模型或继续阈值/尺度搜索。

**15次实际局部命中损失的CPU诊断（2026-10-26，OUR_EXPERIMENT / VERIFIED descriptive）。** [收尾回执](../research/outputs/multiscale_region_v1/lost_local_hits/closeout.json)、[逐例特征](../research/outputs/multiscale_region_v1/lost_local_hits/analysis/case_features.csv)、[完整比较](../research/outputs/multiscale_region_v1/lost_local_hits/analysis/feature_summary.csv)和[模型视觉复核](../research/outputs/multiscale_region_v1/lost_local_hits/visual_review.json)保存本轮证据。15次是12张原图的重复condition观测，覆盖capsules/cashew/fryum，合计19次small组件hit；不是15张独立图片。复用旧GT-free HF连通区域描述子与认证rawmaps/RGB，不启动GPU/encoder，不拟合分类器或改阈值。

- **局部候选仍在。** 不看GT、直接选最高HF峰值所在连通区域，15/15与small GT相交；峰值像素本身仅11/15落在small内。因而本组的报警损失不能归因于局部候选全部消失。全部15次均是MAX独立报警、REGION联合校准不报警，p=3/51；这不等于其余52次含small漏检也有可用局部定位。
- **严格匹配与覆盖缺口。** 正常对照要求同class/seed/condition、HF整图误报且有HF像素热点。3次无合格对照，保留NA；其余12次/10张原图比较到24次/18张正常原图。更严格的“REGION也撤销、同p档”对照只有15次/12张正常原图。逐例视觉配对只按峰值强度最接近选择，12对复用了7次/6张正常原图，不能按12个独立配对算显著性。
- **比较规则。** 主分析对两类都取盲选最高峰blob；另保存GT选中small blob的oracle中位数诊断，不能混成主结果。13项特征均报告，方向固定为“特征越大越像本组缺陷”，先平均同原图重复观测再平均原图。下面是受选择的条件排序比例（并列记0.5），**不是检测器AUROC、独立泛化或已实现的排序提升**；不据此挑权重或报显著性。

| 盲选热点特征 | 全部合格正常FP对照 | 同p档被撤销正常FP对照 | 当前解释 |
|---|---:|---:|---|
| 峰值/原像素阈值 | 0.440 | 0.671 | 更强的峰值不能统一区分 |
| 热点面积 | 0.429 | 0.700 | “更小就是缺陷”依赖对照选择 |
| 峰值到448图像外框的距离 | 0.800 | 0.800 | 有位置线索；不是到物体轮廓的距离，可能是构图/shift代理 |
| 热点与周围环带的HF对比 | 0.480 | 0.448 | 不是可用的普适分隔规则 |
| W在W+H中的贡献占比 | 0.725 | 0.748 | 有分支线索，但不能概括为全局增加W权重 |
| 其余两个seed在14像素内有热点的比例 | 0.578 | 0.800 | 对照依赖强；需要三套参考库，不是免费证据 |

环带特征是`(peak - ring_median)/peak`，环带为峰值外Chebyshev距离14–28像素、排除所有HF阳性像素。W贡献占比基于blob内归一化分支均值。跨seed特征检查欧氏距离≤14；它与相同像素强度不等价，且三seed共享同一原图。全部特征和分类别结果见完整CSV，表中未展示项也未删除。

**反例与可保留线索。** 15次没有一例同时满足`W_support_fraction>0`和`H_support_fraction>0`，所以把两分支独立越阈值当必要条件会拒绝全部15次。HF融合越过自己的阈值而两分支均未越过各自阈值并非计算矛盾。位置线索在覆盖的capsules仅2张、cashew仅1张，不能据此屏蔽图像边缘。跨seed稳定性在capsules全FP对照方向比例仅0.25，fryum约0.611；同p档fryum升至0.857，不能把对照选择效应当稳健增益。历史更广的`all_HF_positive_small`检查中，capsules的W占比在clean/dim/bright方向比例约0.10，而shift约0.892；pipe_fryum在dim/bright/shift约0.425/0.440/0.381。该历史分析使用GT匹配blob中位数，**选择器不同**，只能提示反例风险，不能当作本轮盲峰值复现或独立验证；来源与哈希见[第二公式审核](../research/outputs/multiscale_region_v1/lost_local_hits/audit.json)。

**原图证据（模型观察，非人工语义标注）。** [cashew 065逐例图](../research/outputs/multiscale_region_v1/lost_local_hits/atlas/case_06.png)中，真命中是表面小暗点，对照正常130的热点在物体/背景轮廓；[capsules 036](../research/outputs/multiscale_region_v1/lost_local_hits/atlas/case_04.png)有表面局部暗痕，而对照457热点贴近图像左侧外框。若干fryum命中表现为小色斑、正常热点落在明亮轮廓或交界，但[case13](../research/outputs/multiscale_region_v1/lost_local_hits/atlas/case_13.png)和[case14](../research/outputs/multiscale_region_v1/lost_local_hits/atlas/case_14.png)在bright条件、448图像下低对比，不能断言同一种外观机制。三张contact sheet覆盖全部15例；详细复核case04/06/13/14，其余完整面板已保存但不冒充逐面板人审。缩略图中心来自盲选峰值；cohort资格来自GT，仍是有选择偏差的事后分析。

**对下一方案的约束（OUR_HYPOTHESIS / UNVERIFIED）。** 可继续问“这个局部峰值由正常轮廓/反光解释，还是局部外观破坏”，以及“分支分歧何时仍提供可靠证据”；优先研究候选可靠性，而非再用区域均值或两分支一致性硬门槛。现有ring/形状统计并未实现这种解释，RGB视觉差异也没有被量化为可部署分数。任何新规则必须另冻协议，以正常数据构建、对全部保护样本与正常图评价，并同时对照单峰值、分支比例、位置和额外参考库预算，不能只把这12张重新排对就宣称成功。本轮仅发现弱、类别相关的候选信息，**尚无经验证的误报/小缺陷召回共同改善；原NO_GO不变**。

**复现与收尾。** [分析器](../scripts/research/analyze_lost_local_hits.py)以`--repo . --spec research/outputs/multiscale_region_v1/lost_local_hits/execution.json --output <新目录>`重放；[审核器](../scripts/research/audit_lost_local_hits.py)以`--repo . --output <新JSON>`复核624项条件比较、208项汇总及输入/图集哈希，属于同作者第二公式审核。图集[渲染器](../scripts/research/render_lost_local_hits.py)需认证TAI缓存根和已保存`visual_request.json`，CPU 23.78秒、RSS约392MiB，0GPU/encoder。初次字典遍历时产生缺失key的工程异常发生在输出前，原脚本/日志保留于`initial_failure/`；修复仅改为非变异查询，初始科学定义未改变。旧冻结结果均保留；无可删除的唯一证据或重复文档，远端GT临时解压已自动清理。

**RGB上下文与中心配对资格检查（2026-10-26）。** 用户授权开始验证额外外观证据后，新冻[RGB protocol](../research/outputs/rgb_context_probe_v1/protocol.json)，保留旧REGION/ContextNormal及所有负结果。[CPU scorer](../scripts/research/rgb_context_probe.py)使用[无GT请求](../research/outputs/rgb_context_probe_v1/request.json.gz)，[评价器](../scripts/research/evaluate_rgb_context_probe.py)只在评分封存后读取旧标注。此为手工RGB描述子的机制筛查，不是新语义模型，也不声称上下文检索本身有新颖性。

- 每类只用原50张clean normal-fit的RGB；32×32固定网格产生51200正常patch，三seed共享同一图库。正常threshold50不入库，测试图不入库；normal-fit自查询排除整张自身原图。相比K4 backbone参考，额外使用50张拟合图的像素和检索成本明确披露。
- 热点周围固定56×56窗口，遮去14×14中心。用7×7块均值形成8×8 RGB描述子，去掉中心2×2块；仅用周围块的每通道均值与pooled标准差归一化，标准差下限0.05。所有位置保留，图像外reflect padding，不使用GT/前景mask或坐标筛除。
- 找到5张不同正常图中上下文最像的窗口。比较196个中心像素的RGB RMS误差，取最高20像素均值，再取5个候选中的最小残差。中心参与最终witness选择，不能称为完全由上下文预测中心。5臂固定为CTX_RESID、FULL_RESID（完整块检索后同样计算中心残差）、FULL_DISTANCE、CONTEXT_DISTANCE、SHUFFLED_RESID（每张正常图内部固定打乱中心，保持LOO与边际库）。
- 对全部11737个旧HF阳性blob评分（正常fit/calibration66，测试11671），非仅15次难例。主比较使用盲峰值命中small且原HF已报警的观测，与同class/seed/condition正常FP比较；另外报告全体原small组件命中的覆盖、GT匹配blob中位数oracle、原15次子集和无热点/无正常对照缺口。无热点图不伪造RGB分数。
- 事前点值筛查要求：CTX_RESID的原图等权配对排序比例，比其余4个RGB臂和旧peak/位置/W占比各高至少0.02；各有覆盖类别不低于0.5；原15次有对照子集不低于0.65。全部满足才支持继续另冻整图实验；这是development筛查，非统计显著性/部署保证。不拟合组合权重或新阈值，不产生新的FP/FN/召回数字，失败即停止本版本。
- 资源上限：2 CPU线程、30分钟、2GiB RSS，0GPU/encoder。先完成六类正常图库和正常评分预检，再计算测试分数；所有源码/请求/RGB/geometry留哈希。已完成：983张RGB验真，正常预检约34秒，总评分116.28秒，峰值RSS约470MiB；远端`/mnt/data/kaigeliang/rgb_context_probe_v1_20261026`保留约1.18GB正常图库，未复制入Git。

**RGB资格结果：NO_GO_RGB_CONTEXT_SCREEN，保留有限互补线索。** [评分封存](../research/outputs/rgb_context_probe_v1/scores/receipt.json)、[评价回执](../research/outputs/rgb_context_probe_v1/evaluation/receipt.json)、[完整分类别/条件结果](../research/outputs/rgb_context_probe_v1/evaluation/summary.csv)及[逐项比较](../research/outputs/rgb_context_probe_v1/evaluation/comparisons.csv)记录所有臂。下表是“缺陷描述子分数高于同条件正常FP描述子的比例”，并列记0.5、先同原图内平均再原图等权；**不是检测准确率、完整图像AUROC或召回**。

| 固定描述子 | 原15次中有对照部分（12次/10原图） | 全体盲峰值已命中small的可比较部分（2219次/265原图） |
|---|---:|---:|
| 原HF峰值/像素阈值 | 0.4396 | 0.8788 |
| CTX_RESID：遮挡中心检索后的残差 | 0.8479 | 0.7987 |
| FULL_RESID：完整块检索后的同一残差 | 0.8479 | 0.8014 |
| SHUFFLED_RESID：打乱正常中心对应 | 0.5617 | 0.6898 |
| FULL_DISTANCE：完整RGB块直接距离 | 0.6446 | 0.7435 |
| CONTEXT_DISTANCE：周围RGB直接距离 | 0.6550 | 0.6840 |

原主cohort有2493次/265原图，274次缺少同条件正常FP对照，明确保留NA；原15次仍有3次缺口。全部11520测试观测中5051次没有HF阳性blob，因此本轮无RGB热点分数，不能填零后冒充完整检测器。另对原HF报警且实际局部命中small的2742次观测保留oracle中位数比较，其中2454次/281原图可比较，CTX/FULL残差为0.8019/0.8033、HF峰值0.8455；没有因更换选择器逆转总体解释。全部11306次原small组件命中的相交blob都有保存分数，**只说明诊断覆盖完整，不表示新方法保住召回**。

**可以支持的结论。** RGB中心残差在先前15次困难观测上提供了HF单峰值之外的条件性排序线索，真实配对也高于打乱配对。但CTX未超过FULL_RESID，两个残差臂在11671个测试blob中有8046个分数在1e-7内相同；遮挡中心没有显示必要性。全体比较中CTX低于HF峰值约0.0801，不能用它直接替换原排序。本轮冻结的“相对每个简单对照至少+0.02”门槛失败，原15次≥0.65门槛通过；这不排除未来研究互补融合，但没有拟合融合或证明误报/召回改善。

**类别反例与对照稀疏。** CTX按类别的条件排序比例为candle0.8934、capsules0.3807、cashew0.6161、chewinggum0.9106、fryum0.9089、pipe_fryum0.9159，故逐类≥0.5门槛也失败。capsules clean/dim/bright分别仅0.1765/0.1875/0.1034，但三种条件的正常FP原图都只有`303.JPG`；shift有16张正常对照，CTX约0.7169。多次seed/condition不等于更多独立正常图，不能据此断言整个capsules类别不适合RGB。[固定选取的反例](../research/outputs/rgb_context_probe_v1/counterexample.json)显示seed17/clean异常000原HF峰值1.2823高于正常303的1.1440，而CTX残差2.0327低于正常303的2.2734；正常303的上下文距离反而更低。这个反例说明“周围更像正常”不必然使中心残差成为可靠异常证据，不能只靠context-distance门槛解释本次失败。

**验证与退出。** [正常CPU预检](../research/outputs/rgb_context_probe_v1/scores/preflight.json)通过中心遮挡不泄漏、边缘处理、同图排除、不同原图witness及直接距离检查。[33个blob数值复核](../research/outputs/rgb_context_probe_v1/numeric_audit.json)覆盖六类首尾样本、正常样本和全部15次旧损失；独立块均值计算误差≤1.53e-5，float64直接距离与残差重算误差≤7.67e-7。[第二公式汇总审核](../research/outputs/rgb_context_probe_v1/aggregation_audit.json)复核37480项配对比例、672项汇总。以上是同作者CPU审核，不冒充独立人审。没有发现主要计算错误；当前RGB上下文遮挡方案按冻结规则停止，不据负结果改尺度、邻居数、归一化或阈值。保留所有源代码、正常图库、分数和局限；旧REGION/ContextNormal的NO_GO保持，后续如研究RGB残差的互补性需另冻联合规则、全体保护目标和新的正常对照覆盖。

**RGB辅助HF的完整报警资格实验（2026-10-26）。** 用户授权继续检验互补性后，另冻[单次六臂协议](../research/outputs/rgb_hf_aux_v1/protocol.json)，不修改上述RGB残差或REGION失败版本。主候选WEAK_FULL使用较简单的FULL_RESID，不把已失败的“遮挡中心”重新标为主贡献。六臂为HF、WEAK_FULL、GLOBAL_FULL、WEAK_CTX、WEAK_SHUFFLED、WEAK_ZERO；无GT拟合、无组合权重搜索。

原RGB热点库只有41/900正常拟合观测和18/900正常阈值观测有阳性热点，不能据此估计完整正常RGB分布。[正常补齐器](../scripts/research/extend_rgb_normal_peaks.py)利用已封存singleton峰值坐标，对全部900+900正常观测计算RGB残差；已有阳性blob沿用旧峰值坐标以保持重放。复用每类50图正常图库，fit查询排除自身原图，只读取600张正常RGB，不重读32GB maps、不重新编码或读取GT。fit/cal角色保持分离；test仍复用旧阳性blob分数。

公式在新融合拟合/预测前冻结：每class/seed由50张normal-fit HF分数确定`a=quantile(.98)`、`s=IQR`，令`u=(HF-a)/s`；RGB残差用同50张完整正常峰值分数的median/IQR得到`z`。仅当有旧HF阳性blob且`|u|≤1`时，WEAK_FULL令`g=(u+tanh(z_FULL))/2`，否则`g=u`。每臂用另50张clean normal-threshold的rank49、strict `>`形成一次阈值，跨四条件不变。任何IQR退化即停止，不补floor或换规则。

- 弱区间修正后仍落在[-1,1]内，因此rank49重校准不能改变区间外观测的HF决策；完整预测逐条核验该性质。**这不保证区间内的小缺陷安全**，仍须完整保护门槛。
- 5051个无阳性blob测试观测显式回退`u`，这是分数回退；重校准仍可能改变区间内报警，需单列计数，不能称为无条件决策回退。
- WEAK_ZERO仅把同一弱区间分数改成`u/2`，检查压缩/热点选择本身的作用。GLOBAL_FULL对所有有热点观测应用同一融合，去掉弱区间限制。WEAK_CTX与WEAK_SHUFFLED检查旧上下文配对；SHUFFLED仅是CTX的严格配对消融，与FULL相比还存在检索选择器差异。
- 使用全部11520测试观测和原像素mask，评价完整FP/FN、small-containing/only-small召回、原small组件的图像门控命中及原15次保护；原15次本来已被HF报警，不能记为新挽救HF漏检。主门槛保持macro FPR至少下降1pp且原图分层bootstrap95%上界<0、总体召回不下降、零新增small图像FN/零原small组件hit损失、逐类条件保护，并要求优于无RGB/打乱对照；失败不自动换赢家。

[预测器](../scripts/research/run_rgb_hf_aux.py)只读正常拟合/阈值、旧HF与RGB分数，封存后由[评价器](../scripts/research/evaluate_rgb_hf_aux.py)读取GT侧车。2 CPU线程，正常补齐上限10分钟/2GiB RSS，零GPU/encoder。此为旧development上的正常数据构建规则，历史校准复用不支持新的形式化风险保证；当前状态以TASKPLAN与本版本回执为准。

**完整六臂结果：NO_GO_RGB_HF_AUX。** [正常补齐回执](../research/outputs/rgb_hf_aux_v1/normal_extension/receipt.json)记录16.41秒、约303MiB RSS、600正常原图/1800观测；59个旧阳性正常观测重放误差≤2.39e-7。[预测封存](../research/outputs/rgb_hf_aux_v1/prediction/receipt.json)覆盖11520图像观测/69120臂决策，其中906次满足弱区间+阳性热点条件，5051次明确无热点分数回退。[评价回执](../research/outputs/rgb_hf_aux_v1/evaluation/receipt.json)、[432单元指标](../research/outputs/rgb_hf_aux_v1/evaluation/metrics.csv)和[逐例变化](../research/outputs/rgb_hf_aux_v1/evaluation/changes.csv)保存所有臂，未因结果换主方法。

| 臂 | FP | FN | macro FPR | macro Recall | 相对HF新增含small图像FN | 丢失原small组件hit |
|---|---:|---:|---:|---:|---:|---:|
| HF | 407 | 908 | 9.6111% | 87.3889% | 0 | 0 |
| WEAK_FULL（主候选） | 393 | 920 | 9.2639% | 87.2222% | 49 | 15 |
| GLOBAL_FULL | 399 | 903 | 9.3981% | 87.4583% | 50 | 17 |
| WEAK_CTX | 394 | 918 | 9.2917% | 87.2500% | 49 | 15 |
| WEAK_SHUFFLED | 390 | 980 | 9.3056% | 86.3889% | 59 | 31 |
| WEAK_ZERO | 399 | 927 | 9.4028% | 87.1250% | 26 | 13 |

主候选纠正22次FP、增加8次FP，纠正44次FN、增加56次FN；49次新small FN对应26张原图。原small组件hit丢失15次、获得7次，净11306→11298；原15次实际局部命中保护集丢失1次。macro FPR下降0.3472pp，原图分层2000次bootstrap的95%区间为[-0.6809,-0.0417]pp，但小于事前1pp门槛；macro Recall下降0.1667pp，95%区间[-0.5972,+0.2361]pp。不能用平均AUROC略升（0.970445→0.970970）或GLOBAL_FULL净FP/FN同时略降，遮盖新增small漏检。GLOBAL_FULL不是新赢家：它也新增50次small图像FN并丢失17次组件hit。fryum/bright的seed均值Recall还下降2.3333pp，违反逐类条件保护。

**强区间保护成立，但不足以保护小缺陷。** 四个WEAK臂的37508项区间外决策检查全部保持HF结果，故不是强区间保护代码失效。只要真实小缺陷处于弱区间，仍会受融合影响。仅10/900正常校准观测满足弱区间修正，主候选也改变了6/18组阈值；29次无热点观测的报警变化全部来自重校准（5次纠正FP、3次新FP、10次纠正FN、11次新FN）。这说明“分数回退到HF”不能自动推出“报警回退到HF”。

**直接修正与校准的事后分解。** [第二公式审核及归因](../research/outputs/rgb_hf_aux_v1/audit/receipt.json)以旧/新分数与旧/新阈值交叉检查，不提出新部署门槛。49次新small FN中，24次仅分数修正足以造成损失、16次仅阈值变化足够、2次两者各自都足够、7次需要两者共同作用。因而仅修校准不能解释或修复全部问题。[具体反例](../research/outputs/rgb_hf_aux_v1/diagnosis.json)：capsules/seed29/bright的异常042原`u=0.890529`超过阈值`0.840414`，但RGB标准化残差`z=-0.063252`接近正常中位数；融合把分数变成`0.413681`，阈值完全未变，旧small局部命中因此失去图像报警。当前等权公式把“RGB没有强异常证据”当成压低HF的理由，无法区分“不支持”与“足以否定”。这是当前公式的反例，不证明所有辅助策略不可能有效。

**审核与停止。** [审核器](../scripts/research/audit_rgb_hf_aux.py)以手写linear quantile、指数形式tanh、逐对AUROC复核5400个校准分数、69120个测试分数及432个AUROC/FP/FN单元，最大公式误差3.55e-15；校准rank/p-value/决策一致，旧HF精确重放407 FP/908 FN。审核为同作者第二公式，不冒充独立人审。六项冻结门槛均未通过，停止本版本，不改变弱区间、权重、符号、尺度或校准来重试。保留负结果、正常补齐缓存和全部旧版本；没有GPU、训练更新、新像素map或人工语义标注。后续研究若要否定HF报警，需先建立比单个RGB残差低更可信的正常解释证据；本轮不把该想法写成已有效方法。

**局部配准后的多正常样本撤警资格检查（冻结方案）。** [协议](../research/outputs/rgb_witness_verifier_v1/protocol.json)与[请求](../research/outputs/rgb_witness_verifier_v1/request.json.gz)固定后，另立 `HI_ALIGN_3`：在原RGB直接生成的896视图上，仅用中心外上下文选择位移和逐通道仿射亮度校正，再检查未参与配准的中心残差。五个不同正常原图中至少三个同时支持上下文与中心，且图上全部阳性热点都支持，才撤销HF报警；无热点/支持不足保持原HF决策和原阈值。它不能挽救HF原漏检，不代表语义理解或正常性保证。

低分辨率448、无位移、单样本支持、中心配对打乱为四个必要对照；两种分辨率均搜索相同物理范围的225个位移，不额外增加高分辨率搜索位置。正常拟合每组50原图、独立正常校准50原图；尺度按每图汇总后取中位数，接受门槛固定为正常校准第13个升序值。该下侧25%兼容区不是异常误撤概率保证。使用1807正常query、11671测试blob与全部11520图像观测；50-normal拟合库预算另行披露，不伪装为只用K4。

冻结门槛为macro FPR至少降1pp且配对原图bootstrap95%上界<0、零新FN、零新small FN/旧small组件hit损失，并不能被任一简单对照在FP/FN上弱支配（相同效果也不足以建立新增机制）。只做一个操作点，不搜索阈值、权重或邻居数；失败即停止此版本。CPU上限30分钟/2GiB、零GPU/encoder。原10臂及RGB负结果保持原样，当前运行状态见TASKPLAN。

复现顺序：[`run_rgb_witness_verifier.py`](../scripts/research/run_rgb_witness_verifier.py) 的 `score` 接收认证RGB缓存/旧gallery/冻结请求，正常全量preflight通过后计算测试像素证据；`decide` 在证据封存后只读正常数据与HF；[`evaluate_rgb_witness_verifier.py`](../scripts/research/evaluate_rgb_witness_verifier.py) 再读取GT评价并独立枚举见证票数。所有输出必须写新目录；详细参数见各命令 `--help` 和[派发记录](../research/outputs/rgb_witness_verifier_v1/dispatch.json)。本轮为既有development资格检查，未宣称方法新颖性或独立迁移。

**局部配准正常见证结果：NO_GO_REGISTERED_NORMAL_WITNESS。** [像素证据](../research/outputs/rgb_witness_verifier_v1/evidence/receipt.json)、[决策封存](../research/outputs/rgb_witness_verifier_v1/prediction/receipt.json)、[完整评价](../research/outputs/rgb_witness_verifier_v1/evaluation/receipt.json)覆盖原定13478个query、11520个图像观测和六臂/432个指标单元。全部完成，用时1058.77秒、峰值388.79MiB RSS，0GPU/encoder；规则未更改。

| 臂 | FP | FN | 新small图像FN | 丢失旧small组件hit |
|---|---:|---:|---:|---:|
| HF | 407 | 908 | 0 | 0 |
| HI_ALIGN_3（主候选） | 343 | 1129 | 128 | 151 |
| LO_ALIGN_3 | 347 | 1113 | 126 | 152 |
| HI_FIXED_3 | 348 | 1137 | 137 | 149 |
| HI_ALIGN_1 | 347 | 1103 | 109 | 95 |
| HI_SHUFFLE_3 | 378 | 1285 | 197 | 310 |

主候选减少64次误报（407的15.72%），macro FPR从9.6111%降至8.3611%，变化-1.25pp、原图配对bootstrap95%区间[-1.9676,-0.6481]pp，误报收益门通过；但新增221次FN，macro Recall87.3889%→84.3194%，变化-3.0694pp、95%区间[-4.0281,-2.1667]pp。128次新small FN涉及37张原图，旧small门控hit11306→11155，原15次难例再次丢失2次（capsules异常042/bright/seed29、fryum异常090/bright/seed29）。计数单位是跨seed/condition的观测，不是128张独立图像。

[覆盖与逐类诊断](../research/outputs/rgb_witness_verifier_v1/operating_diagnosis.json)：6699次原报警中6348次有阳性blob可审，含244次FP和6104次真阳性；主方法分别撤销64/244和221/6104。总285次撤警中64次为正确撤警，其余为真实缺陷误撤。5051次无blob观测在全部五个新臂上保持HF决策，没有旧融合的重校准连带变化。正常校准90组均恰好13/50被接受，没有ties扩张；但正常样本上的兼容不能约束缺陷误撤。candle与cashew分别新增92/84次FN，cashew没有纠正任何FP，因此不是仅capsules异常或旧15次过拟合才能解释。

**对机制的限定结论。** 与中心打乱相比，正确配对同时减少FP/FN，说明局部配对确实包含有用信息；但该证据仍不足以支持安全撤警。相对低分辨率，896视图只净少4次FP而多16次FN；相对不配准，配准净少5次FP/8次FN但small组件hit反而多丢2次，不能用总体改善替代小缺陷保护。三样本支持相对单样本支持净少4次FP但多26次FN；由于各臂各自按相同正常接受比例校准，“三票”不自动对应更严格的最终操作点。以上仅为冻结单操作点的消融，不能推断完整ROC支配。主臂未被某个简单对照同时在FP/FN上支配，但三项召回/小缺陷保护门均失败，停止本版本，不扫阈值或切换赢家。

**数值核验与边界。** 评价器用独立见证票数枚举复核57600项新决策，HF精确重放407/908；[像素审核](../research/outputs/rgb_witness_verifier_v1/pixel_audit.json)在事先固定的每类首个正常/测试query上重算480个残差，最大误差5.15e-14。24次真实配准各直接枚举225位移，最优位移全部一致；合成检查验证中心内容不影响上下文位移/亮度拟合。这是同作者第二公式及有界像素抽查，不是独立人审或全量像素重算。旧GT侧车身份在预测完成前做过只读键/哈希检查，指标与错误变化在预测封存后计算；本轮从不声称未见数据盲验。未发现实现错误可解释损失；结论限于当前RGB表征、局部几何和正常拟合/校准规则，不证明所有学习式局部验证都无效，也没有建立可继续大规模训练的有效方法。

**现有缓存的信息诊断：先区分读出能力与表征信息（OUR_HYPOTHESIS）。** 上述RGB撤警版本停止后，另冻[标签辅助探针协议](../research/outputs/cached_information_probe_v1/protocol.json)：960张旧development原图/11520观测，42项无GT输入，比较HF分数2维、加入热图区域/盲峰值描述21维、再加正常配准RGB见证摘要42维。固定线性logistic与浅层ExtraTrees，以及整原图标签打乱对照；不增加encoder/GPU，不改旧报警器。它直接使用真实development异常标签训练，**不是normal-only方法成绩、不是严格能力上界、也不是独立确认**。

每张原图的全部3seed×4condition必须同fold，固定五折分组与整物品类留出（LOCO）；不将路径、类别名、condition、seed、GT大小、命中/错误标签作为输入。拟合scaler只读训练fold，目标类别原有正常校准仍属于已用预算，近重复/生产来源分组未认证。预处理和分组[CPU检查](../research/outputs/cached_information_probe_v1/preflight.json)已通过；具体运行状态见TASKPLAN。主问题为LOCO中TREE_ALL相对TREE_MAP的small-vs-normal AUROC增益，要求≥1pp且原图配对bootstrap95%下界>0，低FPR标准化pAUROC增益≥1pp、无类别small AUC下降超过2pp；只是信息资格门，不能替代先前误报/小缺陷保护门。排序指标之外还报告以测试正常图95%经验rank作阈值的**oracle曲线诊断**，不作为可部署操作点或重新调试旧阈值。全部77次固定小模型拟合限CPU10分钟，不按结果换特征/参数/主比较。

**标签辅助探针结果：有微弱互补信息，未通过跨类信息资格门。** [完整回执](../research/outputs/cached_information_probe_v1/run/receipt.json)记录77次固定CPU拟合、11.49秒、960原图/11520观测、0GPU/encoder；[分组记录](../research/outputs/cached_information_probe_v1/run/split_audit.json)保存每折训练/评估原图，全部复制观测隔离。下表为整物品类留出LOCO的macro结果，均属于使用真实开发标签训练的诊断，不与normal-only方法混报。

| 读出 | small-vs-normal AUROC | 标准化pAUROC@0.05 | oracle FN | oracle新增small FN / 挽救small FN |
|---|---:|---:|---:|---:|
| 原HF分数 | 95.9346% | 90.2388% | 881 | 0 / 0 |
| 线性探针：HF+MAP | 95.4588% | 90.1833% | 941 | 109 / 77 |
| 线性探针：HF+MAP+RGB | 95.6350% | 91.1239% | 894 | 102 / 94 |
| 树探针：HF+MAP | 95.6650% | 90.1726% | 862 | 75 / 95 |
| 树探针：HF+MAP+RGB | 95.8320% | 91.1562% | 850 | 82 / 115 |

主比较TREE_ALL−TREE_MAP的small AUC增加0.1670pp，配对原图bootstrap95%区间[0.0534,0.2848]pp：有正互补信号，但低于事前1pp资格要求；低FPR pAUC增加0.9836pp，略低于事前1pp。不能把接近门槛写成“完全无信息”。六类增益均为正，但完整探针small AUC仍低于原HF约0.1026pp。GROUP5中的同一增量为0.1141pp，95%区间[0.0083,0.2370]pp，未提供更强证据；MAP相对TREE_HF的LOCO small AUC变化约-0.2675pp，区间[-0.5525,-0.0123]pp。只比较两个固定学习器，不能推出所有学习模型或完整latent features都无效。

**低误报尾部收益与样本伤害同时存在。** 表中oracle阈值来自各cell的测试正常图95%经验rank；多数臂总FP=192，与原部署式正常校准的407不是同一个操作点，禁止据此宣称实际误报407→192或FN908→850。离散样本和ties使实际FPR不完全等于5%，TREE_HF为185 FP。完整树探针在这个事后操作点净挽救33次small观测，但同时新丢82次small观测及11次旧small组件hit。cashew新增30/挽救9，而capsules新增6/挽救38；存在跨类别取舍。该结果支持继续研究信息保留的可能性，尚不支持替换报警器。标签打乱臂的全图AUROC为GROUP5=0.6071、LOCO=0.4223；只做一次固定排列，不能将其当成严格置换显著性检验或“完全无泄漏”的证明。

[第二公式审核](../research/outputs/cached_information_probe_v1/audit.json)以逐对计分重算AUC、独立ROC积分重算pAUC、整数rank复算oracle操作点，1152单元/8064标量检查最大误差2.22e-16，11个split原图隔离和LOCO类别隔离通过。bootstrap对固定已拟合模型条件化，不包含重新训练不确定性。原normal-only负结果不改判，继续停止其参数搜索。

**完整patch向量的信息资格检查：坐标错误已确认，原资格结论撤回。** 2026-10-27的CPU覆盖诊断发现本轮实现错误：`region_scan.scan`输出`[y0,x0,y1,x1]`，而`prepare_latent_probe.py:37`按`[x0,y0,x1,y1]`解析，导致11473/11520条查询采样位置错误，涉及全部960原图。此前encoder parity、NN和指标算术审核验证了错误位置输入的数值一致性，却没有验证峰值语义。**此前“完整方向读出NO_GO”的科学解释无效，包括SCALAR在内五个学习臂都需重新评价；RAW_HF不受影响。** [失效标记](../research/outputs/latent_information_probe_v1/INVALIDATED.json)和[错误回执](../research/outputs/defect_evidence_location_v1/corrected/erratum.json)保留范围；原源码/输出/负数值不删除、不回写。

当前问题仍为：缺陷区域的信息是否存在、是否被正确选取和利用。错误位置实验不能用于否定完整特征，也不能支持改换backbone或研究方向。下述旧执行资料仅为可追溯历史；正确坐标CPU诊断和修复准备见后文。

**完整向量诊断的输入与协议。** 后续核对[退役证据](../research/outputs/latent_information_probe_v1/retirement_evidence.json)：另一任务根据用户“保留纪录文档”的清理指令，已移除3840个测试H数组（24,159,682,560 bytes）及旧完整参考数组，归档仅含记录，不能用于恢复payload。TAI实际只保留12张正常parity数组，不能当作完整正常库。此前“未找到”的判断由该逐文件清单补全，历史成功导出事实仍保留。

[原冻结协议](../research/outputs/latent_information_probe_v1/execution/protocol.json)原计划对所有960原图/11520观测取旧HF全局最高点（实际被yx/xy错误破坏），包括无正blob图；通过native半开裁块坐标取边缘余量最大的H tile，在32×32网格双线性采样后L2归一化。同一K4、8旋转、4裁块的131072正常token库进行FP64精确最近邻匹配。该新描述符**不等于原HF分数重建**，六臂共用同一位置与匹配：RAW_HF、SCALAR（HF+残差L2）、DIRECTION（另加384维单位有符号残差）、ABS_DIRECTION、INSTANCE（q与n）、RANDOM_SIGN（按原图固定随机通道符号，只作用于方向通道）。训练器固定为train-only StandardScaler+L2 logistic，沿用GROUP5/LOCO；使用真实development标签，因此不是normal-only新方法或独立确认。主门为LOCO方向相对标量small AUC至少+1pp且配对95%下界>0、pAUC05至少+1pp，无类别下降超过2pp，同时披露原HF、随机对照及小缺陷损伤；不据AUC直接晋级。

[完整CPU回执](../research/outputs/latent_information_probe_v1/execution/preflight/receipt.json)核对1043原图、7229像素view、197个vendor源文件和12个旧正常H数组；30个真实向量的分块NN与独立直接距离枚举一致，最大距离误差0，耗时574.32秒，0GPU/encoder。首次运行选用了manifest顺序的normal-fit ID，因不在12份保留数组内而失败；[准备修正记录](../research/outputs/latent_information_probe_v1/amendment.json)改为每类字典序前二并增加vendor哈希检查，原协议/源码/失败日志保留，未读取新缺陷结果。采样、边界、tie以及[未授权导出保护](../research/outputs/latent_information_probe_v1/execution/export_guard.json)检查通过。

补编码预算为4909测试裁块+2272参考裁块+24正常parity裁块，合计7205 encoder views。测试网格即时采样后释放，只留11,520×384向量；参考数组约3.57GB，不恢复24GB完整测试缓存。使用kgliang-server原Python3.11.14/torch2.5.1+cu121/NumPy1.26.4/Pillow11环境，最多6GiB GPU、2 CPU线程、30分钟；预计6–15分钟仅为历史吞吐推算，不是本轮实测。须先通过12图/24view旧正常特征数值parity（maxabs≤2e-5），失败即停。准备时TAI的GPU占用较高，本轮选择kgliang-server。[待授权配置](../research/outputs/latent_information_probe_v1/execution/gpu_execution.pending.json)保持authorized=false；随后取得本次明确授权并复查进程/显存，共享GPU、不停止其他进程。补编码产生新lineage，不声称恢复旧数组字节。

[目标机CPU回执](../research/outputs/latent_information_probe_v1/execution/target_transfer_receipt.json)确认1256个传输文件及1043原图、12个正常数组哈希匹配，目标环境另重算48个正常像素view一致；完整7229像素view检查在TAI完成，GPU编码时仍逐view复验。[启动参数](../research/outputs/latent_information_probe_v1/execution/launch_plan.json)与[准备回执](../research/outputs/latent_information_probe_v1/execution/preparation_receipt.json)已保存。本轮为同作者代码/输入复核，未做独立agent审查。

用户随后明确授权“允许这次 GPU 补编码及后续 CPU 比较”；[本次授权配置](../research/outputs/latent_information_probe_v1/execution/gpu_execution.authorized.json)独立于保留的pending配置。CPU比较的[执行规格](../research/outputs/latent_information_probe_v1/execution/probe_execution.json)与[实现](../scripts/research/probe_latent_information.py)已在新结果前冻结：55次拟合，固定NumPy2.4.6/sklearn1.8.0、最多2线程/30分钟；随机符号仅作用方向通道，沿用旧pAUC05的“全部异常对正常”定义。没有改变原主比较或资格门。

可复用入口为[准备与preflight](../scripts/research/prepare_latent_probe.py)、[采样/CPU精确匹配](../scripts/research/latent_probe_core.py)、[受限导出与CPU匹配CLI](../scripts/research/export_latent_probe.py)。导出、CPU匹配、拟合与评价现均已完成，结果如下；准备通过本身不支持“方向信息有效”或CVPR创新结论。

**原向量运行的历史数值（坐标错误，不能作为预定假设的NO_GO）。** [编码回执](../research/outputs/latent_information_probe_v1/encoding/receipt.json)记录7205 views/11520 query vectors/71 reference images，573.84秒，峰值GPU allocated 200,688,128 bytes；实际nvidia-smi进程占用更高，二者不混用。12张正常图/24views最大误差4.8727e-6，低于2e-5；[GPU收尾](../research/outputs/latent_information_probe_v1/execution/gpu_closeout.json)确认本轮进程已退出，原服务保持。日志只有预期的xFormers禁用提示，无运行报错。

[CPU匹配](../research/outputs/latent_information_probe_v1/matching/receipt.json)耗时161.67秒；[完整库直接距离审核](../research/outputs/latent_information_probe_v1/execution/pair_audit.json)核对全部11520残差范数与邻居身份，并对固定36个query遍历131072向量，独立于快速内积公式，选择与距离一致。[55次固定拟合及评价](../research/outputs/latent_information_probe_v1/run/receipt.json)耗时12.12秒，所有模型收敛，最高492次迭代，没有追加训练器/超参搜索。下表为macro small-versus-normal AUROC；两种划分仍都只使用旧development。

| 同条件输入 | GROUP5：按原图留出 | LOCO：按物品类留出 |
|---|---:|---:|
| RAW_HF | 95.9346% | 95.9346% |
| SCALAR：HF+同点距离 | 95.9250% | 95.9585% |
| DIRECTION：另加384维方向 | 95.0193% | 92.0355% |
| ABS_DIRECTION：方向绝对值 | 93.9761% | 94.0307% |
| INSTANCE：另加q和n | 95.3475% | 88.2716% |
| RANDOM_SIGN：按原图打乱方向符号 | 92.6037% | 92.4541% |

错误位置输入上的历史比较LOCO DIRECTION−SCALAR为 **−3.9230pp，配对1000原图bootstrap 95%CI[−4.8346,−3.0210]pp**；pAUROC05下降4.6353pp，六类small AUC全部下降，其中fryum−7.3930pp、cashew−5.4247pp，数值上四门全失败，但因采样错误不能用于预定假设判断。GROUP5同一差值亦为−0.9056pp，CI[−1.6709,−0.0918]pp。方向在GROUP5优于破坏符号的对照，但在LOCO没有建立该优势（差值−0.4185pp，CI[−1.4058,+0.6040]pp）；这不能作为超过标量的收益。INSTANCE的历史数值同样不能用于预定假设的晋级判断。

在每个测试cell使用正常测试图95%经验rank的**oracle诊断阈值**下，各臂均为192次FP。RAW_HF为881次FN/617次small FN；DIRECTION为1524/1056，新增563次small FN（涉及155张原图）、挽救124次（涉及68张原图，两组可因条件不同而重叠），另损失506次旧small组件命中。全部次数均为原图×seed×condition重复观察，不能当作独立图片数；这也不是把原部署FP407“降低到192”的结果。SCALAR为880次FN/611次small FN，但仍新增29次small FN，不能据净改善宣称小缺陷保护通过。完整细分见[汇总](../research/outputs/latent_information_probe_v1/run/summary.csv)及[决策复算](../research/outputs/latent_information_probe_v1/decision_audit.json)。

[第二公式审核](../research/outputs/latent_information_probe_v1/audit.json)重算864指标单元/6048标量，最大误差2.22e-16；588项汇总计数复算通过，旧HF分数与11个split成员精确重放。均为同作者不同公式复核，不冒充独立人工验收。完整向量缓存保存在本地工作区外及kgliang-server新run，仓库只提交结果和哈希位置，不能按此前旧缓存清理范围删除它们。

**坐标修正后的CPU诊断（当前有效结果）。** [契约审计与修正工具](../scripts/research/audit_peak_coordinate_contract.py)显式执行`[box[1],box[0]]`转换；非对称合成地图测试通过，6469条有正blob的记录中，修正后的点全部等于独立旧blob记录的最高峰，而旧采样点仅27条落在任一blob峰值。[回执](../research/outputs/defect_evidence_location_v1/corrected/receipt.json)另对11520个名义token输入足迹进行了独立像素中心栅格校验；[汇总复算](../research/outputs/defect_evidence_location_v1/corrected/summary_audit.json)通过245单元/2205项计数。初次位置诊断继承了错误request，原`run/`及冻结源码保留但其“global peak”标签无效，以`corrected/`为准。

| 修正后观察范围 | 观察次数 | 真正最高点在小GT内 | 名义采样token足迹与小GT相交 | 固定K3/K5候选点至少命中一个小GT |
|---|---:|---:|---:|---:|
| 全部含小缺陷 | 4056 | 1353（33.36%） | 2285（56.34%） | 1588 /1592 |
| 只有小缺陷 | 2580 | 1326（51.40%） | 2068（80.16%） | 1421 /1422 |
| 原HF含小缺陷FN | 670 | 234（34.93%） | 387（57.76%） | 234 /234 |
| 原HF含小缺陷TP | 3386 | 1119（33.05%） | 1898（56.05%） | 1354 /1358 |

这些是原图×seed×condition重复观察，不是独立样本；small沿用448网格8连通面积≤196。**足迹是双线性插值使用token的名义输入patch区域，不是ViT实际感受野，更不证明缺陷信息已编码。** GT外也不等于产品背景，可能是正常产品结构；blob与GT相交不证明其响应由缺陷引起。K3/K5固定为真正全局最高点加其余正blob峰值，不枚举低于阈值的次峰。全体small的覆盖增加主要发生在原TP；670次原small FN几乎没有额外正blob候选，因此K3/K5没有改善其点覆盖，不能据总体覆盖率建议直接加top-k报警器。原407次正常FP的候选数从407增至472/474，也不代表误报被抑制。

**当前可以确定：存在“位置已选对仍未报警”的病例；位置选择和证据强度都需要检查。** 不能单独归因于选错位置、表征无信息或阈值压缩。原向量资格实验的比较效力已失效，优先做坐标修复后的同协议重测，而不是依据错误结果提出更复杂方法。此轮没有新模型拟合或GPU调用。

**可复用输入与最小修复预算。** [缓存回执](../research/outputs/defect_evidence_location_v1/cache_readiness.json)实时复核kgliang-server新run的71份正常reference数组全哈希通过，旧错误位置query向量仍保留，但完整测试网格已按原导出策略释放。[正确位置请求预算](../research/outputs/defect_evidence_location_v1/corrected/feature_reuse_budget.json)显示：修复原global-peak实验需4899个缺失H视图；加24个正常parity，合计4923次视图编码，正常参考无需重编。若另做GT内部anchor和top5覆盖比较，共需6519缺失H视图（加parity为6543）；那是不同的诊断范围，本次不混入原向量资格重测，也不把GT anchor当可部署候选。

[坐标修复准备器](../scripts/research/prepare_corrected_peak_probe.py)已生成[新的修复协议](../research/outputs/latent_information_probe_repaired_v1/protocol.json)：保持原六臂、55次logistic拟合、GROUP5/LOCO、主比较和门槛，只修坐标并复用参考库；56条查询行可直接取已缓存的精确相同位置向量，其余必须补编码。[受限导出器](../scripts/research/export_corrected_peak_features.py)要求新的明确GPU授权，启动前核对所有复用哈希和资源上限，先通过正常parity，失败停止。[完整CPU preflight](../research/outputs/latent_information_probe_repaired_v1/preflight/receipt.json)通过：1043原图、7219视图、30次真实查询数值检查、197个vendor源码文件，411.78秒，0 GPU调用。其71个missing只指旧normal-root；修复导出读取此前encoded-root中已全哈希验证的71参考数组。[执行模板](../research/outputs/latent_information_probe_repaired_v1/launch_plan.json)和[准备回执](../research/outputs/latent_information_probe_repaired_v1/preparation_receipt.json)为运行前冻结记录；用户随后明确授权4923视图及原六臂CPU评价，执行结果见下文。预计8–12分钟、上限30分钟/6GiB的预算未扩大。

**正确坐标重测结果：当前固定线性方向读出仍未通过，旧错误结果不恢复效力。** [新编码回执](../research/outputs/latent_information_probe_repaired_v1/encoding/receipt.json)记录4923视图、626.40秒、11520查询行，复用71份正常参考及56行精确相同位置查询；正常parity maxabs4.8727e-6，GPU allocated峰值181,471,744 bytes（监控到的进程占用约558MiB，二者不同）。[GPU收尾](../research/outputs/latent_information_probe_repaired_v1/gpu_closeout.json)确认编码进程退出，原服务保留。[查询身份审核](../research/outputs/latent_information_probe_repaired_v1/query_identity_audit.json)验证56条复用向量完全一致、10083个唯一位置的所有重复行一致、单位范数最大误差1.01e-8。CPU匹配与36次131072完整库直接距离审核通过；不是仅做小库smoke。

[55次固定拟合与评价](../research/outputs/latent_information_probe_repaired_v1/run/receipt.json)耗时9.62秒，全部收敛，最大338次迭代。下表为同一开发数据划分的macro small-versus-normal AUROC；GROUP5按原图分组，LOCO整类留出。

| 对照臂 | GROUP5 | LOCO |
|---|---:|---:|
| RAW_HF | 95.9346% | 95.9346% |
| SCALAR：HF + 同位置残差长度 | 95.8230% | 95.8522% |
| DIRECTION：另加单位有符号残差 | 95.4267% | 90.8228% |
| ABS_DIRECTION | 94.6052% | 92.7971% |
| INSTANCE：另加q和n | 95.5147% | 88.0733% |
| RANDOM_SIGN | 91.6484% | 91.3343% |

主比较LOCO DIRECTION−SCALAR为**−5.0294pp，配对原图bootstrap95%CI[−6.3000,−3.8284]pp**；pAUROC05下降8.2721pp，六类small AUC均下降，其中fryum−12.7932pp、cashew−8.6765pp，原四门均失败。GROUP5差值−0.3963pp，CI[−1.2763,+0.4692]pp，未建立优于标量的证据。GROUP5方向优于随机符号对照（CI[+2.5976,+5.0349]pp），说明这种读出在同类分组下利用了共同方向信息，但这不是比标量更好的缺陷判别，也不能排除类别/正常变化因素；LOCO该优势不成立。ABS_DIRECTION在LOCO优于有符号方向仍未超过标量，不能用次比较救回失败的主比较。

相同测试正常95%经验rank定义的**oracle诊断操作点**，RAW_HF、SCALAR、DIRECTION均192次FP；small FN分别617、618、1266。DIRECTION相对RAW_HF新增776次small FN（166原图）、挽救127次（66原图），丢失966次旧small组件命中。它不是把部署FP407降低到192的方案；所有次数均为原图×seed×condition重复观察。INSTANCE为190 FP，因fryum/seed29/bright_130的一组正常分数在0.9999999999999996并列且使用严格大于阈值；不称所有六臂FP完全相同，也不据此微调阈值。

[第二公式审核](../research/outputs/latent_information_probe_repaired_v1/audit.json)通过864指标单元/6048标量检查，最大误差2.22e-16，RAW_HF和split成员精确重放；[配对决策审核](../research/outputs/latent_information_probe_repaired_v1/decision_audit.json)通过588项汇总复算。均为同作者不同公式复核，不冒充独立人工验收或新数据确认。[执行修正](../research/outputs/latent_information_probe_repaired_v1/execution_amendment.json)仅给审核命令补上已固定的prior路径，源码、参数和划分不变。短暂SSH断连影响监控/首次CPU派发及日志传输，核查首次CPU命令未启动后重派；GPU未重启，encoder/CPU均无实验失败回执。原始传输事件保留。

**解释与停止边界。** 坐标问题已修正，仍没有证据支持“完整残差方向加固定线性分类器”能降低误报并保护小缺陷；该版本停止，不扫C、不自动换训练器或backbone。此次是有真实开发标签的诊断，不是normal-only方法，也不是跨数据集泛化证据。不能将失败单独归因为阈值或backbone完全无信息；同类与跨类差异提示需要区分类别依赖、正常变化、有限样本和读出能力，但未建立其因果归因或新的CVPR方法。旧GPU源码和输出保持，以免丢失错误复现证据；后续只引用本次正确坐标结果，不使用旧−3.923pp指导研究取舍。

**综合已有结果后的研究取舍（2026-10-27，仅分析；无新拟合/预测/encoder）。** 本次只阅读冻结源码、回执、已有summary/metrics和split身份，重整既有指标并查阅primary sources；没有运行新的CPU/GPU实验。所有新解释标为OUR_HYPOTHESIS，不能将修复后的负结果扩大为“表征无信息”。课程工程候选与CVPR机制资格分开。

**先纠正“同类成功、跨类失败”的表述。** GROUP5是六类混合训练，按原图分五折，每个测试类别在训练中出现；不是六个单类专用模型。LOCO只在其余五类的正常/异常开发图上训练，但仍使用目标类别K4正常参考和历史正常fit/cal预算，因此也不是目标域零信息。两者都按类别/标签加权，未输入类别名；全部12个seed/condition复本按原图隔离，源场景/近重复组仍未认证。GROUP5每折768训练原图，LOCO760–810，不能简单解释为跨类训练图片少；已见类别多样性和异常类型覆盖确实改变。训练异常标签存在，所以不能将任一结果冒充normal-only方法。

| 已有small AUC | GROUP5 | LOCO | GROUP5减LOCO（pp） |
|---|---:|---:|---:|
| RAW_HF | 95.9346% | 95.9346% | 0.0000 |
| SCALAR | 95.8230% | 95.8522% | −0.0292 |
| DIRECTION | 95.4267% | 90.8228% | 4.6039 |
| ABS_DIRECTION | 94.6052% | 92.7971% | 1.8081 |
| INSTANCE | 95.5147% | 88.0733% | 7.4415 |
| RANDOM_SIGN | 91.6484% | 91.3343% | 0.3142 |

该表只是[已封存summary](../research/outputs/latent_information_probe_repaired_v1/run/summary.csv)的差值，不是新的配对因果估计。RAW_HF不重新拟合，其跨划分数值相同是固定分数的设计结果，不能单独拿来证明不存在domain shift；更有诊断意义的是重新拟合的SCALAR仍基本稳定。方向在GROUP5也没有胜过SCALAR：−0.3963pp，已有条件bootstrap区间跨0。GROUP5/LOCO差异并不等于“通用缺陷方向已在同类被证实”。源码还表明GROUP5将五个不同模型的out-of-fold概率合并计算每个cell的AUC，而LOCO一个目标类只有一个模型；折间分数尺度可影响前者，跨设置差值不能全归因于语义迁移。此问题不改变同一LOCO设置下方向落后标量的有效结论。现已用已存scores完成fold内排序分解，结果见下文；无需重新训练。

**哪些解释受到已有证据支持。** 这里的“支持”是相容性，不是机制证明。

- 高维类别相关信息更难迁移：SCALAR基本不变，INSTANCE下降最多，方向其次；同维ABS_DIRECTION较有符号方向跨类退化小。更符合“不同物品的正常变化/异常变化并不共享同一线性判别规则”的假设。类别/标签已平衡、类别ID未输入，所以不能直接说模型靠类别先验判异常；嵌入中仍可保留类别特有的纹理、结构和缺陷模式。当前数据无法分离物品类别、缺陷类型和采集来源变化。
- 非单纯亮暗/平移问题：从[已有metrics](../research/outputs/latent_information_probe_repaired_v1/run/metrics.csv)按18个class×seed取均值，clean方向AUC也为96.1186%→91.3086%（约−4.81pp）；bright、dim、shift均下降。按类，方向GROUP5→LOCO的fryum为94.4989%→84.2306%，cashew90.3200%→80.8278%，capsules97.6510%→96.7549%。不能只用一个易类或一个扰动解释总差距。
- 非单纯阈值偏移：AUC已在每个class/seed/condition内部计算；对该cell所有图施加同一严格递增标量变换不会改变排序。LOCO仍按目标测试正常图经验rank作oracle阈值，方向的small FN依然明显更多，说明仅重新选报警阈值不足以解释或修复观察到的排序损失。目标条件化的特征变换会改变排序，是另一假设，不能与标量阈值混为一谈。
- 局部输入与图像级监督可能错配：探针仅取HF全局最高点的H裁块双线性向量，却用整图异常标签拟合。正确坐标下，only-small观测中最高点在小GT内为1326/2580（51.40%）；mixed病例还可能选到大缺陷。点在GT外不等于token完全没有缺陷信息，但不能把这些输入视作经确认的缺陷patch。故当前探针不是“真实小缺陷局部表征是否跨类可分”的纯测量，不能用其失败证明backbone看不见小缺陷。
- 表示和估计问题仍未排除：2维SCALAR、386维方向、770维INSTANCE都用C=1，不等于有效容量相同；有效独立样本约数百原图而非11520。单位残差方向u=(q−n)/||q−n||在残差小时对扰动更敏感，逐通道StandardScaler也可能放大源类低方差通道；线性拼接虽另有长度d，却没有显式学习d与方向可信度的交互。以上是数学/实现层面的风险，尚未统计真实残差长度、目标方差或系数贡献，不能报告为已发现成因。全部55拟合收敛排除的是未收敛故障，不是过拟合或迁移失配；ABS/RANDOM_SIGN同维表现不同也说明不能只用维度解释一切。

**把既有路线一起纳入取舍。** 12臂及同特征PatchCore/LDKNN说明正常排序变化不全是单标量校准，但其比较主要在正常图，尚不能宣布完整缺陷检测优于这些方法。区域检验、RGB融合和配准撤警多次减少FP却损伤small，说明简单弱信号删除缺少足够的判别依据；ContextNormal的零变化属于支持覆盖/规则未触发，不是上下文一般无效。42维RGB/热图树探针存在小的跨类互补量（TREE_ALL−TREE_MAP small AUC+0.1670pp），但没超过原HF且伤害部分small，不能将整个探索概括为“完全无信息”。[EA_split](../research/outputs/course_p3_subspace_v1/README.md)有课程工程层面的整体正向信号，但类别保护和独立确认不足；PCA_NN有局部指标收益却损伤AUPRO，不以本次分析自动复活这些停止版本。部件语义没有人工gold资格证据，当前不优先转向大语义模型。

**优先研究问题：少样本正常参照条件下，区分真实弱缺陷证据与正常变化/参考不确定性。** 具体问：固定局部query后，能否用目标物品正常样本定义的正常变化范围，判断哪些残差信息可跨类使用，并在降低误报时保住弱小缺陷？baseline已经用同类正常NN作参照，不能把“加入目标正常图”本身当新贡献。候选区别必须落在参考选择引起的不确定性如何被识别、如何避免它覆盖或误删微弱缺陷，而不是再接一个全局分类头或做一次PCA/whitening。相对于ContextNormal，“找得到正常相似块”不能直接成为撤警理由；相对于全局PCA，不能默认正常高方差方向就与缺陷无关。这只是待验证问题，尚无新方法或新颖性结论。

| 优先级与问题 | 最小区分性检查与状态 | 结果如何改变取舍 |
|---|---|---|
| 1. 同类/跨类差距有多少来自评价和局部监督？ | COMPLETE_CPU：保存scores的fold内/GT选点分解已完成，见下文。GT只作诊断，不选择部署候选；真实GT内部anchor与场景近重复审计未运行 | 排除fold概率混合为主解释；GT外承载60.41%的方向差距，小GT内仍退化。选点与跨类读出均需关注，监督错配的因果比例未识别 |
| 2. 残差不稳定来自query选点还是正常参照？ | COMPLETE_CPU：11520固定query×3原K4库，34560匹配、108完整库审核完成。严格距离+HF匹配91对；见下文参考敏感性结果 | 距离波动几乎无区分力，方向稳定性仅弱且类别相反；与跨类退化相关较弱，未建立主要成因或报警规则，不因该结果直接扩训练 |
| 3. 局部监督与高维读出设置，哪个解释力更强？ | COMPLETE_CPU：220次标签×读出拟合完成；后续44次PCA/随机投影×联合/标量锚定资格实验也完成、NO_GO；完整模型与第二公式复核，见下文 | 同维缩放明显修复原差距；POINT_GT未修复。固定标量的增益区间跨0且新增109次相对SCALAR的small FN，停止此线性头，不扫参；PCA相对单一随机投影的弱线索不足以晋级 |

此前运行仅保存scores、split与迭代数，没有训练后scaler/分类器系数；下述新受控拟合现已保存全部变换、系数与分项logit统计，旧文件本身仍不能恢复这些量。第1项保存预测诊断现已完成；第2项固定位置跨库匹配及参考敏感性分析也已完成，详见下文；与第1项保存预测切片分开记录。若必须用GT内部anchor，明确标作位置oracle诊断且新增编码另定，不混入部署候选。修复后的结果全部仍来自旧VisA六类development；未来选择好机制后才固定跨数据集/未暴露类别验证，MVTec课程基线本身不能代替新方法迁移验证。

**保存预测的fold与选点分解（2026-10-27，OUR_EXPERIMENT / VERIFIED arithmetic）。** 按用户要求仅分析已有预测，没有模型拟合、推理、特征匹配或GPU。新[分析器](../scripts/research/analyze_saved_probe_ranking.py)读取正确坐标重测的scores与split，以`class/seed/condition/image`连接修正GT位置记录，并逐条核对request中的`peak_xy`，不按数组顺序直接拼接，不读取失效旧DIRECTION标签。输入哈希在分析前后不变；[回执](../research/outputs/latent_ranking_diagnosis_v1/receipt.json)记录11520观察、960原图、31104指标行、23328项二公式检查（最大误差0）、12096项旧AUC及分区重构检查；[汇总复核](../research/outputs/latent_ranking_diagnosis_v1/aggregation_audit.json)追加5652项CSV/旧oracle决策重构。均为同作者数值交叉检查，不冒充独立审稿或未暴露数据确认。

**fold内排序没有消除差距。** AUC按每个class×seed×condition里的异常—正常配对计分，大于为1、相等为0.5；within-fold仅保留原GROUP5折号相同的配对，GROUP5和LOCO使用完全相同的配对。各cell内按配对数加权，再对72个cell等权；不是把五个模型分数重校准后再混合。当前每cell正常样本按5折等分，故恰好20%是fold内配对、80%是跨fold配对。对DIRECTION，`4.603882 = 0.2×4.920751 + 0.8×4.524665` pp；原混合差距比fold内还小0.3169pp，不能解释为混合模型概率制造了迁移损失。配对集合也改变了，0.3169pp不能称作纯校准效应。

| has-small vs normal，fold内配对 | GROUP5 AUC | LOCO AUC | 差距（pp） |
|---|---:|---:|---:|
| RAW_HF | 95.9305% | 95.9305% | 0.0000 |
| SCALAR | 95.8428% | 95.8067% | 0.0361 |
| DIRECTION | 95.6941% | 90.7733% | 4.9208 |
| ABS_DIRECTION | 94.6542% | 92.7851% | 1.8692 |
| INSTANCE | 96.0131% | 87.9185% | 8.0946 |
| RANDOM_SIGN | 91.6633% | 91.3510% | 0.3123 |

独立改变汇总方式，将360个class/seed/condition/fold AUC等权，方向差距仍4.8226pp，SCALAR为0.0318pp；所有360单元都有正负样本，不靠删除缺正例的折得出结论。[逐fold值](../research/outputs/latent_ranking_diagnosis_v1/fold_metrics.csv)与[主汇总](../research/outputs/latent_ranking_diagnosis_v1/summary.csv)保留全臂、各类、all-anomaly/has-small/only-small三cohort。这里没有重新计算显著性区间，不能把原pooled bootstrap区间移用到新子组。

**60.41%的差距位于GT外子组，但点已落在小缺陷内仍有迁移损失。** 下表在含小缺陷的4056次观察（342原图）中划分最高点；每一行均以同cell的正常图为比较对象。子组AUC先在cell内计算，再等权平均；三子组在72个cell均有数据。右列贡献则保留父cohort配对数作分母，才能准确相加为4.9208pp，不能把三个子组AUC差直接平均。small仍为448网格8连通面积≤196；大GT子组是“图里含小缺陷，但最高点在另一个大缺陷”。

| 最高点位置 | 观察数 / 涉及原图数 | GROUP5 DIRECTION | LOCO DIRECTION | 子组差距（pp） | 对总差距的贡献（pp / 占比） |
|---|---:|---:|---:|---:|---:|
| 小GT内 | 1353 / 178 | 97.5432% | 92.8236% | 4.7196 | 1.4847 / 30.17% |
| 大GT内 | 1193 / 118 | 99.1508% | 96.7684% | 2.3824 | 0.4633 / 9.42% |
| GT外 | 1510 / 212 | 91.3274% | 84.1192% | 7.2082 | 2.9727 / 60.41% |

这是**已有差距在哪里的恒等分解，不是选错点或监督错配造成60.41%差距的因果估计**。同一原图可随seed/condition落入不同子组，原图数不能相加；也不是将点移入GT后的反事实结果。GT外点不等于物品背景、不等于token/ViT没有看到缺陷，GT内点也不能证明其响应由缺陷造成。

去掉同时存在大缺陷的病例后，only-small有2580次观察/216原图：fold内方向整体GROUP5 94.1495%→LOCO 88.1897%，差距5.9599pp。1326次峰值在小GT内仍97.6797%→93.1295%（差4.5501pp）；1254次GT外为90.8273%→83.3903%（差7.4370pp）。因此大缺陷混入不能解释全部退化。最严重的类也不是仅选错位置：cashew小GT内差7.8315pp、GT外差13.7999pp；fryum分别7.5358/17.6247pp。candle小GT内差7.6011pp。六类的小GT内方向差均为正，但子组稀疏且有重复观察（例如chewinggum仅42次），不据此宣称跨数据集普遍机制。

**值得保留的条件性线索：方向在正确选点的已见类上可能有信息，但不能直接迁移。** 小GT内同配对SCALAR为95.8942%/95.7463%，DIRECTION在GROUP5高1.6490pp、LOCO低2.9227pp；GT外DIRECTION相对SCALAR分别低2.3584/9.5447pp。全体GROUP5方向仍比标量低0.1487pp，不能把事后选出的小GT子组当新方法获胜。该线索只支持继续辨别监督和类别条件化问题，不说明应丢弃GT外样本、增加维度或改阈值。

**报警后果也没有被“选中缺陷”豁免。** 仅复用原LOCO每cell测试正常图rank95 oracle诊断阈值，不按子组/fold重选。三子组中RAW_HF small FN分别为198/22/397，DIRECTION为386/121/759；小GT内新增242、挽救54次，GT外新增421、挽救59次，大GT内新增113、挽救14次，合计仍776新增/127挽救。SCALAR小GT内FN为193。点落在小缺陷里仍会丢失本来可报警的病例，因此下一候选必须保留这组保护检查；不能用总体减少正常误报替代它。阈值使用测试正常样本，只是旧结果诊断，非可部署成绩。

**监督问题量化到这里为止。** 全部7200个异常观察中2184次（30.33%）最高点在GT外，涉及315/600张异常原图。按原split核对训练输入：GROUP5每折异常训练输入的29.74%–31.30%、LOCO的26.70%–32.55%属于GT外点，仍被赋予整图异常标签；[训练构成](../research/outputs/latent_ranking_diagnosis_v1/training_peak_composition.csv)保留逐折/类数字。它们是局部监督可能错配的候选，不能称为已认证的错误标签。此分析没有重训或构造匹配监督对照，故**无法识别监督错配贡献多少，更不能推断把这30%删掉就会修好迁移**；训练样本难度、类别/缺陷类型、正常参考、特征尺度和模型容量仍混杂。

**后续取舍。** 暂不做fold概率校准修补，也不把大规模训练或再调阈值作为下一步。保留两个待区分问题：一是局部训练监督与真实缺陷证据是否一致，二是点已落在小缺陷内时，正常参考/类别变化为何使方向读出失效。在不训练、不编码的范围内，下一个有辨别力的检查仍是固定query位置/向量、K4和容量，仅更换既有正常参考库，比较小GT内、GT外异常及正常误报热点的参考敏感性；此检查随后按用户授权完成，结果见下文，不假定不稳定就是误报。局部监督与读出设置的受控拟合已随后按用户授权单独冻结并完成，见下文；不由数据切片替代。全部仍为旧六类development；冻结NO_GO与既有失败版本不改判。

复现本次主分析（输出须为不存在的新路径）：

```sh
uv run --with numpy==2.4.6 python scripts/research/analyze_saved_probe_ranking.py --repo . --output /absolute/fresh-ranking-analysis
```

**固定query、更换正常参考库的CPU诊断（2026-10-27，OUR_EXPERIMENT / VERIFIED arithmetic）。** [冻结协议](../research/outputs/fixed_query_reference_sensitivity_v1/protocol.json)在新匹配结果前固定：11520个已修复局部向量逐一检索同类别原seed17/29/43的K4库，每库131072向量，位置、query字节、维度、容量、旋转和裁块均不变。五类三库不重叠，fryum仅有一张共享参考图；没有换成别的物品类别的库。共34560次CPU精确匹配，全部71参考数组核验哈希，11520次原库匹配距离/邻居/索引完全复现；10083唯一点的1437条重复行在三个库上结果完全一致。匹配不读取GT，后续才连接冻结GT分组与原预测。不是新增编码、模型拟合或分类器预测。

[有效匹配回执](../research/outputs/fixed_query_reference_sensitivity_v1/verified_match/receipt.json)及[完整审核](../research/outputs/fixed_query_reference_sensitivity_v1/verified_match/direct_audit.json)记录108次完整131072库的直接减法距离检查，34560个距离和残差方向重建；最大距离误差0、cosine误差1.11e-15，余弦定理独立检查误差5.62e-16。2 CPU线程，18组匹配最后进度约188.04秒，另行恢复审核22.53秒，分析0.42秒；无GPU调用。原匹配末尾保存`direct_audit.json`时因`numpy.int64 query_index`不能JSON序列化而失败；数组已完整保存。[原日志](../research/outputs/fixed_query_reference_sensitivity_v1/match.log)、[失败回执](../research/outputs/fixed_query_reference_sensitivity_v1/matching_failure.json)及一次SSH banner超时均保留。[独立公式审核器](../scripts/research/audit_fixed_query_references.py)从原数组重建证据并另存`verified_match/`，未重跑生产匹配或覆盖失败，未改科学协议。原匹配源码属于冻结运行证据，未以静默修订消除该故障。最终[收尾回执](../research/outputs/fixed_query_reference_sensitivity_v1/completion_receipt.json)区分正常完成的有效结果和已保留故障。

**测量及比较对象。** 对固定q和三个最近邻n，计算三条距离的`(max−min)/mean`及三对残差单位方向的平均夹角；没有零残差，数值均可定义。预先规定“敏感性越小越像真缺陷”的方向，不因结果反转评分。主对照为峰值在small GT且原HF已报警的1119次观察（162原图），对正常HF误报407次（126原图）；小GT内未报警234次（62原图）单列，避免把easy TP当作小缺陷召回。全部仍是原图×seed×condition重复观察，类别/条件间有复用，不能当11520独立样本。

总体上，方向变化幅度确实不小：正常FP、正常TN、小GT内TP、小GT内FN的平均夹角中位数分别55.56°、63.09°、56.87°、57.10°。但这**不是缺陷专属信号**，也不能跨类别直接比较这些混合中位数。以同class/source-seed/condition的TP-vs-FP AUC再做类别等权宏平均，可用61/72单元、六类均有覆盖：原HF为87.38%，原局部距离77.67%，负距离波动63.38%，负方向夹角63.61%。敏感性单独明显弱于原分数；其AUC高于0.5不代表提供超出原分数的净收益，更不是新检测器的全测试AUC。FN-vs-FP的原HF AUC=0由原阈值分组直接决定，不能当额外科学发现。

**控制原始分数后，只剩弱且不一致的方向线索。** [配对明细](../research/outputs/fixed_query_reference_sensitivity_v1/analysis/matched_pairs.csv)在同class/source-seed/condition中做预先指定的一对一无放回greedy配对，距离对称相对差≤10%；更严格版本再要求HF分数差≤10%，没有调caliper。表中“更稳定比例”为真小缺陷敏感性小于正常FP的配对比例，ties计半，不是召回或准确率。

| 固定配对条件 | 观察配对 / small与normal原图数 | 距离波动：真缺陷更稳定 | 方向夹角：真缺陷更稳定 | 真缺陷−正常FP平均夹角 |
|---|---:|---:|---:|---:|
| 仅局部距离相近 | 189 / 90与69 | 56.08% | 65.61% | −4.46° |
| 局部距离和HF都相近 | 91 / 54与40 | 49.45% | 60.44% | −2.29° |

严格配对仅覆盖1119次small TP的8.13%、407次正常FP的22.36%，分布在43/72单元；不能外推到所有异常/误报。严格配对的方向稳定比例按类为：candle64.29%（28对）、capsules18.75%（16对）、cashew100%（5对）、chewinggum25%（4对）、fryum57.89%（19对）、pipe_fryum89.47%（19对）。小样本类别不作成功证据；capsules真缺陷反而平均多变12.28°，不能用统一“多变即正常”规则撤警。没有计算独立样本显著性、没有扫方向或阈值；[汇总](../research/outputs/fixed_query_reference_sensitivity_v1/analysis/matched_summary.csv)保留全部配对和类别差异。

**对跨类退化的解释力有限。** 使用上轮同fold正常对照，逐异常图计算原GROUP5减LOCO的DIRECTION排序胜率损失，并扣除SCALAR对应损失作为对照；这些分数全来自旧预测，没有把更换后的n送入分类器。小GT内敏感性与相对排序损失的cell内Spearman均值：方向夹角+0.133、距离波动+0.075，原局部距离−0.269；方向统计仅58/72单元满足预设至少8样本且非恒定，chewinggum在该子组完全不够数。全部has-small的72单元对应+0.114、+0.073、−0.228。不同类别符号/强弱不一致，不能由此算“解释了多少百分比退化”，也不能把−0.269认定为残差归一化的因果故障。

原LOCO在小GT内新增漏检242次的夹角中位数58.33°，保留原TP的913次为56.52°；前者原距离也更小（0.782 vs 0.834），因而不能把漏检简单归因于参考更不稳定。更换参考库确实能旋转残差，但它不是当前已证实的跨类失败主因：本轮只干预同物品类别的参考样本，未直接干预跨物品类别分布；训练scaler/系数未保存，亦无法无重训地测量分类头对更换参考后的反事实输出。[关联明细](../research/outputs/fixed_query_reference_sensitivity_v1/analysis/rank_loss_associations.csv)和[1276项配对/汇总复核](../research/outputs/fixed_query_reference_sensitivity_v1/analysis_audit.json)保留分母与缺项，均属同作者数值审核。

**研究取舍更新。** 不把“参考不稳定”直接做正常性判据，不晋级统一稳定性分数或撤警模块，也不因60.44%的小样本配对信号扩大训练。保留方向稳定性作为弱、类别相关的诊断变量；当前更值得区分的是：小GT内存在的已见类方向信息，如何被局部监督错配、特征尺度/有效容量和类别特有正常结构影响。下一次若要识别监督因果，应另冻一次同样本预算的CPU拟合对照、保留训练后系数并避免GT用于目标推理；本轮未运行这一步，也不新增GPU。旧NO_GO不改判，本轮未设方法晋级门槛，结论为描述性诊断完成，尚无新报警收益。

主分析可从已认证的`verified_match/`和原本机matched缓存复现，输出须为新目录：

```sh
uv run --with numpy==2.4.6 python scripts/research/analyze_reference_sensitivity.py --repo . --protocol research/outputs/fixed_query_reference_sensitivity_v1/protocol.json --matched research/outputs/fixed_query_reference_sensitivity_v1/verified_match --old-matched /absolute/repaired/matched --output /absolute/fresh-reference-analysis
```

**局部监督与高维读出受控拟合（2026-10-28，OUR_EXPERIMENT / VERIFIED arithmetic）。** [协议](../research/outputs/supervision_readout_control_v1/protocol.json)与[划分](../research/outputs/supervision_readout_control_v1/split_plan.json)先冻结，随后仅复用修复坐标后的11520行特征（960原图，每图12个seed×condition观察）。在每个既定划分内，所有臂使用完全相同的训练ID、行数与原类别/图像标签平衡权重，不删除GT外样本、不随重标再平衡。GROUP5每折768训练原图，LOCO为760–810；这是逐划分等预算的干预比较，不能声称两种迁移协议的训练预算完全相等。11项目标GT变异检查确认测试GT不影响训练标签或权重。

五种监督为原图标签IMAGE、源训练最高点是否落在任一GT内的POINT_GT，以及三个事前固定SHAM。SHAM在源类异常原图之间整体错排12个点标签，保持每类/seed/condition的正例数量和总正例权重，正常图仍为0。POINT_GT只是**点标签代理**：点在GT外不等于整个局部特征及其感受野没有缺陷，不能把它当作认证patch标签。测试仍统一评价图像异常，不以目标GT拟合或调参。

四种读出均使用源训练统计、固定C=1的L2 logistic regression：SCALAR为标准化HF与距离；STANDARD再加入逐通道标准化的384维残差方向；BLOCK保持同386维、同信息，将方向块除以√384，使总训练方差384→1；PCA16在源方向上做固定16维PCA，按源成分标准差归一化再除以4，连同标量共18维、方向总方差1。BLOCK等价于在原标准化坐标中把方向系数的L2惩罚提高384倍，因此识别的是**块尺度/有效正则化的作用**，不是纯维数效应。PCA16保留约32.40%–34.34%方向方差，同时改变容量、谱选择和信息，不能单独归因为降维。

[执行回执](../research/outputs/supervision_readout_control_v1/run/receipt.json)：220次拟合全部收敛，最大188迭代，约19.91秒、2 CPU线程、0 encoder/GPU调用。IMAGE的SCALAR/STANDARD在GROUP5及LOCO均精确重现历史预测（最大误差0）。主指标为同fold内small-v-normal配对AUC，按72个class×seed×condition单元等权宏平均；不混用先前pooled AUC。

| 原图标签下的读出 | GROUP5 small AUC | LOCO small AUC | 同类−跨类（pp） |
|---|---:|---:|---:|
| SCALAR（2维） | 95.8428% | 95.8067% | 0.0361 |
| STANDARD（386维） | 95.6941% | 90.7733% | 4.9208 |
| BLOCK（同386维、方向块缩放） | 96.9761% | 95.7594% | 1.2167 |
| PCA16（18维） | 96.6817% | 96.1766% | 0.5051 |

**主要定位结果。** 不改变标签、维数或信息，BLOCK使LOCO提高4.9861pp、GROUP5提高1.2820pp，差距缩小3.7041pp，即该固定干预消除了观察差距的75.27%。这不是所有跨类退化的因果占比，也不能归纳为纯容量问题。预定1000次配对原图bootstrap的LOCO增益95%区间为[3.9188,6.1237]pp，差距缩小区间[2.8012,4.6158]pp；这些区间仅条件于当前训练模型和旧开发数据，未包含重训不确定性、也不是独立确认。小GT内部LOCO也从92.8236%升至97.7122%，说明改善不只发生在GT外错选点。LOCO方向分项logit标准差均值4.3295→1.4136，但标量项也随重新拟合改变，不能说所有样本都由方向支配。

POINT_GT在STANDARD下使LOCO从90.7733%降至86.1626%（−4.6107pp，条件区间[−6.2184,−2.9723]pp），GROUP5也下降4.3648pp；在BLOCK/PCA16下分别再降3.9264/2.8307pp。POINT_GT仍比三个SHAM的AUC均值高1.7163pp（LOCO条件区间[0.1238,3.4527]pp），说明正确点归属包含一些信息，**但这种源标签替换没有修复图像报警迁移**。它改变了训练目标，且点代理存在感受野错配；不能推出“局部监督无用”，也不能量化监督错配的真实因果比例。

PCA16相对BLOCK的LOCO增量仅0.4172pp（条件区间[0.0037,0.8684]pp），GROUP5下降0.2943pp。BLOCK其实仍比SCALAR低0.0473pp；PCA16只高0.3699pp，未预定PCA16对SCALAR的bootstrap对比，不追加结果驱动的显著性检验。缩小同类/跨类差距可以主要来自恢复强简单基线，不能自动解释为新增缺陷信息。

**保护关口仍未通过。** 下表统一使用测试正常95%经验rank的严格大于阈值，属于oracle诊断，不是部署阈值；四臂均192次FP。新增/挽救均相对RAW_HF（617次small FN），次数是原图×seed×condition重复观察，并非独立原图数。

| LOCO，IMAGE标签 | small FN | 新增small FN | 挽救small FN | 丢失原small组件命中 |
|---|---:|---:|---:|---:|
| SCALAR | 618 | 15 | 14 | 12 |
| STANDARD | 1266 | 776 | 127 | 966 |
| BLOCK | 610 | 167 | 174 | 94 |
| PCA16 | 563 | 116 | 170 | 38 |

PCA16仍损伤个别类：cashew的small FN为207，SCALAR为187；fryum尚有35次新增漏报及15次旧组件命中损失。平均AUC改善与总漏报减少均不足以证明保住已有小缺陷召回，也没有证明降低部署误报。原STANDARD四门NO_GO保留；新矩阵是诊断完成，**不晋级新的检测方法**。下一步值得研究的是尺度与容量受控的可迁移读出及小缺陷保护，而不是把现有负结果归咎于backbone或直接扩大训练。任何方法选择后还需未暴露类别/跨数据集确认；本轮不增加拟合、编码或GPU任务。

[保存模型与第二公式审核](../research/outputs/supervision_readout_control_v1/audit.json)通过460800项模型预测复算（最大误差1.89e-15）、44项固定权重检查、8640指标行/86400第二公式检查（最大误差2.22e-16）和8400汇总检查；冻结输入哈希保持不变。审核为同作者不同公式，不冒充独立人工复核或bootstrap独立重实现。CSV中within_AUC/pooled_AUC按cohort筛选，AUROC/pAUROC05及所有FP/FN/hit列始终是完整cell图像评价、在各cohort行重复；报警统计只读取all_small行。完整scaler、PCA、系数、截距及划分保存在run/models，可不重训重放。

长期复现入口为[受控拟合工具](../scripts/research/probe_supervision_readout.py)及[保存模型审核器](../scripts/research/audit_supervision_readout.py)。保留原stage不覆盖；若以后获准复现，使用新输出目录：

```sh
uv run --with numpy==2.4.6 --with scikit-learn==1.8.0 python scripts/research/probe_supervision_readout.py run --repo . --matched /absolute/repaired/matched --stage research/outputs/supervision_readout_control_v1 --output /absolute/fresh-controlled-run
```

**固定标量与投影选择2×2资格实验（2026-10-28，OUR_EXPERIMENT / VERIFIED arithmetic）。** 用户随后授权继续CPU探索。本轮[协议](../research/outputs/anchored_readout_control_v1/protocol.json)在拟合前冻结，主候选为ANCHOR_PCA16，不根据四臂结果换主候选。沿用同960原图、11520重复观察、11划分和训练权重；每个划分内样本预算相同，GROUP5与LOCO原训练数量差异仍保留。源码、上轮模型/变换、特征和划分全部核验哈希；旧六类development不能因新协议而升级为confirmation。数据暴露记录也明确新增六类并非整体未见；本轮没有读取其测试成绩。

两个因素为PCA16／随机正交投影16，以及JOINT／ANCHOR。两种投影均使用源训练标准化方向，投影后按源成分标准差缩放并除以4，保持16维与总训练方差1。PCA沿用已保存的源PCA；随机投影为固定seed20261029的Gaussian QR，仅一个事前种子。两者仍有保留信息、协方差谱差异，不能视作完美的纯维数控制。JOINT沿用C=1联合拟合两维标量和方向；ANCHOR冻结既有源SCALAR的系数/截距，仅学16个方向系数，无新增截距，最小化加权logistic loss加方向L2惩罚。源训练offset来自同一训练集，未额外做cross-fitting；目标图全部隔离。冻结标量系数不保证最终分数或召回不下降，方向修正仍能改变排序。

44次拟合全部收敛（最多22迭代），执行及评价约3.21秒；不重新拟合PCA，标量模型复用，0 encoder/GPU。合成预检通过梯度数值差分（最大误差7.58e-11）、零方向保留offset及零offset对sklearn同损失对照（系数误差1.67e-16）。已有SCALAR和JOINT_PCA16预测均通过历史parity门槛。[执行回执](../research/outputs/anchored_readout_control_v1/run/receipt.json)保存完整模型与输出哈希。

| 读出 | GROUP5同fold small AUC | LOCO同fold small AUC | LOCO pAUROC05 | LOCO small FN |
|---|---:|---:|---:|---:|
| SCALAR | 95.8428% | 95.8067% | 90.1985% | 618 |
| JOINT_PCA16 | 96.6817% | 96.1766% | 91.0014% | 563 |
| ANCHOR_PCA16（主候选） | 96.6834% | 96.1308% | 91.0000% | 562 |
| JOINT_RANDOM16 | 95.7408% | 95.3627% | 89.2398% | 660 |
| ANCHOR_RANDOM16 | 95.7372% | 95.3778% | 89.3001% | 654 |

**判定：NO_GO_FIXED_ANCHORED_READOUT。** 主候选相对SCALAR的LOCO small AUC仅+0.3241pp，预定1000次配对原图bootstrap条件95%CI[−0.3431,+1.0327]pp；GROUP5为+0.8407pp，CI[+0.1267,+1.6528]pp，同类收益未可靠迁移。相对JOINT_PCA16，锚定LOCO变化−0.0458pp，CI[−0.2133,+0.1201]pp，未建立“只要不让方向改写标量系数就能修好”的证据。该干预也改变可学习参数数目与可行域，不能从近零差值推出所有联合训练机制都无关。

相同历史测试正常rank95的oracle诊断点，五臂均192 FP，不代表实际部署FP降低。主候选相对SCALAR挽救165次small FN，却新增109次（涉及48原图），丢失32次已命中small组件；相对RAW_HF为新增111／挽救166次、丢失32次命中。挽救涉及79原图，与新增原图可因seed/condition不同而重叠，不能相减当独立获益人数。cashew的small FN从SCALAR187升至203；fryum总small FN虽然同为89，相对RAW_HF仍新增31次、丢失10次局部命中。总漏报减少不能替代逐例保护。主候选的区间、逐类排序、RAW_HF与SCALAR保护门均失败；详细逐门布尔值见[资格判定](../research/outputs/anchored_readout_control_v1/run/gates.json)。

**保留下来的机制线索。** JOINT下PCA16较固定随机投影LOCO高0.8139pp，条件CI[+0.0364,+1.5683]pp；ANCHOR下高0.7530pp，CI[+0.0586,+1.4880]pp。在本次固定对照中，PCA保留的方向较有用，收益不只由“压到16维”自动产生。但这是一个随机投影、多个探索性对比，且两种方向协方差谱不同；不能声称随机投影普遍无效或已发现通用缺陷子空间。PCA的这点信息仍不足以稳定超过强标量基线并保护small。

**停止边界。** 上轮BLOCK显示原大幅退化有明显尺度/有效正则化成分；本轮显示修复该设置后，固定线性方向修正的净收益仍弱且有逐例伤害。停止当前标量锚定线性头，不扫C、投影维数、随机seed或融合系数，不借次比较选新的赢家。更大训练并非本轮结论支持的下一步；若后续继续研究，需要新的可辨识证据或重新设计局部训练目标，并先明确与既有失败机制的区别。全部仍是含源异常监督的development诊断，不是normal-only部署方法或CVPR创新性结论；独立数据确认尚未执行。

[无重训审核](../research/outputs/anchored_readout_control_v1/audit.json)通过115200项保存模型预测复算（最大误差6.11e-16）、11划分权重检查、2160指标行/21600第二公式检查（误差2.22e-16）及2100汇总检查。另重建源归一化统计、随机投影、锚定系数和梯度（最大2.35e-9），核验全部报警转换。审核仍是同作者第二公式，未独立重实现bootstrap或认证来源/近重复组。所有CSV中的报警列为完整cell计数，仅从all_small行汇总，不能把small_GT行重复的报警列当作子组计数。

可复现工具为[受控拟合](../scripts/research/probe_anchored_readout.py)和[保存模型审核](../scripts/research/audit_anchored_readout.py)，两者提供`--help`。冻结stage不覆盖；以后获准复现时使用新stage依次prepare/run，协议会重新记录依赖hash。审核只读取已有stage：

```sh
uv run --with numpy==2.4.6 python scripts/research/audit_anchored_readout.py --repo . --matched /absolute/repaired/matched --stage /absolute/fresh-anchored-stage
```

**允许有限新增漏检后的事后重新评估（2026-10-29，仅重读已存决策）。** 用户要求检查此前零新增small FN是否过严。本轮没有新模型评分、拟合、encoder、GPU或bootstrap，也不变动旧阈值或将历史NO_GO改写为通过。根据[计数复核记录](../research/outputs/error_tradeoff_review_v1/review.json)，重读原逐图决策，与封存分配置表交叉核对FP/FN及small净变化。这里重新判断“是否值得继续研究”，不追认事前资格成功。零新增约束适合严格的旧系统保护，但若把它作为所有研究价值的唯一标准，会排除总体双向获益的方案；课程并不要求这条零新增标准。

口径统一为每条路线自身对照、原冻结正常校准阈值、全部六类×三seed×四条件的11520次观察。相同960原图跨seed/条件复用，不能当独立扩样。两条路线的缓存small cohort分别4056与3996次观察，因此不拼接或直接按绝对FP/FN跨路线排名。总体FP是原始计数，macro FPR按类等权，二者可能不同向。新增small损失率的分母为**基线已报警且含small的观察数**，同时报告原图数；原图新增损失和挽救集合可能重叠。

| 路线及同条件比较 | FP变化 | FN变化 | 新增／挽救small FN | 新增small占原已检出 | 重评 |
|---|---:|---:|---:|---:|---|
| BOX14 vs HF | 407→315（−92） | 908→897（−11） | 65／82 | 1.92% | 最值得重新做有限代价的读出资格验证 |
| EA50（EA_split）vs AD50 | 248→198（−50） | 1497→1295（−202） | 292／436 | 9.89% | 总体工程收益明确，但small代价不能称少量 |
| EA203 vs AD203（同校准预算） | 221→215（−6） | 1545→1171（−374） | 258／537 | 8.91% | 召回较强的工程候选，亮光/类别代价仍明显 |
| JOINT203 vs EA203 | 215→200（−15） | 1171→1138（−33） | 149／161 | 4.69% | 总量双降，但类别集中伤害较大，优先级低于前两条 |
| REGION vs HF | 407→352（−55） | 908→908（不变） | 67／74 | 1.98% | 有误报收益，非FP/FN同时下降，整体点值被BOX14支配 |

**BOX14：保留研究价值，不把后选控制直接改名为成功方法。** 原HF含small已检出3386次，新增漏掉65次、挽救82次，小缺陷FN670→653。新增损失涉及44张原图；旧small组件命中丢失8次、新增21次，净增13。单一14像素方窗均值最大值不增加编码成本，解释比复杂REGION直接。整体FP下降22.60%，FN下降1.21%；它确实满足当前开发矩阵中“FP与FN总量都下降”。但按条件拆开，clean为FP+1/FN−12，dim为−5/−18，bright为−48/+4，shift为−40/+15；只有dim两项同时下降。candle全条件FN净增33，bright的macro Recall下降4.667pp。故这是有用的总体取舍，不是已证实每种扰动都更鲁棒。BOX14是原十臂中的控制，本轮不新增其收益区间、不取消开发选择偏差；原NO_GO和后续新确认的必要性保留。若未来研究“少量新增”能否接受，1.92%观察损失与44张原图必须一起审阅，不能只取较小百分比。

**EA50／EA203：课程系统层面最有价值的保留候选。** EA50使用既有E-mean图像分数与Amulti地图；相对AD50，clean/dim/shift均FP和FN双降，bright FP70不变、FN399→368。四条件FN均下降，clean/dim/shift的原有Recall配对区间在0以上，但FPR区间跨0；因此已核实的是有限开发样本上的总量收益，不能声称降低误报已得到独立统计确认。EA50的小缺陷新增漏报292次（76原图）并不轻微，capsules四条件FN净增76；平均收益不能隐藏这一代价。

EA203相对同预算AD203四条件总量FP−6/FN−374；相对旧AD50也双降（248/1497→215/1171），但增加了正常校准预算，不能把全部收益归于新机制。更重要的真实干预比较EA50→EA203是FP198→215、FN1295→1171，即多17次误报换少124次漏报，**不属于两项同时下降**。EA50与EA203构成不同操作取舍，不能简单宣布后者全面更好。EA203相对EA50新增small FN62次、挽救139次，损失率约2.00%（20原图）；bright FP+20、shift FP+3，candle高响应和fryum保守阈值仍是已知问题。课程报告可保留两者并解释正常校准预算/鲁棒性取舍，不依据本轮事后重评重启已停止训练。

**JOINT203：放宽零新增后确有净收益，仍不优先复活。** 相对EA203，FP净少15、FN净少33，small FN净少12；丢失75次旧small组件命中、增加180次，净增105。但新增149次small FN涉及58原图；candle FN净增57、capsules净增54，由cashew等类别收益抵消。四条件原Recall/FPR区间均跨0；dim反而FP+3/FN+5，clean FP+2。它对更保守EA203是总体改善，但相对EA50仍FP+2/FN−157，不能挑较弱对照宣称全面优越。保留为机制比较，当前证据不足以优先于简单BOX14或已有EA系统。

**其余路线不会因为放宽small门槛自动变好。** 全A–F的21臂旧表也重新合计：Amulti相对AD_P为FP248→377、FN1497→1054，是强召回/定位收益但误报增加；Ccutpaste为278/1455，同样不是双降。E-mean与EA50使用同一图像分数，不能算另一份独立成功；E-soft只在clean双降，四条件为188/1552，漏报反而增加。PCA_NN仅clean比较为AD_P57/367→48/366，FN只少1，且AUPRO5下降约0.72pp、没有四条件结果；有有限线索，优先级低。MAX、BOX7、RGB撤警、配准正常见证、RHPM/RDR等主要为误报下降换漏报增加，ContextNormal当前四臂等于基线。最近PCA/锚定线性头的192 FP来自目标测试正常rank的oracle阈值，只有同FP下的漏报诊断，不能和上述冻结正常校准阈值成绩合并为已降低部署误报的候选。

**修正后的取舍。** 在当前证据下，课程工程主线优先保留EA50/EA203的真实净收益与限制；若继续小缺陷读出研究，优先重新考察简单BOX14，复杂REGION和线性头不作为默认主线。未来允许有限新增漏检时，应在新确认结果前固定总体FP/FN目标、small损失占比与原图数、逐类/逐扰动容忍范围及错误成本，不从这次结果倒推一个恰好让某臂通过的百分比。放宽保护规则只改变继续研究的判断，不补足新颖性、独立验证或部署证据。本轮未指定通用“可接受损失”阈值、未挑类别拼装方法、未启动新实验。

**BOX14 的 65 次新增 small FN：读出机制与扰动分解（2026-10-29，CPU、既有结果）。**

[逐例 CSV](../research/outputs/box14_failure_analysis_v1/new_small_FN.csv)、[全部汇总](../research/outputs/box14_failure_analysis_v1/summary.json)、[回执](../research/outputs/box14_failure_analysis_v1/receipt.json)与[第二公式核查](../research/outputs/box14_failure_analysis_v1/audit.json)保存本轮证据。11520 条保存预测与校正后的 xy 点逐条核对；重读原 GT masks，以 yx 半开框计算 BOX14 与 GT 交叠，未重算热图。29 个历史文件哈希不变、18 组正常校准次序统计核对、210 个混淆计数复算通过。同作者第二实现核查不是独立审稿或独立数据确认；0 新拟合、预测、encoder、GPU、阈值搜索及 bootstrap。

首先修正问题定义：65 次涉及 44 张原图，不是 65 个独立缺陷；20 次最高点在小 GT 内、45 次在 GT 外，36 次 BOX14 窗口与小 GT 相交。只有 **7 次图像记录原先有 small 局部命中，共丢失 8 次组件命中**；其余图像虽然含小缺陷并曾报警，不能当作已经正确定位了该小缺陷。原局部像素证据未改动，组件损失来自图像级撤警后的 gating。

最关键的是 **52/65 次原 HF 报警仅由 TOP2007 分支触发，峰值分支在 HF 联合阈值下并不通过**。HF 是标准化峰值与全图最强 2007 像素均值的 max；BOX14 是最强连续 14×14 区域均值，两者不只是对同一个尖峰做不同强度的平均。另 13 次峰值本身过 HF 阈值、BOX14 未过自身阈值，才直接对应“尖峰到区域证据”的损失；上述 7 次真实局部命中损失全部在这 13 次中（capsules 5 次、fryum 1 次、pipe_fryum 1 次）。这要求同时保留“局部尖峰”和“大范围聚合响应”两种失败解释，不能只围绕小缺陷尺寸做修补。TOP2007 不要求这些高响应像素连续，也不能仅凭分支通过就认定它们来自 GT 内；本轮未读取完整热图计算这 2007 个像素的 GT 贡献。

| 条件 | 新 small FN／挽救 | 新漏检中 TOP2007-only | BOX14 在 clean 时仍报警 | 整体 ΔFP／ΔFN |
|---|---:|---:|---:|---:|
| clean | 13／23 | 10／13 | — | +1／−12 |
| dim | 11／23 | 8／11 | 2／11 | −5／−18 |
| bright | 19／17 | 17／19 | 11／19 | −48／+4 |
| shift | 22／19 | 17／22 | 9／22 | −40／+15 |

**Candle 的退化主要不是已定位的小尖峰被压掉。** 16 次新增 small FN 中，15 次是 TOP2007-only，0 次原有 small 局部命中；按 clean/dim/bright/shift 分别 4/1/8/3 次。bright 的 8 次全是 TOP2007-only，BOX14 原始分数全低于同图 clean，7 次从 clean 报警变为不报警，标准化 BOX14 分数下降中位数 1.775；shift 的 3 次也全是 TOP2007-only、全由 clean 报警转为不报警。仍不能把全类 FN 净增 33 全归于小缺陷：含 small 净增 7，不含 small 净增 26。问题是 candle 的异常证据与连续小窗读出不匹配，亮光会进一步削弱该局部读出；物理上的饱和、反光或具体部件原因尚未读取 RGB 验证。

**Bright：有实际局部分数下降与热点切换，但不是统一机制。** 19 次中 14 次 BOX14 原始分数低于 clean；BOX14 z 变化中位数 −0.789，TOP2007 z 变化中位数 +0.035。11 次 clean 时 BOX14 报警，其中 9 次 clean 时 HF 也报警；另 6 次 clean 时两者都不报警，2 次已是 HF-only。最高区域位置相对 clean 位移中位数约 109 个 448 画布像素，支持“最强响应位置会切换”的描述，不能将它称作配准误差，更不能仅凭此断言反光因果。

**Shift：不能把 22 次都叫作扰动压掉了 clean 检出。** 12 次 clean 时两者均不报警、平移后只有 HF 报警，9 次才是 clean 时两者报警而 BOX14 在 shift 丢失，1 次原本就为 HF-only。BOX14 z 变化中位数约 +0.005，TOP2007 为 +0.725，故总体更符合“HF 从大范围聚合响应获得报警而局部窗口未跟上”，不是整体 BOX14 分数统一下跌。按 index 保存的实际 native dx/dy 映射回 448 后，BOX14 位置偏离纯平移的位置残差中位数约 44.9px；这是 argmax 改变，不是已证明的坐标 bug。22 次原生 GT 像素数均未减少、无完整 GT 组件消失；9 次小组件在 448 栅格上的总面积减少，不能据此说缺陷被移出画面。完整 crop/特征非平移等变及固定位置响应变化仍未做因果隔离。

**误报收益与漏检损失共享证据类型。** BOX14 消除 135 次原 FP、同时新增 43 次，净少 92；消除的 135 次中 115 次也是 TOP2007-only（bright 52/57、shift 47/52）。新漏检的区域均值/峰值比中位数 0.900，消除误报为 0.921，且四分位区间明显重叠；不能从这些未匹配的选择后子组宣布一个可靠形状阈值。直接恢复所有大范围聚合响应会同时恢复相当一部分误报，尚未得到额外可分证据。

**校准细节也不能错归因。** 43/65 次 BOX14 p=3/51，离原 p≤0.05 只差一个正常样本的秩，但这不是放宽阈值就无代价的证据。BOX14 是单尺度读出，没有 REGION 的联合多尺度惩罚。其正 IQR 标准化与正常分位数阈值可以代数抵消，等价于 raw BOX14 超过 50 张正常校准图中第 49 小的 raw BOX14；四条件使用同一阈值。因此既不能说 bright/shift 自动提高了阈值，也不能仅凭 IQR 不同宣称校准错误。保存原始峰值 P、区域均值 B 及各自 raw 截止 T_P/T_B，核验 `B−T_B=(P−T_P)−(P−B)+(T_P−T_B)`；这只是账面分解，不是因果贡献比例。

**允许少量新增漏检的验证设计：已固定判断规则，cohort 身份待定，NOT_RUN。** [机器协议](../research/outputs/box14_failure_analysis_v1/validation_design.json)规定唯一主比较为原样 BOX14 对 HF；MAX、TOP2007 只作机制对照，不从四臂事后挑赢家。固定 K4、三 seed、四条件、相同 50-fit/50-threshold 正常 IDs 和原阈值规则；不改窗口宽度、不增加 OR 撤警/救回分支、不挑类回退。下面是研究筛查的风险预算提议，不是工业安全标准，也不是从 1.92% 倒推出“通过线”：

1. **总体净收益：** macro FPR 相对下降至少 10%，配对 ΔFPR 的 95%CI 上界 <0；整体与 small FNR 点估计均不增加，95%CI 上界不超过 +1pp。
2. **有限个体损失：** 新增 small 漏检／HF 原已检出 small 的 95%CI 上界 ≤3%，同时 gated small 组件命中率不能净降。允许个别损失，用总收益和明确上限约束，而不是要求零损失；挽救数不能抵消 gross loss 的计算。
3. **不掩盖局部伤害：** 各类整体及 small FNR 增幅 ≤2pp，各条件 FNR/FPR 增幅 ≤1pp，各类×条件整体及 small FNR 增幅 ≤3pp。完整报告分母与区间，小分母/无法判定不得算通过；这些点估计护栏本身不构成普遍鲁棒性证明。

固定 2000 次按原图/近重复组聚类、类别与原始标签分层的 paired bootstrap，同一原图的所有条件与 seed 一起抽样；区间仅对固定参考/校准选择条件成立。旧 960 原图不能重新随机划分后冒充独立确认；新增 VisA 类与 MVTec 也须先核对历史 pilot/基线/方法选择暴露，再封存精确 IDs、近重复组和缓存。若没有合格新身份，只能标为迁移回放，不能写独立验证。当前未冻结新 cohort、未做功效保证、未运行新评分/拟合/区间或排队 GPU。

**当前判断：BOX14 值得保留为简单强对照，尚不是可靠替代方案。** 在这组旧 development 上，candle 全类 FNR +2.75pp、bright +4.67pp 已超过上述宽松逐类/单元护栏，所以仅取消“零新增”仍不能称全面鲁棒。下一步真正值得验证的问题是：局部连续响应与大范围聚合证据能否在正常扰动下得到可区分的可靠性证据，且保留这 7 次真实局部命中；本轮没有提出或证明一个新融合器，更不将普通 BOX14 包装为 CVPR 创新。

复现：`python3 -B scripts/research/diagnose_box14_failures.py --repo /absolute/repo --masks /absolute/pinned/masks.npz --output /absolute/fresh-output`。脚本只读取冻结预测、正常读出、校正 GT 元数据及原 masks；临时解压通过 TemporaryDirectory 自动清理。解释并入本节、没有另建并列报告，旧协议/结果/NO_GO 原字节保留。

**TOP2007 的像素支撑：缺陷覆盖、大范围背景响应与跨分支一致性（2026-10-29）。**

本轮是 `OUR_EXPERIMENT / VERIFIED` 的已有缓存描述性分析，尚无新报警器或独立确认。先固定[协议](../research/outputs/top2007_support_v1/protocol.json)，再在 TAI 只读完整原缓存，重建 11520 张既有 HF 热图、逐图核对 payload SHA256、校正 xy 点与原 TOP2007 分数；18 组原始 maps/index/parameters 共 54 个文件哈希匹配。提取耗时 424.16 秒、单 CPU 线程、峰值 RSS 约 0.91GiB；0 GPU/encoder/模型拟合/新 detector prediction。阈值和所有历史报警决定未改动。[提取回执](../research/outputs/top2007_support_v1/extraction/receipt.json)、[比较汇总](../research/outputs/top2007_support_v1/comparison/summary.json)、[审核](../research/outputs/top2007_support_v1/audit.json)和[提前固定的配对图](../research/outputs/top2007_support_v1/fixed_examples.png)可复核。审核含 11520 行恒等关系、630 项 brute-force AUC、133 项配对以及 8 个例子的完整排序/独立图遍历连通域；同作者第二实现，不冒充独立审稿。示例图的 margin 经过显示舍入，严格报警依据未舍入原值。

**高响应确实覆盖小缺陷，但很大一部分报警不需要精确 GT 内像素。** 主分析是前述 52 次 BOX14 撤掉的 TOP-only small 报警（34 原图），对照为 115 次同类型正常 FP（76 原图）。TOP2007 只选最大的 2007 个像素，边界相同值按行优先打破平局；全部 11520 条只有 6 条有边界选择歧义，主分析 GT 命中计数无平局歧义。52 次中 51 次与任意 GT 相交，48 次与 small GT 相交；44 次图像只含 small 组件。精确 GT 内像素占 TOP 集合的中位数仅 **2.74%**，但 small GT 覆盖率中位数为 **89.82%**。这两个分母不同：小缺陷本就占图很少，不能因 97% 的入选像素在 GT 外就宣布报警完全错误。

分别从整幅热图排除全部 GT、再排除 GT 与固定欧氏 14px 邻域，重新取剩余像素中的 top2007，只和原 HF 的 TOP 分支 raw 截止比较。这是借助标签的读出代数诊断，不是抹除输入缺陷后的模型重推理，也不是可部署方法。结果为：

| 主分析条件 | TOP-only small 新漏检数 | 排除精确 GT 后仍过门 | 排除 GT+14px 邻域后仍过门 |
|---|---:|---:|---:|
| clean | 10 | 7 | 0 |
| dim | 8 | 6 | 0 |
| bright | 17 | 16 | 7 |
| shift | 17 | 16 | 12 |
| 合计 | 52 | 45 | 19 |

因此 7 次对精确 GT 内像素有必要性，另 26 次只有连同固定邻域排除后才失去 TOP 报警，19 次在更远区域仍有足够聚合响应；后者全部来自 bright/shift。热图平滑会把缺陷证据扩散到 GT 外，14px 也不是完整感受野边界，故“远处仍足以报警”不等于已经证明那些像素物理上正常、或报警由扰动因果产生。主组 GT+邻域覆盖 TOP 像素的中位数 34.80%，承载超出第 2007 大值的响应质量中位数 41.47%。Candle 的 15 次 TOP-only 新漏检，精确 GT 占比中位数 0.95%、GT 覆盖中位数 89.47%；排除精确 GT 后 15 次全保留报警，连同邻域排除后仍有 5 次。它不是“完全没看到缺陷”，也不支持把原图像报警全当作可靠缺陷证据。

**简单形状不能可靠地区分真缺陷与误报。** 预先固定六个不读取 GT 的描述量：最大连通块占比、有效连通块数、空间半径、画布边缘 14px 占比、超额响应的 top196 集中度、W/H 各自 top2007 集合的 Jaccard。按事先方向计算，不在看结果后翻转符号。为避免只研究 BOX14 撤警子集，另比较全部 TOP-only small（140 次/64 原图）与正常 FP（171 次/92 原图），并分析确实选到 small GT 的子组。下表为全部 TOP-only 比较：

| 预设“更像真实 small”的方向 | 未配对 pooled AUC | 同类/seed/条件且报警强度匹配的胜率 |
|---|---:|---:|
| 最大连通块更大 | 0.372 | 49.2% |
| 有效连通块更少 | 0.381 | 40.7% |
| 空间分布更紧凑 | 0.406 | 45.8% |
| 更少落在画布边缘 | 0.472 | 51.7% |
| 超额响应更集中 | 0.591 | 52.5% |
| **W/H 高响应位置更一致** | **0.718** | **68.6%** |

匹配时 TOP 与 MAX 相对 HF 阈值的 margin 差分别 ≤0.5，在合格正常误报中取联合 margin 距离最近者，允许对照复用。得到 59 对、36 个异常原图与 27 个正常原图，不能把 59 对当独立样本；胜率平局计半，不是检测准确率。最大连通性/紧凑性在 candle 和 capsules 等类别的方向不同，不能简单倒转符号再称发现了通用规律。超额响应集中度在匹配后接近随机。

**W/H 支撑一致性是有限线索，未达到可靠规则。** 59 对为 40 胜、18 负、1 平；仅看 small GT 确实被选到的子组为 49 对、67.35% 胜率，单看原 52 次与 115 次的撤警难例则只剩 25 个合格配对，15 胜/9 负/1 平，胜率 62%。全部 TOP-only 的配对条件胜率为 clean 60%（5 对）、dim 80%（5 对）、bright 63.64%（33 对）、shift 78.13%（16 对）。但没有匹配时，clean/dim AUC 为 0.447/0.443，方向与 bright/shift 的 0.731/0.798 相反，提示类别/强度组成影响；不能只引用 pooled 0.718。Candle 占 59 对中的 29 对，fryum 只有 54.5%（11 对），pipe_fryum 仅 1 对且反向；未证明跨类一致有效，也未做聚类置信区间或独立确认。

**平移误报有更明确的描述性特征。** 全部 TOP-only 在 shift 下，W/H 支撑 Jaccard 中位数 small 为 0.201、正常误报为 0.0266；按真实 native 位移映射回 448 并限制共同可见区域后，与同图 clean 的支撑 IoU 中位数分别 0.461、0.0261。误报热点在平移后常换位置且两分支分歧较大，这比“正常响应更分散”更符合当前证据。但 paired-clean IoU 在普通部署没有同一图像的 clean 对照，只能做机制诊断；W/H 的空间一致性才是当前可直接取到的候选证据。没有据此证明 whole 或 Hi 哪一支导致错误，更未证明跨数据集效果。

**研究取舍。** 下一步值得限定为“检验 TOP-only 报警的跨分支空间可信度”，先保持原峰值报警路径，不整体替换为 BOX14；这样研究目标与本轮证据对应，也避免再把原 7 次峰值驱动的真实局部命中当作普通撤警对象。当前只得到一个有条件的候选线索，正常校准下的 FP/FN 净收益、3% 有限损失门及未暴露数据验证均 **NOT_RUN**。本轮不设计/拟合新融合器、不搜索阈值、不自动启动下一实验；W/H 一致性本身也未建立新颖性。

复现入口为 [analyze_top2007_support.py](../scripts/research/analyze_top2007_support.py) 的 `extract` / `summarize`，以及 [audit_top2007_support.py](../scripts/research/audit_top2007_support.py)。bundle 文件身份和原位置见协议；完整原 maps 留在 TAI，只保留 8 张固定示例的数值支持审核与绘图。临时 GT 解压及本机传输目录已清理，解释并入本节，没有新增并列研究报告；旧 BOX14/REGION 协议和 NO_GO 不变。

**本轮定向文献复核及新颖性边界。** ResAD已用正常最近邻残差、normal约束及分布估计处理跨类问题；其Appendix A.2明确讨论少量参考样本代表性不足。[ResAD arXiv:2410.20047v1，§3.1–3.4、A.2–A.3](https://arxiv.org/html/2410.20047v1)。ResAD++进一步包含特征分布匹配，因此简单“残差对齐/normal对齐”不是空白：[arXiv:2509.23741v1，Introduction与§2](https://arxiv.org/html/2509.23741v1)。HNQ-GAD的官方摘要已描述微小缺陷低残差、正常变化高残差，并用残差引导实例正常性学习：[CVPR2026官方摘要](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Hunting_Normality_from_Query_Sample_via_Residual_Learning_for_Generalist_CVPR_2026_paper.html)。后者本次取得官方索引摘要，直接正文访问仍403；未核验全文/实现。Res²CLIP亦研究残差空间对齐：[arXiv:2605.16171v1摘要](https://arxiv.org/abs/2605.16171v1)。以上为定向重叠检查，未复现作者代码、未审读全部图表，不声称穷尽搜索。值得争取的区别只能是可验证的少样本参考失配机制及其小缺陷保护效果；尚不能称为CVPR创新点已经成立。

**相关工作重叠检查。** [来源与实际阅读范围](../research/outputs/cached_information_probe_v1/literature.json)记录六项primary sources。SimpleNet（CVPR2023）已有feature adapter和合成异常判别器；DeSTSeg（CVPR2023）已有合成异常约束与学习式融合；ReConPatch（WACV2024）已有正常特征的对比度量适配；ResAD/ResAD++已有跨类残差学习，因此“增加分类头/adapter”不能单独构成创新。[HNQ-GAD（CVPR2026）](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_Hunting_Normality_from_Query_Sample_via_Residual_Learning_for_Generalist_CVPR_2026_paper.html)官方索引摘要更直接指出细微缺陷可产生低残差、正常变化可产生高残差，提出残差引导的实例正常性学习。当前只核对摘要和元数据，直读返回403，全文/代码/具体监督预算尚未核验，不能声称与作者方法已完成实证区别。我们的负结果与这个问题相符，但不是首次发现。探针首先判断已有标量信息是否值得继续建模；任何后续新方法需另有可检验机制和未用于选择的数据验证。

**文献与新颖性。** [A contrario工业多尺度方法](https://arxiv.org/abs/2205.11611)、[U-Flow](https://arxiv.org/abs/2211.12353)、[conformal outlier检验](https://arxiv.org/abs/2104.08279)及[带nuisance参数的多尺度扫描](https://academic.oup.com/jrsssb/article/87/2/510/7829180)已有相应基础；阅读范围见协议，不冒充全文复现。本方案是机制资格候选，不声称“区域扫描+校准”本身为CVPR创新。完整作者方法复现和未开发数据迁移均仍待后续。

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
| G3 方法 | 针对已辨明机制的最小改动，相对强对照具有预声明收益，并披露误报、漏检、定位及成本代价 | 保留NO_GO/INCONCLUSIVE；不事后放宽旧门槛或扫描难类专属参数 |
| G4 独立确认 | 方法/超参冻结后，未参与选择的数据仍支持主张 | 撤销泛化主张，保留已完成课程交付 |

G1/G2属于机制证据，G3属于系统替换判断，G4属于泛化；三个层次不能相互代替。未来定量效应量/成本门槛须在相应结果揭晓前写入冻结规格；本文不发明“涨多少分即可CVPR”的标准，也不改写已有工程门槛。

## 8. 交付顺序与复核职责

| 顺序 | 交付物 | 依赖 / 责任 |
|---|---|---|
| 首轮准备 | 本路线、初步文献重叠表、既有score的CPU审计与复现命令 | A统筹；独立复核来源、数值及结论边界 |
| 课程闭环 | 完整十二类基线交付及复核、课程报告整合、代码/Demo准备 | B交付数据/基线，A复核与写作；不等待新研究方法 |
| 研究立项检查 | 一个主假设、最小反证矩阵、确认数据用途和预算、停止规则 | A设计，B复核；只推进一条主线 |
| 正式机制/方法实验 | 冻结协议后的完整矩阵与失败日志 | 数据/实现资格、明确资源和新的运行安排齐备后执行 |
| 论文级扩展 | 按主张补强方法、跨数据集/模型或自然变化验证，形成可复现论文证据 | G1–G3支持后安排；不预先承诺通用插件或特定投稿期限 |

首轮可行性阶段建议按约两周的工作量规划，属于排期建议，不是 GPU 授权或成功承诺；实际排期与剩余任务只更新TASKPLAN。所有阶段复用现有证据入口，新的CPU审计只保存脚本和机器回执，不另建同义计划/总结文档。
