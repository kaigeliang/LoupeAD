# 从课程报告到 CVPR：研究路线与首轮可行性检查

范围依据：2026-10-24 用户要求在满足课程报告的基础上向 CVPR 发展，并确认开始。本文维护目标、研究问题、证据要求与推进条件；实际进度、负责人、分支和下一步只维护在 [TASKPLAN](../TASKPLAN.md)。课程原要求见 [COURSE_REQUIREMENTS](COURSE_REQUIREMENTS.md)，所有既有实验从[结果索引](../research/outputs/README.md)进入。

本轮先交付路线、文献重叠核查与既有分数的 CPU 复算。CVPR 是研究目标，不是已形成的贡献或录用承诺；尚未选定投稿年份。新方法实验仍须单独冻结协议与资源安排，本文不启动 GPU、恢复已停止路线或执行外部提交。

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

**仍缺的文献覆盖：** 上表不足以认证“normal-only calibration under distribution shift”的新颖性。后续先补此主题原论文与具体假设，再决定是否立项；[RoDA（arXiv:2503.14910）](https://arxiv.org/abs/2503.14910)仅为UniVAD v2引用指向的待读线索，本轮未核读。attention、confidence weighting、score fusion、boundary construction与统计校准分别登记；必须核对独立正常校准集、阈值规则、测试冻结与shift后的误报，才能评价H-calibration。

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

### 5.3 后续机制实验的设计约束

- 首轮只在已暴露development上做机制辨别，先支持一个主解释；不直接启动十二类×多模型×多候选的搜索。
- 已有whole/AD-P、A及Hi/Lo是必要强对照。需要新编码的同预算全图与fixed/moving factorial保持 `PLANNED / NOT_RUN`，不能由旧score拼接冒充新预测。
- 固定K4、seeds17/29/43、backbone/权重、参考与normal-fit/threshold IDs、地图读出、平滑与评价；使用[共同协议](P3_VISA12_COMPARISON_PROTOCOL.md)的预算与主指标。成本对照先明确token/视图数和实测时延，未匹配前不宣称同预算。
- moving规则必须先通过真实正常coverage与坐标定义检查；全grid clamp可能取消移动，逐窗clamp/padding会改变方法。固定完整规则、退化/拒绝与回退条件后再生成新预测。
- Hi/Lo与fixed/moving之间的插值、可见内容、边界及参考构造可能仍有混杂。保存变换映射；共同可见区域诊断与完整端到端结果分开报告，不能删掉难例来制造“因果隔离”。
- ground-truth只用于冻结预测后的评价与既有development机制分析；不能用于推理时选crop、设阈值或挑reference。synthetic shift不是自然域迁移的替代证据。

### 5.4 冻结前必须填齐的字段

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
