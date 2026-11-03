# 实验结果索引

这是已完成实验及明确延后方案的唯一总索引。研究代码与目录用途见[研究目录](../README.md)。当前任务、分支与 PR 见 [TASKPLAN](../../TASKPLAN.md)；本页不维护第二份待办。每轮先读表中的一个入口，详细数值、源码/数据回执与复现附件从该轮记录按需查阅。

| 实验 | 结论边界 | 单一阅读入口 |
|---|---|---|
| 简单双层补检互斥余集验证 | COMPLETE_VERIFIED / PASS_BINARY_COUNTS_ONLY：182历史暴露余集×3参考，FN102→94、FP7不变；8救回/6图均cashew，7次GT格支持、1次背景峰/边界非GT。33,397独立检查通过，不称未见confirmation | [结果、全部变化图与复现](two_layer_disjoint_v1/README.md) |
| 闭合峰补检小试 | C2PR NO_GO：FN51→43但FP4→7；简单双层对照FN42/FP4，仅开发线索，9次救回中3次由非GT背景峰支持；零新encoder/NN | [方法、对照与结果](closed_peak_rescue_v1/README.md) |
| 失败逐图与正常对照 | COMPLETE：128 query＋40cal正常＋24参考；官方22张曾漏检、2张曾误报。区分局部证据未报警、正常热点混淆、阈值翻转与弱响应；零新模型调用 | [逐图浏览与结论](per_image_failure_v1/README.md) |
| 渐进判定可行性 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：32图、零判定变化、19早退，但检索48.28ms对完整GPU3.04ms；正常图完整评价。26新forward、6,609独立检查通过；未满足速度门，停止固定配方 | [结果与复现](progressive_decision_v1/README.md) |
| 固定正常上下文编码小试 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：FP64内部修正使六组重排差0，完整检测候选AUROC72.12%、PixelAP2.86%、FP31/FN103；官方96.18%/46.84%/FP4/FN51。四保护线全失败，延迟为官方3.65倍；保留数值诊断和方法负结果 | [修正、结果与复现](normal_context_v1/README.md) |
| Δ-Memory尺度/聚合九臂小试 | COMPLETE_VERIFIED / SMALL_POINT_GAIN_UNCONFIRMED：严格K参考拟合、零新增图像/编码；主候选96.3216%，较原版+0.0488pp，FP4/192不变、FN47→46；五项99%区间跨零，同设定Q及双层平均点值更高。216项像素敏感度无flag，保留类别/召回/定位取舍 | [结果与复现入口](delta_memory_settings_v1/README.md) |
| Δ-Memory五臂两类小试 | COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED：同128测试图K4×3参考组，零新编码；Δ融合AUROC96.27%，官方96.18%、独立平均97.12%、固定Q96.13%，四调整区间跨零；正常FP同官方4/192，FN51→47。保留误报/漏检取舍及1项纯Δ像素AP数值flag，固定配方不晋级 | [结果与复现入口](delta_memory_pilot_v1/README.md) |
| BNM五臂两类小试 | COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED：128原图、K4、3参考seed；BNM Image AUROC95.30%，低于官方96.18%及独立平均97.12%，对独立平均的调整后区间全负；正常FP10对官方4（各192重复seed判断），当前配方不晋级 | [结果与复现入口](bnm_pilot_v1/README.md) |
| 经典 MVTec AD P1/P2 | 15类435组、58,725预测完成数值审核及30例模型视觉检查；共享效率195组/4,680计时通过，修订标准下基线收尾完成；原独占NOT_RUN保留，人工验收/提交另计 | [结果与收尾入口](course_p1p2_mvtec_ad_v1/README.md) |
| 正常H/L×检索容量与同特征评分对照 | 原12臂21,600行/216组、6头对照129,600行/1,296组及独立审核完成；固定评分适配未消除正常排序残差，未建立检测收益或研究GO | [研究路线§5.2.3](../../docs/RESEARCH_SCOPE.md#523-同特征强简单对照与两个研究关口) |
| 64图局部响应与命中保护 | 12描述/3,456固定方向AUC及88例图册完成；pixel-supported减少163次FP、新增188次FN（100次small），NO_GO；已报告像素命中不变 | [研究路线§5.2.5](../../docs/RESEARCH_SCOPE.md#525-局部高响应与已命中小缺陷保护) |
| ContextNormal四臂预测评价 | COMPLETE / NO_GO：46080决策与59826匹配记录；三新臂均等于HF，0减少FP、0新增小缺陷FN。407 FP中仅48可进入支持判断，无观察满足全部witness支持；bootstrap差值区间[0,0]，机制未建立 | [研究路线§5.2.6](../../docs/RESEARCH_SCOPE.md#526-新候选用正常对应区域验证报警) |
| ContextNormal局部机制诊断 | 固定16点；结构对应更合理，但额外区分收益未建立，干净外环不足；development诊断，非独立确认 | [机制检查](context_normal_mechanism_v1/README.md) |
| 局部信息路径检查 | 392次前向与工程检查完成；末两层候选NO_GO（远处稳定性0/4、合成局部保留10/10）；无真实缺陷性能结论 | [实验入口](locality_intervention_v1/README.md) |
| 排序与真实错误及小缺陷保护 | 六类Hi/Lo逐图桥接及HF top-only独立核验；top-only五门槛全失败，保留新增FP/FN与组件损失 | [研究路线§5.2.4](../../docs/RESEARCH_SCOPE.md#524-排序与真实错误及小缺陷保护) |
| P1/P2 十二类矩阵 | 348 class-config及补充新六类数值/案例核验；具体效率验收见入口，不代表课程提交 | [结果入口](course_p1p2_visa12_v1/README.md) |
| P1/P2 六类 D033 | 完成基线及报告素材；不代表十二类或课程提交完成 | [验收与报告入口](course_p1p2/REPORT_READY.md) |
| EA_split校准及读出研究线收尾 | 保留EA50/EA203收益与对照；亮度校正、JOINT203未晋级，全部失败和适用边界保留 | [统一收尾入口](course_p3_ea_closeout_v1/README.md) |
| 原图裁块与边界/前景研究 | server-v2 B1及moving v2均NO_GO；逐图归因后单一static回退修复局部定位，但检出/误报保护失败：MECHANISM_ONLY_NO_GO；R证据不足，均仅development | [本轮入口](p3_crop_boundary_v1/README.md) |

<details>
<summary>已结束实验与延后方案（含完整负结果，按需展开）</summary>

| 实验 | 结论边界 | 单一阅读入口 |
|---|---|---|
| 读出融合 D035 | 完成，未达到全部目标 | [结果](course_p3_readout_v1/README.md) |
| 正常热点校正 D037 | 完成，按门槛停止 | [结果](course_p3_hotspot_v1/README.md) |
| 跨模型融合 D040 | 分类有收益，稳健性/类别保护未通过 | [结论](course_p3_crossmodel_v1/RUN_CONCLUSION.md) |
| 后续方向诊断 D041 | 诊断完成，不是新候选效果 | [诊断](p3_direction_d041/README.md) |
| A–F 筛选 D043 | A 改善检出/定位，但有误报和成本代价 | [结论](course_p3_af_v1/RUN_CONCLUSION.md) |
| RHPM D046 | COMPLETE_VERIFIED / NO_GO；S2/S3 未运行 | [结论](course_p3_rhpm_v1/RUN_CONCLUSION.md) |
| RDR D048 | COMPLETE_VERIFIED / NO_GO；S2/S3 未运行 | [结论](course_p3_rdr_v1/RUN_CONCLUSION.md) |
| DPM D050 | S0 诊断完成 / NO_GO；谱约束审计 FAIL，S1/S2/S3 未运行；无真实 AUROC/Pixel AP 结论 | [结论、成本与限制](course_p3_dpm_v1/RUN_CONCLUSION.md) |
| AnyUp D027 pilot | 当前接法开发集 NO_GO，不泛化为所有上采样 | [结果](ad_upsampling_d027/README.md) |

</details>


## 已合入的准备材料（非实验结果）

| 内容 | 边界 | 单一阅读入口 |
|---|---|---|
| DINOv2/V3受控比较准备与V2对照 | V2推理和产物复核完成；V3未获权/未运行，双臂比较未完成，无V3收益结论 | [部分完成与冻结协议](backbone_real_defects_v1/README.md) |
| VisA 十二类 P3 共同协议（PR #1） | 历史表格审计完成；数据接口、候选与执行条件待冻结 | [共同协议](../../docs/P3_VISA12_COMPARISON_PROTOCOL.md) |
| 参考稳定性与小缺陷研究（PR #2） | 初始旧分数/文献诊断；后续六类裁块见上表，十二类P3仍未运行 | [研究入口](../../docs/P3_REFERENCE_SMALL_DEFECTS_REVIEW.md) |
| VisA 十二类数据审计（PR #3） | CPU完整性、角色预算及历史暴露核验；无新模型结果，不认证近重复或独立holdout | [数据审计](../course/visa12_v1/README.md) |

<details>
<summary>复现附件：仅在重跑或核验时展开</summary>

历史文件被脚本、manifest 或哈希链引用，保持原路径和字节；设计时的 NOT_RUN、旧权限和旧分支名按当时阶段解释，不能覆盖结果回执和当前授权。

| 实验 | 复现入口 |
|---|---|
| P1/P2 | [复现](../../docs/COURSE_REPRODUCTION.md) |
| 读出融合 | [冻结方案](../../docs/P3_IMPROVEMENT_PLAN.md) |
| 热点校正 | [复现](../../docs/P3_HOTSPOT_REPRODUCTION.md) |
| 跨模型 | [执行约定](../../docs/P3_CROSS_MODEL_EXECUTION.md) |
| A–F | [复现](../../docs/P3_AF_REPRODUCTION.md) |
| RHPM | [复现](../../docs/P3_RHPM_REPRODUCTION.md) |
| RDR | [复现](../../docs/P3_RDR_REPRODUCTION.md) |
| DPM | [复现](../../docs/P3_DPM_REPRODUCTION.md) |

</details>

<details>
<summary>文献、早期准备与历史追溯</summary>

- 文献（`literature_review/`）：[基础综述](literature_review/README.md)、[扩展综述](literature_review/extended_review.md)、[证据台账](literature_review/evidence_ledger.csv)、[来源/阅读范围](literature_review/source_manifest.json)。来源核对不等于独立模型复现。
- 课程：[原件核验](course_source_audit.md)；早期 [共同诊断框架](../../docs/COMMON_DIAGNOSIS.md) 仅供理解研究背景。
- 历史准备：[P1 CPU](p1_cpu_prep/README.md)、[空间接口](spatial_cpu_prep/README.md)、[三模型 CPU](three_model_cpu_prep/README.md)；不能把准备完成当成完整实验完成。
- 设计证据：`p3_design_20261022/` 是 D034 读出/正常划分的冻结依据；`p3_crossmodel_design_20261022/` 是 [D039 交叉统计](p3_crossmodel_design_20261022/README.md)，后续结果见 D040；`p3_direction_d041/` 的延后预算与诊断见上表，不作为当前执行计划。
- 协议/研究附件：`p3_visa12_protocol/` 的证据审计从共同协议进入；`reference_small_defects_review/` 的结构化诊断从研究综述进入，均不是新模型效果。
- 发布/整合历史：[D035 发布回执](p3_delivery_20261022/receipt.json)、[课程计划整合回执](integration_20261022.json)；其中旧分支及“尚无结果”只描述当时状态。
- 受保护写作：`writing_20261020/` 是本地未跟踪的来源稿，不随独立 checkout 分发；论文当前安排只看 TASKPLAN。
- 早期文献目录中的 `direction_selection.md`、`beyond_af_20261023.md`、`p3_novelty_20261023.md` 保留当时假设与来源；后续实验结果优先，不依据“当前方向”旧标题重启。
- [早期研究归档](../archive/20261021-before-course-review/README.md)、[入口整理前快照](../archive/20261023-doc-navigation/README.md)。旧执行安排不作为当前待办。

</details>
