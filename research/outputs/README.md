# 实验结果索引

这是已完成实验及明确延后方案的唯一总索引。研究代码与目录用途见[研究目录](../README.md)。当前任务、分支与 PR 见 [TASKPLAN](../../TASKPLAN.md)；本页不维护第二份待办。每轮先读表中的一个入口，详细数值、源码/数据回执与复现附件从该轮记录按需查阅。

| 实验 | 结论边界 | 单一阅读入口 |
|---|---|---|
| P1/P2 十二类矩阵 | 348 class-config及补充新六类数值/案例核验；具体效率验收见入口，不代表课程提交 | [结果入口](course_p1p2_visa12_v1/README.md) |
| P1/P2 六类 D033 | 完成基线及报告素材；不代表十二类或课程提交完成 | [验收与报告入口](course_p1p2/REPORT_READY.md) |
| 分类/定位解耦系统 | EA_split四条件macro相对AD-P改善，但类别保护与独立确认未通过；空间收益继承Amulti，工程组合非新机制 | [本轮入口](course_p3_subspace_v1/README.md) |
| JOINT203联合正常校准 | bright整体点估计改善，但capsules四条件召回及小缺陷逐图保护失败，不替换EA203 | [结果入口](course_p3_joint_calibration_v1/README.md) |
| 跨类别global/local机制诊断 | max分支切换及正常通道分歧跨类别存在；支持进一步检验联合正常校准，尚无新改进效果 | [诊断入口](course_p3_ea_mechanism_v1/README.md) |
| fit50配对正常亮度探针 | 六类均未通过固定线性校正的双方向/三seed门槛；candle bright改善但dim恶化，未评价新方案Recall | [结果入口](course_p3_brightness_probe_v1/README.md) |
| EA203亮度与阈值退化诊断 | candle双专家漂移叠加阈值下降；fryum正常高尾推高阈值；简单原图亮度校正证据不足，未生成新候选 | [诊断入口](course_p3_ea_calibration_v1/regression_diagnosis01/README.md) |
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
| EA_split 203-normal校准 | capsules召回恢复、clean/dim整体正向；bright误报与类别保护未通过，不全面替代EA50 | [本轮入口](course_p3_ea_calibration_v1/README.md) |
| AnyUp D027 pilot | 当前接法开发集 NO_GO，不泛化为所有上采样 | [结果](ad_upsampling_d027/README.md) |

</details>

## 已合入的准备材料（非实验结果）

| 内容 | 边界 | 单一阅读入口 |
|---|---|---|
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
