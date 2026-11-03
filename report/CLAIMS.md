# 课程报告证据与主张边界

2026-11-02；仅整理已有结果，不启动实验。主报告见 `main.tex` / `build/main.pdf`；本表是写作边界，不是重新选择门槛。VERIFIED 指现有产物支持，不能理解为独立人工验收或本轮重跑全部模型。

| 证据与来源 | 可以写 | 不能写 |
|---|---|---|
| [VisA 十二类](../research/outputs/course_p1p2_visa12_v1/evaluation_receipt.json)，[表格复核](generated/verification.json) | 348 类别配置；2162 测试图；AD K1/2/4/8、三参考 seed；native K4 I-AUROC 92.61%、recall 73.00%、macro FPR 6.33% | 只用了 K 张目标正常图（另有校准/AE验证）；三 seed 等于三个独立数据集；全部样本未暴露 |
| [补充验收](../research/outputs/course_p1p2_visa12_v1/closeout/receipt.json) | 新六类 42 oracle、32436 nested 检查、20 模型视觉病例、78 组/624 次 isolated 测时完成 | 新六类 QA 仍未运行；已经人工验收；新旧测时是新鲜统一十二类 benchmark；旧文件字节连续性已确认 |
| [MVTec AD](../research/outputs/course_p1p2_mvtec_ad_v1/closeout/receipt_shared.json) | 补充基线 435 组/58725 预测；195 组/4680 shared 测时；30 模型视觉病例 | 这是 MVTec AD 2；shared 延迟是 isolated；主报告中的失效机制已在第二数据集复现 |
| [Crop / boundary](../research/outputs/p3_crop_boundary_v1/README.md) | HiFusion recall/FPR 87.39/9.61；LoFusion 87.67/9.68；两者 I-AUROC 均97.04；联合门25/72 | 高分证明原始高频细节导致图像收益；72个独立数据集；全十二类可靠提升 |
| 同上边界回退 | translated capsules FPR 16.67→3.33，但 edge GT pixel recall 8.14→5.39；有图像仍报警而边缘GT全失案例 | 少误报等于保住真实缺陷；保留 whole 分量必然保护区域；边缘定位损失只是未裁到GT |
| [ContextNormal](../research/outputs/context_normal_v1/prediction/completion_summary.json) | 固定三新臂输出均等于 HF；无新增收益，原NO_GO保留 | 所有上下文信息无用；相同分数支持优越性 |
| [局部信息干预](../research/outputs/locality_intervention_v1/README.md) | 固定 late2 远处稳定性0/4、合成局部保留10/10 | 工程通过等于真实缺陷检测改进；所有局部模型失败 |
| [参考跨位置覆盖](../research/outputs/reference_spatial_cover_v1/decision.json) | K8 原阈值下恢复69异常报警，同时新增141正常报警；正常也受参考混合影响 | 跨位置混用是缺陷特有机制；原阈值恢复数等于重校准收益 |
| [持续单参考漏检](../research/outputs/reference_persistent_miss_v1/decision.json) | 距离读出正常/异常重叠；cashew/063 GT峰值相对本图突出但跨正常图不够分离 | 所有参考不报警证明骨干未编码缺陷；仅降阈值可免费修复；同图峰值证明缺陷语义 |
| [真实错误与patch干预](../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) | 特定token可以改变固定判定；混合内容对照3图MIXED、6图不足；成对响应未建立超越指定简单对照的增量 | 已证明正常内容主导所有匹配；patch全零空间必然抹除局部缺陷；成对响应是新方法 |
| [跨模型](../research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md) | 已测试融合有部分收益，但类别保护/稳健性未过；互补同时引入正常代价 | 模型互补自动保证可靠集成；把未重校准OR当正式收益 |
| [正常子空间](../research/outputs/course_p3_subspace_v1/README.md) | 有AUROC/FPR/AP收益，但AUPRO保护失败 | 所有指标稳定改进；以平均增益抹掉小区域损失 |
| [同主干辅助读出](../research/outputs/crossworktree_direction_audit_v1/april_transfer_result.json) | 183持续漏检，learned与同CLIP NN GT命中44/45；该配方新增价值未建立 | 同DINO对照差距全部来自所提学习机制；完整APRIL强复现失败 |
| [图像-mask交换](../research/outputs/crossworktree_direction_audit_v1/mask_coupling_result.json) | 同一图片和mask集合下，对应关系有诊断价值；六类均下降 | 真实物理缺陷因果已证；源位置/类型/所有捷径均排除 |
| [正常反例与固定读出](../research/outputs/crossworktree_direction_audit_v1/RESEARCH_RESET.md) | 正常反例强增益3/6；固定随机ReLU、符号残差、局部谱未过各自门槛 | “无新增价值”适用于一切模型/所有参数；多个失败计数构成独立重复证据 |
| [同族迁移收尾](../research/outputs/crossworktree_direction_audit_v1/SAME_FAMILY_CLOSEOUT.md) | 同族异类在等图数下更强；47难例15图像/7GT峰/4联合，全4例为macaroni2；正常池含历史校准 | 产品族本身有独立因果作用；普遍修复共同漏检；GT峰值等于完整分割；这是独立10%部署FPR |
| [四角关联与干预](../research/outputs/crossworktree_direction_audit_v1/corner_intervention_result.json) | 缺陷外RGB可预测标签的关联存在；固定双供图机制未过方向性门槛 | 检测器已被证明依赖四角捷径；VisA整体泄漏；关联就是因果 |
| [DPM](../research/outputs/course_p3_dpm_v1/completion_receipt.json) | S0约束审计失败；真实异常S1/S2/S3未运行 | S0合成结果是真实缺陷成绩；未运行等于负性能 |
| [数据与先例资格](../research/outputs/crossworktree_direction_audit_v1/FACTORIAL_ADMISSION.md) | 标签交叉存在，形态/正常域控制未建立；本次研究准入未通过 | 公共数据永远不可能控制；已证明现有工作完全做过同设计；无新方法因此不能有分析论文 |

失败原因应分四类：①性能/保护门未通过；②效应存在但关键归因未识别；③数据或实现资格不足；④没有独立确认或新颖性证据。不能合并成“这些思路都没有用”。完整既有工作保留在[实验总索引](../research/outputs/README.md)，不将文献排重、工程检查和真实性能实验混计。

报告结论：Part 1/2 基线与 Part 3 已实现尝试、受控消融和失败分析有实证基础。课程不要求发明新模型或击败所有SOTA；不保证评分或验收。补作者信息、人工审阅、demo和外部提交另计。关于研究故事的重新判断见[叙事评估](STORY.md)，不修改任何历史STOP或恢复实验。

研究叙事新增边界：AUPIMO已有逐图低误报定位；IAP/PL已有区域成功定义；CVPR2021 PCT已有negative flips。不能把这些概念称为本项目首创。JOINT四条件的净小区域命中均增加，同时有原区域损失；不能据损失数宣称总体恶化。详见[先例核查](PRIOR_ART.md)与[修订主线](STORY.md)。


研究稿缓存补证边界（2026-11-02）：

- [GT复核](generated/story_asset_audit.json)：75丢失命中中61可解析身份且非原图单像素，另14仍不明确；不能写75个独立缺陷或GT均已人工确认。
- [MVTec原区域复算](generated/cached_alignment_evidence.json)：全15类模板配准对照中，always-output any-hit净+11而>50%覆盖净−5，normal FP新增5/消除4；不能写完整IAP已算、等FPR比较、现代检测器普遍失效或JOINT机制独立复现。
- 该MVTec对照补充跨家族/数据集案例；前表“主机制未在第二数据集复现”的边界仍成立。正文见[analysis.tex](analysis.tex)，不以新增缓存分析重新开放历史候选。


现代矩阵新增边界：AD三组主检验和18组相邻K对照均在any-hit与>50%下净改善，必须报告为对普遍符号反转的反证；AC另一几何操作存在+12/−40的符号反转。不得只挑AC支持叙事。冻结后复算已暴露MVTec不等于独立确认；MPDD现已完成六类独立确认与机制补证，详见STORY§12；不能把它说成VisA原干预的直接复现。见[实验入口](../research/outputs/modern_confirmation_v1/README.md)。

设计认识更新见STORY§11：嵌套最近邻扩库的单调性及分数/阈值余量分解是有条件的代数事实，不是新算法或已验证的新颖定理。该历史状态已由下文MPDD完成记录取代。Hi/Lo与固定地图控制支持分阶段验收要求，不支持已经实现了更优的分阶段系统。不得把阈值移动解释成AUROC提升原因。

MPDD完成边界：三个seed的always-output充分覆盖净增均稳健；个别校准敏感退步不等于地图证据被不可逆破坏。丢掉正常011虽消除该例8次退步，却增加正常空间误报，不能叫无代价修复。预设空间集中度预测器只有一个稳定类/seed单元，未通过跨类门槛；不支持新预测方法或安全更新策略。


## MVTec缓存与直接先例复核结论

本轮完成26配置/15类/22对照的52,650张地图CPU回放，无新模型推理或训练。主对照Half净增192/331/273的单次校准删除范围为[159,220]/[309,349]/[219,313]；46次名义损失中24次始终损失。18组相邻扩库只有17组在该敏感性检查中始终保持Half净增，native seed43 K4→8可从+11变成−6。因此旧“18组改善”只限名义校准集。188/390类配置存在报警数不变而未门控正常正像素增加。

全矩阵、空间成本反例与限制见[缓存审计](../research/outputs/modern_confirmation_v1/MVTEC_CALIBRATION_AUDIT.md)。MVTec已暴露，不能叫新独立确认；删除校准图不是可部署的GT选阈值方案；重复seed/配置不能当独立样本。直接先例已覆盖小样本校准不稳定与图像/空间成本分离，结论为**未建立超出已有校准知识的新设计规律**。不将该线索包装成已成立的CVPR主贡献，不再自动启动新实验或候选搜索。
