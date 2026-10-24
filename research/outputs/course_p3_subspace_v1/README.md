# 正常子空间与1NN互补：受控缓存筛选

用户要求继续寻找有效改进后，重新核对未实际测试的机制。裁块回退修复局部定位却未守住检出保护；本轮转向正常特征分布建模，历史失败不改判。当前状态只维护 [TASKPLAN](../../../TASKPLAN.md)。

主候选 **PCA_NN** 将正常PCA重建残差与原1NN地图按正常fit IQR等权融合；预定次候选 **PCA99** 使用残差单路；**Random_NN** 用同维度随机子空间作反证控制。99%解释方差来自[官方参数](https://raw.githubusercontent.com/CLendering/SubspaceAD/main/src/subspacead/config.py)，不在测试集挑rank。机制来源为[SubspaceAD](https://arxiv.org/html/2602.23013v1)；本轮S/14末层、448、8旋转、单位特征和query mask均沿用项目，不能称官方G骨干/多层/672/30旋转复现。阅读范围与备选淘汰理由见[来源记录](source_review.json)。

[冻结协议](plan.json)规定：原六类、K4、seeds17/29/43，先跑clean完整筛选；K4与50fit/50threshold身份不变。PCA只拟合K4 reference特征，fit正常图仅用于尺度/读出，另50张取第49顺位阈值；没有异常训练、测试阈值搜索或额外正常信息。所有新臂先导出分数并封存，再统一打开GT。沿用相同query mask与postprocessing，重新核验AD_P/Amulti控制数值。

进入鲁棒性阶段要求相对AD_P的clean图像排序、Recall/FPR、PixelAP/AUPRO5和联合命中共同守住，并且PixelAP/联合命中不劣于Amulti；完整输出每类每seed和配对FP/FN，随机控制同样好时不能宣称PCA机制成立。近似像素差不足以判断时不晋级。筛选只是development资格，不是稳健成功或新类别确认；即使通过，也先冻结后续四条件验证，不直接扩十二类。

运行在kgliang-server独立checkout，复用原AF认证特征和bank，CPU2线程、各阶段1小时上限。GPU当前由其他用户占用，本轮零encoder forward。PCA单路可降低bank存储，但混合臂仍需要原1NN bank；缓存评分时间不代表完整部署延迟。

复现依次运行 `scripts/normal_subspace/produce.py --cache <AF缓存> --out <新目录>`，再运行 `evaluate.py --scores <封存目录> --evaluation <原crop6评价资产> --out <新评价目录>`；不覆盖旧输出。原始native数组/模型留服务器，只收集可移植分数、指标、来源与回执。

## 分类/定位解耦：已发现的整体正向候选

在PCA筛选独立进行时，另行冻结并核验一个**工程组合 EA_split**：[协议](../course_p3_decoupled_v1/plan.json)保持D040/D043 E-mean图像分数及阈值不变，地图与像素阈值使用Amulti。它组合两个已知强对照，不重新拟合或选权重，不宣称新的独立机制。完整六类×3seed×4条件重放后，[结果回执](../course_p3_decoupled_v1/receipt.json)的四条件macro筛选均通过。

下表为六类等权macro；FP/FN和联合TP为三seed的重复判断合计，并非独立图像扩样。箭头为AD-P→EA_split；PixelAP/AUPRO为**独立定位**，地图保持Amulti，不能冒充端到端像素指标。

| 条件 | Recall %↑ | FPR %↓ | Pixel AP %↑ | AUPRO5 %↑ | FP / FN | 判出且命中GT的联合TP↑ |
|---|---|---|---|---|---|---|
| clean | 79.611→82.722 | 5.407→4.167 | 48.650→53.111 | 81.669→84.697 | 57/367→45/311 | 1318→1335 |
| dim | 79.444→82.111 | 5.148→3.167 | 48.625→53.145 | 81.387→84.329 | 53/370→33/322 | 1314→1328 |
| bright | 77.833→79.556 | 6.185→5.333 | 46.269→51.006 | 77.735→80.877 | 70/399→70/368 | 1250→1282 |
| shift | 79.944→83.667 | 6.352→4.444 | 48.809→53.470 | 81.223→84.435 | 68/361→50/294 | 1321→1354 |

clean Image AUROC由96.025%升到97.209%；四条件AUROC/AP均高于AD-P。图像层面收益完全来自既有E-mean，空间层面收益完全来自既有Amulti；新核验的关键是两者组合后的联合TP，相对原E-mean clean的1254增至1335，也高于AD-P的1318。**仍低于Amulti的1411**，不能声称保留A全部检出/联合收益。该组合的CPU重放不增加模型forward，实际部署仍要AC+DINO448/672，成本高于单DINO，尚无新鲜组合延迟测量。

[独立审核](../course_p3_decoupled_v1/audit_receipt.json)从冻结逐图分数、阈值与原组件记录重建648项图像/联合指标，误差0；原Amulti联合TP的72个配置身份控制通过。保留[11,520条配对判断](../course_p3_decoupled_v1/paired_images.csv)、[计数汇总](../course_p3_decoupled_v1/paired_totals.csv)及[每类/seed保护表](../course_p3_decoupled_v1/class_protection.csv)。

**正向证据和限制分开。** 2000次按类、正常/异常分层的原图配对bootstrap，共享三个seed与四条件抽样；clean Recall差+3.111pp，条件95%区间[+0.610,+5.611]pp。dim/shift的Recall区间也在0以上；bright跨0。四条件FPR差及联合命中率差的区间均跨0，不能称已统计确认降低误报或提高联合命中。source group未知，仅按图像聚类；区间不覆盖方法开发选择或新类别总体。

72个class×seed×condition配置中，23个Recall退化，8个FPR退化超过2pp；最差capsules/seed17/bright Recall −18pp（clean −17pp）。因此当前身份为**MACRO_SYSTEM_CANDIDATE：有整体正向效果、但类别保护不完整**，尚未通过十二类共同协议，不重新判定D040旧主候选成功。下一研究重点应先定位这些类别的正常校准尾部，并检查同有效尾概率的更多独立正常校准能否缓解；不能按测试结果给capsules手调阈值或切换专家。已有D041扩量方案仅供下一步审阅，本轮没有执行新正常图encoder。

![整体收益与不确定性](../course_p3_decoupled_v1/comparison.png)

图已由模型视觉复查：零线/误差条可见、数值方向一致、类别退化边界完整显示；不等于人工验收。复算脚本为 `scripts/normal_subspace/decoupled.py`（要求新输出目录以保护本轮结果）及 `audit_decoupled.py`；前者以原始记录重组身份，后者使用独立sklearn图像指标与按图像聚类的bootstrap。冻结分数与像素结果均未修改。
