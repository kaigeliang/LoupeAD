# 局部像素不变时，远处画面会不会把特征带偏？

本轮已完成新方向筛选、CPU缓存资格和受控输入准备；用户随后授权执行固定实验，并明确允许在kliang-server现有负载下使用GPU。当前模型runner及执行协议已冻结，结果尚未产生。 当前候选研究 encoder 内的信息混合路径；不是继续 ContextNormal 的外环检索。新颖性和检测有效性均未建立。

## 1. 为什么先研究这一点

`OUR_HYPOTHESIS / UNVERIFIED`：同一块材料没有变化，但 DINO token 混入周围不同内容，可能使该位置远离正常参照；只限制特定远程信息路径，或许能减少这种漂移，同时保留局部差异。

这只是待反证的解释。ContextNormal 的8正常+8异常点位中，Context/Center局部AUROC为0.859/0.969，12个两参照结构均合理点位两者均为1.0；不足以诊断骨干普遍失效。数据、选择和限制固定在[PR #21](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/21)，来源commit `4227522a9b9969bdefe9480aac4b88b89bbb0d36` 的 `research/outputs/context_normal_mechanism_v1/README.md`。这是开发点位检查，不是全图性能或独立确认。

当前分支基于dev `aa863088dcacb7f5e7586ea9ddd0662b7261171f`。ContextNormal完整运行/诊断另在 `33077a45fd029124fe433cc69385ac1b2fd76254`，此处引用其证据，不复制或修改停止版本。

## 2. 候选取舍与最近工作

| 候选 | 本轮判断 | 依据与限制 |
|---|---|---|
| 正常扰动配对→小adapter/子空间 | 暂不作为下一主线 | 本项目[RHPM](../course_p3_rhpm_v1/RUN_CONCLUSION.md) C7、[DPM](../course_p3_dpm_v1/RUN_CONCLUSION.md) 已测试相关机制；ReConPatch已有normal-only线性适配，DVT已有跨视图去噪。重命名不能解决已有反证 |
| 正常概念重建、query适配 | 保留为未来强对照 | Dinomaly已有正常特征重建；ConceptADapt已有few-shot概念重建和query阶段适配。训练量、query更新权限和费用不同，不能直接套成绩 |
| 固定权重，直接干预局部token接收的远处信息 | **优先做机制资格检查** | 已有PL-SCEA直接改冻结骨干attention，不能主张空白；我们先隔离中心像素、网格、位置和局部变化响应，判断是否值得设计方法 |

[文献证据表](literature.json)记录7篇原始来源、版本、实际阅读范围及预算；未复现论文。关键边界：

- [DVT，ECCV 2024](https://arxiv.org/html/2401.02957v2)研究位置伪影与跨视图去噪；其结果不等于证明我们的远处context造成误报。
- [PL-SCEA，2026-09预印本](https://arxiv.org/html/2609.03655v1) §3在冻结RADIOv3末层改token关系；“改眼睛/改attention”本身已有直接先例。
- [DCP-SFR，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Defect_Cue-Preserved_Structural_Feature_Refinement_for_Few-Shot_Anomaly_Detection_CVPR_2026_paper.html) §3.3–3.4/Eq12、14–17用图像/像素/边缘监督，§4.1冻结CLIP和DINOv2。1-shot正常参照不能代表全部训练预算；具体query训练划分仍待澄清。

## 3. 已完成：旧缓存不具备严格同patch对照资格

[CPU回执](cache_geometry_audit.json)只访问原selection中的50张 `candle/normal_fit/clean` RGB：SHA与尺寸50/50通过。全部1284×1168，四角裁块734×667后各自resize至448。

300个跨tile对的**严格同native采样支撑patch对为0**，两轴网格相位同时一致的tile对也为0。原因是裁块平移不是14-pixel token步长在原图中的整数倍；不应对特征插值后称为“同一局部像素”。因此本轮没有计算或解释旧H特征的跨视图差异。

脚本[入口](../../../scripts/research/audit_context_sampling.py)用精确有理数检查采样与裁块滤波支撑；整齐网格、半格偏移、滤波边界和identity四项自检通过。其结论是**缓存不能识别该因果问题**，不是假设已被支持或否定。角色继承selection声明，未重审官方划分；selection不含历史H-view像素hash，未认证旧H特征或视图字节。

## 4. 当前固定输入设计：先分清两个方向的变化

[输入配方](input_recipe.json)只从上述50张fit正常图中，按固定salt+ID的SHA顺序取8张源图和8张不重叠context donor。只用原H的左上窗口；anchor固定token `(16,16)`，不根据图像内容、特征、误报或GT选位置。此选择**不保证anchor在物体前景，也不代表其他类别**。

每张图生成16个输入，共128个PNG。变换先完成一次448预处理，再在像素数组上编辑；此后不resize、不移动中心：

| 因素 | 固定取值 | 要检验什么 |
|---|---|---|
| 远处context | 原图；同类正常donor替换外围；外围×0.85变暗 | 中心没变时的远处信息影响；donor合成并不保证整图正常 |
| 保护区域 | 9×9、17×17 tokens，均以固定anchor为中心 | 接缝距离的诊断控制；同时改变编辑面积，不能声称单独隔离接缝效应 |
| 中心局部编辑 | 无；中央14×14中的2像素宽暗线−32；同patch棋盘±16 | 局部变化响应，不称为真实缺陷，也不把它用于训练 |
| identity sham | 用自身执行恢复操作，输出与原图逐字节相同 | 检查实现；**不能排除拼接OOD** |

5种context×3种局部状态加1个sham=16。每种中心编辑在所有context中完全相同，构成双因素对照；单独降低远处漂移却抹掉局部变化不算成功。回执记录各变换像素改动数量/L1幅度，远处与中心编辑能量不同，不能以响应比值直接宣称远处比缺陷更重要。

[准备脚本](../../../scripts/research/prepare_locality_inputs.py)不加载模型，只校验原RGB、保存/重读PNG并验证同局部编辑下9×9保护区相同。输入及源图都在仓库外；数值回执为 `input_receipt.json`，预览只展示实验输入。

## 5. 固定模型检查及执行协议

保持DINOv2 ViT-S/14冻结、eval、448输入、patch14，原权重预期SHA为 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`，来自冻结crop6 producer。新runner必须另行核验实际权重、第三方源码、预处理及标准前向等价；历史hash不代替实时核验。

只比较三臂，不训练、不扫层数/半径：

1. **原始encoder**。缓存第3/6/9/12 block及最终中心特征。
2. **固定末2层干预**。只对9×9保护岛内的query禁看岛外key，以及CLS/register key；保留QKV、投影、残差、MLP、LayerNorm。不改变位置编码。更早层仍可能已引入远处信息，失败不能否定所有context效应。
3. **全层同样隔离**。用于检查远程路径是否真的被切断；其不变性由构造保证，**不能作为方法收益或备用“胜出臂”**。每层阻断整个岛的入站路径，不能只遮最终中心token。

所有输入的attention mask均固定为r4的9×9岛；r8只改变像素编辑的保护范围，不另换模型mask。因此同一臂的原图和全部context对照共享完全相同计算规则。

这批128输入×3臂=384次448前向；另最多8次全允许mask/原实现parity，共**不超过392次**。训练步0、检测阈值0、参数搜索0。使用kliang-server的一张RTX A6000；并发占用已核查，按用户明确授权共享运行，不中断他人进程。FP32、batch1、数学SDPA、禁TF32、2 CPU线程、GPU进程显存上限20%；1800秒硬预算，不加warmup前向。共享负载下计时不作为独占效率结果。

[执行协议](execution_protocol.json)在模型结果产生前冻结数值容差、读出和候选资格：每一种远处干预的中位漂移至少下降20%；每个context×local组的配对局部响应保留比中位数至少0.9且单源最低0.5；正常来源间平均距离和有效秩至少保留0.9。原始响应≤1e-6时不计算有意义的保留比、不删除该样本，资格为不可辨识。它们是本轮预先选择的工程资格线，不是检测阈值、统计功效保证或课程要求。通过仍只标记机制probe资格。

[runner](../../../scripts/research/run_locality_intervention.py)仅内存修改attention调用，不修改第三方冻结源码。输入与资产哈希、权重加载、patch14/stride14、单CLS/零register、遮罩76464条边和完整前向parity均有检查；原实现对照8张覆盖4个层级全部1024patch。全层隔离与identity容差固定max-abs≤1e-4、unit-L2≤1e-5；参数/缓冲的运行前后哈希必须一致。模型实现检查由当前执行者和独立公式完成，不冒充另一位人员复核；历史agent回执仅认证当时输入设计。

本阶段不做检测器分数或正常bank匹配，先看编码本身：

- 中心token的cosine漂移、范数、逐层变化，按8张来源逐条报告；4种远处变换不能当32个独立样本。
- 局部编辑引起的特征变化，在原context和改变的context下是否保留；报告交互项而非只看两个平均值。
- 8个不同来源中心的两两距离/有效秩，以检查整体坍缩；它们并不保证属于不同语义，不能当分类准确率。
- identity及原实现parity先过工程核验；全层隔离的稳定性先过实现核验。数值容差须在runner实现审查时固定，不能看到干预结果后放宽。

停止/升级规则：

| 观察 | 决策 |
|---|---|
| 原encoder远处漂移仅在重复前向的数值噪声内 | 不优先设计此方向的adapter |
| 只有拼接替换有效，变暗或较大保护区不支持 | 记为合成/边界敏感性，不能解释实际误报；不进入真实性能扩展 |
| 漂移下降同时局部编辑响应及来源间差异一起下降 | 记为一般压缩/坍缩，停止候选 |
| 末2层无效、全层隔离通过 | 仅说明末2层干预不足；不自动扫更早层，不把全层臂改为新方法 |
| 两种context族与两种保护区域方向一致，局部变化响应保留 | 只获得继续设计的机制线索；8张单类样本不构成统计/跨类晋级证据 |

即使正常探针通过，下一门仍是固定方法后的真实小缺陷保留检查：独立选定开发probe、同时计新增FP/FN与定位损失；现有异常样本均按development登记。之后才考虑未经方法选择的新类/新数据验证。不得用这128张合成图声称缺陷召回提高，或声称已有CVPR贡献。

## 6. 与报告的关系及复现

该问题对应Part3的具体鲁棒性失败，骨干权重保持冻结，符合课程允许的研究范围。若最终无收益，受控实验与负结果仍可作为失败分析；当前未改 `report/` 或Overleaf，未承诺替换最终方法。

在仓库根目录用有numpy/Pillow的Python运行，输出路径必须全新：

```sh
python scripts/research/audit_context_sampling.py --selection /path/selection.json --raw-root /path/raw --output /new/cache_geometry_audit.json
python scripts/research/prepare_locality_inputs.py --selection /path/selection.json --raw-root /path/raw --recipe research/outputs/locality_intervention_v1/input_recipe.json --output /new/locality_inputs
```

本轮仅新增具有独立复现用途的两项CPU脚本、机器证据和一个阅读入口；文献子任务的替代协议没有并入执行入口。未删除历史冻结证据、原始缓存或其他任务文件。检查记录见 `review_receipt.json`；科学复核仍需团队成员验收，agent复核不等于人工盲评。
