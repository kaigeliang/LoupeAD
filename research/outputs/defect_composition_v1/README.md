# 缺陷共存时的证据干扰：必要性筛查

状态：**COMPLETE / VERIFIED / NO_GO**。用户于2026-10-29要求继续寻找报告内的CVPR候选并先验证。本轮已完成360次CPU forward（59.76秒）及独立审核；支持条件全部通过，但原生缺陷没有出现预设的大幅证据下降或local-hit丢失，停止当前组合训练动机。没有建立可作为CVPR主线的方法贡献。

## 本轮结果

源码与协议先冻结于 `a5d97aa` 再运行；[运行回执](run/receipt.json)、[原日志](run.log)、[原生逐图结果](run/native.csv)、[合成四路结果](run/synthetic.csv)、[完整汇总](run/summary.json)保留。24原生异常全部几何有效并符合可检性资格，24合成背景的A增量也全部达到资格要求；normal-source 19/24低于B诊断阈值。本轮不是样本/信号不足导致的停止。

| 原生A保持像素不变，远端加入B | 下降≥10%的病例 | 新增local-hit丢失 | 观测到的最大下降 |
|---|---:|---:|---:|
| Checker主要干预 | 0/24 | 0 | 3.65% |
| Noise另一编辑族 | 0/24 | 0 | 5.97% |
| Normal-source粘贴 | 0/24 | 0 | 7.98% |

`OUR_EXPERIMENT / VERIFIED`：合成checker的encoder gap为 **1.834%**，原图分层bootstrap95% CI **[0.490%,3.194%]**，低于事前5%门槛；固定参考锚点后仍为1.925%。这说明小幅非加性并非全由最近邻切换造成，但不能归因到注意力竞争。更关键的是，合成A的实际分数平均**上升1.507%**；相对feature-additive预测较低，不等于相对single-A受损。合成四路score交互均值为+0.000734，也没有建立实用的压制方向。

类别差异完整保留：checker gap在candle/chewinggum为9.40%/7.34%，cashew为0.79%，其他三类为负。原生下降相对明显的却是capsules，且其normal-source平均下降高于checker。因此不挑两个正类继续训练，也不把一般的远端上下文作用改写成缺陷特异性。

原生阈值只是描述性local-hit读数，不是正式图像漏检/FPR结果；24例是固定排序的小型development样本，不代表所有弱小缺陷。零事件产生的样本内bootstrap `[0,0]` 不证明总体等效或绝对安全。当前证据支持保留“小幅、类别依赖的非加性”观察，**不支持启动组合adapter或扩本版本矩阵**。

[独立审计](run/audit.json)通过2046项检查：全部102个缓存、144个输入文件、权重/源码/冻结commit及结果哈希通过；48校准scoremap复算阈值差0；每类首synthetic与首valid native共12例，以独立float64全bank读数复算A/B区域、fixed anchor、additive null和GT权重，最大raw score差4.62e-7、比率差3.16e-6；全CSV门槛与bootstrap一致。审计用时3.06秒、零模型forward；并未独立重编码整个矩阵。此为独立AI实现审核，非人工验收。

## 候选与查新边界

课程对应 [P3 Robustness & Reliable Decisions](../../../docs/COURSE_REQUIREMENTS.md)：仍使用少量正常参考、单张RGB输入、图像/局部异常证据；不改变报告的P1/P2任务。若机制值得继续，后续才考虑通过组合一致性约束学习一个小型缺陷表征；本轮不实现或训练该模块。

`AUTHOR_RESULT / AUTHOR_LIMITATION` 与 `OUR_HYPOTHESIS` 分开：

| 原始近邻 | 已有覆盖 | 本轮不能冒认的新意 |
|---|---|---|
| [Industrial Anomaly Detection Focusing on Individual Anomalies，SI2024](https://www.robot.t.u-tokyo.ac.jp/~yamashita/paper/E/E495Final.pdf) | 多异常图中CLIP可能偏重显著异常；用指定区域mask及AlphaCLIP微调分别识别 | “大缺陷掩盖小缺陷”不是首次发现 |
| [MultiADS，ICCV2025](https://www.openaccess.thecvf.com/content/ICCV2025/papers/Sadikaj_MultiADS_Defect-aware_Supervision_for_Multi-type_Anomaly_Detection_and_Segmentation_in_ICCV_2025_paper.pdf) | 缺陷类型监督下的多类型异常识别/分割 | 多缺陷能力本身不是空白 |
| [DCP-SFR，CVPR2026](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Defect_Cue-Preserved_Structural_Feature_Refinement_for_Few-Shot_Anomaly_Detection_CVPR_2026_paper.html) | few-shot缺陷线索保留、特征与注意力调整 | 仅称“保护弱缺陷”不构成差异 |
| [PG-ACD，2026](https://doi.org/10.1016/j.asoc.2026.116078) | 远程背景传播对ViT异常表征的影响 | 限制远程注意力/增加局部裁剪不能直接作为新贡献 |

查新范围为上述问题/方法相关部分及2025–2026直接近邻检索，并非穷尽全文综述。尚未找到完全相同的固定bank、原生A像素不变、四路交互加特征可加性零假设设计；这只是候选差异，不是新颖性证明。已排除匹配容量约束、跨层一致性和简单Jacobian描述符等差异不足的候选。

`OUR_HYPOTHESIS`：空间分离、不会相互修复的材料缺陷可能存在表征交互。逻辑异常可能被第二处修改修复，因此不主张普遍的集合单调性。上一轮光照校正STOP及既有注意力局部化/探针等负结果保持不变，本轮不是重启其参数搜索。

## 冻结协议

完整参数与判定见 [protocol.json](protocol.json)，输入身份见 [input_manifest.json](input_manifest.json)。所有120张源图均为已暴露development：24 reference（每类K4、seed17）、24正常合成背景、48正常校准（每类8）、24原生异常（每类排序前4）。ID及字节跨角色不重合；物理采集组独立性未知。正常背景不是其自身的参考。

单一冻结DINOv2 ViT-S/14，448平方RGB、float32，正常bank4096token；关闭旋转增强、query mask、PCA、image gate、平滑及按图归一化。该受控K4读出用于机制筛查，不是完整官方AnomalyDINO或报告基线的再现。原生GT只用于这项特权诊断的区域定位、保护及读数，不能作为部署方法。

每张正常背景生成 `x0,xA`，并对 checker、noise、normal_source 三种B分别生成 `xB,xAB`，共8次前向。A为对齐patch网格的28²色差，B为远隔至少56像素的56²编辑；位置只由原图RGB标准差从4个固定候选中选定。原生异常只保持真实A，增加三个远端B；GT膨胀保护后没有可用位置的图记invalid，不替换。**normal_source粘贴不保证语义正常，也没有匹配能量/频谱；noise同样不是良性变化的证明。**

同时记录原始局部score是否下降、正常校准阈值处local hit是否消失、四路score交互及feature方向响应。关键零假设先在额外L2前构造 `Fadd=FA+FB−F0`，再用完全相同的1NN/固定锚点读出；这避免将距离曲率或最近邻切换误称为编码器竞争。固定锚点由single-A图确定，所有变体共用。合成A的4个token取均值，原生A按GT像素占token面积加权；不按分数挑A区域。

## 事前投入门槛

本轮只筛明显且有实际local-hit影响的干扰，不是CVPR录用或baseline替换标准。支持不足记 `INCONCLUSIVE`；有支持但联合效应未达标记 `NO_GO`；工程错误记 `INVALID`，不拿失败资格当科学负结果。

- 至少18张原生图几何有效，至少12张原生A原本hit且checker B达到诊断阈值，覆盖至少4类；同一eligible图用于所有B比较。normal_source在至少半数eligible图中低于B诊断阈值，但这仍不是语义正常证明。
- 至少18正常背景的single-A增量≥.005；以这些原图评价合成交互，避免近零分母。
- 原生checker条件下，class-macro的“局部score下降≥10%”比例至少20%，且至少3次原有local hit消失；相对normal_source的配对发生率增加≥10个百分点，原图分层bootstrap95%区间下界>0。
- 合成checker的编码器额外压制 `mean((score_add−score_AB)/score_A)` ≥.05，区间下界>0，且至少3类均值为正。完整呈现noise、固定锚点、feature projection与编辑能量。

Bootstrap固定2000次、seed20261029，以原图为单位在类别内配对重采样并宏平均；不把token/变体当独立样本。即使所有门槛通过，也只支持 `SUPPORT_NATIVE_A_REMOTE_SYNTHETIC_B_INTERFERENCE`；缺陷特异性、真实双缺陷泛化、方法收益和新颖性仍未建立。后续组合训练必须对照相同图像/adapter的普通监督，不能将多缺陷增强当机制贡献。

## 工程与复现

[工程预检](preflight.json)保留原始MPS失败：本地PyTorch2.5.1不支持所需bicubic插值；同一权重CPU已完成程序生成梯度图的forward（0.123s），主实验因此在读取科学样本前选择CPU，不启用隐式fallback、不改容差。预检记录1次成功CPU和1次失败MPS尝试，旧core哈希对应后来纯位置选择API修订前版本；模型loader未改。

主实验上限360次CPU forward、1800秒（每次forward前及readout/cache结束后检查），包含24reference+48calibration+24×8synthetic+24×4native；本次实际360次、59.76秒、无invalid原生图。总体尝试计362次（含1次成功CPU预检和1次失败MPS尝试），0训练/0GPU；特征缓存543MiB保留于本工作树ignored的 `runs/defect_composition_v1/`，没有提交数据图/权重/特征。核心20项合成测试通过；干净项目CPU CI合计 **161 passed、7 skipped**，来源/链接与保存分数审计通过，[完整CI日志](validation.log)保留。临时CI环境及重复日志清理，科学缓存与原MPS失败回执保留。

```bash
python -m pytest -q tests/test_defect_composition.py
python scripts/research/run_defect_composition.py \
  --asset-root /path/to/existing/project-assets \
  --archive /path/to/VisA_20220922.tar \
  --run-dir research/outputs/defect_composition_v1/run \
  --cache-dir runs/defect_composition_v1
python scripts/research/evaluate_defect_composition.py \
  --run-dir research/outputs/defect_composition_v1/run
```

[独立审核程序](../../../scripts/research/audit_defect_composition.py)的复现参数见 `--help`，保存执行命令见审计回执。全部结果遵循各自源码/协议哈希，不覆写原运行或评价输出。

所有输出拒绝覆盖。报告正文、Overleaf、既有实验均不修改；该版本失败后不调整编辑强度、位置、阈值或样本来挽救结果。
