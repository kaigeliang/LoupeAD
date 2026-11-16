# 实验结果索引

- [HiFusion 上下文参考选择结构小试](hifusion_context_route_v1/README.md)：三类×三seed，clean AUROC/同FPR召回97.53/88.78%高于两主对照；shift96.08/81.67%，召回低于受控baseline83.56%，也弱于细节路由消融，未证明大视野结构收益。含完整Subspace位移对照及独立数值审核。

- [HiFusion context-halo 小试](hifusion_context_halo_v1/README.md)：三类×三seed完成，独立标量审计PASS；位移FPR 30.11→8.74/8.00%，Recall89.56→85.22/85.11%，clean召回与定位退化，原联合门NO_GO；追加等FPR诊断显示位移有条件召回收益，尚非普遍或部署改善。
- [HiFusion 正常位置上界修正：VisA12 对照](hifusion_normal_prior_v1/README.md)：clean误报下降但召回和像素 AP 下降，原六类位移误报几乎未改善。

- [HiFusion × SubspaceAD 互补及融合探索](hifusion_subspace_complement_v1/README.md)：有独有检出和误报，固定融合在交叉拆分中未稳定同时改善误报与召回。

- [SubspaceAD 与 HiFusion：VisA12 同参考对照](subspacead_matched_v1/README.md)：36 个类别×seed 完成，图像评分和身份自检；像素协议不同。

- [正常位移增强校准：六类探索结果](shift_calibration_v1/README.md)：位移误报明显下降但召回损失较大，当前不建议直接替代。

- [VisA12 HiFusion 固定误报扩展](p3_crop_boundary_v1/README.md#visa12-hifusion-固定误报扩展)：完整 clean K4 三 seed，新增六类保留相对 Whole 的检出及定位收益；LoFusion 保留大部分定位收益。附 Hi–Lo 的逐图归因、像素校准和误报分布诊断。

- [VisA 裁块正常响应与阈值复审](crop_fusion_pilot_v1/README.md#visa-专项正常响应与阈值复审)：封存小试工作点、同坐标热图、旧六类固定阈值下的扰动复算，B 暂不晋级。

- [VisA 跨层缺陷区域与匹配正常区域对照](visa_cross_layer_matched_normal_v1/README.md)：candle/pcb1 同位置同面积及固定图对、负 patch 诊断；A 未过继续门。

- [B3全分辨率读出/融合混杂审计](b3_readout_confound_v1/README.md)：封存地图资格、统一重渲染与逐臂校准配对诊断。

- [两项 Evidence Mechanism 最小诊断](evidence_mechanism_diagnostic_v1/README.md)：封存资产资格、同读出跨层及裁块阈值分解，历史开发诊断。

- [Historical Evidence × Prior-Art Experimental Audit](historical_prior_art_audit_v1/README.md)：A/B 资格结论、先行工作及候选 C 的 VisA 空间复现、PCB 真实缺陷对照及完整 VisA12 图像级复查。

- [Score Perturbation × Calibration Interaction](score_calibration_interaction_v1/README.md)：M1–M5连续分数、文件bootstrap、校准四格、机制判别及强基线比较完成独立复核；历史文件级诊断，不评异常FN或物理来源泛化。

- [Fixed-K4 File-Level Replacement](file_level_replacement_v1/README.md)：251历史正常图、32文件替换bank/类，两层诊断及独立复核完成；来源物理独立未知、原阈值固定，未评价异常FN。

- [Source-Level Mechanism Feasibility Phase 0](source_feasibility_audit_v1/README.md)：四类715缓存及379正常图文件SHA匹配；物理来源/近重复与样本精度未资格化，Phase 1 BLOCKED。

- [Research Direction v3 — Research Gap Audit](research_direction_audit_v3/README.md)：reference resampling + query instability + selection 已有直接先例；区分无标签波动与异常错误风险，非平凡gap未确认，机制实验未运行。

- [Research Direction Audit v2](research_direction_audit_v2/README.md)：既有失败机制和分数/阈值反事实、定向原论文排重完成；三个候选及最小机制实验均为草案、未运行，尚无原创性或新架构结论。

- [Cross-Layer Reference Seed Stability v1](cross_layer_seed_stability_v1/README.md)：四类 GPU 资格及256参考视图完成，seed 1/2 历史数据评价与独立图像算术复核通过；L9 对 L12 的误报与漏检交换随参考和类别改变，不能视作独立确认。

- [Cross-Layer Evidence Audit v1](cross_layer_evidence_audit_v1/README.md)：A.4及B1–B3完成、独立复核；中间层有局部互补，固定融合总体FN下降但FP增加且capsule召回受损，Stage D新架构门未满足；单seed、历史开发集，融合与基线image读出不同。

- [Reference Contribution Attribution Audit v1](reference_contribution_attribution_v1/README.md)：四类历史缓存及GT归因完成，独立算术复核通过；投影敏感、小FN且混杂，未达继续调查门。

- [Reference Influence Audit v1](reference_influence_audit_v1/README.md)：四类缓存LOO完成，官方重放误差0，图像与像素评价完成；救回门固定假设NO-GO，历史开发集、单seed。

- [检索条件证据解码器：实现与CPU资格](retrieval_evidence_implementation_v1/README.md)：AB-016八头＋完整12臂封存/GT评价调度已实现，A31整合及B14核心/调度审查通过。459官方cached native/rendered误差0、阈值相同、587首尾hash一致；仅64正常格实际head＋459恒等代数，不是方法收益。276辅助正常只生成候选、mid未提取，未训练/编码/GPU/真实方法评测；正式模板默认禁用，不声称效果或全球原创。

- [深层特征跨位置／严格同格缓存对照](deep_position_control_v1/README.md)：历史无严格等价，复用587特征及官方结果；同特征/同读出51FP18FN→43FP63FN，Pixel AP40.49%→31.65%，候选限制损害总体且有类别差异。数值身份独立审计PASS，评价OpenCV默认12线程偏离6线程配置如实保留；0新encoder/GPU，不StageB/全量。

- [ContextMixture第一阶段小规模验证](context_mixture_pilot_v1/README.md)：四类379test含全部251normal，固定主候选26FP/124FN，官方51/18、Hi71/7、Lo53/10；精确Pixel AP5.17%对官方40.49%，NO_GO_FIXED_RECIPE。34项CPU、官方8pair零差异及缓存资格通过；B独立结果审计PASS、28例AI审图完成，第二阶段/全量未运行。 缓存定位完成：未发现确定评分BUG，首要解释为低层同位置证据取代官方深层NN；全379图/6064区代数重放、正常图与KL/模式/汇总分解归档，因果分量仍有不可辨识边界。

- [裁块融合资格、四类小试与误报定位](crop_fusion_pilot_v1/README.md)：原小试COMPLETE_VERIFIED / FIXED_GATE_NOT_MET；379test含全部251正常，官方51FP/18FN，裁块71/7。B24559项PASS，24新增FP与4移除FP完整审图；阈值上尾收缩及正常局部响应共同参与。解耦Lo报警＋Hi定位候选已实现，旧缓存回放53/10，明确POSTHOC_REPLAY、尚无新样本验证，0新增encoder/训练，不扩全量。

- [最新版课程要求与Part3裁块协议](../../docs/COURSE_REQUIREMENTS.md#裁块融合新版执行协议)：VisA12＋经典MVTec AD15完整设计已补齐；官方mask按数据集区分，K＋20纯cal/0额外fit，972主表＋243消融。此链接记录设计冻结时状态；后续用户已授权资格＋固定小试，当前执行见[TASKPLAN](../../TASKPLAN.md)，完整27类矩阵未启动，旧v1/v2设计和实验保持。
- [局部正常距离收缩校正](local_contraction_v1/README.md)：AB-011 COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE；仅K4正常参考拟合局部尺度，20cal只取q95，0新encoder/重训。六扰动主候选7FP/112FN对ordinary22/54；移除16FP又新增1FP，丢58原TP，41既有救回仅留8（7有GT支持）。density153/11、shuffle50/39、全局缩放22/54；均不支持目标。B独立299551项PASS，A6页15观察审图，停止固定配方、不按test调参。
- [冻结局部增量模型真实检测补评](local_increment_frozen_eval_v1/README.md)：AB-010 COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE；0重训/调参、772新forward，全部64正常+64异常×7条件。六扰动主候选FP/FN36/82，对官方11/95、普通增强36/64、简单双层17/87；次要top24/54对普通top22/54，未达少漏检且不增误报。B独立504313项PASS；全部非GT救回单列，原代理STOP保持。 后续A只读缓存定位ordinary_top：救41/丢0、12新增FP仅5来源；去不完整格16/59仍有代价，保留普通增强收益，0新模型，不升级为无损抑制方法。 后续303/272覆盖定位：13/15与10/10格在原/适配空间均有更近cal局部，K4相对缺口先已存在；非均匀收缩使cal排名18/20→19/20，q95核对无误。仅CPU缓存代数及A自检，无扩库/调参/新实验。

- [局部增量保护受控小试](local_increment_v1/README.md)：AB-010完成8checkpoint/4800更新、396 forward；capsules未训练平滑编辑能量保留46.42%低于预设50%，训练后在query前停止。普通增强同组52.35%；真实正常/异常图FP/FN及官方/双层检测对照NOT_RUN，不将代理门失败冒称实际检出退步。

- [历史复核后的鲁棒性下一步](robustness_next_plan_v1/README.md)：HISTORY_REVIEW_COMPLETE / PLAN_ONLY；已做热点/组合/梯度/合成头与SPACE的负结果保持。建议检验旧草案中未运行的局部增量保护，用表示×读出交叉对照排除普通适配和聚合收益；零新实验、未建立原创性或方法有效性。

- [SPACE论文重实现与残差一致性小试](space_rtc_v1/README.md)：AB-009 COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE；用户已终止SPACE路线，后续补测取消、原证据保留。六扰动RTC FP/FN161/141，对SPACE215/121、同增强163/122、同门控KD241/81；少误报却增漏检，58/144门失败。B独立92044项核验通过，全部正常图与非GT救回保留；K4/10k短试，标准SPACE性能尚未复现。 后续AnomalyDINO缓存对照完成：SPACE新增FP/FN85/11对9/8；共同clean成功集79/4对3/8，未建立整体鲁棒优势；448保比例float与256方形uint8扰动不同，严格同输入比较尚未运行。

- [SPACE正文核查与残差传输一致性设计](space_review_v1/README.md)：公式/附录审查完成，官方代码未定位；提出检测残差一致性的可证伪候选及同视图蒸馏强对照。DESIGN_ONLY，0实验，不把AnomalyDINO的失败当SPACE已验证问题。

- [缺陷增量守恒适配：方法草案](defect_increment_design_v1/README.md)：DESIGN_ONLY / NOT_RUN；历史排重后提出四元组局部增量保护＋正常上尾控制；明确与既有合成头/一致性/共享状态的区别、强消融及迁移风险。0新实验，全球原创性与效果未建立。

- [拍摄条件鲁棒性：共享参考成像状态](acquisition_state_v1/README.md)：AB-008 COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE；两类128历史query含64正常、7条件、clean阈值固定。六扰动FP/FN16/87，对四旋转分数均值15/99、热图均值17/86；11门失败，新状态机制未建立。4092forward、两阶段独立数值审核通过，背景/非GT救回单列。 后续[缓存归因](acquisition_state_v1/cache_attribution/README.md)完成：0forward，17次新增错误及全部正常配对、组件交换和插值敏感度保留。

- [双向局部内容转移：方法与验证设计](reciprocal_evidence_design_v1/README.md)：AB-007设计完成，DESIGN_ONLY / NOT_RUN；从正常热点与单向替换失败提出两方向内容交换假设，固定正常校准、来源排除、强对照与停止条件；零新实验，不是已验证结果或全球原创性结论。

- [允许变化/验收规则资格审查](normality_spec_qualification_v1/README.md)：AB-006由A直接完成；LogicQA/Echo/SCAN构成直接先例，公开规则存在但当前VisA规格绑定未资格化，不将通用“增加规则/语义”立项；零新实验。

- [跨版本方法、失败与未完成证据图谱](research_evidence_map_v1/README.md)：AB-005只读综合；覆盖登记工作区168结果目录，保留阳性/固定负结果/不确定/资格未满足的区别，识别重复选题与尚未闭合的问题；含 [VisA12 与历史最佳结果复查](research_evidence_map_v1/README.md#7-截至-2026-11-14-的最佳实测结果复查)。

- [现代检测器冻结矩阵与独立确认](modern_confirmation_v1/README.md)：22组历史配对及MPDD六类独立确认完成；扩库充分覆盖净增稳健，局部退步对校准敏感，预设风险信号未通过跨类门槛。

- 当前写作入口：[课程收尾报告、先例核查与分析故事](../../report/README.md)。已有完整英文研究稿；600原GT及MVTec全15类既有配准对照补证完成，范围见报告入口。5篇相关正文核查及既有逐图决策复核完成；以受控操作解释组织主线，不将AUPIMO/区域指标/negative flips改名为新贡献；仅CPU缓存复核，无训练/新推理。

- 一次性准入终审：[关闭结论](crossworktree_direction_audit_v1/FACTORIAL_ADMISSION.md)。标签交叉存在，机制控制及CVPR差异性未建立；无训练、不自动续题。
- 历史研究收敛：[当时的证据、失败原因与候选](crossworktree_direction_audit_v1/RESEARCH_RESET.md)。该候选随后在准入阶段关闭；原选择依据保留，不是当前实验队列。
- 同族迁移定向核查：[结论与证据](crossworktree_direction_audit_v1/SAME_FAMILY_CLOSEOUT.md)。共同困难例4/47联合命中，类型混杂未排除，不晋级CVPR方法方向。
- 同族异类等预算迁移：[结果与复核](crossworktree_direction_audit_v1/same_family_transfer_audit.json)。诊断阳性6/6，非新方法GO；原停止路线保持。
- 相位/小波提案先例：[资格记录](crossworktree_direction_audit_v1/frequency_phase_prior_qualification.json)。泛化创新表述不晋级，未做新性能实验。
- ResAD实际骨干尺寸及对照资格收束：[CPU结构回执](crossworktree_direction_audit_v1/resad_backbone_shape_audit.json)。随机权重1次前向，非性能复现；默认完整训练暂不执行。
- ResAD源数据当前身份：[6612文件哈希及1202目标身份精确去重回执](crossworktree_direction_audit_v1/resad_source_identity_result.json)。仅数据资格，非研究GO。
- ResAD++ flow调度检查：[回执](crossworktree_direction_audit_v1/resad_flow_dispatch_audit.json)。仅原函数合成CPU执行；非模型复现或研究GO，解释见研究范围§3.5。
当前四区域审图/095芯片匹配追踪、pcb4覆盖干预与旧STOP结果见[研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件)；当前转入报告与分析叙事整理，尚无新方法GO。
这是已完成实验及明确延后方案的唯一总索引。研究代码与目录用途见[研究目录](../README.md)。当前任务、分支与 PR 见 [TASKPLAN](../../TASKPLAN.md)；本页不维护第二份待办。每轮先读表中的一个入口，详细数值、源码/数据回执与复现附件从该轮记录按需查阅。

| 实验 | 结论边界 | 单一阅读入口 |
|---|---|---|
| 产品像素敏感性补检 | COMPLETE_VERIFIED / NO_GO：128历史开发图，候选FN48/FP7/GT救回3，raw42/4/GT6，简单位置46/4/GT5；新增3有效救回但丢原6、新增3正常误报。独立116676项核验通过，正常图完整评价 | [方法、逐图机制与复现](product_attributed_rescue_v1/README.md) |
| 双层共享正常组合解释 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：128历史开发图，候选FN39/FP5对官方51/4、rawdual42/4；GT支持救回同rawdual为6，新增1正常误报和更多非GT救回。独立101881项核验通过，固定配方停止 | [结果、逐图归因与复现](coupled_normal_simplex_v1/README.md) |
| 简单双层补检互斥余集验证 | COMPLETE_VERIFIED / PASS_BINARY_COUNTS_ONLY：182历史暴露余集×3参考，FN102→94、FP7不变；8救回/6图均cashew，7次GT格支持、1次背景峰/边界非GT。33,397独立检查通过，不称未见confirmation | [结果、全部变化图与复现](two_layer_disjoint_v1/README.md) |
| 闭合峰补检小试 | C2PR NO_GO：FN51→43但FP4→7；简单双层对照FN42/FP4，仅开发线索，9次救回中3次由非GT背景峰支持；零新encoder/NN | [方法、对照与结果](closed_peak_rescue_v1/README.md) |
| 失败逐图与正常对照 | COMPLETE：128 query＋40cal正常＋24参考；官方22张曾漏检、2张曾误报。区分局部证据未报警、正常热点混淆、阈值翻转与弱响应；零新模型调用 | [逐图浏览与结论](per_image_failure_v1/README.md) |
| 渐进判定可行性 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：32图、零判定变化、19早退，但检索48.28ms对完整GPU3.04ms；正常图完整评价。26新forward、6,609独立检查通过；未满足速度门，停止固定配方 | [结果与复现](progressive_decision_v1/README.md) |
| 固定正常上下文编码小试 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：FP64内部修正使六组重排差0，完整检测候选AUROC72.12%、PixelAP2.86%、FP31/FN103；官方96.18%/46.84%/FP4/FN51。四保护线全失败，延迟为官方3.65倍；保留数值诊断和方法负结果 | [修正、结果与复现](normal_context_v1/README.md) |
| Δ-Memory尺度/聚合九臂小试 | COMPLETE_VERIFIED / SMALL_POINT_GAIN_UNCONFIRMED：严格K参考拟合、零新增图像/编码；主候选96.3216%，较原版+0.0488pp，FP4/192不变、FN47→46；五项99%区间跨零，同设定Q及双层平均点值更高。216项像素敏感度无flag，保留类别/召回/定位取舍 | [结果与复现入口](delta_memory_settings_v1/README.md) |
| Δ-Memory五臂两类小试 | COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED：同128测试图K4×3参考组，零新编码；Δ融合AUROC96.27%，官方96.18%、独立平均97.12%、固定Q96.13%，四调整区间跨零；正常FP同官方4/192，FN51→47。保留误报/漏检取舍及1项纯Δ像素AP数值flag，固定配方不晋级 | [结果与复现入口](delta_memory_pilot_v1/README.md) |
| BNM五臂两类小试 | COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED：128原图、K4、3参考seed；BNM Image AUROC95.30%，低于官方96.18%及独立平均97.12%，对独立平均的调整后区间全负；正常FP10对官方4（各192重复seed判断），当前配方不晋级 | [结果与复现入口](bnm_pilot_v1/README.md) |
| ResAD++源监督与输入预检 | 源目录/掩码齐备；600目标中心crop全失7/部分23，需明确视野；未启动模型训练 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 共同难例峰值与ResAD资格 | 47例GT峰值低正常重叠3例；ResAD++源码可核、训练头未定位、目标选模需隔离；未运行模型 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 形变排重与编辑配对来源资格 | 形变为旧先例；CPMP仅作者摘要可核、payload与源图隔离未验证；未启动训练 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 共同漏检运行点诊断 | 同一完整正常池：68例中21有低重叠评分、47均高重叠；1429复核，非部署恢复或方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 辅助读出与真实基线失败对齐 | 407尾部例中248已有旧配置alert+GT命中；共同no-alert46，全600为68；非部署组合或方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 固定非线性读出容量对照 | 同样本/维数/正则，跨族强增益1/6；固定映射STOP，不外推全部非线性方法 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 跨族高分尾部空间审图 | 6异常+6正常，原分数重现；正常产品结构干扰可见，非仅外背景或近GT扩散，非方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 跨族分数方向与相对响应先例 | 整体反转非主导；LRAR索引预览覆盖正常响应优势约束，监督预算未核明；无方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 图像—掩码对应关系诊断 | 固定图片/mask集合，交换后六类AP下降22.50–55.19pp；18305项复核，非因果或方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 目标正常反例跨族纠正 | 60 CPU模型；定位强增益3/6未达冻结门槛，部分正常成本收益保留；2751项复核，固定配方STOP | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 条件层间预测排重补充 | 恢复旧FBFT记录并核对方法公式；通用层间预测候选取消，零新实验 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 层选择/融合先例资格 | ALF摘要与FARAD固定源码核查；通用融合非新，FARAD入口不完整；无方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 残差引导先例与监督边界 | NAGL固定源码预算核验、HNQ官方摘要排重；不作同条件基线或新方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 完整空间标注先验对照 | 两静态模板/相同训练预算；局部AP优势6/6保留，4822复核；非内容因果或方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 正常引导辅助源选择排重 | DFTGL方法文字及AAAI2020摘要核查；通用筛源已有先例，无方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 等预算scratch形态审图 | 10裁片/20源哈希；同名形态异质，不能据类型覆盖推断材料机制；无方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 等预算实际源类型覆盖 | 60模型实际训练成员核查；83单scratch有双侧覆盖，定位差距仍在；非形态匹配或方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 等预算跨族读出诊断 | 60头/2404行；六类保留≥.10 AP差距，6232项复核；支持机制诊断，不是方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 复杂背景合成PAD来源资格 | 公开v4 ZIP目录及一个相机JSON核验；背景因果配对未确认，非方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 局部可读出证据边界 | 600图配对、3915检查；排除整图常量偏移解释，跨族PCB局部排序仍弱；仅既有开发证据重析 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 正常锚点跨类方向排重 | DE-CLIP/Res²CLIP方法原文已有直接先例；通用方案不立项，未运行新实验 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 局部特征谱差异诊断 | 1202图；含trace强度对照，条件区分0/6通过，固定候选STOP | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 反向匹配竞争诊断 | 1202图、零编码；正regret条件区分0/6通过，固定候选STOP | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| MIRAD正常图案分组资格 | 228正常图、10图案家族、149单对象/79双对象；仅支持分组可行性，非方法收益或CVPR GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 真实错误问题表与参考身份控制 | 完整4组710记录及160×13单token干预通过独立审核；目标η8单加充分9、单删必要4（图像恢复1），60正常无新增FP。三项GT-free信号与ring_mean控制的160图、8指标、1280coverage复算PASS，均未建立超越同支持d1的价值；目标正常支持仅2图。追加混合内容33+33forward独立复算：3图MIXED、6图控制不足，无稳定来源主导；成对响应48normal/864+864forward亦未通过附加价值门，P较Bthin仅+0.1736pp；四项替代配对数据未确认资格。跨位置覆盖710记录零forward复算完成，K8恢复69异常报警/新增141正常报警，八组AUROC全下降，固定候选停止。追加持续漏检检查：图像1/0、局部51/28，正常分数重叠，阈值修复和表征失效均未建立。跨模型2880pair重查确认互补及正常代价，D039/D040已有失败融合实验，不重启。旧限制、负结果及CVPR GO未建立保持 | [问题表、近邻与受控归因](../../docs/RESEARCH_SCOPE.md#31-当前边界与计数口径) |
| 真实失败家族重筛 | chip42+正常200：轮廓STOP；内部梯度11/42、结构张量15/42，均未过多数门槛，固定配方STOP；melt134+正常301连接配方STOP：18/134，模板49/134；两项门槛失败；ObjectCore直接排重完成；bent根部提取STOP；局部模板38/46阳性；交换ROI仅51合格对、无完整病例；candle同图正常差异阳性，但真实检测STOP：外参TP15/FP2，同图13/6、融合16/5，未过联合门槛；两例正常误报194forward重建分数差0，定位到板边/元件亮纹线索；同部件重叠唯一正例语义错配，CAReg/CFR排重不支持通用可信匹配创新；511单类型的类别/类别×类型oracle覆盖354/384，未建立正常路由或方法收益；AnomalyMoE排重完成；类型随机对照图像关联阳性、留一定位−4.5；G²SF局部方向度量排重完成；post-LN幅度可恢复性CPU核查反驳独立幅度遗漏动机；1NN参考重复不增加票数；参考分歧92名额捕获53FN，margin66FN，固定规则STOP；FastRef正式方法与版本差异核查完成；183持续FN分层为45至少一次GT-hit/138无GT-hit，现有102图缓存与该队列无交集，后续完整1202图五折探针局部定位阳性，但整族留出低正常成本GTmax仅2/183，去均值不统一修复；通用跨类读出不晋级；InCTRL/v2排重、192参考缓存核验通过，有符号残差对照已完成STOP：17/183不胜距离18/183，六类AP均低于距离，数值失败及严格恢复保留；12实际匹配已视觉复核，缺失位置可借用普通背景/裸板，SAM-LAD v4公式不支持query mask外必零分推断，作者实现未核验，非方法GO；四角RGB完整1202图监督诊断五类AUROC≥.80，六类零角落GT交叠，独立重拟合与描述子重提取通过；仅支持缺陷外标签关联；后续元数据同类编码一致且无EXIF，双供图干预2416forward/0类过方向性门槛，固定四角机制STOP，非所有背景效应不存在；几何拓扑直接先例及602正常图坐标资格完成，多参考索引无共同坐标，原始池化Jacobian不进入检测实验；物理配对来源核查：ICTPolarReal仅样例、2021划痕训练为细线代理，未取得真实损伤公开配对资格；通用变化迁移已有AD-Copilot先例，未启动训练；token重复占用1202图诊断STOP，六类AP低于距离；MIRAGE辅助来源7500行核查及固定15对及正常源图SHA/三联图审阅完成，zipper白边代理与mask重叠59.84%，对齐先例/真实边缘缺陷已核查，普通仿射正常13/15通过；真实zipper684fits AP升、FP5→0但TP26→11，联合门槛失败；几何迁移宽泛候选停止；InCTRL批次轴9组合CPU检查完成，仅合成实现诊断，APRIL同主干1202图对照及独立复算完成，183持续漏检GT命中44/45，正常FP57/62，新增收益未建立；投影NN同队列命中2/183对原始45，独立审核及重放一致通过，度量控制去偏置2/行空间39/随机42/原始45，独立复算通过，学习子空间增量未建立STOP；10剩余单scratch/8正常原图与响应已审，20分数重叠复算，频率门控原文确认直接先例，无新方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 局部重叠、照明与反射率组件诊断 | 055融合反例由空间响应错位解释；延后融合对R改善/恶化持平，GT依赖，不晋级；R正向证据保留 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 正常参考区域支持资格 | 固定SLIC仅5/20胜网格，按预设门槛停止；区域oracle不是检测收益，ComAD软区域先例已核查 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 局部证据聚合与错位控制 | 局部/整图max/错位成本9.35%/27.55%/36.00%；支持oracle位置价值，非自动区域收益，CSAD先例已核查 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 预期位置局部证据诊断 | 20缺失/101正常；121地图分数复算误差0，10例局部排序改善；GT-only，未建立部署收益 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| PCB已有配准对照重放 | 802图/1604决策；missing收益伴正常代价，pcb3排序均值变差；两图原环境分数复算误差0 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 缺失部件外部证据与对照 | Flownomaly原图支持同类失败；官方模型预算不同，未复现；DMAD覆盖变形评分原则 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| VID-AD公开数据资格 | 10,395图目录与6图核验；无mask/配对/序列清单，不启动同名因果配对；非方法失败 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| PCB结构关系排重与类型核查 | 新六类600异常路径连接；PCB52共同FN，疑似连接病例标签需修正；通用图关系已有先例，不晋级 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 缺失区域前景过滤归因 | 593特征/51地图精确恢复；关闭keep后图像报警0→5/33但GT命中仍0/33；选中正常FP18/18不变，不支持定位修复 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 扩展六类逐图失败筛查 | 36detail哈希/7212决策重放，87共同FN、62高正常成本；17图视觉核查确认部分整部件缺失，根因未建立 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 首层零空间与局部支持资格 | 零forward；完整patch零空间204维，原9缺陷/8正常支持均满列秩，不能直接解释局部缺陷完全消失；已有近邻，无方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| I-BADAS参考组成最小对照 | 476forward；污渍响应下降但残留物响应损失超限、正常误报增加，NO_GO；54库距离抽查通过，仅补充development诊断 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 公开缺陷类型事后诊断 | 600异常完整路径连接；28共同FN分散18种组合，808项复算通过；仅诊断无方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 四旋转联合响应筛查 | 零forward；联合离群分数未胜均值/对角控制，固定配方停止，144项指标复算通过 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 合成异常池源图预算核查 | 72组reference交集复算通过，K1/2/4/8空组9/5/1/0；固定池不足以直接做完整K-shot筛选比较，未训练 | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 原生组件与评价排序复核 | 29配置原生组件身份一致；16 common448配置120对比较出现召回3对/覆盖4对翻转，非标签单因素因果；没有方法GO | [研究路线§3.5](../../docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件) |
| 缺陷共存证据干扰 | 六类24原生缺陷+24正常合成背景，360CPU forward；主要远端干预0/24大幅下降、0局部hit丢失，联合门槛NO_GO；独立审核通过 | [唯一入口](defect_composition_v1/README.md) |
| 缺陷独立光照校正 Stage A | 24已暴露正常背景、2304配对干预完成；块排除未胜Huber/trimmed，STOP；独立CPU复算通过，非真实few-shot或检测性能 | [唯一入口](photometric_contamination_v1/README.md) |
| 缺陷可观测性 Stage 0 | 36条件解析/数值核验通过；当前准则等价经典 PS 信息，NO_GO_AS_DISTINCT_CRITERION。998个M²AD逻辑样本元数据已审计，数值标定/实物身份未确认；真实实验NOT_RUN | [首轮检查](defect_observability_v1/README.md) |
| 强基线残余错误、后处理、校准及跨层对应 | cashew/pcb1新160来源/9臂/852前向：deep→mid的AP较mean−0.0047pp、concat−0.1305pp，两CI跨零；同0.1%误报small命中81/177 vs mean113/concat98，523,089项独立复算PASS。停止该非对称配方，保留简单平均低误报定位线索，不替换baseline；此前区域估权等结果完整保留 | [诊断、协议与独立审核](residual_failure_audit_v1/README.md) |
| 局部四视图融合 | 1272次新前向/12臂；PixelAP较热图均值+0.0633pp但CI跨0，略低于全局加权；位置对照未支持局部增量，独立CPU复算通过，研究UNCERTAIN、不替换baseline | [结果、冻结协议与审核](local_view_fusion_v1/README.md) |
| 响应标定与稳健读出 | CPU 2×2×3臂完整回放；主simple读出修正约10%，probe额外收益未建立；raw_huber简单读出约14%修复但强参考增量小；独立全量复算通过 | [结果与冻结协议](probe_calibration_v1/README.md) |
| Capsules新来源确认 | 16新来源/72固定模型，578新增/3978累计前向；跨算子−0.0105%且CI跨0，同算子+0.9251%亦未确认；CPU方向诊断发现跨算子劣于zero参考，原INCONCLUSIVE保持，baseline替换未评估 | [结果与冻结合同](probe_confirmation_v1/README.md) |
| 探针分组交叉拟合 | 0新encoder；96已暴露来源的nested分组CV及独立复算通过；同算子宏平均+0.0808%、跨算子−0.5555%；类别异质，探索标记非有效性确认，baseline替换未评估 | [结果与冻结合同](probe_refit_v1/README.md) |
| 局部探针跨算子预测 | 3400前向、96来源、独立CPU重建通过；主MAE改善0.618%但95%CI跨0，INCONCLUSIVE；位置特异性未建立、baseline替换未评估 | [结果与冻结入口](probe_transfer_v1/README.md) |
| 跨分支结果与门槛回顾审核 | 127个结果/准备目录、94阶段解释；保留工程收益、机制线索与真实伤害，区分INVALID/NOT_RUN；不是127次实验或新确认 | [全量台账与结论](results_audit_v1/README.md) |
| 按需多尺度复检 | TRADEOFF_STOP：固定分支有oracle机会，候选未优于简单路由且误报/类别保护失败；序列化恢复与独立复算PASS | [本轮协议与结果](selective_reinspection_v1/README.md) |
| DINO patch投影盲区补偿 | COMPLETE / SCREEN_CRITERIA_NOT_MET：零空间204维数学通过；271新前向后TTA＋null AUROC 90.22% vs 92.36%，总错误未减少；停止固定方案 | [核查入口](patch_nullspace_audit_v1/README.md) |
| 匹配参考源色度残差 | 6/19门槛失败；参考源中心与全局中心288决策一致、网格AP略低 | [结果入口](anchor_chroma_residual_v1/README.md) |
| 正常干预响应反演迁移门 | 合成正常图7/11未过；反演对已知编辑位置不优于直接最大值，未评真实缺陷 | [结果入口](normal_response_inverse_v1/README.md) |
| 同参考局部匹配位移 | 6/15门槛未过；误报下降但漏检、AUROC及粗网格AP弱于原identity | [结果入口](reference_displacement_v1/README.md) |
| 匹配参考块干预响应 | 固定筛查8/16门槛失败；错位源更差但候选FN远高于原K4和四旋转 | [结果入口](matched_patch_intervention_v1/README.md) |
| 锚点局部gamma方向 | 5/17门槛未过；FN优于identity但不达预设幅度、低于四旋转且网格AP低于局部正常散布PCA | [结果入口](anchor_gamma_direction_v1/README.md) |
| 像素粘贴合成监督头 | 固定筛查未过：主MLP漏检41.67/48，对K4 16.33，四旋转13.67；128干预重建及算术审核通过 | [结果入口](pixel_paste_head_v1/README.md) |
| 传统纹理与四旋转融合 | 仅图像级固定筛查未过6/11门槛；误报减少但漏检增加，LBP单路接近全漏 | [结果入口](lbp_complement_screen_v1/README.md) |
| 查询-参考-查询双向竞争差额 | 固定筛查未达3/12门槛；比原K4及四旋转漏检更多，独立算术审核通过 | [结果入口](mutual_anchor_gap_v1/README.md) |
| 跨旋转参考来源一致性 | 固定门槛未过：比原始与四旋转漏检更多，网格AP低于原始及错位对照 | [固定筛查](rotation_source_consistency_v1/README.md) |
| 旋转×gamma视角交互 | 固定正常拟合交互读出未达门槛；相对纯旋转FN增加、AUROC/AP下降，原32校准对照精确重放 | [筛查结果](rotation_gamma_interaction_v1/README.md) |
| 旋转×gamma亮度TTA | 固定门槛未过；相对纯旋转288个查询/seed决策完全相同，排序指标略高，查询前向3倍 | [筛查协议](rotation_gamma_tta_v1/README.md) / [正常图幅度检查](rotation_gamma_probe_v1/README.md) |
| 锚点条件四方向局部残差 | 固定门槛未过：相对K4漏检增加且网格AP下降；打乱关系更差 | [筛查协议](anchor_edge_screen_v1/README.md) |
| 合成相位等token对照 | 同32张正常图事后设计的等token筛查未达冻结线；不能推断真实缺陷效果 | [等token结果](phase_equal_window_v1/README.md) / [原合成诊断](phase_mechanism_v1/README.md) |
| CoinDefect开发集接入 | 完整包已按发布者MD5验证；旧截断及错误转录校验失败记录保留，开发支线不阻塞主线 | [恢复核验](coindefect_archive_recovery_v1/README.md) / [旧续传](coindefect_resume_v1/README.md) |
| CoinDefect开发角色与强基线 | 540图已物化及独立审计；近重复筛查无标记但物理独立性未建立；基线模型未运行 | [选择](coindefect_development_selection_v1/README.md) / [物化](coindefect_development_materialization_v1/README.md) / [独立审计](coindefect_materialization_audit_v1/README.md) / [近重复筛查](coindefect_nearduplicate_screen_v1/README.md) / [基线v1.2](coindefect_baseline_v1_2/README.md) |
| MVTec查询旋转分数均值 | 已暴露15类扩展开发评价达到预设门槛；两视角强对照接近，类别退步、成本及独立确认仍需研究 | [新参考复现](mvtec_rotation_newrefs_v1/README.md) / [方向对照](mvtec_direction_pair_audit_v1/README.md) / [配对诊断](mvtec_rotation_paired_audit_v1/README.md) / [扩展结果](mvtec_rotation_expanded_v1/README.md) / [4类筛查](mvtec_query_rotation_screen_v1/README.md) |
| 位置正常尾部有上限扣除 | 15类已曝光开发：相对原基线有收益，但未达打乱位置的预设误报条件；原定位图不变 | [结果入口](spatial_capped_normal_tail_v1/README.md) |
| 同参考锚点跨深度距离差 | 固定开发筛查未保护原基线，漏检及网格AP恶化；错配与联合检索控制保留 | [结果入口](cross_depth_anchor_engineering_v1_1/README.md) |
| 跨参考一致性反向覆盖 | 已曝光开发筛查几乎漏掉所有异常，未达冻结条件；仅图像级 | [结果入口](reference_coverage_screen_v1/README.md) |
| 正常条件残差融合 | 固定开发筛查未达错配对照门槛，直接均值更好；定位与确认未评 | [结果入口](conditional_score_residual_v1/README.md) |
| 合成特征噪声判别头 | 工程修订后真实特征复现及固定筛查完成；主MLP漏检增加且网格AP下降，未达门槛，保留v1失败 | [长度干预诊断](noise_head_radial_diagnostic_v1/README.md) / [修订结果](noise_head_engineering_v2/README.md) / [v1失败](noise_head_screen_v1/README.md) |
| 多尺度空间scan读出 | 独立normal-fit/校准的固定开发筛查未达线；置换、max和旋转分数对照均保留 | [结果入口](scan_readout_screen_v1/README.md) |
| 持续漏检配对图谱与确认资格 | 12例agent视觉描述；2066预留ID已有项目历史暴露，独立确认资格未成立 | [结果入口](miss_atlas_diagnostic_v1/README.md) |
| register骨干替换 | 官方预训练checkpoint与原基线共享mask的开发筛查未达条件；不归因于register | [结果入口](register_backbone_screen_v1/README.md) |
| 跨筛查配对错误审计 | 10个已暴露候选在同一开发图的误差重叠；并集有明显误报代价，非确认或新方法 | [结果入口](crossscreen_error_audit_v1/README.md) |
| 查询旋转一致性 | 四视图对齐网格均值未达筛查线，同预算分数平均及错位对照已保存 | [结果入口](query_rotation_screen_v1/README.md) |
| 输入亮度归一化探针 | 固定median候选在正常像素配对和合成局部对比门槛未通过，未运行模型 | [结果入口](exposure_input_probe_v1/README.md) |
| 参考局部密度 | 真实异常开发筛查未达固定条件，原基线、欧氏和密度置换对照均保留 | [结果入口](reference_density_screen_v1/README.md) |
| 邻域特征配对 | 相对原基线及局部均值/错配的固定开发筛查未达条件，停止候选 | [结果入口](neighborhood_pair_screen_v1/README.md) |
| 全图描述符互补性 | CLS 未达固定开发筛查线；独立复核通过，仅图像级诊断 | [结果入口](global_descriptor_screen_v1/README.md) |
| 参考位置约束 | 位置窗口与等候选数随机对照未达开发筛查线；两种完整参考基线与候选不变量复核，未做确认或自然位移评价 | [结果入口](spatial_reference_screen_v1/README.md) |
| 同图非局部匹配 | 逐图transductive固定候选未达开发筛查线；外部基线、同候选数随机控制及不变量复核，不作新颖或确认结论 | [结果入口](selfmatch_screen_v1/README.md) |
| 局部环形分数对比 | 开发筛查未达冻结条件；全图与打乱对照、144组异常网格独立公式复核，未做确认或完整定位 | [结果入口](local_contrast_screen_v1/README.md) |
| 随机秩校准简单对照 | 开发数据上的随机期望收益与误报代价未达冻结筛查线；可交换性未知，未验证实际FPR | [结果入口](randomized_calibration_screen_v1/README.md) |
| K4参考文件分组筛查 | 对全库1NN及等容量打乱分组的开发筛查未达晋级条件；来源采集独立性未知，未做确认或完整定位 | [结果入口](source_consensus_screen_v1/README.md) |
| 参考 token PCA筛选 | 完整库、PCA和等容量随机三臂开发筛查未达晋级条件；两处最近邻索引歧义，未建立语义前景或完整定位效果 | [结果入口](refmask_screen_v1/README.md) |
| DINOv2 第6层检索筛查 | 开发集固定候选未达晋级条件；与末层基线分数 parity 及独立算术复核通过，无确认或完整定位结论 | [结果入口](depth_screen_v1/README.md) |
| RotRef rotation-reference stage 1 | 4类 development 五臂筛查完成；mean A0/A1 image AUROC/AP近零且类别异质；rotated-match关联不证明因果；无完整pixel/localization或确认评估，机制/方法未建立 | [结果入口](rotref_minimal_v1/README.md) |
| PhotoMaxCal-v1 normal-only阈值候选 | STOPPED_PARITY_FAIL：clean E_mean parity最大误差4.28e-6，超过冻结1e-6；候选效果未评估，未读测试结果/GT | [结果入口](photomaxcal_v1/README.md) |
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
