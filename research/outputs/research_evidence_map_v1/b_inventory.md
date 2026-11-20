# AB-005 B只读盘点意见

范围：以 product-attributed-rescue HEAD 524155a 为主；补读 aiaa3201-cvpr-roadmap HEAD 694bc733 的三个额外结果目录。仅本地既有文字/标量JSON；0实验、0模型、0服务器访问、0新GT/图像读取。不声称本轮重做全部数值验收或查新。以下“项目未做”只限当前搜到的源码/回执，不能推出全球原创。

## 1. 不应被统一NO_GO标签抹掉的证据

- 读出/尺度与工程组合确有阳性：AC readout recall +16.50pp同时FPR+1.17pp；A多尺度clean recall+5.67pp、PixelAP+4.46pp但bright FPR6.19→16.37%；EA clean recall+3.11pp但并非逐类保护。旧正常fit/校准/多骨干预算与本轮strict-K不同，不能直接改称当前受控课程成绩。
- 成本/决策本来就无需提升AUROC：E25 bank48→12MiB（非精度等效证明）；F accepted risk9.76%对同coverage随机12.45%，但拒判异常需人工而非自动TP。
- 监督诊断证明有可读出信息：同维BLOCK比普通拼接AUC+4.986pp，强SCALAR仍近似；图像-mask正确配对对重分配6/6局部AP阳性。它们使用辅助异常监督，不能当normal-only方法；也不能将失败头解释为表征没有缺陷信息。
- 简单双层raw补检在128开发图与182互斥历史余集均有二分类阳性。余集FN102→94/FP7不变，8次涉及6图、7次GT格支持，capsules零收益；非全项目未见确认/精确定位，近阈值个案存在。
- 参考增量有真正跨队列正证据：MPDD主K1→4三seed AUROC+8.21/+8.60/+9.18pp，always >50%区域净+30/+40/+47，正常新FP/移除7/23、7/4、11/5；不能把reference coverage整体写成失败。其事前风险预测器却未过支撑门。
- 旋转均值：原15类开发recall+2.030pp；新互斥参考集仅+.949pp且一seed负，4次query成本。保留阳性，可靠参考选择和额外计算效益未解决。
- PCB4正常变体替换：原K4→marked swap GT定位65→82、pixelAP .4032→.5294、FP10→9，但imageTP98→93；通过覆盖诊断门而非方法GO。全正常FC75组FP9/9→5/9，其余1/92→4/92，失衡得到部分改善但有转移。

主要来源（下述相对路径均相对主worktree）:
- research/outputs/results_audit_v1/README.md:22–47；原numerical_checks.json=15642 checks/7818 rows，回顾性保存表复核。
- research/outputs/crossworktree_direction_audit_v1/RESEARCH_RESET.md:9–20；mask_coupling_result.json六类meanAP配对优势已直接读取。
- research/outputs/two_layer_disjoint_v1/README.md:7–32。
- research/outputs/modern_confirmation_v1/README.md:58–72；mpdd_evaluation.json aggregate、mpdd_mechanism_result.json aggregate直接核过。
- research/outputs/mvtec_rotation_newrefs_v1/README.md:3–17。
- docs/RESEARCH_SCOPE.md:395–443；pcb4_reference_swap_result.json和pcb4_full_normal_variant_result.json直接核过。

## 2. 按机制去重及停止的实际含义

| 家族 | 已做内容 | 证据结论和不可跨越的边界 |
|---|---|---|
| 空间/尺度/聚合/阈值 | A/EA、crop、REGION/BOX/TOP/scan、q95/max及map×threshold交叉 | 有收益与损害；已反复证明读出/校准不是中性。不能再将“重算聚合/多尺度/条件阈值”泛称新增信息。 |
| 参考覆盖/选择/竞争 | K增长、PCB4 fixed swap、reference density/consensus/disagreement、reverse coverage/competition、gap/entropy资格 | 总体覆盖有用，但个例缺陷混同和校准改变均存在；现有GT-free选择信号未超过简单score/margin或未完成资格。 |
| 跨层/残差/配对几何 | independent mean、BNM、joint、Δ、scale/late对照、shared simplex、错配/置换控制 | 简单独立双层保留互补；锁定同token/共享权重/残差方向没有建立额外机制。不能把每个新融合名称当独立信息。 |
| 正常结构/上下文/前景 | ContextNormal、ObjectCore相关排重、PCA/Otsu/空间支持、fixed-normalKV、AB004输入梯度 | 不同失败须分开：ContextNormal触发为identity；fixedKV实际严重损伤；AB004抑制背景却新增物内正常FP、丢6原GT救回。前景不是缺陷语义。 |
| 辅助监督/迁移 | direction/BLOCK/SCALAR、within/cross-family ridge、mask reassignment、normal counterexample、随机ReLU、APRIL等 | 特征可读、正确图像对应有价值；跨族落差不是单一阈值或训练数量可解释，但缺陷形态/来源共变未隔离。 |
| 扰动/成像/复检 | TTA、gamma、四角donor、paired-response、normal probes、selective reinspection | 有TTA与风险排序局部阳性；人工图像扰动、同类normal pairing、同实物成像重复、真实缺陷前后四者不同。 |
| 效率/不确定性 | E压缩、F拒判、progressive exact decision、GPU后端 | 成本和风险结果单列；渐进检索受encoder瓶颈及强GPU完整检索支配，不能用不同历史延迟当同测基线。 |

固定NO_GO不等于整族理论失败；INVALID/数值资格STOP/NOT_RUN必须另列。典型反例：DPM非正分母及微小谱越界不是已测真实缺陷退化；旧坐标失效探针不能入科学负结果；本轮梯度原RMS资格STOP保留而修订后检测配方确实失败。

## 3. 四个新问题的重叠与真正缺口

### A. Reference coverage / action selection

不是空白：MPDD/MVTec K增长、PCB4覆盖替换、普通高分normal挑选已做。PCB4额外16正常候选中两个FC75 donor恰为原raw最大分数前1/2；不存在“还需要新指标才能发现覆盖缺口”的已证实动机。跨seed分歧92名额捕53FN，margin同预算66FN；discrepancy复检不胜随机且弱于margin。正常分数方差可任意正比例缩小而不改变排序，不能作选型效用证据。

真正未建立的是：在执行更新/二次观测之前，凭独立于目标异常标签的信息预测动作对缺陷保留的增量，同时计入动作成本、正常图与校准变化。至少需要固定动作菜单、同预算random/margin/always-action强控制、选择与校准分离、动作前后逐图结果、足够独立来源的损害事件。MPDD只有一个类/seed有≥5损失和保留，尚不能学出或验证一般风险预测器。已有oracle上限/GT参考身份干预不算此能力。该缺口是未完成证据，不是已成立的新机制；广义active/ref selection也已被本地先例表覆盖。

来源：docs/RESEARCH_SCOPE.md:395–431、925–927、951、978–982；modern_confirmation_v1/README.md:66–72；MVTEC_CALIBRATION_AUDIT.md:38–54。

### B. Normality specification / acceptable variation

已做：正常颜色/前景估计、正常特征子空间、正常反例、产品/缺陷类型oracle分组、语义任务相关性先例审查；不能再用“产品区域→缺陷”或“normal-only PCA”改名重试。AB004正常产品内alpha与真实GT组重叠；038端部GT所在F占比0说明估计F也排除真缺陷。

尚未找到的是以可审的外部产品验收规则、允许结构/材料/文字变化清单作为输入，并用与之匹配的实例级合法/非法变化对照进行评价的本地实现/资格回执。K张normal只是允许集合的样本，不定义所有未见变化是否合法；同样视觉变化在不同产品规格下可能有不同标签。这个信息缺口不能靠距离重排保证解决。

这可作为最优先澄清的“问题定义”，不是建议马上加VLM/BOM模块。需先确认规格真正存在、由谁提供、预算是什么、是否含目标缺陷知识及能否输出可验证局部证据；暂无这样的合格资产。Echo/FOCT等任务知识/前景先例已在本地查过，不能将宽泛task relevance称原创。

来源：product_attributed_rescue_v1/README.md:37–49；docs/RESEARCH_SCOPE.md:454；同页IDEAL v3:213、DE-CLIP/Res²CLIP:196。

### C. Same physical object paired observations

这是尚未通过的数据资格，不是没想到过的问题。既有gamma/rotation/corner edits是数字扰动；paired-response的normal pairs通常是不同正常图；图像-mask配对是标注绑定；ReinAD contrastive pairs按类别随机取normal；都不能冒充同一实物真实损伤前后。MIRAGE/CPMP编辑对也可能引入编辑边界且来源隔离待核。

已查ReinAD最小HDF5没有所需实物ID；ISP-AD可能同缺陷重复采集但目录/loader无可信pair manifest，未查全部潜在线索；PAD视角编号不证明背景干预固定了对象/缺陷。不可说世界上没有数据。

缺的是同实物身份、正常重复采集基线、真实缺陷前后状态、同步光照/姿态/成像元数据、配准质量和正常假变化对照。缺这些，无法区分“缺陷本身变了”和“采集变化”。应记DATA_QUALIFICATION_UNMET；不再先建新网络。

来源：docs/RESEARCH_SCOPE.md:130–132、192、203–205、235–237；crossworktree对应 *_pair_identity_qualification.json。

### D. New normal mode / generalization

已存在MIRAD正常分组：228图、307对象、10设计家族、背景标签；故“查找正常变体数据”不是全新工作。没有未见design的检测实验；没有实物ID/独立二人标注；蓝背景每家族1–2单对象图不足以定组尾阈值，多设计同帧还会跨组泄漏。FC75是已暴露单类现象，不能代替新normal模式泛化。

真正缺的是将产品设计、采集背景/节点和缺陷类型分别冻结的分组，以及在新合法模式上保持缺陷敏感性。不能用random split、same-name缺陷或背景颜色替代这些身份。普通擦除正常变化已被IDEAL等先例覆盖，normal-only预算差异也不自动构成创新。

来源：docs/RESEARCH_SCOPE.md:213–237；FACTORIAL_ADMISSION.md:7–35：同名类型数量四格可行，但crack/scratch形态跨材料不同，面积重叠后若干格不足20，不支持固定正常域和物理机制已解耦。关闭的是这次限定准入，不是证明所有数据设计不可能。

## 4. 外部worktree额外三目录

均在 /Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/；不是三个新算法，均为旧decision/maps诊断。旧results_audit日期10/28，以下10/29后补证据不能漏。

1. error_tradeoff_review_v1/review.json：保存决策复核，BOX14 FP407→315、FN908→897，净smallFN670→653，但新增65/救82、44受损源图，零新增保护不等于课程要求；未做新CI/确认、不追认旧NO_GO。
2. box14_failure_analysis_v1/{summary,receipt,audit}.json：65新增smallFN有52为原TOP2007-only；只有7条原先实际small局部命中，共丢8组件。其余“含小缺陷图被漏”不等于之前正确定位了缺陷。validation_design.json=DESIGN_FIXED_COHORT_IDENTITY_PENDING_NOT_RUN；即便允许3%有限损失，candle全类/bright仍超提议护栏。
3. top2007_support_v1/{protocol,comparison/summary,audit}.json：52撤销TOP-only小缺陷报警中48有small重叠，但排除精确GT后45仍报警、排GT+14px后19仍报警。此为热图代数不等于删除输入缺陷后的因果；97% top像素在GT外也不等于完全错报，因为smallGT覆盖率中位89.82%。W/H support Jaccard pooled AUC .718；同margin59对胜率68.6%，但clean/dim未配对AUC .447/.443方向反、candle占29对，未做独立区间/确认/新detector。是可保留有限线索，不是新性能结果；普通一致性的新颖性未建立。

精确叙述源：外部docs/RESEARCH_SCOPE.md:991–1087。audit均为同作者第二公式，不升级成独立科学审核。写作目录不视为实验，不触碰。

## 5. 综合判断

不建议把下一轮目标写成“再找一个新公式修好全部正常热点”。已有信息重排路线很多，真正未完成的主要是可识别任务语义、独立设计/采集/缺陷因素身份，以及动作效用的事前证据。最先需要的是一个能补上这些信息的可核验数据/监督合同，而不是增加模型模块。

本轮可明确交付：哪些是固定配方已否定、哪些是值得保留的有代价阳性、哪些只是数据或测量资格未满足、哪些尚未实现。不能将“未找到本地实现”提升为全球首次，也不能因某未来问题有价值自动重启旧STOP或访问新数据。
