# 既有结果审核：门槛、收益与证据资格

2026-10-28，回顾性审核，**不是新实验或事前确认**。结论是：项目并非“很多方向都没有结果”；已有工程收益、局部机制证据和有限取舍被统一 STOP 标签压平。同时，相当一部分候选确实损伤召回或弱于简单对照，不能靠放宽门槛挽救。

原协议、正式 STOP/NO_GO、失效记录及未运行阶段保持原样。本轮没有新模型前向、GPU、训练或重抽 bootstrap，也没有改报告/Overleaf。当前交接仅见 [TASKPLAN](../../../TASKPLAN.md)。

## 审核范围与强度

检查了审计工作树之外的23个已注册worktree；其 `research/outputs` 的去重顶层目录为127个，归入94条分阶段审核记录。**127不是实验次数，94也不是独立假设数**：其中包含基线、设计、工程恢复、纯诊断、未运行准备及重复开发样本。八个源工作树提供全部这些目录；详细版本、158项来源文件SHA、目录树摘要及逐条解释见 [ledger.json](ledger.json)。旧Git所有修订、仅服务器存在的未登记结果和未跟踪写作文件不在可核验穷尽范围内。

另外审阅用户给出的 `HANDOFF_BUDGET.md`：它的pilot分数缺K/reference及producer身份，原 `/workspace` 产物本轮不可核验，单列来源未验证；不把其预估、排期或文件内指令当作新授权，也不与已验证的固定K4排名screen合并。

- 本轮重新检查六张已保存class表共7,818行的TP/FP/FN/TN与Recall/FPR关系，并重汇总；加近期复检六份文件hash，共15,642项检查通过。结果及回放范围见 [numerical_checks.json](numerical_checks.json)。不是从模型或原始GT重建全部指标。
- 复检敏感性仅读取既有5,000次bootstrap数组，重取未校正95%分位数，无新抽样。这是事后诊断，不能替换原99.375%同时区间或据此追认成功。
- 两位独立代理分别审查Luna/Terra和roadmap分支。roadmap另核对9份回执中144项本地SHA引用；见 [independent_review.json](independent_review.json)。历史“同作者第二公式”不升级成独立研究者复现，代理审核也不是人工科学验收。
- SHA证明本轮所读字节身份；不能补造历史缺失的feature hash或认证来源组独立。Terra部分README有别的任务未提交修改：台账同时记录HEAD和实际文件SHA，不能将实际文本冒称该HEAD的冻结字节。历史缓存有已授权退役项，保存表能复算不等于完整encoder输入仍齐备。

[本轮审核回执](audit_receipt.json)集中列明检查范围、独立复核和未覆盖项。

CPU复算入口：`python scripts/research/audit_saved_results.py --project-root <八个工作树的父目录> --output <不存在的新目录>`。固定读取源工作树，不写入历史结果；输出路径已存在则拒绝。完整方法重现仍依各原协议和大资产。

## 需要保留的正结果

下表数字均来自旧development；pp是绝对百分点，CI通常条件于固定模型/参考/正常校准和已见类别。各行使用各自原比较器和评价路径，不能跨表拼接。来源及原状态逐项在下文台账中。

| 结果 | 已有证据 | 不能省略的限制 | 审核解释 |
|---|---|---|---|
| D035 AC读出融合 | 对同50-normal原生读出Recall +16.50pp，95%CI[12.67,20.34] | FPR +1.17pp超过自定+1pp线，个别类也受损；简单map-max有竞争力 | 有明确检出收益；完整替换目标未达 |
| A多尺度 | 对AD-P clean Recall +5.67pp、PixelAP +4.46pp | bright FPR6.19→16.37%，bank48→156MiB；672由448放大 | 有空间/召回收益和重大误报代价，适合P3受控主结果 |
| EA_split | clean Recall +3.11pp，95%CI[0.61,5.61]；地图指标继承A改善 | 联合TP仅+17且CI跨0；23/72配置Recall下降；双骨干和双尺度成本 | 有整体收益的工程组合，不是全类保护或新机制 |
| E压缩 / F拒判 | E25 bank48→12MiB；F/E-mean coverage92.88%，accepted risk9.76%对随机12.45% | 压缩非精度等效证明；拒判异常不计自动TP，人工成本另计 | 成本与可靠决策各有正证据，无须都增加AUROC |
| REGION | FPR −1.310pp，CI[-2.005,-0.662]，平均Recall不变 | 新增67次small FN、19次组件hit损失，机制对照未支持 | 明确有代价收益，不能写“无效” |
| RGB树探针 | TREE_ALL对TREE_MAP small AUC +0.167pp，CI[0.053,0.285]，六类均正 | 未达自定1pp；完整探针仍弱于HF，源异常监督及oracle阈值 | 微弱互补信息存在，未建立净方法收益 |
| 同维BLOCK读出 | 相同386维信息，LOCO AUC90.773→95.759%，+4.986pp CI[3.919,6.124] | 使用源异常标签训练，非normal-only方法成绩；BLOCK仍约等于强SCALAR，解释限本设置的尺度/有效正则化 | 最明确的设置机制证据之一，未晋级检测器不应抹掉它 |
| MVTec旋转均值 | 15类扩展Recall +2.030pp，CI[1.185,2.856]；原development gate确实通过 | 四次query成本、两视图已接近；新refs仅+0.949pp且一seed负；地图未变 | 有真实开发正结果，参考稳定性与额外计算价值仍未解决 |
| margin复检对照 | 25%配额下Recall +5.222pp，探索95%CI[3.889,6.667] | bright FPR6.19→12.39%；事后不能替换预指定discrepancy主候选 | 有代价强对照，当前不够可靠部署 |

这些结果足以支持课程Part 3的“识别失败模式、实现有依据改进、受控消融与失败分析”。不代表整个课程交付已经完成；十二类P3范围、效率/案例/报告/Demo和提交各自核验。课程要求见 [原件摘记](../../../docs/COURSE_REQUIREMENTS.md)，本轮没有重查LMS。

## 哪些门槛或测量设计确实有问题

1. **把三种问题压成一个判决。** 现象/机制存在、研究收益成立、可以替换baseline是不同主张。“每类不退、所有条件不退、原small一次不丢”可以是强替换合同，却不能同时成为“值得研究”的唯一标准。仓库§7.1早已规定三轴；本次补的是历史证据解释，不改旧门。
2. **主效应门超过当前任务的天花板。** 正常响应反演要求比raw提高至少5pp，而raw固定/重匹配已达99.22%/97.66%，可提升空间仅0.78/2.34pp。当前门在此任务上不可能通过；inverse也确实等于raw，故既不能声称有隐藏收益，也不能据此否定所有反演机制。未来开发预检应先确认难度与动态范围。
3. **比例没有合法零点。** DPM中心化q90在三类为非正，比值无法回答“尾部降低百分比”；三类FP实际0→0。应归测量资格问题，不能归为性能恶化。最终谱约束微小越界另列工程FAIL，不能混成真实缺陷负结果。
4. **二分类支持不足被误读成候选无信号。** 探针连续rho0.520，CI[0.281,0.676]；challenge仅1/128检出，AUC未定义。保留跨族敏感度关联，但简单对照增益CI跨0、真实缺陷桥接未跑；这轮不能回答漏检预测成败。
5. **硬切点把“略低于目标”写成“零收益”。** MVTec新refs +0.949pp距1pp仅0.051pp；RGB树+0.167pp小而可测；正常几何1/12拒绝已是8.33%，5%线实际上要求该cell零拒绝。这些都需效应量、区间和分母解释。不能因为接近阈值就改判通过，seed异质性等独立问题仍在。
6. **容差失败与方法失败混淆。** PhotoMaxCal parity 4.281e−6高于1e−6后停止，没有候选效果。需要输入身份、算子误差来源及下游决策敏感性依据，才能制定下一版本容差；当前不能直接说误差无害。旧向量探针11,473/11,520坐标错位则是明确INVALID，不能进入科学负结果计数。

同时区间本身不是错误：它回答一组效应能否同时覆盖。单个“全部共同条件均成立”的交并检验，与“任一臂显著就算成功”是不同的多重比较问题；未来应从主张推导检验设计，不能机械叠加所有校正，也不能一律去掉校正。反复尝试大量候选后，这些条件CI尤其不能消除方法选择偏差。统计原则参考[FDA Multiple Endpoints (2022), §III.B–C, pp.8–9](https://www.fda.gov/media/162416/download)；这里只采用共同终点与功效的统计区分，不把临床监管要求套作CV门槛。

## 哪些停止并非仅因过严

- **RDR**：clean Recall/AUROC差的95%CI均完全为负；四条件独立NN控制FP/FN均优于完整候选。改门槛不能证明锁定对应的额外价值。
- **修正坐标后的方向头**：对SCALAR AUC −5.03pp，CI[-6.30,-3.83]。后续BLOCK证明设置有影响，但恢复到标量附近不等于超越标量。
- **RGB配准撤警**：少64次FP，却多221次FN，Recall −3.07pp；存在信息不代表足以安全撤警。
- **当前discrepancy复检**：相对随机的Recall差只有+0.048pp，探索95%CI[-0.963,1.058]；相对margin −4.778pp，CI[-6.113,-3.500]。换用95%区间也没有救回证据。固定最终阈值后第二尺度只救12次、损57次；亮光误报和单类伤害另外失败。
- **预算反转**：正式INCONCLUSIVE来自风险匹配资格，但八个平均TPR差同时区间全在AD>AC一侧。放松FPR匹配也不会凭空出现稳定平均反转；不能据此推翻全部预算研究。
- **多数固定head/空间约束**：noise head、pixel-paste、selfmatch、深度替换、reverse coverage等实际增加漏检或损伤排序。胜过破坏控制只能说明关系有信息，不能自动胜过强baseline。

ContextNormal另属一类：三臂输出完全不变，算法内部适用/触发规则让它成为identity。它没有实现收益，也没有充分检验纯正常context假设；这里是内部触发门和样本支持问题，不能简单归咎于评价CI过严。

## 对下一步的明确建议

**先用A/EA_split加成本、拒判与失败案例收敛课程P3，不再把“找到全面替换的CVPR候选”当课程完成前提。** 预算分析作公平性辅线；保留探针的连续信号，但不继续原二分类screen。当前discrepancy路由、RDR、撤警和失败head版本维持停止。

研究潜力优先保留在两个已有事实：更高计算/尺度确有检出机会，而读出、校准与特征尺度决定这些机会能否兑现；BLOCK也说明部分“无可迁移信息”的旧解释过强。这些可形成后续窄问题，但本轮没有验证新颖性或确认集增益。旋转均值是强简单对照，不能包装成新的CVPR机制。

未来如新立协议，先做G0语义/数值与动态范围预检；一个主要问题、一项主要收益，代价另列，给δ/ε实际错误数和可识别精度依据。用`有收益且代价可接受 / 有代价收益 / 不确定 / 当前版本不支持 / INVALID / NOT_RUN`分别解释，保留原任务动作。任何新确认都先冻结未参与选择的数据身份，不能把旧六类、MVTec已暴露查询或重复seed当独立验证。**这轮审核不自动启动后续实验。**

## 全部目录与阶段台账

以下为[机器台账](ledger.json)的同源可读视图。原状态是各阶段的历史判决；审核解释只补充分层结论。多行可对应同一目录的不同阶段，准备family可含多个目录。详细原路径、commit和字节SHA以机器台账为准。

<details>
<summary>展开94条逐项审核</summary>

### 主线与近期验证

**R001 · `course_p1p2`, `course_p1p2_visa12_v1`, `course_p1p2_mvtec_ad_v1`**

原状态：`BASELINE_CLOSEOUT / 具体版本见回执`。审核：`BASELINE`。

六类D033、VisA十二类348 class-config、MVTec十五类435组均是已完成基线证据。MVTec共享效率195配置/4680计时为修订后的完成项，旧isolated NOT_RUN保留；VisA旧六类历史特征字节连续性仍UNKNOWN。基线完成不等于P3贡献、人工验收或课程提交。

处理：用于报告公平基线；保持shared与isolated、历史身份与当前数值复算的区别。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p1p2/REPORT_READY.md>)；精确来源与其他证据见机器台账。

**R002 · `ad_upsampling_d027`**

原状态：`NO_GO_CURRENT_M2`。审核：`NEGATIVE_CURRENT_IMPLEMENTATION`。

四类96图/单seed：AnyUp query-only相对原448 AUPRO5 −13.11pp、AUROC −8.33pp、TP30→23、FP2→3；不是仅门槛过严。M3后处理PixelAP +6.71pp而AUROC −3.82pp，保留局部取舍。不否定所有上采样。

处理：停止当前接法，保留小规模负结果和局部定位对照。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/ad_upsampling_d027/README.md>)；精确来源与其他证据见机器台账。

**R003 · `course_p3_readout_v1`**

原状态：`完成，工程目标未达到`。审核：`BENEFIT_WITH_TRADEOFF`。

AC P对同50-normal B1 Recall +16.50pp，95%CI[12.67,20.34]；FPR +1.17pp而原容忍+1pp，局部类别也退化。AD P FPR −2.50pp CI[-4.11,-0.87]、Recall增益不确定。把这轮称完全无效错误；AC主收益清楚，但不优于全部简单读出。

处理：保留P3有效改进/取舍，不能追认原门槛通过。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_readout_v1/README.md>)；精确来源与其他证据见机器台账。

**R004 · `course_p3_hotspot_v1`**

原状态：`停止扩大路线`。审核：`MIXED_ARMS`。

AC median校正C AUROC +0.56pp CI[0.11,1.00]，PixelAP +1.01pp、AUPRO5 +1.04pp，但Recall −0.67pp且小区域丢25增4；AD C Recall −2.33pp，H更明显退化（AD −13.72pp）。C有限排序/定位信号与H伤害须分开；正常IQR退化到epsilon是实现风险线索，不是已识别全部成因。

处理：保留C取舍；停止当前H与无代价鲁棒性主张。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_hotspot_v1/README.md>)；精确来源与其他证据见机器台账。

**R005 · `course_p3_crossmodel_v1`**

原状态：`主E-soft及完整门槛未达`。审核：`MIXED_ARMS`。

E-soft Recall仅+0.278pp CI[-2.500,2.779]，缺少额外收益；E-mean对AD-P Recall +3.111pp CI[0.556,5.611]、FP57→45，但seed29 fryum FPR +6pp、正常重划分6/16通过。原地图不变且联合TP1318→1254。E-mean是有价值工程对照，不追认E-soft成功。

处理：保留简单均值融合及尾部诊断，不宣称分类改善即定位改善。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md>)；精确来源与其他证据见机器台账。

**R006 · `course_p3_af_v1`**

原状态：`A–F固定矩阵完成，A优先但未替换`。审核：`MULTIPLE_POSITIVE_RESULTS`。

A对AD-P Recall79.611→85.278%、PixelAP48.650→53.111%，bright FPR6.185→16.370%；B减bank/FPR但增FN；C CutPaste有限定位信号，scar差；D均值融合分类收益；E25 bank48→12MiB且clean AUROC仅−0.054pp（非精度等效证明）；F/E-mean coverage92.88%、accepted risk9.76%对同coverage random12.45%，风险差CI[-3.42,-1.93]pp。F有141次异常需人工复核，不计自动TP。A672是448放大，不是原图新细节。

处理：课程主证据：A空间收益、D/EA决策、E成本、F风险；分别报成本/伤害，不要求全部方向同获胜。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_af_v1/RUN_CONCLUSION.md>)；精确来源与其他证据见机器台账。

**R007 · `course_p3_rhpm_v1`**

原状态：`COMPLETE_VERIFIED / NO_GO；S2/S3 NOT_RUN`。审核：`TRADEOFF_WITH_UNSUPPORTED_MECHANISM`。

bright AUROC +0.532pp、FPR −1.907pp，但Recall −2.667pp CI[-3.778,-1.556]；clean Recall也无正收益。区域留出与共享/随机排除近似且无额外稳定收益；不能称留出机制成立。

处理：停止本版本；保留亮度取舍与受控失败，不误把未运行后续阶段算失败实验。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md>)；精确来源与其他证据见机器台账。

**R008 · `course_p3_rdr_v1`**

原状态：`COMPLETE_VERIFIED / NO_GO；S2/S3 NOT_RUN`。审核：`NEGATIVE_CURRENT_IMPLEMENTATION`。

clean FN367→411，Recall差95%CI[-3.278,-1.722]pp、AUROC差[-1.562,-0.577]pp；六类FN均增加。独立NN控制R4四条件FP/FN均少于R6；细节单图PixelAP仅5.213%。停止有实质依据，放宽门槛无助于证明机制。R2原图672另有召回/FP取舍。

处理：保留负结果，停止锁对应RDR版本。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md>)；精确来源与其他证据见机器台账。

**R009 · `course_p3_dpm_v1`**

原状态：`S0 NO_GO / spectral audit FAIL；S1–S3 NOT_RUN`。审核：`MEASUREMENT_AND_ENGINEERING_LIMITED`。

三类中心化identity q90非正使比例门不可辨识，三类FP实际0→0；不能称误报恶化。谱界8/108适配器超0.250001，最大0.250001779，微小但原FAIL保留。主M5对普通M7 copy检出仅+0.0694pp CI[-0.0694,0.2431]；缺乏机制增益，未测真实AUROC/PixelAP。

处理：归为资格设计问题加弱合成证据；不宣称真实缺陷方法已被证伪，也不后改容差放行。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md>)；精确来源与其他证据见机器台账。

**R010 · `course_p3_decoupled_v1`, `course_p3_ea_closeout_v1`**

原状态：`MACRO_SYSTEM_CANDIDATE / CLOSEOUT_COMPLETE`。审核：`POSITIVE_ENGINEERING_CANDIDATE`。

EA50对AD-P clean Recall +3.111pp CI[0.610,5.611]、PixelAP +4.46pp、AUPRO5 +3.03pp；四条件macro点值改善。联合TP+17及FPR差区间跨0；23/72配置Recall下降、8配置FPR退化>2pp。分类来自E-mean、地图来自Amulti，不是新独立机制，也未保留Amulti全部召回。

处理：优先作为课程P3工程主结果；类别退化和AC+DINO448/672预算完整披露；不自动替换或宣称新颖。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_subspace_v1/README.md>)；精确来源与其他证据见机器台账。

**R011 · `course_p3_subspace_v1`**

原状态：`PCA_NN/PCA99未进入鲁棒性扩展`。审核：`BENEFIT_WITH_TRADEOFF`。

同PIL GT口径PCA_NN对AD-P AUROC96.0248→96.7191%、PixelAP48.5927→51.8620%、FPR5.4074→4.4815%，AUPRO5却81.6406→80.9215%；强于Random_NN但不保留Amulti优势。PCA99节省bank但Recall76.67%。不跨OpenCV/PIL GT表拼数值。

处理：保留正常子空间信号；停止原联合目标版本，不宣称混合臂省bank。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_subspace_v1/README.md>)；精确来源与其他证据见机器台账。

**R012 · `course_p3_ea_calibration_v1`**

原状态：`EA203保留为扩量对照，类别保护失败`。审核：`BENEFIT_WITH_TRADEOFF`。

50→203阈值正常图后capsules四条件Recall +4.67–5.67pp且FPR0；clean总体Recall82.72→84.39%、FP45→40；bright FP70→90、shift50→53。fit50+threshold203=253适配正常图，reference另计。更大预算有收益也有尾部风险。

处理：保留EA50/EA203同尾概率对照；不能把扩量等同所有条件更稳。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_ea_calibration_v1/README.md>)；精确来源与其他证据见机器台账。

**R013 · `course_p3_brightness_probe_v1`**

原状态：`LINEAR_CORRECTION_NO_GO`。审核：`NORMAL_ONLY_DIAGNOSTIC`。

candle bright响应MAE减少约27%，dim却增加20–30%；六类没有同时过双方向三seed25%改善线。正负亮度响应不对称得到支持；未评校正后真实检测。

处理：保留非对称响应现象，停止单斜率形式，不当作真实缺陷性能失败。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_brightness_probe_v1/README.md>)；精确来源与其他证据见机器台账。

**R014 · `course_p3_ea_mechanism_v1`**

原状态：`COMPLETE_DIAGNOSTIC / JOINT_READOUT_HYPOTHESIS_SUPPORTED`。审核：`DESCRIPTIVE_NOT_CAUSAL`。

max(g,l)=(g+l)/2+|g-l|/2恒等分解成立；增亮AC主导通道切换30–52%，四类正常高尾由局部主导。高尾按max相关分数选择存在定义性富集，不证明物理因果或联合分布校准有效；后续JOINT203须另判。

处理：保留读出结构分析，不把HYPOTHESIS_SUPPORTED解释为检测机制已证实。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_ea_mechanism_v1/README.md>)；精确来源与其他证据见机器台账。

**R015 · `course_p3_joint_calibration_v1`**

原状态：`JOINT203不采用`。审核：`BENEFIT_WITH_TRADEOFF`。

对EA203 bright FP90→72、Recall80.89→81.72%；capsules四条件Recall −1.33至−6.67pp，新增149次small图像FN（58原图）/75原small命中损失，差值CI跨0。不能用总体点值覆盖保护伤害。

处理：停止当前联合校准；保留有限取舍，不选有利类别拼系统。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/course_p3_joint_calibration_v1/README.md>)；精确来源与其他证据见机器台账。

**R016 · `p3_crop_boundary_v1`**

原状态：`多阶段NO_GO；回退MECHANISM_ONLY_NO_GO`。审核：`MULTISTAGE_BENEFIT_AND_HARM`。

六类HF相对同实验AD-P Recall79.319→87.389%、AUROC95.444→97.045%、FPR5.972→9.611%；低细节Lo同样有收益，不能归因高频。边界接管降低部分位移FP却损边缘GT；moving未联合通过；static回退local PRO5 +7.55pp但净增1FN/1FP。含R/Q筛查、两类pilot、完整六类、等FPR oracle、边界/移动、逐图归因及回退；oracle不作部署。

处理：保留裁块收益与局部修复机制，停止既定边界/回退版本；不将25/72通过率当独立实验成功率。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/p3_crop_boundary_v1/README.md>)；精确来源与其他证据见机器台账。

**R017 · `cvpr_feasibility_v1`**

原状态：`CPU资格/正常几何诊断完成`。审核：`MEASUREMENT_QUALIFICATION`。

移动几何v2在reference/shift单cell拒绝1/12=8.33%超5%线，整数支持太粗；保守外框语义未通过，数值复算不能认证语义。低细节同样收益与校准预算须分离。此资格失败不证明所有裁块无效。

处理：保留几何/支持限制与历史失败；未来门槛应先核对样本分辨率。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/docs/RESEARCH_SCOPE.md>)；精确来源与其他证据见机器台账。

**R018 · `feature_controls_normal_v1`, `feature_method_controls_normal_v1`**

原状态：`COMPLETE_VERIFIED；研究GO未建立`。审核：`NORMAL_RANKING_DIAGNOSTIC`。

H/L×检索容量12臂21600行，6读出头129600行独立核验；同信息简单评分仍有正常排序残差。此为正常诊断，不能直接推出检测增益或缺陷信息丢失。

处理：作为竞争解释/控制证据，不重复算作多个检测失败。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/docs/RESEARCH_SCOPE.md>)；精确来源与其他证据见机器台账。

**R019 · `rank_error_bridge_v1`**

原状态：`HF top-only NO_GO`。审核：`NEGATIVE_CURRENT_IMPLEMENTATION`。

HF top-only FP407→604、FN908→970，五保护项均失败；H/L改变导致双向错误交换。不是只因过严格CI停止。

处理：停止top-only读出；保留排序与真实错误桥接。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/docs/RESEARCH_SCOPE.md>)；精确来源与其他证据见机器台账。

**R020 · `local_response_diagnosis_v1`**

原状态：`pixel-supported NO_GO`。审核：`BENEFIT_WITH_TRADEOFF`。

64图/12描述诊断后完整pixel-supported gate少163次FP、多188次FN（100small）；FPR差CI[-4.78,-3.34]pp、Recall[-3.24,-2.03]。最终二值像素图恒等，定位/像素FP未改善；不能只展示旧242次被保护观测。

处理：保留明确误报/漏检取舍，停止统一撤销pixel-empty报警。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/docs/RESEARCH_SCOPE.md>)；精确来源与其他证据见机器台账。

**R021 · `context_normal_v1`**

原状态：`COMPLETE / NO_GO；机制INCONCLUSIVE`。审核：`NO_EFFECT_WITH_LOW_TRIGGER_SUPPORT`。

四臂46080决策；三新臂对HF零变化。407FP仅48可进入支持判断且全candle，无观察满足全部witness。算法内部支持/触发门把方法锁成identity，需与统计晋级门区分；保住Recall不能当保护机制成功。

处理：停止冻结v1；记录适用支持不足，不普遍证伪上下文。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/docs/RESEARCH_SCOPE.md>)；精确来源与其他证据见机器台账。

**R022 · `context_normal_mechanism_v1`**

原状态：`NO_ADDED_VALUE_ESTABLISHED_FOR_CURRENT_CONTEXT_ROUTE`。审核：`SMALL_SAMPLE_INCONCLUSIVE`。

16点Context/Center AUROC0.8594/0.9688，差CI[-0.375,0.03125]；结构adequate率更高但12个双参照adequate点两者AUC均1。8异常仅1图存在干净外环候选，严格纯正常context机制支持不足；agent视觉不等于独立人工gold。

处理：保留结构匹配现象，停止当前增益主张，不称总体显著劣势。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/context_normal_mechanism_v1/README.md>)；精确来源与其他证据见机器台账。

**R023 · `locality_intervention_v1`**

原状态：`NO_GO_FOR_FIXED_LATE2_CANDIDATE`。审核：`PHENOMENON_WITH_NEGATIVE_INTERVENTION`。

固定中心像素下远处内容在第3层即改变中心表征；late2在四干预中3个中位漂移放大，仅1个−3.5%，局部合成响应保留10/10。现象成立，阻断候选未选择性消除干扰；不是整体坍缩。

处理：保留早期混合诊断；停止late2，不宣称真实缺陷收益或新颖性。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/locality_intervention_v1/README.md>)；精确来源与其他证据见机器台账。

**R024 · `backbone_real_defects_v1`**

原状态：`V2完成；V3未获权/未运行`。审核：`PARTIAL_NOT_COMPARATIVE_RESULT`。

V2共1098 forward/811文件复核；尚未读GT作本轮指标。V3没有正式推理回执；环境准备不是模型评价。

处理：不得计入V3负结果或声称双模型比较完成。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/backbone_real_defects_v1/README.md>)；精确来源与其他证据见机器台账。

**R025 · `p3_direction_d041`, `p3_crossmodel_design_20261022`, `p3_design_20261022`, `reference_small_defects_review`, `p3_visa12_protocol`, `literature_review`, `p1_cpu_prep`, `spatial_cpu_prep`, `three_model_cpu_prep`, `p3_delivery_20261022`**

原状态：`诊断/设计/文献/准备/交付记录`。审核：`SUPPORTING_NOT_NEW_METHOD_RESULT`。

D041曲线/预算方案后来已有EA203实际结果；D039交叉统计服务D040；早期准备和文献不是新模型效果。保留历史NOT_RUN语境，不让旧计划覆盖后续完成状态。来源读取不等于论文复现。

处理：保留为可追溯附件，不计入方法失败率；课程所有part不能省略。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-few-shot-anomaly-detection/research/outputs/README.md>)；精确来源与其他证据见机器台账。

**R026 · `probe_detectability_v1`**

原状态：`INCONCLUSIVE_STOP；B NOT_RUN`。审核：`CONTINUOUS_SIGNAL_BINARY_SUPPORT_FAILURE`。

跨编辑rho0.5204 CI[0.2809,0.6762]；比最佳简单对照的增益CI[-0.0724,0.4400]。challenge仅1/128检出，二分类AUC未定义/有效bootstrap0，不能记0.5或解释成探针无信息；16screen源图不能当128独立样本。

处理：保留连续关联；若未来另立试验先在独立正常开发池校准动态范围，本次不重启。

[首读证据](</Users/kaigeliang/course/y3/cv/project/probe-detectability/research/outputs/probe_detectability_v1/README.md>)；精确来源与其他证据见机器台账。

**R027 · `budget_ranking_v1`**

原状态：`INCONCLUSIVE_STOP`。审核：`NO_OBSERVED_STABLE_REVERSAL_WITH_RISK_MISMATCH`。

等预算B20/40/60的AD−AC平均TPR +7.38/+12.67/+13.36pp，八同时CI全为正；B20保守部署反转9.8%、smoothed0.2%。正式风险匹配未过，不能改状态为NO_SIGNAL；但放宽资格也不能造出平均排名反转。预算只匹配target正常数量，不匹配辅助监督。

处理：保留公平预算/离散化分析为辅线，不优先扩大排名反转课题。

[首读证据](</Users/kaigeliang/course/y3/cv/project/budget-ranking/research/outputs/budget_ranking_v1/README.md>)；精确来源与其他证据见机器台账。

**R028 · `selective_reinspection_v1`**

原状态：`TRADEOFF_STOP`。审核：`ROUTER_UNSUPPORTED_CONTROL_HAS_TRADEOFF`。

25% discrepancy vs random Recall +0.048pp，回顾性95%CI[-0.963,1.058]；vs margin −4.778pp CI[-6.113,-3.500]。bright FPR6.185→12.278%、pipe_fryum clean Recall−8.667pp；固定最终阈值下换二尺度救12损57，非只CI门槛问题。margin vs none +5.222pp CI[3.889,6.667]，但bright FPR12.389%，有代价信号保留。

处理：停止signed差路由；保留oracle机会和margin强对照，不事后换主候选或部署。

[首读证据](</Users/kaigeliang/course/y3/cv/project/selective-reinspection/research/outputs/selective_reinspection_v1/README.md>)；精确来源与其他证据见机器台账。


### 区域、监督与读出诊断

**R029 · `multiscale_region_v1`**

原状态：`NO_GO`。审核：`TRADEOFF_WITH_MECHANISM_INCONCLUSIVE`。

10臂115200测试分数；REGION FPR -1.3102pp，95%CI[-2.0047,-0.6620]，Recall持平；FP407→352、FN908→908；67次新small FN（41原图）、19次hit损失。相对MULTITOP small pAUC +0.1321pp，CI[-1.2063,1.4544]；BOX14点值更好。旧六类development、重复seed/condition观察，未独立确认。

处理：保留误报收益及逐例伤害为课程案例；不把系统保护失败解释为无收益，不晋级复杂空间机制。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/multiscale_region_v1/results/gates.json>)；精确来源与其他证据见机器台账。

**R030 · `multiscale_region_v1`**

原状态：`COMPLETE_SAVED_SCORE_DIAGNOSIS`。审核：`DIAGNOSTIC_CONSTRAINT_SUPPORTED`。

固定REGION排序保全部原small图像报警的oracle最少513 FP，逐condition oracle仍418，对HF407；仅保护原已局部命中small的oracle下界273。是固定排序的阈值可行性界，不是部署结果或新算法。

处理：保留不能仅调单阈值实现原全体保护目标的结论；不扩展为全部条件化方法不可能。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/multiscale_region_v1/diagnosis/receipt.json>)；精确来源与其他证据见机器台账。

**R031 · `multiscale_region_v1`**

原状态：`COMPLETE_LOST_LOCAL_HIT_DIAGNOSIS`。审核：`DESCRIPTIVE_SIGNAL_ONLY`。

15次损失对应12原图/19组件；盲峰blob15/15与small相交，峰值点11/15在small内，3次无正常FP对照。位置条件排序0.800、W占比0.725、环带0.480；选择偏差与重复观测，不是检测器AUROC。

处理：保留局部候选仍在但被读出否掉的证据；位置与分支线索不作为新报警规则。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/multiscale_region_v1/lost_local_hits/closeout.json>)；精确来源与其他证据见机器台账。

**R032 · `rgb_context_probe_v1`**

原状态：`NO_GO_RGB_CONTEXT_SCREEN`。审核：`COMPLEMENTARY_SIGNAL_MECHANISM_NOT_ESTABLISHED`。

11737 blob/5臂；旧困难子组CTX排序0.8479对HF0.4396，全体CTX0.7987/FULL0.8014/HF0.8788。没有完整报警成绩；capsules clean/dim/bright正常FP对照仅303.JPG，5051无blob观测无RGB分数。

处理：保留受限互补现象，停止当前遮挡中心必要性主张；不能推断整个类别或RGB一般无效。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/rgb_context_probe_v1/closeout.json>)；精确来源与其他证据见机器台账。

**R033 · `rgb_hf_aux_v1`**

原状态：`NO_GO_RGB_HF_AUX`。审核：`SMALL_BENEFIT_WITH_REAL_HARM`。

六臂69120分数；WEAK_FULL FP407→393、FN908→920；FPR -0.3472pp，CI[-0.6809,-0.0417]，Recall -0.1667pp，CI[-0.5972,0.2361]；49次新small FN/15 hit损失。49次中24仅分数修正足够、16仅阈值足够、2两者各自足够、7共同作用。

处理：保留小误报收益及副作用；不能以未达1pp写成零收益，也不能只修校准解释全部损伤。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/rgb_hf_aux_v1/evaluation/receipt.json>)；精确来源与其他证据见机器台账。

**R034 · `rgb_witness_verifier_v1`**

原状态：`NO_GO_REGISTERED_NORMAL_WITNESS`。审核：`SUBSTANTIAL_RECALL_HARM`。

六臂完整；FP407→343(-64)，FN908→1129(+221)；Recall -3.0694pp，CI[-4.0281,-2.1667]；128次新small FN（37原图）/151 hit损失。285次撤警仅64次正确；正确配对优于打乱，但安全撤警未建立。

处理：停止当前撤警版本；保留配对包含信息的有限消融结论，不因放宽零损失要求掩盖221次新增FN。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/rgb_witness_verifier_v1/evaluation/receipt.json>)；精确来源与其他证据见机器台账。

**R035 · `cached_information_probe_v1`**

原状态：`NO_TRANSFERABLE_RGB_INFORMATION_GATE`。审核：`SMALL_COMPLEMENTARY_SIGNAL_SUPPORTED`。

77次使用真实源异常标签的CPU拟合；TREE_ALL-TREE_MAP small AUC +0.1670pp，95%CI[0.0534,0.2848]，六类正；pAUC +0.9836pp，未达自定1pp。完整TREE_ALL95.8320%仍低于HF95.9346%；oracle新增82次small FN/11 hit损失。旧closeout vector BLOCKED是历史状态，后续已完成。

处理：纠正无信息解读，保留小信号；不能当normal-only或部署方法收益。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/cached_information_probe_v1/run/receipt.json>)；精确来源与其他证据见机器台账。

**R036 · `latent_information_probe_v1`**

原状态：`INVALIDATED_FOR_INTENDED_HF_PEAK_HYPOTHESIS`。审核：`INVALID_ENGINEERING`。

yx/xy错误使11473/11520位置错，涉及960原图；SCALAR及全部向量学习臂受影响，RAW_HF不受影响。旧parity/NN/指标审核只认证错误输入的一致性，不能认证峰值语义。

处理：保留原错误证据但从有效科学负结果中剔除；引用修正版，不据旧负数值否定表征。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/latent_information_probe_v1/INVALIDATED.json>)；精确来源与其他证据见机器台账。

**R037 · `defect_evidence_location_v1`**

原状态：`INITIAL_RUN_INVALIDATED_SUPERSEDED_BY_CORRECTED`。审核：`CORRECTED_MEASUREMENT_WITH_LIMITED_DIAGNOSIS`。

原run继承转置位置而无效，corrected有效。670次HF small FN中234次真正峰在small内(34.93%)，387名义token足迹相交；固定K3/K5仍只覆盖234/234。足迹不是ViT感受野；位置正确不证明编码缺陷。

处理：只引用corrected；保留已选对点仍漏检及当前正blob top-k不能增加漏检覆盖的观察。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/defect_evidence_location_v1/INITIAL_RUN_INVALIDATED.json>)；精确来源与其他证据见机器台账。

**R038 · `latent_information_probe_repaired_v1`**

原状态：`COMPLETE_VERIFIED_NO_GO_CORRECTED_COORDINATES`。审核：`FIXED_READOUT_NEGATIVE`。

正确坐标4923 view补编码、55拟合；LOCO DIRECTION90.8228%对SCALAR95.8522%，-5.0294pp，CI[-6.3000,-3.8284]；oracle192FP下small FN617→1266，新增776/挽救127/hit损失966。真实源异常监督，旧六类development，不是normal-only；重复观察不是独立原图。

处理：停止当前逐通道标准化固定线性方向头；不能归纳backbone无信息，后续BLOCK机制结果须并读。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/latent_information_probe_repaired_v1/completion_receipt.json>)；精确来源与其他证据见机器台账。

**R039 · `latent_ranking_diagnosis_v1`**

原状态：`COMPLETE_SAVED_PREDICTION_CPU_DIAGNOSIS`。审核：`DESCRIPTIVE_EXPLANATION_ELIMINATION`。

零拟合保存预测分析；fold内方向GROUP5-LOCO差4.9208pp，pooled4.6039pp；GT外贡献60.41%差距，小GT内仍差4.7196pp。训练GT外峰26.70%-32.55%，不是认证错误patch标签或监督因果比例。

处理：排除fold概率混合为主解释；保留监督/选点线索但不声称删GT外样本即可修复。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/latent_ranking_diagnosis_v1/receipt.json>)；精确来源与其他证据见机器台账。

**R040 · `fixed_query_reference_sensitivity_v1`**

原状态：`COMPLETE_DESCRIPTIVE_CPU_ANALYSIS_NO_METHOD_PROMOTION`。审核：`WEAK_HETEROGENEOUS_SIGNAL`。

11520固定query×3原K4库=34560匹配；严格距离+HF匹配91对，真small更稳定比例：距离49.45%、方向60.44%，capsules方向18.75%；方向敏感性与跨类排序损失平均Spearman+0.133。尾部JSON失败从已保存数组恢复核验，没有重跑producer。

处理：保留参考影响方向的描述，不能认定主要迁移失败原因或采用统一不稳定即正常规则。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/fixed_query_reference_sensitivity_v1/completion_receipt.json>)；精确来源与其他证据见机器台账。

**R041 · `supervision_readout_control_v1`**

原状态：`COMPLETE_CPU_DIAGNOSTIC_NOT_METHOD_PROMOTION`。审核：`SETTING_MECHANISM_SUPPORTED_METHOD_UNQUALIFIED`。

220次等预算标签×读出拟合；同维BLOCK使LOCO90.7733→95.7594%，+4.9861pp，CI[3.9188,6.1237]；已见/跨类差4.9208→1.2167pp。POINT_GT反降86.1626%。PCA16为96.1766%，small FN617→563但新增116/hit损失38。BLOCK约等于SCALAR95.8067%；源异常监督、oracle阈值，条件于固定训练模型。

处理：突出同维块尺度/有效正则化机制成功，不将未晋级等同无价值；75.27%仅本设置差距减少，不是全部迁移失败因果占比。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/supervision_readout_control_v1/completion_receipt.json>)；精确来源与其他证据见机器台账。

**R042 · `anchored_readout_control_v1`**

原状态：`NO_GO_FIXED_ANCHORED_READOUT`。审核：`METHOD_GAIN_INCONCLUSIVE_WITH_REAL_HARM`。

44次PCA/random×joint/anchor拟合；主ANCHOR_PCA16 LOCO96.1308%，对SCALAR+0.3241pp，CI[-0.3431,1.0327]；相对SCALAR新增109/挽救165次small FN、32 hit损失。协议仅delta>0和CI>0，无1pp门槛。PCA对固定随机投影+0.7530pp，CI[0.0586,1.4880]，单随机控制/多对比仍有限。

处理：保留PCA有限机制信号；当前锚定头停止，不能声称仅被高效应门槛杀死或事后挑次臂晋级。

[首读证据](</Users/kaigeliang/course/y3/cv/project/aiaa3201-cvpr-roadmap/research/outputs/anchored_readout_control_v1/protocol.json>)；精确来源与其他证据见机器台账。


### 旋转、筛查与接入准备

**R043 · `mvtec_query_rotation_screen_v1`**

原状态：`SCREEN_QUALIFIED_FOR_FURTHER_STUDY`。审核：`POSITIVE_DEVELOPMENT_SCREEN`。

MVTec四类96开发查询：四视图分数均值 FP/FN 1.00/7.00→1.33/5.00，AUROC .97396→.97743；条件bootstrap TP差+2/48，95%CI[0,4.67]，FP差+.33[0,1]。确有继续开发资格，非独立确认；4×query成本。

处理：列为真实正向信号，保留成本与区间含零；不写成方法成功。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/mvtec_query_rotation_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R044 · `mvtec_rotation_expanded_v1`**

原状态：`DEVELOPMENT_GATE_MET`。审核：`POSITIVE_DEVELOPMENT_GATE_MET`。

15个已暴露MVTec类、1629查询：四视图−单视图Recall +2.03049pp，FPR −0.74421pp，AUROC +0.29670pp；三seed Recall均正；条件95%CI Recall[+1.185,+2.856]pp。小组件联合+0.0405pp，地图未变；最差transistor Recall−8.333pp。注册门真通过。

处理：结果索引必须显式保留成功；不把小组件报警变化称定位改进，未独立确认。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/mvtec_rotation_expanded_v1/README.md>)；精确来源与其他证据见机器台账。

**R045 · `mvtec_rotation_newrefs_v1`**

原状态：`DEVELOPMENT_GATE_NOT_MET`。审核：`POSITIVE_MEAN_BELOW_THRESHOLD_REFERENCE_UNSTABLE`。

相同1629查询、另三套disjoint K4 references：四视图Recall +0.948924pp，FPR −0.10669pp，AUROC +0.30067pp，小组件+0.02982pp；距≥1pp Recall门只差0.05108pp。seed Recall变化−0.513、+1.862、+1.498pp，说明参考敏感性；不是零收益。

处理：保持正式未通过，同时报告连续效应与距离门槛；不可事后将门槛降至0.9pp冒充通过。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/mvtec_rotation_newrefs_v1/README.md>)；精确来源与其他证据见机器台账。

**R046 · `mvtec_rotation_paired_audit_v1`**

原状态：`COMPLETE_POSTHOC`。审核：`INCONCLUSIVE_EXTRA_COMPUTE_VALUE`。

四视图−两视图Recall +0.124pp，95%CI[−0.731,+0.936]；FPR−0.554pp CI[−1.765,+0.583]；三seed Recall+1.502,−.656,−.473pp，transistor−20pp。小组件联合−.280pp。

处理：区分四视图对单视图的正收益与四对二尚无稳定优势；不声称4视图最佳。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/mvtec_rotation_paired_audit_v1/README.md>)；精确来源与其他证据见机器台账。

**R047 · `mvtec_direction_pair_audit_v1`**

原状态：`COMPLETE_POSTHOC`。审核：`POSTHOC_DESCRIPTIVE_NOT_SELECTION`。

六个两角分数组合Recall .87235–.88306、FPR .06802–.09924；仅0+180预注册，其余事后。非零角两组需原图mask前向，实际3次query而非2次。

处理：保留方向异质性，不从六组挑赢家；AD2仅有限路径历史检查，未建立未曝光。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/mvtec_direction_pair_audit_v1/README.md>)；精确来源与其他证据见机器台账。

**R048 · `spatial_capped_normal_tail_v1`**

原状态：`HEADER FROZEN/NOT_RUN; completed SCREEN_CRITERIA_NOT_MET`。审核：`BASELINE_BENEFIT_WITH_MECHANISM_TRADEOFF`。

15类相同MVTec保存网格，10fit+10cal：candidate−single Recall +0.91105pp、FPR −0.71926pp、AUROC +0.18421pp；对shuffled Recall +1.68760pp但FPR +0.54084pp，原门要求FPR≤−.2pp。小组件联合−.23057pp，cap−uncapped小组件0，screw Recall−7.563pp。

处理：修正文档过时顶栏；分开基线收益、位置机制及cap保护。全对照双指标优势是较强门，失败不等于无效，但也未证明cap必要。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/spatial_capped_normal_tail_v1/README.md>)；精确来源与其他证据见机器台账。

**R049 · `query_rotation_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`BENEFIT_VS_BASE_BUT_SIMPLE_CONTROL_STRONGER`。

对齐地图均值FP/FN 3.33/14.33，对原3/16.33有召回收益；同成本分数均值3/13.67更好。类别AUROC变化+.0255,−.0370,+.0486,+.0278，cashew伤害超−.02；粗网格AP三类提升。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：不能抹去TTA总体信号；原对齐地图候选停止有实质理由，同成本分数平均已导出独立后续开发。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/query_rotation_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R050 · `global_descriptor_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`PARTIAL_COMPLEMENTARITY_BELOW_EFFECT_GATE`。

CLS诊断OR救回2.333/48 FN、增加1.333/48 FP，未达救回≥3；mean-patch OR仅救回1.333、增加3.333。CLS对简单全局控制确有更好互补，收益集中pcb1/macaroni1，另两类零。OR独立校准不保证联合FPR。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：报告实际救回和风险，不写CLS无价值；门槛是效应规模/风险要求，不是无信息证据。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/global_descriptor_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R051 · `randomized_calibration_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`REAL_RECALL_RISK_TRADEOFF`。

32normal，固定65%次高/35%最大阈值期望：FP/FN 3/16.33→5.82/14.38；FN改善1.95距≥2差.05，但FP增加2.82>允许1且macaroni1类FP失败。

处理：虽存在边界效应门，但主要风险代价实质不合格；不能只因差.05宣称门过严。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/randomized_calibration_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R052 · `conditional_score_residual_v1`**

原状态：`HEADER FROZEN/NOT_RUN; completed SCREEN_CRITERIA_NOT_MET`。审核：`MECHANISM_NEGATIVE_SIMPLE_FUSION_DOMINATES`。

16normal fit+16threshold：候选FP/FN6.67/13、AUROC .89583；原5/15.33/.90856，直接均值3.33/12.67/.92188，错配5.33/13/.90741；cashew AUROC−.05093。

处理：修正顶栏；候选确有召回交换但被简单均值主导，非仅联合门严。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/conditional_score_residual_v1/README.md>)；精确来源与其他证据见机器台账。

**R053 · `normal_response_inverse_v1`**

原状态：`NORMAL_TRANSFER_GATE_NOT_MET`。审核：`CEILING_LIMITED_INCREMENTAL_TEST_WITH_WINDOW_FAILURE`。

正常跨编辑族128heldout edits：inverse=raw固定99.22%、rematch97.66%，要求超raw≥5pp在实测天花板下不可能（最大仅.78/2.34pp）；无类严格改善。Gaussian固定100%、rematch99.22%；9×9覆盖仅28.13–52.98%/21.80–41.31%。

处理：不能称跨编辑定位全不成立，也不能称inverse优越；原增益门没有分辨力但实际增益为零。冻结原stop，不自动转真实GT。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/normal_response_inverse_v1/README.md>)；精确来源与其他证据见机器台账。

**R054 · `photomaxcal_v1`**

原状态：`STOPPED_PARITY_FAIL / CANDIDATE_EFFECT_NOT_EVALUATED`。审核：`ENGINEERING_STOP_EFFECT_UNMEASURED`。

54正常parity Emean最大4.281144e−6>绝对1e−6；DINO global0/map1.49e−8，AC global6.56e−7/map1.85e−6、AC_P5.33e−6。旧rgb448缓存缺失，输入字节和内核差异原因未定位。尚无五阈值臂、测试FP/FN、bootstrap或small hit结果。

处理：绝不能计科学负例。1e−6绝对门缺下游rank/阈值稳定性论证，可能过敏，但未知尺度/近阈margin不能直接宣布无害；应记录来源问题与新版本容差需事先论证，不改旧stop。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/photomaxcal_v1/README.md>)；精确来源与其他证据见机器台账。

**R055 · `anchor_gamma_direction_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`SMALL_BASELINE_GAIN_NOT_DISTINCT_MECHANISM`。

候选FP/FN3.67/15 vs identity4.33/15.33（轻微双改善）；shifted4/15.33、global4.33/15.33、normal-neighbor PCA2.67/15.33、TTA3/13.67。AUROC .90394 vsidentity .90220但PCA .91146；grid AP .56090 vsidentity .55563但PCA .56215。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：不要将5/17失败当结论；承认小收益，同时未超强简单控制/旋转，局部gamma机制不足。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/anchor_gamma_direction_v1/README.md>)；精确来源与其他证据见机器台账。

**R056 · `anchor_chroma_residual_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`SMALL_GAIN_SOURCE_CONDITIONING_UNSUPPORTED`。

候选3.67/15优于identity4.33/15.33，但global center3.67/15完全同288二元决策；AUROC都.90394，grid AP .557839略低global .557847；TTA3/13.67。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留轻微基线改进；新增按source居中没有可辨识增益，并非完全无信号。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/anchor_chroma_residual_v1/README.md>)；精确来源与其他证据见机器台账。

**R057 · `anchor_edge_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_VS_BASELINE`。

候选FP/FN2.67/18.67 vs K4 3/16.33、TTA3/13.67、shuffle3.67/20；AUROC .87558<.90856，grid AP .54591<.58177，无类FN改善。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：正确边关系好于打乱不足以抵消基线退步；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/anchor_edge_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R058 · `reference_displacement_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`RISK_TRADEOFF_AND_RANK_DEGRADATION`。

候选3/16 vs identity4.33/15.33（FP↓FN↑）；shifted3.67/15.33、TTA3/13.67；AUROC .89583<.90220，grid AP .53949<.55563。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/reference_displacement_v1/README.md>)；精确来源与其他证据见机器台账。

**R059 · `matched_patch_intervention_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`STRONG_NEGATIVE_VS_BASELINE`。

1615forward：候选FP/FN1.33/30 vsidentity4.33/15.33，offset1.67/32.67，raw max2/30。AUROC .85359<identity .90220且<rawmax .88137。正常patch粘贴正确来源比错位少漏检，但远弱基线。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：不把matched优于offset当因果修复；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/matched_patch_intervention_v1/README.md>)；精确来源与其他证据见机器台账。

**R060 · `mutual_anchor_gap_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`TINY_RANK_GAIN_NO_OPERATING_POINT_BENEFIT`。

候选FP/FN3.33/16.67 vsbase3/16.33，TTA3/13.67；AUROC .90914 vs .90856、grid AP .58299 vs .58177仅极小升，shuffle3/16.33。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/mutual_anchor_gap_v1/README.md>)；精确来源与其他证据见机器台账。

**R061 · `lbp_complement_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`STRONG_RECALL_TRADEOFF_NEGATIVE`。

16fit/16threshold matched rotation FP/FN6.67/11.33；LBP max2/19.67，mean1.67/18.67，LBP alone0/46.67；AUROC .85648<rotation .92361。旧32cal rotation3/13.67不可混为同cal基线。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/lbp_complement_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R062 · `source_consensus_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_GROUPING_WITH_USEFUL_DIAGNOSTIC`。

文件分组−全库四类AUROC +.0185,−.0278,−.0347,−.0116；grid AP +.0078,−.0144,−.0215,−.0556。事后15/48跨seed持续漏检，但全部最高1%格含至少一个GT格，说明报警与粗命中可分离，不是充分定位。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/source_consensus_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R063 · `depth_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`STRONG_NEGATIVE_FIXED_LAYER`。

L6−L12类AUROC −.3993,−.0775,+.0035,−.0440；grid AP所有类负，macro−.1575。与早期合成attention限制实验不同。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留不同问题的区分；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/depth_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R064 · `refmask_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_PCA_SUBSET_NOT_GENERAL_MASK_FAILURE`。

PCA−random类AUROC +.0012,−.0046,−.0347,−.0069；PCA−full +.0035,−.0116,−.0637,−.0012，grid AP对full四类均负；平均保留41.44%tokens；2近邻索引歧义。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/refmask_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R065 · `rotref_minimal_v1`**

原状态：`STAGE1_COMPLETE / MECHANISM_NOT_ESTABLISHED`。审核：`NEAR_NULL_AVERAGE_UNIDENTIFIED_MECHANISM`。

attempt01运行预算工程中止；attempt03五臂：24cells A0(fullrot)−A1(identity)AUROC/AP符号11正11负2同，均值−.00029/−.00221；2950/4740异常格取非零角且距离降低只是关联。A0胜A4压缩19/24 AUROC不分离unique token覆盖；A1重复bank分数全相等。

处理：保留已完成诊断与早期工程失败；不是所有旋转方法负例。GT早期读bytes哈希与未用像素需分开；2066预留历史已曝光。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/rotref_minimal_v1/README.md>)；精确来源与其他证据见机器台账。

**R066 · `scan_readout_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`CLEAR_NEGATIVE_OPERATING_POINT`。

scanFP/FN1.67/24.67 vs top1%3/16.33，capsules额外FN6；TP差−8.33/48条件95%CI[−13.67,−3.33]；对shuffle AUROC+.0214但仍不抵基线FN代价。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/scan_readout_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R067 · `register_backbone_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`HETEROGENEOUS_BUT_NEGATIVE_FIXED_BACKBONE`。

register共享mask FP/FN2.33/21.67 vsbase3/16.33；macaroni1 AUROC+.0625而pcb1−.0509；grid AP capsules+.0667但cashew−.0217，平均不足.01。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：不能归因register本身：预训练权重和位置插值同时不同；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/register_backbone_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R068 · `reference_density_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`SMALL_RECALL_TRADEOFF_WITH_RANK_DAMAGE`。

密度FP/FN4.67/16 vsbase3/16.33：救回.33伴额外1.67FP；对原AUROC四类−.0394,−.0231,+.0023,−.0069，grid AP macro负。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/reference_density_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R069 · `neighborhood_pair_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`RELATION_SIGNAL_BUT_NEGATIVE_VS_STRONG_BASE`。

配对FP/FN1.33/23 vsbase3/16.33、错配.67/30；对错配grid AP四类+.1046,+.0240,+.0670,+.1612，但对base macro负，macaroni1 AUROC−.0949。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：明确配对对错配有信息，但不可把弱对照收益当可用检测收益；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/neighborhood_pair_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R070 · `local_contrast_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_FIXED_LOCAL_CONTRAST`。

环形−打乱四类AUROC−.0046,−.0046,+.0093,−.0139；环形−原grid AP四类−.0434,−.0327,−.0014,−.0386；基线原网格公式独立复算最大差0。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/local_contrast_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R071 · `selfmatch_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`STRONG_NEGATIVE_SELF_MATCH_FUSION`。

同图非局部max融合对external AUROC四类−.1181,−.0694,−.0810,−.8241；grid AP均降−.1373至−.3579。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/selfmatch_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R072 · `spatial_reference_screen_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`POSITION_CONTROL_SIGNAL_WITH_BASELINE_HARM`。

位置限制对random AUROC约0,+.0579,−.0069,+.0139，唯cashew有明显正信号；对fullrot−.0208,−.0370,−.0347,+.0093，grid AP四类全负；只保留identity候选7.44%。四个已暴露VisA类，各12正常/12异常，三seed复用图像；粗网格AP不是pixel AP/AUPRO。

处理：不能把位置匹配优于随机解释成已解决语义误匹配；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/spatial_reference_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R073 · `reference_coverage_screen_v1`**

原状态：`HEADER FROZEN/NOT_RUN; completed SCREEN_CRITERIA_NOT_MET`。审核：`STRONG_NEGATIVE_REVERSE_COVERAGE`。

反向筛选FP/FN2/45.67、AUROC .66030，对原3/16.33/.90856；比随机1.33/46.67/.55729有排序信号，但几乎漏全部异常。

处理：修正顶栏；对随机改善不等于主任务收益；保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/reference_coverage_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R074 · `rotation_brightness_probe_v1`**

原状态：`NO_QUALIFYING_AMPLITUDE`。审核：`OPERATOR_VALIDITY_STOP_NOT_DETECTOR_NEGATIVE`。

32normal，线性+5%新增饱和channel max pcb1 4.24%、cashew3.03%超过≤1%；±10%/±5%均不合格；0model，未测真实缺陷。

处理：这是扰动合格性门，单独保留；不推断亮度TTA无效。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/rotation_brightness_probe_v1/README.md>)；精确来源与其他证据见机器台账。

**R075 · `rotation_gamma_probe_v1`**

原状态：`NORMAL_ONLY_PROBE_PASS`。审核：`OPERATOR_QUALIFICATION_ONLY`。

gamma .9/1.1在32normal通过相同clipping/合成contrast门；0model、无真实缺陷。

处理：不得把合格性PASS当检测效果，数字gamma非物理光照角度。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/rotation_gamma_probe_v1/README.md>)；精确来源与其他证据见机器台账。

**R076 · `rotation_gamma_tta_v1`**

原状态：`COMBINATION_SCREEN_CRITERIA_NOT_MET`。审核：`SMALL_RANK_GAIN_NO_DECISION_GAIN_HIGHER_COST`。

rotation×gamma对rotation AUROC+.002894/AP+.001646，但288二元决策全相同（FP/FN3/13.67），query前向12vs4。相对original rotation本身FN16.33→13.67、FP均3。

处理：报告微小排序改善，停止额外gamma的实际收益主张合理；不要抹去rotation贡献。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/rotation_gamma_tta_v1/README.md>)；精确来源与其他证据见机器台账。

**R077 · `rotation_gamma_interaction_v1`**

原状态：`INTERACTION_SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_FIXED_INTERACTION`。

16cal：interactionFP/FN3.67/15.67 vsrotation3.67/13，AUROC .90278<.92361；shuffle4.33/13.33；interactionalone2.67/42。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/rotation_gamma_interaction_v1/README.md>)；精确来源与其他证据见机器台账。

**R078 · `rotation_source_consistency_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_SOURCE_CONSISTENCY`。

candidateFP/FN3.33/18.33 vsbase3/16.33、TTA3/13.67、misaligned3.67/17.33；AUROC .89641<.90856，grid AP .54977<base .58177且<misaligned .56670。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/rotation_source_consistency_v1/README.md>)；精确来源与其他证据见机器台账。

**R079 · `phase_mechanism_v1`**

原状态：`DESCRIPTIVE_SUPPORT / ATTRIBUTION_UNRESOLVED`。审核：`POSITIVE_GATE_INVALID_FOR_MECHANISM`。

正常32图合成6×6；mean shift7−avg(0,14)所有12类seed +.0629至+.1849，门通过，但shift7只占1token、其他占4，sum方向全部相反；支持数混淆。

处理：标记描述统计pass而非机制pass；采用已有equal-window结果更新解释，不丢弃旧记录。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/phase_mechanism_v1/README.md>)；精确来源与其他证据见机器台账。

**R080 · `phase_equal_window_v1`**

原状态：`NO_SUPPORT`。审核：`NEGATIVE_CORRECTED_SYNTHETIC_MECHANISM`。

四token窗口统一后shift7−shift0所有12组负[−.08851,−.00187]；对shift14有11/12负，无组同时> .005。同normal/编辑，非独立重复。

处理：这一负结果不只是门严：主要方向已反；限定正常合成场景，不外推全部phase检测。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/phase_equal_window_v1/README.md>)；精确来源与其他证据见机器台账。

**R081 · `exposure_input_probe_v1`**

原状态：`INPUT_PROBE_CRITERIA_NOT_MET`。审核：`NEGATIVE_PIXEL_OPERATOR_NOT_DETECTOR_RESULT`。

median归一化漂移/raw：macaroni1 dim1.382、cashew dim1.361/bright1.358，超过≤.5；比mean两向低5%类0/4；macaroni1合成对比保留.729/.681<.8。0model。

处理：记录pcb1/capsules像素改善，同时该统一操作类失稳；不推断真实缺陷召回。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/exposure_input_probe_v1/README.md>)；精确来源与其他证据见机器台账。

**R082 · `noise_head_screen_v1`**

原状态：`STOPPED_DETERMINISM_CONFIGURATION / CANDIDATE_EFFECT_NOT_EVALUATED`。审核：`ENGINEERING_FAILURE_EFFECT_UNMEASURED`。

缺CUBLAS_WORKSPACE_CONFIG，88编码后首矩阵运算失败，0optimizer更新、无scores/metrics。合成修复检查不能证明真实训练可复现。

处理：失败成本与后续v2分开，不计方法负例。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/noise_head_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R083 · `noise_head_engineering_v2`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_TRAINED_HEAD`。

真实正常训练工程复现通过；主MLPFP/FN2.67/22 vsbase3/16.33，AUROC .89468<.90856，gridAP−.03944，pcb1额外FN4；19,200更新+每类额外32fit。

处理：v1无效与v2真负结果分开；不是等总normal预算、不是零训练。保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/noise_head_engineering_v2/README.md>)；精确来源与其他证据见机器台账。

**R084 · `noise_head_radial_diagnostic_v1`**

原状态：`COMPLETE / SIMPLE_RADIAL_HYPOTHESIS_REJECTED`。审核：`MECHANISM_DIAGNOSTIC_NEGATIVE_RADIAL_ONLY`。

正常特征MLP logit变化：Gaussian+5.729、长度匹配+5.294（92%）、纯径向−.227；0训练128编码。

处理：否定响应主要由长度上升的简单解释；不能解释所有真实漏检或称学到因果方向。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/noise_head_radial_diagnostic_v1/README.md>)；精确来源与其他证据见机器台账。

**R085 · `pixel_paste_head_v1`**

原状态：`SCREEN_CRITERIA_NOT_MET`。审核：`STRONG_NEGATIVE_SYNTHETIC_TRAINING`。

MLPFP/FN .67/41.67 vsbase3/16.33，AUROC .69676<.90856；gridAP四类−.21050,−.27560,−.17046,+.00747；480forward14,400更新。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/pixel_paste_head_v1/README.md>)；精确来源与其他证据见机器台账。

**R086 · `cross_depth_anchor_screen_v1`**

原状态：`HEADER FROZEN/NOT_RUN; FAILED_IMPORT_BEFORE_MODEL_LOAD`。审核：`ENGINEERING_FAILURE_EFFECT_UNMEASURED`。

src.utils导入早于依赖路径设置，0编码0训练无score。

处理：修正过时状态入口；不能计作模型效果失败。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/cross_depth_anchor_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R087 · `cross_depth_anchor_engineering_v1_1`**

原状态：`HEADER FROZEN/NOT_RUN; completed SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_ANCHOR_MECHANISM_WITH_SMALL_SIMPLE_CONTROL_GAIN`。

修复import后candidateFP/FN3/22.67 vsL12 3/16.33；AUROC .84549<.90856，gridAP−.12966；独立两层均值2.67/16/.91030反有小幅基线收益。

处理：修正顶栏；明确主锚点机制弱，简单层均值有小幅正向但未按本轮当候选晋级。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/cross_depth_anchor_engineering_v1_1/README.md>)；精确来源与其他证据见机器台账。

**R088 · `crossscreen_error_audit_v1`**

原状态：`POSTHOC_DEPENDENCE_AUDIT / PASS`。审核：`POSTHOC_DEPENDENCE_NOT_NEW_METHOD`。

十个候选事后并集FP/FN10.67/9 vsbase3/16.33：救回7.33伴新增7.67FP；15跨seed持漏中9在任一候选seed救回，仅2在三seed均救回，6始终未救。

处理：证明失败相关、不能把十轮当十个独立证据；OR未经联合FPR校准，不能宣称部署改进。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/crossscreen_error_audit_v1/README.md>)；精确来源与其他证据见机器台账。

**R089 · `miss_atlas_diagnostic_v1`**

原状态：`AGENT_VISUAL_REVIEW_COMPLETE`。审核：`POSTHOC_VISUAL_AND_EXPOSURE_AUDIT`。

6持续漏检+6对照的事后GT引导图谱；微弱表面/内缘缺口只是线索非因果。2066分支预留IDs全部有项目历史解码哈希，462还在已完成三类推理清单。

处理：不能称真人标注或独立确认；主索引应传播预留集合资格更正。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/miss_atlas_diagnostic_v1/README.md>)；精确来源与其他证据见机器台账。

**R090 · `coindefect_archive_inventory_v1`, `coindefect_archive_inventory_v1_1`, `coindefect_archive_recovery_v1`, `coindefect_baseline_v1`, `coindefect_baseline_v1_1`, `coindefect_baseline_v1_2`, `coindefect_baseline_v1_3`, `coindefect_baseline_v1_4`, `coindefect_development_materialization_v1`, `coindefect_development_materialization_v1_1`, `coindefect_development_prep_v1`, `coindefect_development_selection_v1`, `coindefect_development_selection_v1_1`, `coindefect_materialization_audit_v1`, `coindefect_materialization_audit_v1_1`, `coindefect_nearduplicate_screen_v1`, `coindefect_nearduplicate_screen_v1_1`, `coindefect_range_probe_v1`, `coindefect_ranges_v1`, `coindefect_resume_v1`, `coindefect_resume_v2`, `coindefect_resume_v3`, `coindefect_tail_probe_v1`**

原状态：`MIXED ENGINEERING_FAILURE / PREPARATION_PASS / BASELINES_NOT_RUN`。审核：`DATA_PREPARATION_AND_ENGINEERING_NOT_PERFORMANCE`。

23个数据接入/工程版本目录（实际计数见directories）。早期partial/DNS/504失败保持；resume_v3全565chunks因误抄31位MD5失败。recovery最终591808561bytes/正确32位MD5核验通过；1502ZIPmembers、540images materialization/角色audit及无exact duplicate。near-duplicate 90144跨角色对0视觉flags，但22同camera≤1秒pairs，非采集独立。baseline v1–v1.3没有真实推理；v1.4仅protocol FROZEN_AFTER_IMAGE_AUDIT_BEFORE_INFERENCE，新增PIL/OpenCV逐图parity，未见运行回执；fake-encoder 2208forward是合成CPUfixture。

处理：不要把下载/校验失败计为方法失败，也不把无重复heuristic当independent confirmation。baseline仍NOT_RUN；最新工程版本需索引完整。

[首读证据](</Users/kaigeliang/course/y3/cv/project/luna-experiment-loop/research/outputs/coindefect_development_prep_v1/README.md>)；精确来源与其他证据见机器台账。

**R091 · `phase_response_screen_v1`**

原状态：`COMPLETE / SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_SIGNAL_WITH_RISK_TRADEOFF`。

相位固定锚点响应max融合：AUROC .8756 vsTTA .9236，AP .8935 vs .9240，FP/FN4/14.33 vs6.67/9.33；少2.67FP伴多5FN。16fit/16cal，4已暴露类96query，1084forward；辅助bank支持/成本不同。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/terra-next-experiments/research/outputs/phase_response_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R092 · `anchor_neighborhood_screen_v1`**

原状态：`COMPLETE / SCREEN_CRITERIA_NOT_MET`。审核：`NEGATIVE_FIXED_GRADIENT`。

固定梯度残差融合AUROC90.97%<TTA92.36%，FP/FN5/12.33 vs6.67/9.33，总错误17.33>16；三seed AUROC与总错误均未改善。梯度单路AUROC67.19%；复用phase缓存0新forward。

处理：保留原冻结停止；只能否定该固定实现及本开发工作点，不推广整个方法族。

[首读证据](</Users/kaigeliang/course/y3/cv/project/terra-next-experiments/research/outputs/anchor_neighborhood_screen_v1/README.md>)；精确来源与其他证据见机器台账。

**R093 · `rotation_covariance_pool_v1`**

原状态：`FROZEN / READY_TO_RUN`。审核：`NOT_RUN_NO_EFFECT_EVIDENCE`。

只有normal covariance权重协议与代码：16fit/16cal、固定50%diagonal shrinkage、w=.125+.5u；README无实测结果，未见execution回执。

处理：不要按失败计入；当前只报告准备态，不启动。

[首读证据](</Users/kaigeliang/course/y3/cv/project/terra-next-experiments/research/outputs/rotation_covariance_pool_v1/README.md>)；精确来源与其他证据见机器台账。

**R094 · `patch_nullspace_audit_v1`**

原状态：`MATH_PASS; NORMAL_DIAGNOSTIC_COMPLETE; FULLGRID_SCREEN_CRITERIA_NOT_MET`。审核：`MATH_VALID_BUT_FIXED_COMPLEMENT_NEGATIVE`。

真实权重384×588秩384/null维204，数学泄漏float64 2.06e−16、float32 3.87e−8通过。全网格4类96开发query：TTA+null AUROC90.22%<92.36%，AP91.14%<92.40%，FP/FN3.67/12.33 vs6.67/9.33（少3FP多3FN，总错误16不变），且排序弱于random/rowspace/RGB/错位；271forward。首次symlink比较失败0forward单列。

处理：保留数学正结论；固定融合科学负结论真实，不可说零空间不存在或所有零空间法无效；16cal不能与Luna32cal混比。

[首读证据](</Users/kaigeliang/course/y3/cv/project/terra-nullspace-audit/research/outputs/patch_nullspace_audit_v1/README.md>)；精确来源与其他证据见机器台账。


</details>
