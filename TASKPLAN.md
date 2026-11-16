# 当前状态与待办

## 当前：完整 VisA12 × 1/4-shot 四方法对比（CPU_PREPARING / GPU_AUTOLAUNCH_ARMED）

用户 2026-11-16 明确授权把原 HiFusion、受控 AnomalyDINO baseline、SubspaceAD 与 ContextRouteHi 扩展到全部十二类、K1/K4；延续 clean/shift。A实现，B关键代码独立复核；服务器 kgliangserver。沿用已有 seeds17/29/43、嵌套参考及50fit/50cal；披露额外正常图，K1 ContextRoute恒等HiFusion。主表 Image AUROC、Recall@FPR≤5%与实际FPR，附固定clean校准阈值的位移结果。预算小模型60012与Subspace30186新前向，0训练；小模型12h/Subspace36h/总51h，单元失败停机无自动重试。独立代码审核PASS、46个绑定hash核验通过；CPU正在生成/逐像素核对2162张位移图，tmux cv_visa12_shots_20261116已启动自动门控，CPU preflight封存后自动进入GPU，当前尚未新GPU前向。单一入口：[实验协议与运行](research/outputs/visa12_shot_comparison_v1/README.md)。

## 当前：HiFusion 上下文参考选择结构小试（COMPLETE / 不建议替换）

用户授权的三类×三seed结构小试及Subspace对照全部完成，0训练，候选14472、Subspace4248前向。clean AUROC/同FPR召回：ContextRoute97.53/88.78%，受控baseline96.37/83.44%，Subspace96.71/81.78%；shift分别96.08/81.67%、95.89/83.56%、64.56/15.78%。同FPR实际macro4.667%。候选clean有收益，但shift召回低于baseline1.89pp；DetailRoute消融两条件均略好，未证明大视野选择的额外贡献。固定clean阈值候选shift FPR19.67%高于baseline11.81%，不能称误报问题已解决。

A实现/整合、B只读独立复核；90AUROC/450混淆/360配对表/50macro统计，4219标量误差0、65文件hash通过。Subspace异常下降未见ID/label/公式错误，但仅18clean parity非全量模型复现，不泛化方法鲁棒性。服务器大地图hash与510张shift RGB像素核验另见runtime_audit。所有数据仍为历史development；不扫参/扩类/重试。

唯一入口：[结构小试结果](research/outputs/hifusion_context_route_v1/README.md)。kg运行根`~/runs/hifusion_context_route_20261116`，controller COMPLETE_REVIEW_REQUIRED，源码/协议/负结果保留。任务分支research/cross-layer-evidence-audit；未修改报告、未合并dev/main。当前不再启动新实验；后续方向需另据用户指令。

## 当前：固定双尺度召回折中（候选COMPLETE / Subspace补测已完成）

用户2026-11-16明确授权“保住clean召回、保留位移提升，在kgliangserver试一个方案；主对照baseline和SubspaceAD”。单一固定0.5×50fit标准化HiFusion分数+0.5×标准化HaloWeighted分数，另50clean normal校准，不扫参/扩类。主对照为same-ref square448原生patch读出的AnomalyDINO_controlled（非官方aspect预处理）与SubspaceAD；AD_P/HF/Halo仅消融。历史三类×三seed开发数据，非确认。5%上限实际macroFPR4.67%时，clean候选88.78%对受控baseline83.44%、Subspace81.78%，shift84.56%对受控baseline83.56%，Subspace shift待补；相对HF clean−1.89pp、Halo shift−2.33pp，未完全保住。clean-normal校准候选shift FPR17.07%高于受控baseline11.81%，不能称部署误报已改善。

A负责固定实现/整合；B `/root/experiment_review`只读独立审核。候选在kgliangserver CPU完成，0新encoder/训练；21444标量独立比较PASS、最大误差2.22e−16，未重算bootstrap/encoder。Subspace补同源shift test+50clean cal+2clean parity/类/seed，4248预计前向，4300/6h硬上限、单cell1h、不自动重试，giant/672与候选small/448预算不相等。现有授权覆盖此小试，A技术APPROVED，B源码/协议审查PASS；不涉及报告发布或dev/main合并。

唯一入口：[固定双尺度](research/outputs/hifusion_dualscale_v1/README.md)。任务分支`research/cross-layer-evidence-audit`，基于076d26f6；本聊天维护当前worktree，B只读。候选kg运行根`~/runs/hifusion_dualscale_20261116`。首次补测PID1722329在prepare阶段发现原PCA两遍漏计，0forward停止、EXIT143保留。追加execution plan仅修预算常量；第二次在prepare发现原giant无用attention保留的显存开销，0forward停止/EXIT143。当前隔离根`~/runs/hifusion_dualscale_memory_20261116`，tmux `cv_dualscale_memory_20261116`，日志`run.log`；显存wrapper强制eager、关闭无用attention输出、禁mask/specular/viz、封存实际导入SHA，batch1前两张parity即时检查后才继续新query。B源码/补丁审核PASS；510张shift图和全部输入预检通过，controller1724859、capsules/seed17 CUDA模型进程1725319已启动（时刻快照），capsules/seed17已完成462前向、两图parity误差0，seed29进行中（本次核验）；尚不能汇总Subspace shift。该段为启动时快照；Subspace现已9/9完成，其完整分数/封存与审计见上方结构小试入口。不自动根据已看到的候选结果调权重。

用户追加Image AUROC比较：同三类×三seed clean 候选/baseline/Subspace为97.69/96.37/96.71%，shift候选/baseline为96.82/95.89%，Subspace全矩阵待完成。0新前向，A以秩公式/逐对比较自检99个AUROC误差0、46输入哈希通过；不冒称独立审核，完整表与限制仍在上述唯一入口。

## 当前：HiFusion context-halo 小试（COMPLETE / NO_GO）

用户授权启动后，按用户纠正把剩余GPU推理迁至kgliangserver，TAI GPU停止，保留capsules并在TAI CPU评价。三类×三seed：clean Hi/U/W FPR 5.74/5.48/5.81%、Recall 87.78/85.89/85.67%；shift FPR 30.11/8.74/8.00%、Recall 89.56/85.22/85.11%。两臂明显降位移误报但损失召回和独立/门控定位；capsules clean误报上升，candle召回损失较大。联合门失败，不替代、不自动扩类/扫参。独立标量审计PASS，90混淆/配对/AUC/AP，非模型或像素独立重跑。保留8412有效视图，实际总计算至少9787且精确值未知，0训练。唯一入口：[context-halo](research/outputs/hifusion_context_halo_v1/README.md)。 用户随后授权等FPR诊断：实际macro4.67%下clean Hi/U/W Recall90.67/88.11/87.56%，shift78.22/85.89/86.89%；位移加权+8.67pp主要来自capsules，但paired image bootstrap95%区间[-2.33,+10.44]pp跨0，clean退化，低FPR无一致增益；测试正常选阈值，仅诊断。0新前向/训练，原联合门NO_GO保持。

## 当前：HiFusion 正常位置上界修正（VisA12 clean + 原六类扰动完成，自检通过）

用户要求不做双模型融合，改进 HiFusion 并对比 baseline。固定以50张 fit-normal 的每位置 HiFusion map 90分位为正常上界并扣除，另以50 threshold-normal rank49校准。VisA12 clean×3 seed：候选 vs Hi FPR 3.86/5.38%、Recall 69.89/76.56%、Image AUROC 94.39/95.05%、Pixel AP 46.32/47.68%；固定测试5FP Recall 79.53/81.28%。原六类位移 FPR 17.46/18.06%、Recall 86.06/88.89%，没有有效解决位移误报；macaroni2 clean Recall 69.67→26.67%。不推荐替换。原六类扩展在看到新增六类结果后追加，候选未改；所有测试为已暴露development，新增六类未测扰动。两个阶段均0新前向/训练，全量原图像分数重放误差0，540混淆表与72 sampled map算术自检通过；未独立重跑encoder/全像素排序。详见[位置上界对照](research/outputs/hifusion_normal_prior_v1/README.md)。

## 当前：HiFusion × SubspaceAD 逐图互补与融合探索（完成，算术自检通过）

VisA12 clean、K4、3 seed，复用 36 个同参考封存逐图分数。固定测试正常图每类5 FP时，Hi-only/Sub-only异常为167/59、113/68、154/70；OR提高召回同时增加FP，AND降低FP同时损失大量召回。按测试正常图固定二分交叉拟合 median/IQR 与顺序统计阈值，Hi FPR/Recall为3.72/72.93%，mean-z为3.65/72.18%，OR为5.90/79.78%，AND为1.50/53.58%；当前无稳定同时提升。全部测试已暴露，正常测试标签用于探索性拆分，非独立确认；无 SubspaceAD 独立校准分数或完整热图。事后整批测试正常拟合下mean-z同5FP有所提升，不能作部署性能。无新前向/训练，72拆分×6臂和36 oracle×4臂标量自检通过。详见[配对与融合探索](research/outputs/hifusion_subspace_complement_v1/README.md)。

## 当前：正常位移增强校准（完成，标量自检通过）

用户要求试验降低 HiFusion 误报并尽量保持召回；原六类 K4、三个 seed、50 个正常组，固定 clean / (+12,−8) / (−12,+8) 每图最大分数的第49顺位阈值。位移 FPR 18.06→3.33%，Recall 88.89→76.22%；clean FPR 4.65→2.33%，Recall 86.83→75.06%，capsules 位移 Recall 87.33→48.67%。仅抬阈值，不改排序，召回保护不成立；不推荐直接替代。数据为已暴露历史测试，测试位移方向在增强族内。5,870 encoder 视图、0训练，18 clean 分数 parity 最大差 8.66e−6；90 阈值/计数单元标量自检通过，不称独立模型重跑。完整规则与结果见[正常位移增强校准](research/outputs/shift_calibration_v1/README.md)。

## 当前：SubspaceAD 与 HiFusion 同参考对照（36 单元完成，图像算术自检通过）

VisA12 clean、K4、seed17/29/43，2,162 测试图和参考身份逐图对齐。SubspaceAD/HiFusion 类别宏平均 Image AUROC **94.803%/95.052%**；测试正常图每类固定5 FP的 TP 为 **864/972、924/969、901/985**。36 单元 HiFusion AUROC 19胜、SubspaceAD 17胜；cashew 等有反例。5 FP 是测试集工作点，不是部署FPR；模型、输入、参考增强与正常fit预算不同。像素评估672/448协议不完全相同，不能严格排名。全部 36 个类别×seed 完成并重算图像 AUROC/身份；像素排序与encoder未独立重跑。见[完整对照](research/outputs/subspacead_matched_v1/README.md)。

## 当前：VisA12 正常校准高响应覆盖（完成，独立复核通过）

macaroni2 校准 RGB 与叠图已见同类曲边、尖端和垫面细线。测试热点峰值、过线面积同时超出两臂各自校准最大值且同一图稳定跨三 seed 的，macaroni2 有 3 张，chewinggum 与 pcb1 各 1 张。锁定原阈值，零新推理和训练。[覆盖诊断](research/outputs/p3_crop_boundary_v1/README.md#正常校准图的高响应覆盖)。

## 当前：VisA macaroni2 正常热点叠图（完成，独立复核通过）

复用本类 100 张测试正常图的 600 张热图。前五张高误报图同 seed Hi–Lo 非空像素掩码 IoU 中位数 0.745，两臂各自跨 seed 约 0.565；复核同位置边缘、亮点、底板细线及低误报对照。零新增推理和训练。[结果](research/outputs/p3_crop_boundary_v1/README.md#macaroni2-正常图热点叠图)。

## 当前：VisA12 像素误报漂移及 seed 43 集中度（完成，独立复核通过）

新增六类 Hi／Lo 的像素 FPR 增量中约 89%／66% 来自过线图中更多的误报像素，最高 10 张正常图占测试误报 44%／40%。校准和测试各自剔除最高约 5% 后仍有上尾差距。seed 43 图像和像素都只用正常图校准时，新增六类净增 57 区域，其中 pcb4／pcb1／macaroni2 合计 +54；去三类后 +3 区域。封存图 CPU 重放，零新增推理和训练。[诊断结果](research/outputs/p3_crop_boundary_v1/README.md#像素误报漂移与-seed-43-类别贡献)。

## 当前：VisA12 正常校准等像素误报（完成，独立复核通过）

每类×seed×方法只用 50 张正常热图锁定 501 个像素误报，72 个单元全部精确达到校准预算。新增六类 Hi／Lo 区域命中在原 5 FP 图像工作点为 36.02%／35.17%；图像阈值也只用正常校准时为 36.74%／36.25%，1/3 seed 为正。测试正常像素 FPR 0.01050%／0.01221%，均高于校准约 0.005%。封存热图 CPU 回放，零模型前向和训练。[完整结果](research/outputs/p3_crop_boundary_v1/README.md#正常校准像素预算固定回放)。

## 当前：VisA12 Hi–Lo 热图归因（完成，独立复核通过）

完整十二类有 92／33 次 Hi-only／Lo-only 图像×seed 判定。新增六类的 68 次 Hi-only 中，52 次有 GT 内图像分数正贡献。原像素阈值下 33 次命中至少一个缺陷区域，34 次全图无像素越阈。原联合区域命中 Hi／Lo 28.17%／28.19%，同等测试正常像素误报预算下 32.05%／30.33%。只读封存 CPU 回放，零新前向或训练。[配对诊断](research/outputs/p3_crop_boundary_v1/README.md#hifusion-与-lofusion-配对热图归因)。

## 当前：VisA12 HiFusion 固定误报扩展（完成，独立复核通过）

用户授权沿用历史 HiFusion clean 配方，固定 K4 和每类每 seed 5 FP，对照 Whole 同读出及 LoFusion。新增六类 Hi 对 Whole 多检出 47 / 68 / 72 张，Pixel AP 34.56%→41.29%，AUPRO@0.05 68.45%→77.73%，18/18 单元均提高；对 Lo 多检出 19 / 16 / 11 张，联合区域命中约 28.2% 持平。复用原六类封存，新增 21,402 个冻结前向视图和 891 个正常图一致性视图，训练更新 0。见[完整结果](research/outputs/p3_crop_boundary_v1/README.md#visa12-hifusion-固定误报扩展)。

## 当前：历史最佳表现复查（完成）

完整 VisA12 基线最高图像 AUROC 为 AnomalyDINO native448 K8 的 93.51%，Pixel AP 最高为 common448 K8 的 42.95%。按每类固定 5 FP 重放同一批 VisA12，K4→K8 的 common448 三 seed 分别多检出 19／37／34 张，独立复核通过，参考预算加倍。原六类 HiFusion 的 clean 表现与 EA_split 的四条件综合表现均有可保留的收益，仍有对应误报和类别代价。零新模型前向或训练。见[历史最佳结果复查](research/outputs/research_evidence_map_v1/README.md#7-截至-2026-11-14-的最佳实测结果复查)。

## 当前：VisA12 候选 C 固定配方复查（完成，独立复核通过）

全部 2,162 张历史测试图，每类 5 FP。原始、单 seed、双 seed 共检出 827／828／823 张，宏 AUROC 91.26%／91.11%／91.14%。补齐六类双 seed 净减 1 张，全 12 类净减 4 张。450 个历史缓存与 1,078 个原冻结模型前向逐份匹配原特征 SHA，2,880 张重建地图逐张匹配历史 SHA，零训练。见[VisA12 完整图像级复查](research/outputs/historical_prior_art_audit_v1/README.md#visa12-完整图像级复查)。

## 当前：VisA 裁块正常响应与阈值复审（完成，独立算术复核通过）

用户确认 A 收尾并授权复审 B。VisA 两类 Whole→Hi 新增 17 FP，11 个只换阈值可触发，6 个需分数与阈值同换；旧热点升分 5/17，新热点升分 16/17，后者在稳定 TN 中也常见。旧六类固定 clean 阈值的位移新增 Whole/Lo/Hi 30/108/134 次 FP。保留 B 为可靠性诊断，暂不晋级 Main Conference 方法主线。0 新检索、前向、训练或 GPU。见[专项复审](research/outputs/crop_fusion_pilot_v1/README.md#visa-专项正常响应与阈值复审)。

## 当前：VisA candle/pcb1 跨层同位置正常对照（完成，独立算术复核通过）

用户授权只用封存地图比较同位置同面积的缺陷与正常区域，K4 seeds 0/1/2。792 NPZ、64 历史 GT 核验通过。area 主分析 0/6 单元同时有正缺陷排序增益和正交互；pcb1 排序增益跨 seed 出现，缺陷特异性依赖 GT 投影。保留诊断结论，暂缓扩类与融合。0 新检索、前向、训练或 GPU。见[完整对照](research/outputs/visa_cross_layer_matched_normal_v1/README.md)。

固定图对与负 patch 的后续诊断完成，独立算术复核通过。pcb1 共有正 patch 的真实排序三个 seed 均提高，交互为 +4.21/+6.35/−0.84 pp，三个区间均跨零，未过 3/3 继续门。固定图对缩小投影差距，固定负 patch 后仍存在，area 新纳入的正 patch 可算术分解该差距。A 主线资格审查结束，保留诊断证据。B 不自动晋级。0 新检索、前向、训练或 GPU。见[固定图对结果](research/outputs/visa_cross_layer_matched_normal_v1/README.md#固定图对与负-patch-的后续诊断)。

## 当前：A/B 机制资格及 Main Conference 主张筛查（完成，只读自检）

用户明确 VisA 为研究主数据集，主评估目标为 VisA12。VisA 两类历史图中，13 张任一 seed 救回图只有 1 张三个 seed 都救回；历史结果只作开发证据。DT-FS 与 Beyond Benchmark Scores 覆盖同预算融合和宽泛层扫描，A 暂缓晋升。外部配对只用于补充同件真实缺陷响应机制，B 保留为工作点对照。见[资格复审及论文筛查](research/outputs/historical_prior_art_audit_v1/README.md#8-main-conference-主张筛查)。

## 当前：B3全分辨率读出/融合混杂（完成，独立复核通过）

按用户要求资格化并重渲染379图×L9/L12，758渲染SHA一致；80 cal先封存各臂阈值，配对native/render/ECDF/B3融合。历史FP/FN随读出和重校准及融合各自变化；阶段对照非因果归因，独立来源未知。0新增NN/encoder/GPU/原始GT；见[审计入口](research/outputs/b3_readout_confound_v1/README.md)。

## 当前：两项 Evidence Mechanism 最小诊断（独立复核通过）

远端459跨层地图和379裁块地图SHA、cal阈值及身份资格通过；冻结合同后CPU replay：A四类128异常图的L9−L12图内AP方向不一致，预定探索门未过；B W→Hi新增23正常FP中9例分数未升，存在阈值相关算术作用。历史开发集，无新NN/encoder/GPU/原始GT；统一全分辨率重渲染尚未运行。见[诊断入口](research/outputs/evidence_mechanism_diagnostic_v1/README.md)。

## 当前：Historical Evidence × Prior-Art Experimental Audit（初轮完成 / 文献资格未完）

按Notion第39节重读历史与SGCAD原文，构建先行工作实验矩阵和竞争解释，提出两项待资格化最小机制诊断。DCP-SFR监督和消融已核验；SGCAD图表/代码与部分方法配置待核；不称完全排重或选定方法；0新增训练/模型前向/GPU/GT。见[唯一入口](research/outputs/historical_prior_art_audit_v1/README.md)。

## 当前：M5 强基线与信息增量（完成，独立复核通过）

四类251历史正常query，L12按query留一比较简单分数/阈值距离、LOO/bootstrap和同源replacement统计。连续扰动拟合改善但目标与特征同源；联合翻转率未见跨类一致明显增益；小样本与来源限制不能用于异常风险或新方法声明。仅CPU读取封存结果，0新NN/encoder/GPU/GT；详见[结果入口](research/outputs/score_calibration_interaction_v1/README.md)。

## 历史：M4 机制判别审计（完成，独立复核通过）

按 Notion 第36节只读核验并分析251历史正常query、两层和32个固定替换bank；哈希、query/bank/阈值全对齐，按query计算波动、LOO/bootstrap关联及四格报警重叠。类别关联和工作点方向不同，未证明独立增量或异常风险；M5未运行，物理来源独立仍未知。0新NN/encoder/GPU/GT。见[本轮入口](research/outputs/score_calibration_interaction_v1/README.md)。

## 历史：M2 固定 K4 校准交互（全量完成，独立复核通过）

用户明确要求先完成执行器和小样本parity，通过后运行完整正常校准分析；继续限定四类正常cal/query、文件级参考、L12主/L9次、0新encoder/GPU/异常GT，先封存所有bank校准分数/阈值再读取已封存正常query分数。最新原runs盘约7.4GiB可用，采用启动≥3GiB、运行中≥0.5GiB、总输出≤2GiB、CPU6线程、16GiB RAM和总7200秒；四类真实资格16个替换direct及baseline地图误差0，独立回执复核通过，80正常cal/256替换阈值先封存，251历史正常query的16,064两层四格及独立算术/抽样全bank复核通过。合同及结果入口[Score Calibration Interaction](research/outputs/score_calibration_interaction_v1/README.md)。

## 历史：Score Perturbation × Calibration Interaction（M1完成，后续M2已获授权执行）

按 Notion 第33节完成 M1 251正常query×32文件bank×两层连续分数/排序分析及独立复核；另复用RIA逐来源地图精确穷举L12四文件bootstrap，全量独立复核通过。M2 464缓存/80 cal keep和旧map重放资产独立核验通过，单替换bank校准分数尚无、parity与新1NN NOT RUN；11月11日原runs磁盘仅约83MiB可用，2GiB候选输出预算未通过，/tmp空间未资格化。0新NN/GPU/encoder/GT；物理来源独立仍未知。详见[结果入口](research/outputs/score_calibration_interaction_v1/README.md)。

## 当前：File-Level Fixed-K4 Replacement（计算完成 / 独立复核通过）

用户同意视觉检查后提出的文件级参考替换开发诊断，物理来源独立未证明；251历史正常query、四类各32个固定K4替换、L12主/L9次、原B2阈值和keep冻结。四类资格及16个直接bank对照误差0；完整CPU诊断251正常query已完成，L12 59/251图至少一个替换报警翻转；原阈值固定、来源物理独立未知，独立复核全部算术及8个抽样全bank通过，0新增encoder/GPU/GT/训练。见[本轮入口](research/outputs/file_level_replacement_v1/README.md)。

## 当前：Source-Level Mechanism Feasibility Phase 0（BLOCKED，已做视觉检查）

用户要求开始 Notion 第29节 Phase 0；四类715份正常相关特征NPZ与379个正常原图文件 SHA 均匹配，文件级每类4 base/8 replacement候选/20 cal、正常query分别100/100/23/28，4×8=32种组合仅是路径上限。物理source/scene/采集批次和近重复不能确认，采样精度门未冻结，Phase1 BLOCKED；0新增解码/GT/encoder/GPU/训练/评分。详见[资格审计](research/outputs/source_feasibility_audit_v1/README.md)。 用户随后授权视觉检查379张正常图，并查看32组跨角色高相似候选；未能证实或排除同一物理来源，详见[视觉回执](research/outputs/source_feasibility_audit_v1/visual_review.md)。

## 当前：Research Direction v3（文献 gap 审计完成 / 非平凡 gap 未确认）

用户要求开始 v3；按 Notion 第27节完成 selective/conformal/参考扰动定向审查。Lee & Kang 2026 的 reference bootstrap instability + selection 高度接近；正常数据可测波动，不保证可预测异常FN。A 的宽泛新颖性主张不成立，窄K4 source-replacement问题仍未验证；IEEE Access 全文PDF获取受阻。未运行模型、GPU或新实验。详见[v3审计](research/outputs/research_direction_audit_v3/README.md)。

## 当前：Research Direction Audit v2（审计完成 / 机制实验草案未运行）

按用户要求完成已有 RIA/RCA/B1–B3/seed 失败机制归纳、封存分数与阈值交叉敏感性分析、定向原论文排重，提出三个机制候选及最小可证伪方案。参考来源与阈值耦合、GT已曝光；FastRef、SubspaceAD等构成强先例，不能直接宣称新方法。未训练或运行新机制实验、GPU或encoder；详见[审计入口](research/outputs/research_direction_audit_v2/README.md)。

## 当前：Cross-Layer 已暴露数据 seed 稳定性（评价完成，独立复核通过）

用户明确授权四类 GPU 资格后提取256个新参考视图；四类 L9/L12 parity 最大误差0，260次 forward 全提交、特征独立审计通过。seed 1/2 对同379 test、80 cal 完成 L9/L12 评价，预测先封存后读历史 GT；seed 1 L12→L9 FP/FN 70/21→55/28，seed 2 为55/11→77/10，误报与漏检权衡随参考选择变化。历史数据已曝光、同图跨 seed 非独立确认；Stage D 门原决定不变。详见[结果和范围](research/outputs/cross_layer_seed_stability_v1/README.md)。

## 当前：Cross-Layer 独立确认资格设计（DRAFT）

用户要求按 Notion 第20节开始下一步；单独建立 [独立确认草案](research/outputs/cross_layer_independent_confirmation_v1/README.md)，不是重跑B3或启用新架构。MPDD、VisA12、MVTec AD历史测试均已项目暴露；MVTec AD 2 TESTpub为八类候选，项目曝光、scene/state分组、来源可得、角色清单与资源尚未资格化。L9/L12同读出、独立来源cal、scene单位和安全门仅为提案；独立review已反馈并修正FN后选、分组与权限问题。没有读取候选test元数据、RGB或GT，0新encoder/GPU/训练/评分。确认数据、正式预测与预算尚需资格化和单独授权；具体见草案与[桌面回执](research/outputs/cross_layer_independent_confirmation_v1/qualification_desk_review.json)。

## 当前：Cross-Layer Evidence Audit v1（B1–B3 完成）

用户要求开始实现最新 Notion 计划；独立分支 research/cross-layer-evidence-audit 基于0ccde11c。初始A只读检查及tap原语，B独立审查。初始587目标L12缓存hash/shape及尺寸grid通过，1761个L3/L6/L9 view尚无资格缓存；最多587目标view前向（smoke若不复用另计），三层未压缩payload 2.883GiB。用户随后明确要求执行A.2：四类各1张cal、4次前向；四层保存/hash读回通过，L12逐元素误差0，独立只读复核通过。共享A6000 PyTorch峰allocated122.13MiB/reserved152MiB，wall16.58秒；仅四图smoke，未验证其余583视图或批处理。0训练/GT。用户随后明确要求进入A.4：按合同完成583新forward＋复用4 smoke，587份四层特征、L12全量逐元素误差0，独立只读逐文件审计通过；共享GPU、wall约789.65秒，实际运行未中断，真实中断恢复仍未验证。用户随后授权进入 Stage B：第16节 B1 协议生效，B1 完成并独立复核，L9在历史FN组显示探索性互补信号，达到预冻结B1→B2门；B2完成并独立复核，L9有探索性互补且伴随新增FP和TP损失，达到预冻结B2→B3门；B3固定融合与独立复核完成；总体FN减少但FP增加，capsule召回显著受损；Stage D新架构门未满足，不设计模块。详见[Cross-Layer Audit](research/outputs/cross_layer_evidence_audit_v1/README.md)。

## 当前：Reference Contribution Attribution Audit v1

用户要求开始实现 Notion 下一步。A实现、B独立只读复核；独立分支 research/reference-contribution-attribution 基于 RIA commit 37264277，不合并dev/main。用户后续明确授权后完成真实封存核验及历史GT CPU归因：459图、69.13秒、164交换案例，独立算术复核通过；投影差异和小FN样本限制下未达预声明继续调查门，无额外机制的独立证据。0encoder/GPU/训练/新RGB。唯一入口 [RCA实现](research/outputs/reference_contribution_attribution_v1/README.md)，含禁用契约与命令。

## 当前：Reference Influence Audit v1

用户授权完成缓存 LOO 审计；四类历史开发数据，0 encoder / GPU / training，新结果不可作为独立确认。任务分支 research/reference-influence-audit 基于 795b55b；A 负责实现运行与集成，B 独立审查。唯一入口 [RIA](research/outputs/reference_influence_audit_v1/README.md)，COMPLETE：459 cached Full-K4 native score/grid及379历史rendered map误差0；四类自身q95的救回门仅candle一个来源满足，固定假设NO-GO；四类20组像素评价完成；单seed、历史开发集，不是独立确认。

## 当前：AB-016 检索条件证据解码器（实现与CPU资格完成，真实实验未运行）

- 最新用户指令“开始实现吧”：覆盖冻结方案的代码实现、必要CPU行为/缓存官方一致性检查和任务分支push；本轮不启动辅助数据编码、训练、正式新检测臂评分、GPU或全量。旧设计及B审查原字节保留；实现契约单独记录，旧NOT_RUN不是本轮实现禁令。
- A完成核心、训练与调度，B crop_review独立核心/调度审查及B编写封存评价器（A独立审读集成），只写各自目录。分支research/retrieval-evidence-implementation基于2ab28f290d1d94ea56849acaeb8f4b37eaef66aa，依赖未合并研究链，不合并/改报告。A技术APPROVED仅限实现与CPU；实际实验/额外图像使用NOT_GRANTED。本轮主CPU上限6线程/1800秒/16GiB RAM，0新backbone/优化/GPU/RGB或GT解码。
- 唯一入口[实现与CPU资格](research/outputs/retrieval_evidence_implementation_v1/README.md)。16模块包含8头、exact检索、正常候选/episode/proxy、特征/训练/proxy-val、完整12臂cal→score seal→GT→exact像素/AP/AUPRO/paired/bootstrap调度。原12核心及CPU契约1ab92131不变；新增4模块与3依赖由默认禁用的实验模板e3acd08e单独绑定。未来独立run contract须绑模板/源/辅助来源SHA，先资格再GPU，所有阶段共用预算，非授权模板直接拒绝。真实端到端流程及7200秒可行性未验证。
- A最终31合成CPU整合PASS（0.915秒/exit0），B核心14独立PASS（1.386秒）及较早调度4guard PASS；B评价器7toy由A独立审读并纳入整合套件，不冒称A另写独立oracle。最后dispatcher f3ccba44/template e3ac由B静态增量PASS（回执ed087d5b），核心回执9932d9d4、评价器交付5ebc81cc；16source+13input绑定一致。初次macOS挂起/OMP179、FP64修复前及B fixture错误日志保留；不计失败环境为通过，不改旧实验NO_GO。
- 官方缓存CPU资格COMPLETE_PASS：kliang-server source projects/retrieval-evidence-implementation-20261109-cpu01；唯一run runs/retrieval_evidence_implementation_cpu_20261109/attempt01。8normalcal共64格actualhead=0；459原NN/z0代数身份native/rendered分数最大差0，四类各20cal阈值相同，587特征首尾SHA未变。内部545.48秒/外层557.48秒，0encoder/权重/训练/GPU/新增RGB或GT，不是459完整head推理/方法收益/部署速度。B只核JSON/身份回执16a79321，不重算原特征；新增调度不改核心，故不重复459，补充source cpu02/03/04分别保留阶段toy及最终31source。
- 276候选（207fit/69val）仅metadata；实际bytes/capture/near-duplicate资格PENDING，完整587 mid未提取。当前所有正式入口均拒绝，旧数据/权重/冻结源码/报告保留。已将唯一CPU结果和A/B证据归档到入口，临时包/本任务pycache精确清理；服务器四份source与CPU结果保留复现。下一步需另有覆盖辅助276正常及预算的运行指令，届时先完成来源资格/预检，不自动进入训练/StageB/全量。

### 已冻结设计（以下为上一轮设计证据）

- 用户2026-11-09要求保留官方final-DINO深层特征和跨位置检索，核对历史后确定区分正常热点与真实缺陷的新架构及验证方案，明确先别跑实验。A设计/文献核查/协议，B crop_review独立历史排重与关键科学审查；A可写TASKPLAN、唯一设计入口及总索引，B只写其独立/tmp审查目录。分支research/retrieval-evidence-design基于78ff3e6308c7a708eee2ff0538bb10c6fe3c5dae，依赖未合并研究链，不合并、不改report。
- 唯一入口[架构与验证设计](research/outputs/retrieval_evidence_design_v1/README.md)。拟议非线性query/reference3×3比较器＋四来源集合解码，辅助每来源top4而不缩减原全bank1NN；最终d0×exp(tanh z)，identity初始化，原keep/top1%/20cal q95。既有signed残差、paired decoder、局部关系、双向交换、正常尾部控制和ResAD/InCTRL均已披露，全球原创性/收益未成立。
- 设计提出23辅助类×12正常来源=276（207fit/69proxy-val），四目标类K4/80cal不参与头拟合；episode1query+4bankA+4bankB避免LOO3→4，语义家族仍有重叠。额外辅助正常预算仅提议，NOT_AUTHORIZED_FOR_USE；来源清单、角色/近重复资格待未来实现前核验。目标仍379历史test含全部251正常，不是独立确认。
- 固定4基础臂＋8学习臂，同辅助数据/顺序/更新；query-only、distance-only、residual-only、no-pair是关键否证。pair仅正则，不能保证参考依赖或真实缺陷保护；有界修正不能救零响应/极弱证据。实用开发门FP≤46/FN≤18、每类FN不增、Pixel AP保留1pp；完整报告新FP/新FN及GT/背景/正常产品峰，不后选消融。
- 当前执行预算为0：无实现/测试/训练/新评分/GPU/新增RGB或GT解码。未来候选上限3600encoder视图、16000updates、7200秒/24GiB GPU/64GiB RAM/60GiB盘/6CPU，尚未测速且没有运行授权；StageB/全量禁止。B独立最终设计审查DESIGN_REVIEW_PASS_WITH_LIMITATIONS（回执2e1a7290，绑定README d50411c3／protocol71f741fb／evidence8ed7bb43）；A已核对回执和19旧文件hash、JSON/链接，技术APPROVED仅限设计。设计授权COVERED_BY_LATEST_USER_INSTRUCTION，额外数据及运行NOT_GRANTED。设计归档推送任务分支，不运行下一阶段、不让用户转发微任务；实现级位置salt/消融接线/双层缓存资格仍待未来契约。

## AB-015 深层跨位置/同格缓存对照（已完成，数值PASS／资源配置偏离）

- 用户2026-11-08授权历史去重、复用缓存并补相同深层特征的跨位置/严格同格比较；原stageA全部251normal+128anomaly，80cal、K4seed0；禁止第二阶段/全量/新encoder/训练/GPU。A实现/运行/集成，B crop_review独立历史、预审、toy及结果审计；任务分支research/deep-position-control基于fb44335，freeze2a8c59c，依赖未合并研究链，不合并dev/main、不改报告。
- 已查spatial_reference_screen的identity邻域半径.125、coverage聚合、spatial_capped等，未找到严格等价；不声称穷尽远端历史。复用官方native/W-rendered的全旧分数及exact像素指标和587whole特征，补Same的两种匹配读出。唯一入口[深层位置对照](research/outputs/deep_position_control_v1/README.md)。历史暴露和每类前32异常偏差保持。
- 协议08d50021、源码37698a65、catalogue3ae33ed1原样冻结。A7CPU、B5独立toy及预审94e58a4 PASS；四类first2normalcal全库CPU NN的两读出与旧官方分数误差0、FP64oracle max3.18e-7，所有四类先通过资格才新test。每臂同20cal独立linear q95，GT前459记录/四臂finite/角色/全部NPZ SHA/q95门；587缓存首尾身份一致。0新encoder/权重/训练/GPU。
- run/evaluate均rc0并双seal。Cross_native51FP18FN → Same_native43FP63FN，Pixel AP40.49%→31.65%；同rendered读出54/14→49/57。native救7丢52／新增27FP移除35，rendered救4丢47；27个native新FP全在pcb1。candle/capsule各净增23FN；carpet32异常仍全检出且AP略升，不能否定所有位置方法。
- B数值/身份审计a78f1907及分列结论931233d8通过：587feature/475RGB/128mask首尾、全459最小值/索引/keep/读出/q95、1516判断/配对/2000bootstrap；固定459×8格×32mode FP64oracle误差0，4组两图像素oracle通过，未重算全量pixel。全部margin>2e-5。B113.30秒，独立CPU审计。
- 本轮资源有已确认偏离：run的OpenCV1、OMP/BLAS6，但独立evaluate漏设OpenCV上限，同ENV默认12/pthreads；不声称实测历史同时活跃12，也不说完整遵守CPU6。B用cv2=1重放数值一致。主分数此前已seal，不改协议/源码/结果、不为补资源记录重跑。资源实查及execution_deviation.json归档，整体状态NUMERICAL_IDENTITY_PASS_WITH_EXECUTION_RESOURCE_DEVIATION。
- A封存后审4页15例含5正常，全部7独立救回均无GT主峰，视觉主峰为正常外观logo/环/网/板面，非纯背景内部；GT外不自动叫背景，原TP/FN指标保留。全部251正常数值评价，不冒称全正常目视审查。原ContextMixture NO_GO不变；控制只定位匹配范围/数量约束，不能分出物理配准、候选数、表示/距离/区域混合的因果百分比。
- 唯一远端run：kliang-server:/data/disk1/home/kgliang033/runs/deep_position_control_stageA_v1_20261108/attempt01；冻结source deep-position-control-src-20261108。外层timeout7200覆盖全workflow，实际349.62秒；评分内部153.33秒，producer峰RSS1.26GiB非整个评价峰值。只归档metadata/日志/图册，587原特征及459份32mode数组留远端；不作部署速度声明。已完成任务分支归档push；不StageB/全量或参数扩展。

## AB-014 ContextMixture缓存失败定位（COMPLETE_CPU_CACHE_DIAGNOSIS / 原NO_GO保持）

- 用户2026-11-07授权按冻结方案实现，通过CPU/官方一致性后仅跑第一阶段379test（全部251normal＋128anomaly），对照官方/Hi/Lo与简单模式；背景/KL主导救回单列；阶段B和全量禁止。算法、门槛和原三份设计SHA均未改变。
- A实现/运行/集成，B crop_review独立评价器实现（A复核）、核心/guard/pre-run与结果复核；不通过用户转交。分支research/reference-difference-design；依赖未合并crop-fusion/协议链，不merge、不改报告。唯一结果入口[ContextMixture](research/outputs/context_mixture_pilot_v1/README.md)，合同contract0c8422de；scoring/evaluator仅接受阶段A名单。
- A集成34项CPU PASS，远端同34项PASS；B独立27项与pre-run审查PASS。四类各2normal cal直接原官方runner共8pair距离/map/score误差0；严格中心mask输入相同/π上界0，stem CPU/GPU/batch max2.1458e-6。旧官方/Hi/Lo attempt03全身份缓存资格PASS，非论文数字或新推理。
- run/evaluate均return0，459含cal分数与379test maps已双seal，本地mirror逐SHA通过。1428.28秒评分，完整workflow4029.60秒；10259 fullDINO/1206stem，allocated13.33GiB、reserved16GiB；评分自有GPU进程已退出。预算15187 fullDINO/7200秒/24GiB GPU/64GiB RAM/30GiB盘/6CPU线程，0训练、不借阶段B。
- 固定候选为NO_GO_FIXED_RECIPE：FP/FN26/124，官方51/18，Hi71/7，Lo53/10；精确四类macro Pixel AP5.17%对官方40.49%、Hi48.27%、Lo47.71%。主候选Recall3.125%；相对三主对照无救回，相对官方丢106原TP/新增23FP/移除48FP。R-only同124FN；不调阈值/重选臂挽救。
- B独立结果PASS（receipt4928a6e5）：475RGB/128mask/251正常/全379×12判断、48类臂q95、七组配对、379主图归因、2000bootstrap及预算复核；48个固定像素subset oracle最大误差2.887e-15，未独立重算全量像素。A已审7页28例含15正常，54页214案例图册远端保留、本地归档已阅页；唯一simple-control救回capsule/crack/003主峰为正常轮廓/背景交界，非R支持、非KL主导，不算有效缺陷救回。三主对照无救回，背景/KL救回名单空。显示索引int64序列化错误仅元数据恢复，图片和评分/评价seal未变，错误回执保留。
- 远端唯一run：kliang-server:/data/disk1/home/kgliang033/runs/context_mixture_stageA_v1_20261107/attempt01，冻结源码context-mixture-stageA-src-20261107。第二阶段始终NOT_AUTHORIZED_NOT_RUN；历史暴露开发数据，不是鲁棒性或独立确认结果。结果与独立回执已归档，任务分支正常push；不合并dev/main，不启动新实验。

- 追加用户指令的只读CPU缓存定位已完成：A379图/6064区域重放，80cal仅读旧score，0模型/权重/训练/GPU/新增RGB或GT解码/新检测臂。logπ误差1.78e-15，logw/KL/F误差0，R区域均值误差3.55e-15，M/R读出误差7.11e-15；尺度/LOO/source索引精确重建，旧seal全保持。辅助诊断JSON首轮int64写出失败记录保留，修正后成功97.49秒；不是原实验重跑或评分bug。源码diagnose e1511cf9，结果和日志/执行回执追加既有唯一入口。
- B独立语义审查a2296b85/缓存诊断代码审查8916c4b3 PASS，未发现确定冻结评分BUG；首要解释是官方final-DINO空间NN被低层同位置RGB/stem二次距离替换，而非单独KL/阈值。主异常峰入GT17/128对官方74/128；candle/pcb0/64。124FN仅14峰在GT、9的GT峰高于当前image tau（描述性，不是max方案成绩）。KL报警top1贡献median1.19%/max9.32%、0张主导；prior effective模式仍分散，简单head均严重漏检。raw/stem及per-mode逐格e未存，不能唯一分离表示/距离/对应或证明背景驱动选择。B复核源码及sealedJSON关键计数，A完成全缓存代数，不冒称B重复全重放。已在既有README集中解释，不改原科学判定、不运行新实验或StageB/全量；普通任务分支push，不合并。


## AB-012 裁块融合小试与误报定位（已审核，修复候选待新样本验证）

- 用户最新授权实现完整双数据集协议，先验证官方一致性与MVTec缓存，通过后小试；禁止直接全量。旧v2设计文件保持原字节，本次执行以 research/outputs/crop_fusion_pilot_v1/contract.json 覆盖历史未授权状态。
- A实现/运行/集成，B对关键实现和结果做独立复核。分支research/crop-fusion-pilot基于5118466（docs/course-requirements-audit，依赖未合并PR52及祖先）；不假设dev含这些依赖、不合并、不改报告。
- 资格：27类first2cal、K1/K4 seed0，直接未改官方runner双路径，keep完全相同，距离/分数/图最大误差2e-5。MVTec2090候选逐视图核payload/解码/输入，结合source/deps与normal fresh检查；不通过缓存则明确拒用。
- 小试：candle/pcb1/capsule/carpet，K4seed0，全部251正常＋每类排序前32异常（128），80cal，六臂；异常子集有类型顺序偏差，不作完整benchmark。上限8000编码视图/7200秒/24GiB GPU/64GiB RAM/60GiB新磁盘，6CPU线程，0训练。通过资格后运行，不扩27类test。
- 实现已完成，A六项CPU回归、B独立45项CPU及关键源码预审PASS。attempt01在模型前因vendored源码git路径门停止（0forward），2d7f31c改为209源码文件hash并在新attempt02执行；27类108资格pairs全部零差异PASS，2376forward。缓存资格完成2008/2090准入、grid82拒用，28fresh正常probe零差异；attempt02在第4张正常cal、0test时因CPU局部库检索约60秒/图主动停止。新执行修订仅Hi/Lo精确检索改GPU，官方CPU不动，32正常crop全库CPU/GPU门后才能test；321已编码特征按SHA续用、预算carry2726上界且墙钟不重置。7项合成回归及B修订预审PASS；attempt03四类32crop GPU/CPU门PASS（maxdist1.282e-6、map8.400e-7），0额外编码，attempt03已完成379test（251normal＋128anomaly）及80cal，分数封存、像素评价资格PASS、11页变化图册生成完成，进程已退出。B独立24559项/475RGB＋128mask/24阈值/2274预测/像素指标/100配对PASS，A11页41变化观察已审；AD_official FP/FN51/18，CropFusion_K71/7（新24FP移除4，救12丢1），原科学门未过。新增误报定位完成：相同读出W对照23新FP中9例分数不升但阈值降更多；Hi相对Lo新增19移除1，cal上尾两图杠杆和正常细节响应叠加。24新FP局部token20个有更近cal邻居，TN控制10/12也如此，不能归为充分因果。已实现解耦修复候选（Lo图像判断＋Hi定位）和0encoder回放53FP/10FN，8CPU测试PASS，明确事后选择且新cohort验证NOT_RUN，不改原配方结论；证据集中于research/outputs/crop_fusion_pilot_v1/README.md。预期复用123旧缓存、累计7565前向上界，严守原时限。人工授权COVERED_BY_LATEST_USER_INSTRUCTION；新协议正常预算、readout控制、no-test-tuning保持。

## AB-011 正常参考局部收缩校正小试（已完成）

用户授权针对局部正常外观与校准不匹配设计改进并小规模验证，禁止测试调参。A实现/执行，B baseline_audit 独立预审及结果复核（独立目录/tmp/cv-local-contraction-b-review）。

- 分支research/local-contraction，[draft PR52](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/52)指向dev，基于8549103（依赖未合并PR51），工作树project/robustness-next-plan；不改旧冻结输出/报告，不合并dev/main。
- 只用原K4正常参考拟合跨来源适配前后距离收缩；各源自身及全部旋转排除。ordinary权重不动；20cal仅各臂原q95，不拟合局部规则或进bank；128历史query含全部64正常×7，不能称独立确认。
- 主候选local_contraction；ordinary、official、raw_two_layer，及local_density、shuffle_contraction机制对照全部预报；全局缩放作等价自检，不选次要臂救主结论。
- 预算：0新encoder/训练，仅缓存特征计算；最多1800秒共享GPU检索/6GiB，原2类K4/seed0，不扩数据。冻结公式后执行一次，不根据test扫参。状态COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE，冻结源码9dd41ee / contract6c35397c；CPU8行为门通过、B预审PASS。结果入口research/outputs/local_contraction_v1/README.md。
- 成功门：六扰动相对ordinary移除至少1FP、无新FP、无新FN，保留全部41既有救回；clean无新FP/FN。另报相对官方及简单双层、来源worst与GT支持。技术通过不等于科学通过，失败即停此固定配方。
- 主候选六扰动7FP/112FN对ordinary22/54；移除16FP又新增1FP、丢58原TP，41原救回只留8（7有GT支持）；clean0/20对2/9。全部4科学门失败，停止固定配方，不按test改参。205.67秒/889.10MiB，0新encoder/训练。A完成6页15观察审图；B独立299551项/40726276数值PASS，3807输入末尾hash、全部936记录/14阈值/6272行与配对门一致。固定384参考距离及758 query全库NN抽查通过。技术PASS不翻科学NO_GO。
- 人工授权COVERED_BY_LATEST_USER_INSTRUCTION；A技术验收/B预审覆盖运行，普通任务push已授权。

## 303/272正常参考覆盖与校准缓存定位（已完成）

用户明确要求只用已有缓存区分参考覆盖不足与适配后校准问题，不跑新实验、不拿测试图调参。A直接进行CPU数值/视觉诊断，自检不称独立B审核；沿research/local-increment-frozen-eval / draft PR51。

- 固定两目标已有七条件的official/ordinary top1%并集，比较原K4×8旋转bank及原20cal正常图保留格的最近邻；两池大小不同，仅作覆盖证据，不将cal加入bank、不输出新检测成绩。
- 重放原ordinary rank8矩阵的NumPy FP64代数以恢复缓存未存的NN索引，核对旧距离；不加载/运行图像encoder，不训练/GPU/新GT解码。权重/阈值/参考身份不变。
- 同时检查全部64正常来源的448已有观察及40cal的排名/收缩比例；目标test仅用于定位，不用于选择参考或拟合。
- 状态COMPLETE_CPU_CACHE_SELF_CHECK；[既有唯一入口](research/outputs/local_increment_frozen_eval_v1/README.md)已补全。218格重放最大误差6.86e-7、202绑定输入末尾重hash、5758本地自检；2页固定clean top3共6行AI审图，未派B。CPU24.26秒，0 encoder/训练/GPU。
- 303的13/15、272的10/10评分格在原/适配空间均有更近cal局部：原K4相对覆盖缺口先已存在。两目标相对cal排名18/20→19/20，分数保留38.75%/40.17%而阈值仅35.66%/36.39%；q95与尾部身份核对无误。303最高格细化为胶囊旁背景暗点，272为正常表面。未证明补覆盖即可无损降FP，不将cal/test加bank，不改阈值或启动新实验。

## 普通增强top1%新增误报缓存分析（已完成）

用户要求保留普通增强的漏检收益，先分析误报集中位置，明确不重跑实验。A直接完成已有CSV/距离图/GT网格诊断与正常案例AI审图，自检不称B独立审核；沿research/local-increment-frozen-eval / draft PR51。

- 范围：原封存936观测（896query、40cal），不新训练/推理/GPU，不改权重/阈值/原预测，不扩样本或恢复旧配方。
- 分析新增FP来源/条件/评分格、41次救回与所有原成功/正常图；三项只读缓存反事实为去不完整视野格、去最外一圈网格、同20cal最大值阈值。保持top-k分母，不扫参，不作新方法/独立确认主张。
- 状态COMPLETE_CPU_CACHE_SELF_CHECK；结果补入[既有唯一入口](research/outputs/local_increment_frozen_eval_v1/README.md)。全部936×2分数精确重放，6354本地自检；9页26正常报警观察全AI审图，未独立派B。0模型/训练/GPU/新GT解码。
- ordinary_top对official六扰动救41、丢0，全部救回有GT格支持；新增12FP仅5来源，9次集中303/272且clean已误报。去不完整格22/54→16/59，max20→2/153，未找到无损降误报规则；保留普通增强收益，后续先核正常参考/校准覆盖，不在5张test正常图上选参，不自动开展新实验。

## AB-010 冻结模型真实检测补评（已完成）

用户明确要求用已冻结模型补做真实检测，不重新训练/调参；保留旧代理STOP。A完成推理、评价、30例AI审图与归档，B baseline_audit完成独立源码和数值复核。状态 **COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**。

- 新分支research/local-increment-frozen-eval；[draft PR51](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/51)已创建，冻结7fdd4d5，依赖3109355及draft PR50祖先；不合并dev/main，不改报告/旧冻结证据。[唯一结果入口](research/outputs/local_increment_frozen_eval_v1/README.md)。
- 两类K4/seed0，128历史query含全部64正常×7条件，40clean cal；8旧checkpoint SHA不变，13预设臂全报，主protected_max/次protected_top不重选。不是独立确认，没有扩到182余集。
- 真实六扰动FP/FN：protected_max36/82、official11/95、ordinary_max36/64、raw_two_layer17/87；主候选未达少漏检且不增加误报。protected_top24/54对ordinary_top22/54，同样无保护机制额外优势。
- 主候选对official救回37/新增24FN，31救回有GT格支持、6非GT（其中2背景边缘）；新增33FP/消除8FP。全部正常数值评价，141唯一变化案例生成图册；实际AI审图30例含13正常与所有8含clean非GT，不冒称全图目视审查。
- 实际772新forward、0优化更新；生产828.30秒/评价40.90秒，峰值allocated780.01MiB，共享A6000已释放。预算800/1500秒/24GiB未超；旧396forward/230.91秒单列。
- B真实独立504313项/556525506数值PASS，4496输入末尾重hash；全936mask/12168score/11648CSV/96门和固定448token×6全库FP64距离通过，38/96科学子门失败。技术正确不等于方法有效。
- 停止该固定配方，不重训/调阈值/重选次要读出；旧PROXY_COLLAPSE_STOP原字节保留。用户授权覆盖此次任务分支push；没有待重复运行确认或自动扩大实验。

## AB-010前阶段：局部增量保护训练与代理门停止（保留）

用户最新明确授权按既定方案实现和运行，包含普通增强适配、简单双层与全部正常图；覆盖上一轮仅设计状态。A负责实现、运行、评价与集成，B baseline_audit 在独立目录做协议/源码/结果审核，无用户转交微任务。SPACE/RTC继续USER_STOPPED，不恢复、不合并或修改报告。

- 分支research/local-increment，工作树project/robustness-next-plan，起点0ddbb31；依赖上一方案分支及PR49祖先；[draft PR50](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/50)指向dev，未合并，不假定dev含有最新研究。
- 范围：两类K4/seed0、128历史query含64正常×7条件、40独立clean cal；只用8正常参考来源训练。不是独立确认，不读182余集来调参。
- 预算：3000新encoder forward / 1800秒GPU流程 / 24GiB；预计1164 forward，4训练臂×2类×600更新。原四旋转与官方对照从完全相同的封存输入重放，fresh mid/deep检查距离与mask一致。
- 状态VERIFIED_PROXY_GATE_STOP / REAL_QUERY_EVALUATION_NOT_RUN（冻结bf8d9f8，B预审PASS / 独立CPU27项PASS）；[唯一实验入口](research/outputs/local_increment_v1/README.md)，[已授权上一方案](research/outputs/robustness_next_plan_v1/README.md)。A完成实现后冻结，B预审通过才启动；原始GT只在预测与阈值seal后评价。
- 主要候选protected_max，protected_top固定次要结果；同表示×读出交叉，normal-only适配、synthetic分类、shuffled增量、官方、rawmax、rawdual与四旋转强对照完整保留。
- 人工运行授权COVERED_BY_LATEST_USER_INSTRUCTION，无待重复确认；旧冻结材料保持。实际完成396 forward、8checkpoint/4800更新，capsules heldout代理能量比0.46424触发预设0.5门，在query前停止；真实64正常+64异常测试、rawdual等检测对照NOT_RUN。B独立11663项/141782610数值审计PASS（0新模型/GPU/query/GT）；已确认唯一触发capsules heldout。代理改善不稳定跨编辑迁移，真实检出效果未知；归档固定失败，不扫参或自动绕门。

## SPACE对AnomalyDINO的鲁棒性资格复核（历史完成，后续补测已取消）

用户明确优先AnomalyDINO，机制基础模型随后再补。A已直接完成已封存结果的896对源×条件核对，0新模型/训练/GPU/原图或GT解码；未派B、未称新独立审核。[唯一入口](research/outputs/space_rtc_v1/README.md#anomalydino基线鲁棒性复核后续cpu分析)，沿research/space-rtc与draft PR49。

现有协议下SPACE clean FP/FN24/27对AnomalyDINO1/19；六扰动215/121对11/95；各自clean新增FP/FN85/11对9/8。两者clean均正确的39正常+30异常来源上，SPACE79FP/4FN对AnomalyDINO3FP/8FN，仍为误报/漏检取舍，没有整体鲁棒优势证据。

状态COMPLETE_A_CACHE_AUDIT / STRICT_MATCHED_INPUT_COMPARISON_NOT_RUN。原始来源/参考/cal一致，但DINO448保比例float扰动与SPACE256方形uint8扰动不同，不能称严格相同拍摄条件排名。当时拟先共同RGB生成扰动、再各用原预处理比较；用户随后放弃SPACE，现已取消该补测，保持未重训、未追加GPU推理、未重启RTC。原AB-009负结果及完成回执不改判；本轮只维护补充证据与任务分支，不合并或改报告。

## SPACE论文重实现与RTC四臂小试（AB-009，完成、固定配方停止）

用户授权的四臂小试已完成；A实现执行/AI审图，既有B独立审核。状态 **COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**，58/144门失败；完整论文标准性能仍未复现，不将短程few-shot适配冒称官方代码或论文分数复现。

| 项目 | 当前状态 |
|---|---|
| 分支 / 依赖 | research/space-rtc、project/space-rtc；冻结源码a5b3525、contract9051c021；[draft PR49](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/49)，依赖PR48，不合并dev/main |
| 范围 | capsules/cashew，seed0；每类K4训练+8地图归一化+20正常cal；128历史query含64正常×7条件，非独立确认；每臂10k步，共享5k预热 |
| 结果 | 六扰动FP/FN：SPACE215/121，同增强163/122，同门控增强蒸馏241/81，RTC161/141；RTC少误报但增加漏检，clean保护也失败 |
| 缺陷支持 | RTC对同增强六扰动新增25FN，其中19原有GT超阈值支持；全部七条件8救回仅1GT支持。15次跨对照NO_GT救回全AI目视单列，不把GT外都叫背景 |
| 基线边界 | SPACE重实现clean FP/FN24/27，标准性能未建立；后续若继续应先补基线实现/训练/校准资格，当前未新启动 |
| 核验 / 成本 | B独立92044项/469768635数值PASS，A13页44唯一变化案例AI审图；实际50k优化步、训练5974.24秒，pipeline6356.98秒，GPU已释放；大缓存远端保留 |
| 交付 / 决定 | [唯一结果、逐图证据和复现入口](research/outputs/space_rtc_v1/README.md)。A技术验收完成，科学NO_GO；停止此配方，不扫参/扩大实验/改报告，既有授权覆盖任务push |


## SPACE正文审查与改进设计（历史记录，路线已停止）

用户要求先研究SPACE及可改进点。A已核arXiv v1方法、评分、实施说明与附录伪代码；[唯一结果入口](research/outputs/space_review_v1/README.md)。SPACE本身用max，不套用AnomalyDINO top15失效。提出正常拍摄变化下的师生残差传输一致性，门控单独消融，必须击败同增强普通蒸馏；r0=0时二者等价，正常稳定不保证缺陷保护。

状态PAPER_REVIEW_COMPLETE / OFFICIAL_CODE_NOT_LOCATED / DESIGN_ONLY；有界搜索未定位可核验作者仓库，未称读过官方代码或确认SPACE已出现假设失效。0模型/训练/性能重算；A自检，未派B。保留上一版设计而不直接移植异常特征增量；后续需实现/资产资格及同预算基线，不自动训练、合并或改报告。

## 缺陷增量守恒适配（设计完成，未运行）

用户要求先核对已做工作，再提出解决当前鲁棒性问题的新方法。A直接完成有界历史排重、三个作者摘要核查与[完整方法/消融/停止方案](research/outputs/defect_increment_design_v1/README.md)。冻结DINO后的小适配器拟通过正常/局部编辑×clean/扰动四元组保护局部增量，同时控制正常上尾，使用独立cal重新校准局部max。适配器、合成训练和一致性均有先例，全球原创及效用未建立。

状态DESIGN_ONLY / NOT_RUN；A自检，0模型/训练/性能重算，未派B。拟K4正常来源训练、原128历史query含64正常、强简单对照与完整正常代价；运行超参数/资产预算尚未冻结，未排队，不自动重启旧方案。原AB-008结果与缓存分析保留；当前仍沿research/acquisition-state / draft PR48（依赖47/46/45），不合并dev/main或改报告。

上一阶段：用户授权的新增错误缓存拆分已完成，A直接CPU分析/自检（非B独立审核），[唯一分析入口](research/outputs/acquisition_state_v1/cache_attribution/README.md)。896官方分数精确重放、768配对含64正常来源；9新增FP分为4次边界越界、1次距离×mask交互、4次有效域距离变化；8新增FN的GT均未被mask删去，5次总降分主要来自无GT支持格。保留全部正常代价、旋转投影敏感度和逐例证据；0模型/训练/原图解码，旧阈值及结果不变，不自动运行新方法。

2026-11-04最新指令先分析官方方法再考虑改进：A完成[基线链路与配对失效分析](research/outputs/acquisition_state_v1/baseline_diagnosis.md)，直接重算已封存CSV、自检，不称独立审核。新增9次FP/8次FN涉及8正常/5异常来源；本次0模型forward，AB-008固定版本继续停止，后续先定位边界、mask、距离与聚合的贡献，不自动续跑新方法。

## AB-008：拍摄条件鲁棒性（完成、固定版本停止）

用户2026-11-04授权实验，随后明确主目标为拍摄条件鲁棒性并选择光照、旋转和轻微模糊。A端到端实现/执行，B完成独立协议、源码与数值审核，无用户转交微任务。

| 项目 | 当前状态 |
|---|---|
| 分支 / 依赖 | research/acquisition-state、project/acquisition-state；冻结f6ef8a5；[draft PR48](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/48)，依赖PR47/46/45，不自动合并 |
| 范围 | 两类K4/seed0，128历史query（64正常）×7条件＋40clean cal；各臂clean-only q95跨条件固定；无未见确认资格 |
| 结果 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE；六扰动候选FP/FN16/87，对四旋转score_mean15/99、map_mean17/86；93门中11失败。相对map_mean未建立新增价值，不能只据少12次FN称成功 |
| 失效 | bright新增FN、+12°相对map_mean新增FN、组合相对score_mean新增FP；cashew074/dim贡献格全无GT支持，非缺陷救回单列 |
| 成本 | 4092forward、零训练/反传；预测375.75秒含bank/检索/IO、不含load；allocated峰值936MiB，GPU已释放；原6000forward/3600秒/24GiB限额未触发 |
| 核验 | A CPU10行为检查；B预审209公式检查；独立预测52490、评价763060检查，432全bank FP64距离和28GT几何；判决一致。AI审图范围见唯一结果入口，不冒称人工/全模型重现 |
| 交付 | [完整结果、方法、失败个案与复现](research/outputs/acquisition_state_v1/README.md)；完整特征/地图大缓存远端保留，本地逐图CSV无损gzip封装 |
| 决定 / 下一步 | A技术验收完成，科学NO_GO；19张变化卡已由B全部AI审图，正常/非GT证据完整保留。停止固定状态选择，不扩参或自动续跑，不修改报告/提交成果；结果归档到任务分支 |

AB-007内容转移在用户改目标后停止实施：0forward，只建分支及只读检查；旧设计原样保留。本轮实验授权由用户明确新指令覆盖，无待人工审批动作。

## AB-007：从旧失败提出双向局部内容转移（设计完成、未运行）

用户2026-11-04要求继续找值得解决且不重复的问题，先想清方法与验证方案，能由A完成的直接做，明确“先别跑实验”。本次只交付科学设计，覆盖历史自动续题/运行授权；不启动新实验或B微任务。

| 项目 | 当前安排 |
|---|---|
| A / B | A直接完成失败证据与先例核查、方法及验证设计、文档自检；未委派B，不称独立科学复核 |
| 分支 / 起点 | research/evidence-map，project/evidence-map，起点0372821e80c7cc612fc10efe19be5a604867c5d5；沿draft PR47交付，保留PR46/45依赖；不合并dev/main |
| 授权 / 实际边界 | 既有文档/代码只读与有限公开先例核查，新增一个方案入口及必要导航、任务分支commit/push；0模型/训练/GPU/服务器/新原图或像素GT/性能重算 |
| 问题 / 假设 | 正常热点也能被替换消除；检验候选内容是否在查询移除与两张正常图插入时同时产生局部响应，并超出单向/均值/错位控制。可转移性可能仍不等于缺陷语义 |
| 方案 | 两方向四编辑图，固定环带比较，接收图排除自身全部旋转bank；不训练、无GT提案；normal-max20补检OR不变official |
| 预定验证 | 128历史query（含64正常）＋40cal、两类seed0/K4；全正常评估、GT/非GT/背景救回及原成功丢失，固定强对照；未来计划上限6000 forward/3600秒，当前未执行 |
| 结果入口 | [完整方法、排重、公式、对照、预算及停止条件](research/outputs/reciprocal_evidence_design_v1/README.md)；DESIGN_ONLY / NOT_RUN，全球原创性与效用未建立 |
| A决定 / 下一步 | 设计材料交付完成；不是方法GO或执行预检PASS。保持实验NOT_RUN，不自动实现、重启或扩数据；未来实施需按具体用户指令再冻结代码/资产/数值资格 |

## AB-006：允许变化与缺陷区分的问题资格审查（A直接完成）

用户2026-11-04修订协作方式：“这边你可以完成的就先完成……比较大的任务才进行分工……这里的审查你都可以完成”。因此取消本次B交接，普通小任务由A端到端推进；原派发卡可由4b4b644恢复，未启动B或创建B工作区。

| 项目 | 完成情况 |
|---|---|
| 范围 / 执行者 | A完成本地证据、3个公开来源和5个论文入口的有界资格审查；其中MMAD正文遇访问验证，仅以作者仓库支持相应结论；未称独立审核 |
| 分支 / 起点 | research/evidence-map，起点4b4b644；沿PR47交付，保留PR46/45依赖；未合并dev/main |
| 主要发现 | LogicQA已有正常性定义＋少量正常图；Echo已有领域知识/参考检索；SCAN出版社摘要明确规则驱动检测。LOCO有公开逻辑约束；MMAD知识含异常描述；SCAN/FLAW官方入口未核到可用资产 |
| 结果 | DUPLICATES_EXISTING_GENERIC_FRAMING / NOT_READY_DATA_FOR_VISA；不以“增加验收规格/语义”作为当前新方法立项，不证明所有相关方法无效 |
| 交付 | [资格结论及来源](research/outputs/normality_spec_qualification_v1/README.md)，含本地反例、预算边界、最小设计草案与机器来源表 |
| 验证 / 边界 | A文档/链接/来源hash自检；0模型/训练/GPU/服务器/新原始图像或像素GT/性能重算/新标注；旧冻结证据和报告不变 |
| 流程修订 | AGENTS、TEAM_WORKFLOW、B提示词明确小任务A直接处理；较大工作包或关键独立复核再委派B，不要求用户逐步转交 |
| 后续 | 此次有界审查完成；用户后续设计请求已由AB-007接续，原语义规格资格结论保持，不启动实验 |

## AB-005：跨版本方法、失败与证据缺口梳理（完成）

用户2026-11-03要求系统梳理已做方法、失败原因、缺失证据与真正未解决的问题，明确先不重复跑实验。本次最新指令覆盖历史自动续题队列。

| 项目 | 当前安排 |
|---|---|
| A / B | A完成19机制家族综合；B（baseline_audit）独立复核PASS，四项措辞/遗漏修正已验收；A技术APPROVED仅指本次证据材料 |
| 分支 / 依赖 | research/evidence-map，project/evidence-map；固定base 524155a（未合并PR46，继承PR45）；[PR47](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/47)已推送、draft待审；不自动合入dev/main |
| 授权 / 禁止 | 只读既有本地文档、标量结果和来源哈希；维护本任务文档、提交及push。0新模型/训练/GPU/服务器/新GT/性能重算；不重启旧STOP或新方向 |
| 范围 | 旧results_audit的94阶段记录＋当前树及已登记worktree的后续证据；目录数量不等于独立方法数量；区分固定配方失败、有限阳性、不确定、工程失效和NOT_RUN |
| 交付 / 检查 | [跨版本证据图谱](research/outputs/research_evidence_map_v1/README.md)，168目录、94旧审阅、247补充JSON索引；151旧引用与37直接引用hash一致，B复核绑定正文039ff2f4；链接/变更范围检查完成，旧协议/结果/报告原样保留 |
| 结论 / 下一步 | 保留多尺度/融合/旋转/扩库/压缩/拒判等有限阳性；任务验收语义、动作收益预测及因素身份仍缺证据，不是新方法GO。本轮停止，未来数据资格/实验、dev/main合并另按用户明确授权 |

## AB-004：产品像素敏感性补检（完成、固定配方停止）

用户2026-11-03授权分析正常热点、提出真正不同的新方法并小规模验证，正常图一起评估。本轮已完成，科学NO_GO；下一动作仅复核/人工决定，不重启搜索。

| 项目 | 当前状态 |
|---|---|
| A / B | A设计/实现/执行并AI目视19卡；B独立预审、全量数值审计及关键卡复核 |
| 分支 / 依赖 | research/product-attributed-rescue，project/product-attributed-rescue；依赖未合并PR45 df7bc80；[PR46](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/46)待审、未合并 |
| 冻结 / 修订 | 原75fc9a8的RMS方向资格STOP保留；57a27d8仅将数值差分方向改单位L2，检测公式/阈值不变；B预审通过，修订资格8/8通过 |
| 范围 / 成本 | K4 RGB支持、raw top2输入梯度；128历史开发query含64正常＋40cal×3ref；累计248F+1016B=1264≤1280，零训练/新图/182余集访问 |
| 结果 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：候选FN48/FP7/GT救回3；官方51/4，raw42/4/GT6，简单full位置46/4/GT5；候选新增3GT、丢原6GT、去3背景救回、新增3正常FP |
| 机制 | 正常产品热点也高梯度归因；真正边界缺陷可能落在F外；top2截断改变cal尾阈值。不能由这轮失败推出特征原则上不可分 |
| 验证 | CPU250pass7skip+7行为、独立auditor37自测；B116676项/5311022数值核验、2016全bank NN、统计差0；运行GPU已释放 |
| 交付入口 | [完整结果、逐图归因、原失败与复现](research/outputs/product_attributed_rescue_v1/README.md)；大梯度数组远端保留 |
| 审批 / 下一步 | A技术APPROVED、科学NO_GO；本次用户指令覆盖小试与任务push。停止本配方不调参/扩确认；dev/main合并仍须单独人工决定 |

## AB-003：双层共享正常组合解释小试（完成、固定配方停止）

2026-11-03用户授权针对真实缺陷证据与正常热点提出新方法，先验证减少漏检且不增加正常误报。本轮已按固定小试完成；不因主指标点增益改判。

| 项目 | 当前状态 |
|---|---|
| A / B | A提出候选、实现/执行及22图AI目视；B独立预审、独立审计实现与结果复核 |
| 分支 / 冻结 | `research/coupled-normal-simplex`，独立`project/coupled-normal-simplex`；科学冻结`b4a8ad7`，base dev `3c1c40f`；[PR #45](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/45)已推送、未合并 |
| 配方 / 范围 | K4同来源每图一对近邻顶点，双层共享凸组合残差max补检；128历史开发query（64正常/64异常）×3参考、cal20不参与拟合；0新增encoder/训练/图，不读182余集 |
| 实际结果 | COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE：官方FN51/FP4，rawdual42/4，候选39/5；候选12次救回只有6次GT格支持，另6次非GT；新增Normal303/s1误报 |
| 机制 / 空间 | 相对rawdual新增4GT救回、丢4GT救回，GT净增0；另增3非GT救回。6非GT含3纯背景、2物体非GT（1邻近GT）、1边界混合。独立/错配simplex37/5，未建立共享约束收益 |
| 验证 / 成本 | CPU250通过/7跳过，48主优化器及55审计自测通过；独立101881项/5809888数值检查通过、统计差0；预测160.10秒、GPU allocated约195MiB，共享缓存计算非端到端测速 |
| 交付入口 | [唯一结果、原失败日志与复现](research/outputs/coupled_normal_simplex_v1/README.md)；不修改旧证据或报告 |
| 下一步 / 人工门槛 | 停止此固定配方，不扫参、不扩确认；保留简单双层作为对照。本任务分支push已授权，后续dev/main合并须单独人工决定，本轮不自动合并 |

## AB-002：全部PR集成与分支清理（已完成）

2026-11-03用户明确授权：“你现在先把我们所有的pr merge一下然后把分支都清理了吧”。这是本轮人工批准，覆盖当前17个open PR（#26、#28–43）的必要冲突/CI修复、按依赖合入dev和可恢复分支清理；不新增模型实验，不升级科学结论，不包含对外提交或覆盖未提交工作。

| 项目 | 当前安排 |
|---|---|
| A / B | A主Agent负责冲突协调、技术验收、推送/合并与清理；B（baseline_audit）只读独立复核规则、版本校验和清理风险 |
| 工程起点 | dev=`d2e45b0`；17个原PR head先登记，独有提交/失效detached HEAD先建立远端archive tags并核SHA；只保留main/dev及尚有进行中修改的分支 |
| 工作区 | A在独立`project/pr-merge-integration`完成集成；原工作区、未提交报告、terra-next-experiments修改、ignored缓存/运行产物均保留，不使用force清理 |
| 关键修复 | #26导航冲突；CI的no-Torch边界测试独立进程；#35完整新report版本的55文件固定hash校验，旧保护回执与report bytes不改，7个拒绝/完整性测试通过；CI取所有分支测试并集 |
| B审查 | 最终工程PASS：17个PR历史和5,490个原路径保留，科学源码/结果blob未变；CI包含原27个pytest路径与19个Python命令；独有提交/失效HEAD已有远端恢复标签 |
| A技术状态 | COMPLETE_VERIFIED：原17个PR已串行合入dev=`b5dff66`，GitHub检查通过；整合树与B复核候选一致。本地CPU 250 passed / 7 skipped；仅新增整合文件diff-check PASS，继承的冻结CSV/日志空白保持 |
| 人工门槛 | `H-AB-001 / APPROVED`及本轮批量合并/归档清理由上述用户指令覆盖，无需重复批准；main没有待合并PR，保持当前稳定里程碑 |
| 预算 / 停止 | 0模型forward、0训练、0新GT读取；只运行必要CPU工程检查与证据hash审计；合并/分支清理核验后停止 |
| 交付入口 | [机器回执及证据哈希](research/archive/pr_merge_20261103/receipt.json)、[B独立复核](research/archive/pr_merge_20261103/b_review.json)、[恢复标签](research/archive/pr_merge_20261103/archive_tags.json)；[AB规则](docs/TEAM_WORKFLOW.md)、[B启动提示词](docs/AGENT_B_PROMPT.md) |
| 分支清理 | 原任务分支本地31/远端30已删除，38个远端恢复标签核SHA；7个缺失目录登记已prune；保留main/dev和有未提交修改的research/terra-phase-response。非PR独有提交仅归档，不冒充已合并 |
| 文件保护 / 下一步 | 28个工作区仅detach，目录/ignored缓存不删，287个未提交文件hash核验不变。最新dev在project/pr-merge-integration；原主目录保留d2e45b0及旧报告。A/B等待新任务，本轮不自动重启研究 |

最新研究结论：双层补检在182历史暴露余集上FN102→94、FP7不变，7次GT格支持、1次背景峰/边界非GT救回。所有旧NO_GO、未运行阶段和确认资格限制保持；完成结果从[唯一结果索引](research/outputs/README.md)进入。此次合并不是新科学验收或新实验许可。

<details>
<summary>合入前任务记录（历史状态，不是当前执行队列；分支与PR现状以上方和最终回执为准）</summary>

2026-11-03：简单双层补检互斥余集验证COMPLETE_VERIFIED / PASS_BINARY_COUNTS_ONLY。182历史已暴露图（136异常/46正常）×3参考、原K4/阈值不变；官方FN102/FP7→补检FN94/FP7，8次救回涉及6图，全部cashew。7次/5图有GT格支持；044/s0为背景峰/边界混合格且无GT支持，单列。186forward、1309秒；33,397独立检查与8/8变化图AI目视完成；审计面积容差实现问题已修正，首轮失败完整保留、科学输出不改。独立`research/two-layer-disjoint-validation` / [PR #42](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/42)依赖#41，已推送未合并；[唯一入口](research/outputs/two_layer_disjoint_v1/README.md)。保留简单候选/对照，不称未见confirmation或原创方法已成立，本轮不追加调参。

2026-11-03：用户授权针对局部缺陷/正常热点问题做新方法小试。独立`research/closed-peak-rescue` / [PR #41](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/41)依赖#40、已推送未合并，C2PR双层闭合峰＋normal-max20补检，原官方报警与像素图保留；128历史开发图×3参考、cal20，零新forward/NN。冻结6dc8895；实际C2PR FN43/FP7对官方51/4，新增3正常FP，NO_GO_FIXED_RECIPE。原始双层简单对照FN42/FP4，但3次救回由非GT背景峰支持；仅development线索。121,403项独立检查通过、数值差0；[唯一入口](research/outputs/closed_peak_rescue_v1/README.md)。

2026-11-03：已有失败逐图分析COMPLETE_VERIFIED：128 query（64正常/64异常）×3参考＋40cal正常＋24参考原图；官方51次FN对应22张、4次FP对应2张。56,199项独立检查通过，AI目视覆盖完整，零新encoder/训练/NN。问题锁定局部缺陷与正常热点混淆及报警读出，尚无新方法有效性主张。独立`research/per-image-failure-audit`继承#39；结果commit `ff82835`，先前两次HTTP408后本轮已补推并核对远端`a79584e`；[PR #40](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/40)依赖#39、未合并；[唯一结果入口](research/outputs/per_image_failure_v1/README.md)。

2026-11-03：渐进判定小试COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE。冻结728124e，32历史开发图、两类seed0，候选19/32早退、与官方零判定差异（FP0/FN3）；但检索48.28ms对完整GPU3.04ms、upper-only24.49ms。8图端到端投影118.67对78.74ms（0.6635×，非实测），两速度门失败。26新forward，独立6,609检查通过，GPU释放，停止固定配方。独立`research/progressive-decision` / [PR #39](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/39)依赖#38、未合并；入口：[结果与复现](research/outputs/progressive_decision_v1/README.md)。

2026-11-03：固定正常上下文正式FP64修正重跑COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE。冻结e8aef34，2,068forward、504预测及两项独立审计通过，六组joint差0。候选AUROC72.12%、PixelAP2.86%、FP31/FN103，对official96.18%/46.84%/FP4/FN51；四保护线全失败。共享延迟621对170ms，耗时约为官方3.65倍。停止本配方，原失败/诊断保留，正常图完整评价。唯一入口：[修正及结果](research/outputs/normal_context_v1/README.md)。

2026-11-03：固定正常上下文数值定位COMPLETE_VERIFIED。冻结1cb8fb7，同capsules/013.JPG、seed1；原失败raw差0.000214099884精确重现，最早分歧在第1层FP32 SDPA（1.03712e−5），之前input/norm1/Q及重复/trace/历史canonical均逐值一致。仅attention FP64的final两序差0，整block FP64差3.29514e−13；84文件/877张量及31,661独立检查PASS。新增10完整forward+1prepare，保守总1067/2200，GPU释放；零GT/NN/检测评价。原ENGINEERING_INCOMPLETE及容差保持，不自动恢复五臂；后续修正需新冻结和一致重编码。独立`research/normal-context` / [PR #38](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/38)；唯一入口：[实际检查、数值定位与复现](research/outputs/normal_context_v1/README.md)。

2026-11-02：Δ-Memory设置九臂小试COMPLETE_VERIFIED / SMALL_POINT_GAIN_UNCONFIRMED。冻结558276f，仍在`research/delta-memory` / [PR #37](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/37)（依赖#36，未合并）。严格K参考方差平衡+晚融合AUROC96.3216%，原版96.2728%，仅+0.0488pp；正常FP同为4/192，FN47→46（救3、丢2）。五项99%区间均跨零；同设定Q96.3379%、双层平均96.8913%，原始双层平均97.1191%。28,944预测/21,148指标检查PASS，216像素敏感度检查无flag；CPU-only751秒、零新encoder。旧版96份受保护文件保持，结束本轮固定矩阵，不追加测试驱动调参。唯一入口：[设置小试结果与复现](research/outputs/delta_memory_settings_v1/README.md)。

2026-11-02：Δ-Memory五臂小试COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED，固定配方不晋级。独立分支`research/delta-memory`，[PR #37](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/37)依赖#36、未合并；科学冻结`870421a`。Δ融合Image AUROC96.27%，官方96.18%，独立平均97.12%，Q对照96.13%；四个调整后区间均跨零。正常FP同官方4/192，FN51→47；对独立平均少11FP但多16FN。零新encoder/训练，4032token匹配和7325统计检查通过；纯Δ对照1项像素AP数值flag保留披露。唯一入口：[结果、边界与复现](research/outputs/delta_memory_pilot_v1/README.md)。不扫参、不扩矩阵，旧BNM停止结论保持。

2026-11-02：BNM及四强对照小试已完成并独立核验，COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED；当前固定配方不晋级。独立分支 `research/bnm-pilot`，[PR #36](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/36)待集成；冻结实现e0d1c6a、来源名单9dd1c55。两类K4、三组参考、128测试原图＋40正常demo校准；364前向、504官方重放零误差，匹配/指标独立核验PASS，GPU已释放。BNM Image AUROC95.30%，官方96.18%，独立平均97.12%；正常图已纳入评价，保留全部得失。唯一入口：[BNM小试](research/outputs/bnm_pilot_v1/README.md)。不调参、不扩矩阵；旧停止实验不重启。

用户追问后的来源核验与事后诊断已完成：官方96.18%确为本轮受控实现结果，非论文总表。零新增encoder；全排序对和384条保存地图显示capsules主要损于中层max，cashew主要损于共同token约束造成的跨图排序；空间诊断不支持把cashew统一解释为“转离缺陷”。新脚本/回执接入同一[BNM入口](research/outputs/bnm_pilot_v1/README.md#用户追问后的事后诊断官方来源与排序损失)，原停止结论及封存产物保持。

2026-11-02 MPDD独立确认与机制分析完成：六类458测试/508原区域，643次前向、零训练，预测先seal后GT；三seed充分覆盖净+30/+40/+47。校准删一揭示局部退步敏感性但总体净增稳健；旧地图预测信号未通过跨类门槛。首读[完整结果](research/outputs/modern_confirmation_v1/README.md#完成结果mpdd与机制分析)。不继续在MPDD筛特征，不据局部例子宣称新方法。

2026-11-02 MPDD访问根因已更正：之前urllib未保留分享重定向Cookie，导致403；使用CookieJar后Mac/服务器均匿名200并列出六类。作者链接可用，访问阻塞解除；全量数据资格与独立确认仍待执行。见[访问诊断](research/outputs/modern_confirmation_v1/access_diagnosis.json)，历史失败回执保留。

2026-11-02 现代对照已按冻结协议实际执行：22组配对、390份现代类配置detail核验；AD主检验3seed与18次检验均双标准净改善，AC几何对照any-hit+12/>50%−40。已将反证写进研究稿；独立MPDD确认因作者链接两端403且无合格副本而未运行，非实验负结果。首读[现代对照与确认入口](research/outputs/modern_confirmation_v1/README.md)。用户已授权必要实验；数据门未过，不启动无效GPU任务。

2026-11-02 缓存补证与英文研究稿完成：600原GT哈希/7200组件记录核验；61/75丢失命中可解析身份且非单像素。MVTec15类1725图1888原区域的既有配准对照复算，always-output any-hit净+11而>50%覆盖净−5；另一家族案例，非JOINT独立确认。首读[报告入口](report/README.md)及8页研究稿；E1/E2/E3均有进展但未全部通过。只读CPU/旧缓存，无训练或新推理，旧STOP保留。

2026-11-02 新版课程PDF核查完成：5页，arXiv/AE/AC/额外鲁棒性可选，六类及5困难例；指定seeds0/1/2与排序前20正常demo校准，旧冻结结果尚未按此对齐，agnostic本身已符合。见[课程约束](docs/COURSE_REQUIREMENTS.md)。用户要求加入CVPR三项证据补强，已在[研究稿§7](report/STORY.md#7-三项证据补强包已开始缓存补证)列E1设计认识/E2泛化范围/E3区域与门控语义；现已获用户授权先做缓存补证，首轮7200异常组件关联与4320正常零GT核验通过；149条小图漏报中仅73条/31原图丢失既有小区域命中。E1部分、E2未通过、E3语义已收窄；首次MVTec分类SSH曾超时，现已恢复并完成第二轮核查。见[研究稿§8](report/STORY.md#8-缓存补证首轮结果2026-11-02部分完成)，不训练/新推理。

2026-11-02 分析故事定向核查完成：AUPIMO正式版及IAP/PL/PCT/像素评价论文共5篇相关正文已核读；逐图、区域成功、negative flips均非新概念。主线收窄为具体操作的证据/决策归因；补入英文摘要、引言与CVPR缺口。仅复核11520既有决策，未运行新指标、训练、推理或新实验。首读[报告入口](report/README.md)，其中STORY与PRIOR_ART分别为叙事和先例依据。已有STOP保持，当前仍无CVPR投稿强度确认。

文档更新：2026-10-29。本轮完成缺陷共存证据干扰的CPU必要性筛查，按冻结联合门槛NO_GO；此前按用户修订的共享效率标准完成MVTec补测与基线收尾，原独占方案/NOT_RUN和全部历史负结果保留。DINOv3对照仍未运行；课程/论文提交及人工验收另计。分工见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

研究评价维护（2026-10-25）：用户要求将研究价值、机制证据与baseline替换分开，标准已整理至[研究路线§7](docs/RESEARCH_SCOPE.md#7-继续收窄与停止条件)。当前ContextNormal保持原协议与原停止条件；新增框架不追溯改判、不追加实验。该文档变更只定义评价框架，不授权新实验；结果状态以对应回执和下表为准。

Luna 滚动研究Goal（2026-10-27）：Goal目标是持续自主探索并验证报告范围内的异常检测/定位改进方向，完成强基线、必要负控制、完整模块消融、多seed及有资格的确认验证；单一候选诊断只是筛查阶段。每轮保留少量机制不同、证据可追溯的候选，先冻结小预算、可解释的最小辨别实验；支持则扩展完整验收，失败/信息不足只停止该候选，归档后提出下一条有依据路线。队列耗尽时从现有失败及原论文/官方实现继续构造候选，不做开放式文献盘点、无信息调参或简单恢复已停止路线。全部搜索样本登记为development；不得反复查看确认数据或降低门槛。只有所有预设研究闭环达到验收才可结束Goal；短期阻塞、候选耗尽或单轮NO_GO不等于Goal完成。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| 真实FP/FN问题表与参考身份控制 / 本线程 | MPDD_COMPLETE / PREDICTOR_NO_ADDED_VALUE：主实验与机制补证完成，不继续新模块筛选 | [研究路线§3.5](docs/RESEARCH_SCOPE.md#35-下一项验证及退出条件)；用户已授权冻结MPDD独立确认推理；不训练，不扩展候选。[Draft PR #35](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/35)，分支`research/failure-led-agenda` |
| 缺陷共存证据干扰 / 本线程，独立agent复核 | COMPLETE / VERIFIED / NO_GO：360CPU forward，24原生异常主干预下降≥10%为0例、local-hit丢失0；合成encoder gap1.83%低于5%门槛，独立审核通过 | [唯一入口](research/outputs/defect_composition_v1/README.md)；[Draft PR #34](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/34)待审、未合并。停止本版本，不训练/扩矩阵；单模型小型development诊断，非方法收益或CVPR新颖性证明 |
| 缺陷独立光照校正 / 本线程，独立agent复核 | COMPLETE / VERIFIED / STOP：六类24正常背景、2304配对干预；trimmed10方向响应99.9887%，block98.5172%，0/24背景达额外优势门槛；独立复算通过 | [唯一入口](research/outputs/photometric_contamination_v1/README.md)；[Draft PR #33](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/33)待审、未合并。按冻结门槛停止，不训练/扩矩阵；真实few-shot、DINO、真实缺陷未运行。干净CPU CI 170 passed、7 skipped；人工验收另计 |
| 缺陷可观测性 Stage 0 / 本线程，数学与数据分别复核 | COMPLETE / NO_GO_AS_DISTINCT_CRITERION；真实验证 NOT_RUN | [唯一入口](research/outputs/defect_observability_v1/README.md)：36条件支持当前准则与经典 PS 信息等价；M²AD 998逻辑样本元数据已审计，物理实物身份和数值标定UNVERIFIED；160项CPU测试通过/7跳过，零真实图像/GT/GPU；分支 `research/defect-observability`，冻结源码 `6ba25a3`；[PR #32](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/32)为Draft待审、未合并；当前具体准则停止，不扩大训练 |
| 深层对应与中层细节核验 / 本线程，独立复核 | COMPLETE / NO_ADDITIONAL_VALUE_ESTABLISHED：cf73f3d冻结9臂/852前向，523,089项独立复算PASS；AP较mean−0.0047pp/concat−0.1305pp，两CI跨零；同FP候选仍少small命中，GPU已释放 | [唯一入口](research/outputs/residual_failure_audit_v1/README.md#深层对应与中层细节核验)；停止本非对称配方，不追加层/权重搜索；保留简单平均低误报定位增益作为次要研究线索；两类development，不替换baseline |
| 区域条件正常尺度 / 本线程，独立复核 | COMPLETE / NO_ADAPTIVE_INCREMENT：b07993b新80来源/8臂完成，416前向/约546秒；AP较固定0.8−2.4130pp、较旧prior−1.9538pp，条件区间均负；183,636项原生独立复算PASS，GPU已释放 | [唯一入口](research/outputs/residual_failure_audit_v1/README.md#固定08与新来源验证)；new-to-series且历史development；停止该q99重估配方、不替换baseline；保留区域抑制作用和跨来源失效分析，不追加参数搜索 |
| capsules排序与校准 / 本线程，独立复核 | COMPLETE：3b7e57c冻结2×2，原生独立复算PASS；raw新校准0→14命中但mask-new44；等均值误报oracle仍少3/13次small命中，高anchor GT像素召回+2.7878pp且单图FP尾部更高；0encoder/GPU | [唯一入口](research/outputs/residual_failure_audit_v1/README.md#capsules排序与校准验证)；保留原baseline；校准敏感性/非small覆盖机会与部署收益分开，单类开发探索，不追加参数选择 |
| mask×平滑机制检查 / 本线程，独立复核 | COMPLETE：b20c181冻结四臂；独立全复算PASS，0encoder/GPU；正常重校准后无新增小组件命中，保留mask+σ4；开发集机制诊断，不替换baseline、不扩展GPU | [唯一入口](research/outputs/residual_failure_audit_v1/README.md#mask平滑四组验证)；raw AUROC提高但AP/AUPRO下降，全部正负组件迁移与正常FP代价保留；材料复核见入口；[PR #31](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/31)，保留原冻结版本 |
| 强基线残余错误探索 / 本线程，独立复核 | COMPLETE / EXPLORATORY：25%复核margin捕获26/45错误，ref-std仅9/45且0FN；小组件缺口78地图未命中/12命中未报警；独立复算PASS，零新前向 | [唯一入口](research/outputs/residual_failure_audit_v1/README.md)；保留强baseline；reference不确定性不优先，后续mask×平滑检查见上行；原诊断不等于方法收益，不自动扩GPU |
| 局部多视图融合 / 本线程，独立复核 | COMPLETE / UNCERTAIN：PixelAP较均值+0.0633pp、较全局−0.0421pp；局部机制未确认、不替换baseline；1272新前向，独立复算PASS | [唯一入口](research/outputs/local_view_fusion_v1/README.md)；原fixed_version_stop=false保留；当前不扩参/不扩GPU；四类历史development，完整强对照与失败审核记录保留 |
| 响应标定与稳健读出 / 本线程，独立复核 | COMPLETE / EXPLORATORY_REPLAY：主读出修正约10%，探针replay增量−1.10%；3744+48估计、独立复算通过、零新前向 | [唯一入口](research/outputs/probe_calibration_v1/README.md)；raw_huber简单读出改善约14%但相对中位数仅约2%；保留为强对照，当前探针/能量方案不扩GPU，不改旧判定 |
| 探针方向性CPU诊断 / 本线程，独立复核 | COMPLETE：零新前向/零拟合；独立复算通过，跨算子probe劣于zero参考，未发现大幅结构分层收益 | [既有唯一入口](research/outputs/probe_confirmation_v1/README.md)；事后探索；原INCONCLUSIVE保持，当前方案不扩GPU/不启动阶段B |
| Capsules 新来源固定模型确认 / 本线程，独立复核 | COMPLETE / INCONCLUSIVE：16新来源、72固定状态，578新增/3978累计；跨算子−0.0105%，CI跨0；零重拟合 | [唯一入口](research/outputs/probe_confirmation_v1/README.md)；研究增量未确认，baseline替换未评估；不启动阶段B；18432预测及原始编辑独立复算通过，GPU已释放 |
| 探针分组交叉拟合 / 本线程，独立复核 | COMPLETE：0新encoder；独立复算82944预测通过；主同算子+0.0808%、跨算子−0.5555%，仅探索线索 | [唯一入口](research/outputs/probe_refit_v1/README.md)；开发重分析，旧INCONCLUSIVE保留，baseline替换未评估 |
| 局部探针跨算子预测 / 本线程，独立agent复核 | COMPLETE / INCONCLUSIVE：3400前向、96来源完成、GPU已释放；独立协议/数值/措辞复核通过，MAE改善点估计0.618%但CI跨0 | [唯一入口](research/outputs/probe_transfer_v1/README.md)；[PR #31](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/31)待合入dev；原INCONCLUSIVE保留；设置CPU审核发现fit来源敏感、同算子增益仍小，优先重设计拟合稳定性；baseline替换未评估，不自动GPU扩展 |
| 既有结果与门槛审核 / 本线程，独立代理复核 | COMPLETE_RETROSPECTIVE_AUDIT：127目录/94阶段记录；六张历史class表7818行、15642项检查；零新模型/GPU | [唯一审核入口](research/outputs/results_audit_v1/README.md)：收益、机制、替换资格及INVALID/NOT_RUN分开；原STOP不改。分支 `research/results-audit`，独立解释/回放逻辑审核通过；[PR #30](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/30)已创建待审，不自动启动新实验或改报告 |
| 按需多尺度复检 / 本线程，独立复核 | COMPLETE / TRADEOFF_STOP；原序列化故障已从保存数组恢复 | [唯一入口](research/outputs/selective_reinspection_v1/README.md)：25%固定复检有oracle机会，但候选clean Recall仅+0.44pp，bright/shift误报和单类保护失败；22130项独立审核PASS，CPU CI154 passed/7 skipped，服务器21文件hash一致；零新GPU，不晋级；[PR #29](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/29)已创建待审，未合并；分支 `research/selective-reinspection` |
| Terra 盲区补偿核查 / 当前聊天 | COMPLETE / SCREEN_CRITERIA_NOT_MET：数学审计、223正常图诊断、271新前向全网格筛查及独立保存结果复算完成；TTA＋null AUROC 90.22% vs TTA 92.36%，总错误无改善，停止该固定方案 | 独立分支 `research/terra-nullspace-audit`；[Draft PR #28](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/28) 待复核；[唯一入口](research/outputs/patch_nullspace_audit_v1/README.md)，仅kliang-server；保留首次模型加载前失败与全部负结果，不调参/扩类 |
| Luna 连续实验探索 / 独立任务 | ACTIVE：用户明确扩展为滚动研究目标，按候选级停止、Goal级持续；当前五臂 `rotref-minimal-v1.2` 旋转参考筛查已完成（600 forwards/164.86秒/96距离parity）；候选效果/机制未建立，不能据此结束广义Goal。v1.1及CPU-capacity失败均保留为阶段记录。此前 `PhotoMaxCal-v1` 保留 `STOPPED_PARITY_FAIL / CANDIDATE_EFFECT_NOT_EVALUATED`，该候选失败不关闭Goal。研究搜索仅属development，不因单轮NO_GO结束，不使用确认数据选择方案。 | 独立分支 `research/luna-experiment-loop`；[旋转首轮证据](research/outputs/rotref_minimal_v1/README.md)已归档；[第6层与第12层固定筛查](research/outputs/depth_screen_v1/README.md)完成并未达冻结晋级条件；独立算术复核通过，停止该固定候选；[参考 token PCA筛选与等容量随机对照](research/outputs/refmask_screen_v1/README.md)完成且未达冻结晋级条件，已复核并停止该固定候选；[K4参考文件分组与等容量打乱对照](research/outputs/source_consensus_screen_v1/README.md)完成且未达冻结晋级条件，独立算术复核通过；停止该固定候选。[固定K4基线工作点事后审计](research/outputs/source_consensus_screen_v1/README.md)显示跨seed持续漏检；[随机秩校准简单对照](research/outputs/randomized_calibration_screen_v1/README.md)完成且未达冻结筛查线，精确有理数审核通过；停止固定对照。[持续漏检网格事后检查](research/outputs/source_consensus_screen_v1/README.md)支持检查图内信号；[局部环形对比与打乱对照](research/outputs/local_contrast_screen_v1/README.md)完成且未达冻结筛查线，指标和144组异常网格独立复核通过；停止该固定候选。[同图非局部匹配及等候选数随机对照](research/outputs/selfmatch_screen_v1/README.md)完成且未达冻结筛查线，属于逐图transductive；算术及候选mask/融合不变量复核通过，停止该固定候选。[开发GT与非GT最近邻位置事后检查](research/outputs/rotref_minimal_v1/README.md)引出[位置约束与等候选数随机对照](research/outputs/spatial_reference_screen_v1/README.md)完成且未达冻结筛查线；两种全库与144组异常候选不变量复核通过，停止该固定候选。[CLS与均值全图描述符互补性](research/outputs/global_descriptor_screen_v1/README.md)完成图像级筛查且未达冻结条件，独立算术和门槛复核通过；停止固定候选。[特征邻域配对与局部均值、错配对照](research/outputs/neighborhood_pair_screen_v1/README.md)完成固定筛查且未达晋级条件，算术/门槛复核通过；停止固定候选。[LDKNN式参考密度与置换对照](research/outputs/reference_density_screen_v1/README.md)完成固定开发筛查且未达资格线，独立算术及门槛复核通过；停止固定候选。[输入亮度归一化正常像素探针](research/outputs/exposure_input_probe_v1/README.md)未通过冻结资格线，0模型前向并经独立算术复核，停止固定组合；非真实缺陷性能评价。[查询旋转对齐均值与分数均值对照](research/outputs/query_rotation_screen_v1/README.md)完成开发筛查且未达固定资格线；算术、门槛、top-k不变量复核通过，停止固定网格平均候选。[十轮已封存开发筛查配对错误审计](research/outputs/crossscreen_error_audit_v1/README.md)完成：共同基线的15张持续漏检中6张未被任何候选任何seed救回；事后并集的误报代价、选择偏差和条件bootstrap局限已记录，不改变原停止决定。[官方register骨干替换](research/outputs/register_backbone_screen_v1/README.md)固定开发筛查未达资格线，原基线mask/GT网格逐格及算术门槛复核通过；停止固定替换，不作register因果结论。[持续漏检配对图谱与历史确认资格核对](research/outputs/miss_atlas_diagnostic_v1/README.md)完成；2066预留ID全部在十二类历史test清单有解码哈希、462在V2推理test清单，不能宣称项目级独立确认。本分支仍不得用预留图作开发选择。用户另授权仅在kliang-server/kgliang033按需创建隔离环境并下载官方、许可允许的依赖/权重，优先复用现有环境，不修改共享系统、不绕过受限权重许可；研究取向依用户最新指令：找到有意义且稳定的小改进→理解为何有效→强简单对照和消融→验证适用边界与代价；允许基于已有框架的有依据小增量，新版本须保留旧停止结论、预注册主指标与允许代价，不以小涨分直接宣称CVPR成功。[独立normal-fit的多尺度scan读出](research/outputs/scan_readout_screen_v1/README.md)完成，固定scan减少误报但额外漏检，未达资格线；积分图复核及1056地图哈希通过。保留高成本四视图分数平均作为未来强对照而非独立成功。[合成特征噪声判别头](research/outputs/noise_head_screen_v1/README.md)首轮因cuBLAS确定性环境缺失在88次编码、0次更新后停止；合成算子验证配置可行但候选效果未评价，不自动重跑。[MVTec四视图分数均值](research/outputs/mvtec_query_rotation_screen_v1/README.md)在4个哈希选取且历史暴露类别的固定图像级筛查达后续研究线；平均FN−2/48、FP+0.33/48，条件区间含0、3处近邻索引不一致。需不改公式的更充分开发评价、定位和成本/视图消融及另行确认资格，不等于方法成功。此前误将末两层 attention 干预的 NO_GO 等同于中间层检索比较，现予纠正。停止只作用于候选；继续保留少量机制不同的依据充分候选，逐轮做最小可辨别筛查；有支持再冻结完整比较/消融/多seed/适当确认，没有则记负结果并继续找新机制。仅用 kliang-server/kgliang033；不改 main/dev、报告或 Overleaf。已有 [Draft PR #26](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/26) 后续同步本分支里程碑。 |
| kliang-server 旧产物清理 / 本线程 | COMPLETE：原 CV 清理 208,923 文件 / 282.07 GiB；后续 AIAA4220 与 When to Step In 清理 101,697 文件 / 62.59 GiB；保留记录及归档核验通过 | [PR #24](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/24)清理记录归档；[原 CV 回执](research/archive/20261026-server-cleanup/receipt.json)、[另两项目回执](research/archive/20261026-server-cleanup/other_projects.json)。两轮记录均保存在服务器与 Mac；2026-10-26 最终可用空间快照 361.46 GiB（非当前测量）。旧权重/数组已退役，重算需重新取得或生成，历史结论不变 |
| DINOv2/DINOv3真实小缺陷对照 / 本线程 | PARTIAL / V3_BLOCKED：V2对照完成；本线程已确认原申请被拒，未取得已授权V3权重，V3未运行 | [唯一入口](research/outputs/backbone_real_defects_v1/README.md)；[PR #23](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/23)仅归档V2对照和冻结准备代码。2026-10-27服务器811份V2产物哈希核验通过，无V3目录/回执。本轮未重新查询HF申请；无V2/V3配对指标或V3收益结论，合并不触发后续实验 |
| 局部信息路径 / 本任务 | COMPLETE / ENGINEERING_PASS / LATE2_NO_GO；[PR #22](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/22)负结果归档；本轮保存向量复算通过，非人工科学验收 | [唯一入口](research/outputs/locality_intervention_v1/README.md)：392次前向已完成、GPU已释放；远处稳定性0/4组通过、局部合成保留10/10组通过；第二公式复算通过，停止当前候选，不扩参/训练 |
| ContextNormal局部机制 / 本任务 | COMPLETE / NO_ADDED_VALUE_ESTABLISHED；[PR #21](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/21)诊断归档；本轮CPU复算通过，非独立人工验收 | [机制检查](research/outputs/context_normal_mechanism_v1/README.md)：8正常+8异常完成，Context/Center局部AUROC 0.859/0.969；仅1异常具干净GT外环；不晋级、不扩实验 |
| 正常结构与缺陷上下文 / 本线程，独立agent复核 | EVALUATED_POST_SEAL / NO_GO：三新臂输出均等于HF，0误报减少、0新增漏检；独立结果验收通过 | [研究路线§5.2.6](docs/RESEARCH_SCOPE.md#526-新候选用正常对应区域验证报警)：实际检索336个query条件/19942cells；6699原报警仅815满足几何条件，407 FP中仅48可处理且全部candle；没有任何报警满足全部witness支持。当前v1收尾；不调阈值、不扩矩阵，后续仅另立有依据的新方案 |
| 经典 MVTec AD P1/P2 / 收尾 | 数值与模型视觉验收完成：435组/58,725预测、21像素oracle、30例覆盖15类；共享效率已完成并审核通过：195组/4,680次计时/7,890forward，20.05分钟；修订后的基线收尾完成，原独占NOT_RUN保留 | [唯一入口](research/outputs/course_p1p2_mvtec_ad_v1/README.md)；[PR #25](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/25)已合入dev。[修订收尾回执](research/outputs/course_p1p2_mvtec_ad_v1/closeout/receipt_shared.json)；[PR #27](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/27)。仅kliang-server完成195组×8图×3遍；score/map误差0、mask差异0。原独占方案/回执与模型结果保持；人工验收和提交另计 |
| 十二类 P1/P2 / 本线程补充交付 | BASELINE_CLOSEOUT_VERIFIED：348 class-config；52,258预测、32,436嵌套检查、42组oracle、20例模型视觉复核及isolated效率通过 | [执行入口](research/outputs/course_p1p2_visa12_v1/README.md)：补充QA已完成：78个class-config/624图isolated efficiency，分数差0；旧六类数值复用PASS，历史字节连续性仍UNKNOWN |
| B2 moving crop / 本线程 | COMPLETE / NO_GO：`ab25873`，12,554次forward、778.33秒、峰值2.51GiB；168项评价及684项独立图像/阈值复算通过，GPU已释放 | [研究入口](research/outputs/p3_crop_boundary_v1/README.md)：chewinggum/K4/3seed/4condition；七臂，最多12,740forward/1小时。v1 coverage NO_GO保留，v2只在clean-reference范围准入；按冻结联合门槛不晋级；不扫参、不扩矩阵，收益和召回/定位代价见结果 |
| P3逐图归因与参考来源 / 本线程 | COMPLETE：零forward/GPU；744项复算、1126份历史哈希、696次1NN parity通过 | [诊断入口](research/outputs/p3_crop_boundary_v1/README.md)：moving新增漏检非裁掉；定位诊断净下降89.2%来自OOB whole-only子集。R暂缓；后续单一回退对照见下行 |
| Moving→Static单一回退 / 本线程 | COMPLETE / MECHANISM_ONLY_NO_GO：回退local PRO5 +7.55pp，但相对MovingHi净增1次FN和1次FP；零forward/GPU | [结果入口](research/outputs/p3_crop_boundary_v1/README.md)：独立复算通过；停止候选，交付负结果与共享校准影响给论文审阅；不扫参、不扩类 |
| 正常子空间方向 / 本线程 | COMPLETE：PCA_NN有AUROC/FPR/PixelAP收益，但AUPRO保护失败；PCA99也未晋级 | [执行入口](research/outputs/course_p3_subspace_v1/README.md)：14040分数、900图像/组件与360原始重建审核通过；本版本不扩展，零新GPU/encoder |
| EA_split校准与后续读出研究 / 本线程 | CLOSEOUT_COMPLETE / EXPERIMENTS_PAUSED_BY_USER：已有收益、失败原因及适用边界已整理；保留EA50/EA203对照，未晋级后续修正 | [收尾与对照交接](research/outputs/course_p3_ea_closeout_v1/README.md)：暂不运行/排队新实验；历史待办不再生效；另一个方向按封存对照契约复用 |
| 十二类 P3 / A，B 复核 | 共同协议和数据审计已合入；来源/近重复组资格、候选和执行条件未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：接入[数据审计](research/course/visa12_v1/README.md)，完成候选及消融取舍；R/L/BNET 不因文档合入获得运行授权，BNET 仍为 DISCUSSION_ONLY / NOT_RUN |
| 课程到 CVPR 可行性 / A统筹，后续B复核 | COMPLETE_VERIFIED：原12臂21600行/216校准组；同特征6头129600行/1296校准组，独立CPU审核PASS。两项解释检查有结果，研究GO未建立 | [研究路线§5.2.3](docs/RESEARCH_SCOPE.md#523-同特征强简单对照与两个研究关口)。新增[64图局部诊断§5.2.5](docs/RESEARCH_SCOPE.md#525-局部高响应与已命中小缺陷保护)已完成并独立核验，pixel-supported同样NO_GO；[真实错误桥接§5.2.4](docs/RESEARCH_SCOPE.md#524-排序与真实错误及小缺陷保护)已完成：同库Hi/Lo存在双向错误变化；top-only五门槛全失败。异常/shift仅为旧development回放，无独立确认；不自动扩参。冻结source2ba857a及独立服务器run根`/data/disk1/home/kgliang033/runs/cvpr_feature_method_controls_normal_v1_20261024`保留；历史PID见启动回执，不据旧PID操作。不自动扩参或重跑 |
| MVTec AD 2 / B，A 复核 | PREPARATION_PLANNED | 按[接入清单](docs/TEAM_WORKFLOW.md#4-mvtec-ad-2接入准备)完成来源、manifest、loader 和正常图 CPU 检查；正式评价和官方提交未运行 |
| 课程论文初稿 / 既有写作任务 | 独立 `aiaa3201-paper-draft` 已有8页正文+1页参考文献编译初稿及未提交修改 | 原dirty副本保持；本分支 report/ 已整合现有QA、负结果及失败分析，附主张边界与研究故事；未正式提交 |
| Demo / 外部提交 / A+B | PENDING | 本地论文写作之外，Demo、Overleaf 同步及 Canvas/arXiv 提交另行安排；交付要求见[课程要求](docs/COURSE_REQUIREMENTS.md) |

原六类已用于开发；新增类中的 pcb1/macaroni1 有历史 pilot，不能将新增六类整体称为未见 holdout。基线旧流水线已结束；保护冻结源码/输出，不争用服务器资源，不重启 RHPM/RDR/DPM 等已停止版本。

既有写作任务及其自动跟进独立维护，本线程未修改自动化。基线矩阵及本次补充QA已完成；后续写作整合应引用本次结果并保留旧计时、模型视觉审阅与人工验收的区别。

## 分支与交接

2026-10-27 资源规则维护：按用户要求，AGENTS 已明确共享服务器默认积极利用可用算力、允许普通实验同卡并发并在预算内提高并行度；不因其他 PID 存在就阻塞普通任务。MVTec 独占效率仍需满足冻结测量条件，本次仅修改规则，未运行新实验。

2026-10-27 批量集成：按用户授权处理 PR #18–#24；#19、#20、#18、#21、#22、#23 已通过各自最新 GitHub CPU 检查并合入 dev，#24 交付最后的状态协调与清理记录。[合并前核验回执](research/archive/pr18_24_merge_review.json)记录复算、文件完整性与限制；最终合并及 CI 状态以各 PR 为准。279 份冻结代码/证据保持原字节，仅修正磁盘相关测试夹具并增加低磁盘拒绝测试；未运行 GPU、新模型前向或修改报告/Overleaf。工程合入不等于新增人工科学验收。

2026-10-25 集成：按用户授权审查并合入 [PR #17](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/17)（`223c1bc`）。收尾规则及5个冗余入口/一次性脚本清理已生效；与最新dev合并后的资料、链接、依赖及Git恢复检查通过，原有测试和实验文件不变。删除原文见[恢复记录](research/archive/20261025-repository-hygiene/recovery.json)；此为代码/资料审查，不是新增实验或人工科学验收。

2026-10-25 集成：PR #16已转为Ready并合入dev（`d3f51da`，审阅head `bd0e099`）。11项合成测试、分析器/审核器自检及保存结果独立复核通过（504 cells、57,600配对、36,000排序记录）；交付哈希一致，无合并冲突。GitHub未配置CI检查。HF top-only五项保护门槛全部失败，保留NO_GO及开发集证据边界；原maps/GT及bootstrap未独立重建。main、MVTec冻结源码/产物、既有基线和EA50/EA203保持；未启动实验或操作服务器流水线。

2026-10-25 集成：PR #15已作为准备/执行基础设施合入dev（`fa0df93`），不是完整基准验收；PR #14冲突按最新dev状态协调后已合入（`1087446`）。审阅与保护检查见[回执](research/archive/pr14_15_merge_review.json)。

2026-10-24 集成：PR #9→#10→#11→#12→#13已按依赖顺序合入dev；该轮#14独立保留，main不变。审阅依据及检查限制见[机器回执](research/archive/pr9_13_merge_review.json)。

历史核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `research/locality-intervention` | 局部信息路径完整实验与负结果；[PR #22](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/22)已合入 dev；运行及数值核验完成，固定末2层候选NO_GO；团队科学验收待完成 |
| `main` | 稳定里程碑 `e46d168`；本轮不合入、不修改 |
| `ci/cpu-checks` | [PR #19](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/19) 已合入 dev：轻量 CPU CI及后续ContextNormal测试已配置；最新GitHub检查通过，详情见PR Checks，不操作服务器或启动实验 |
| `dev` | A串行集成；保留已验收十二类基线、EA50/EA203与全部负结果；合入基础设施不等于新实验验收 |
| `exp/mvtec-ad-p1p2` | [PR #15](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/15) 已合入；保留运行冻结commit，后续结果另行验收；不以合并触发实验 |
| `research/course-to-cvpr-roadmap` | [PR #14](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/14) 已合入dev；正常图诊断完成，不宣称检测收益或CVPR研究GO |
| `research/rank-error-bridge` | 前轮[PR #16](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/16)已合入dev；本轮[PR #18](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/18) 已合入 dev：64图诊断负结果已核验，追加ContextNormal正常CPU接口及全量preflight PASS、跨主机对齐与完整fit预算；完整正常fit已完成独立验收，正常encoder parity误差0、完整测试H与四臂预测评价完成、真实效果为零变化NO_GO，原有独立结果验收记录保留，本轮仅工程审查归档 |

PR #9–#13及旧基线/裁块/文档任务的十个历史分支已于2026-10-24归档删除；冻结提交保留于远端 `archive/2026-10-24/<原分支名>` tags，可据tag重建分支。含未跟踪产物/缓存的本地目录保留，不能据旧分支表删除目录。
本次文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付；已对照 #6/#8 消解状态冲突，保留论文写作授权与最新研究结论。审核通过 66 项 CPU 测试、1,280 项 compact 独立核算、369 份冻结证据及 25 份交付文件哈希检查；未重跑 GPU。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

2026-10-26：按用户要求撤回本轮部件代理实验、人工标注页及对应脚本/测试/文档，停止继续开发。此前ContextNormal、基线、课程报告保持。已提交内容可由Git提交 `5ea3b94`（初版 `1ea7d6d`）恢复；本轮未跟踪缓存移至本机回收站 `~/.Trash/aiaa3201-semantic-qualification-withdrawn-20261026-130647-3da51f`，核对73份非环境文件哈希一致；仅停止本轮页面服务PID3081。

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。

2026-10-27 扩展里程碑：[MVTec 15类四视角评价](research/outputs/mvtec_rotation_expanded_v1/README.md)达到预注册开发门槛，宏召回 +0.02030、FPR −0.00744，三个种子均正；two-view召回增益接近，transistor下降0.08333，四视角需四次查询前向。小组件联合命中不等于定位图改进。已暴露MVTec并非独立确认；距离核对有2处索引差异。继续验证方法机制、强对照、成本与可用确认数据资格，Goal保持ACTIVE。

2026-10-27 CPU事后审计：[四视角与两视角直接配对](research/outputs/mvtec_rotation_paired_audit_v1/README.md)显示宏召回差+0.00124、FPR差−0.00554，两个条件区间均跨0，三个seed仅一个召回差为正；transistor −0.20。确认数据候选MVTec AD 2的来源及官方定位评价边界已初核，资格及项目曝光仍待审，不作独立确认。未运行GPU，原开发门槛不变。

2026-10-27 CPU方向对照：[封存分数的六种两视角组合](research/outputs/mvtec_direction_pair_audit_v1/README.md)完成事后诊断与原注册对照复核；非0°组合仍需原图编码生成PCA掩码，至少三次查询前向，且后选五组不能用于确认或选优。AD 2限于接入准备、有限目录名称检查不能证明未曝光，确认资格仍未完成。

2026-10-27 新参考复现：[冻结的三组全新互不重叠参考](research/outputs/mvtec_rotation_newrefs_v1/README.md)完成；四视角宏召回差+0.00949，低于预设+0.01，DEVELOPMENT_GATE_NOT_MET，seed差−0.00513/+0.01862/+0.01498；两视角FPR相对单视角+0.01109。独立算术复核通过，距差校验2个索引不同，固定TTA不作稳定候选且不改过去结果。旋转TTA有直接先例，不构成新方法贡献；保留为强基线，继续新机制和合格确认数据资格工作。

2026-10-27 判别头工程修订：[v2真实正常特征确定性复现及固定主筛查](research/outputs/noise_head_engineering_v2/README.md)完成；原v1失败保留，四头双次400步模型及Adam状态一致；主MLP FN 16.33→22.00/48、pcb1额外FN 4、网格AP差−0.03944，未达原冻结门槛。独立算术与哈希复核通过；停止固定版本，不改噪声/步数挽救，整体Goal继续。

2026-10-27 噪声头机制诊断：[正常特征长度干预](research/outputs/noise_head_radial_diagnostic_v1/README.md)完成，原正常评分1536组逐一重建；主MLP平均logit变化Gaussian +5.729、长度匹配 +5.294、纯径向 −0.227，单纯长度上升不能解释该人工扰动响应，不证明真实缺陷机制。停止结论不变；GLASS已研究受约束特征空间合成，后续明确差异与负控制，不以简单硬噪声声称创新。

2026-10-27 条件残差融合：[正常拟合的K4/噪声头关系与简单融合、错配对照](research/outputs/conditional_score_residual_v1/README.md)按事前固定16/16拆分执行；候选FP/FN=6.67/13.00，错配=5.33/13.00，直接均值=3.33/12.67，每48张，未达预设错配保护；5376个分数与96组指标独立复核，停止固定候选。仅图像开发筛查，不改变旧判定；继续寻找有直接先例差异且可验证的新机制。

2026-10-27 反向覆盖筛查：[跨参考一致性筛选的反向覆盖](research/outputs/reference_coverage_screen_v1/README.md)以271编码完成；候选FP/FN=2.00/45.67，原K4为3.00/16.33（每48正常/异常），未过预设门槛；随机同容量FN=46.67。48参考筛选与672距离文件独立复核，固定候选停止。仅开发图像级、不作定位或新颖性结论；继续机制不同的新候选。

2026-10-27 跨深度锚点筛查：[v1导入错误后的独立工程修订](research/outputs/cross_depth_anchor_engineering_v1_1/README.md)完成，候选FP/FN=3.00/22.67、L12原基线3.00/16.33，粗网格AP差−0.12966，不满足冻结条件；错配和联合匹配对照保留，候选停止。672图及864网格AP独立复算通过，无像素/小缺陷或独立确认结论；继续寻找机制不同的增量。

2026-10-27 位置尾部有上限扣除：[MVTec 15类封存网格筛查](research/outputs/spatial_capped_normal_tail_v1/README.md)完成；候选相对同10正常阈值基线宏FPR −0.00719、召回+0.00911，但相对打乱位置FPR +0.00541（预设要求≤−0.002），SCREEN_CRITERIA_NOT_MET；同期相对打乱召回+0.01688，存在权衡。联合小组件差−0.00231且cap相对无上限无改善；5787网格独立复算通过。固定版本停止，数据已曝光且原定位图不变，不作独立确认或新颖结论。

2026-10-27 相位合成复核与新开发数据接入：[等数量token对照](research/outputs/phase_equal_window_v1/README.md)按先前结果事后设计并事前冻结，三个seed均未达固定门槛，停止该固定候选；同一正常图不构成独立验证。CoinDefect制造缺陷数据仅用于未来开发；两次获取均因截断停止，没有完整MD5验证，部分文件及失败记录保留。[缺失尾部传输诊断](research/outputs/coindefect_tail_probe_v1/result.json)已成功，单次响应不能验证完整压缩包；新[有界续传](research/outputs/coindefect_resume_v1/README.md)已启动，只有完整下载通过发布者校验后才能执行预备的[中心目录元数据审计](research/outputs/coindefect_archive_inventory_v1/protocol.json)。确认数据不参与开发选择，整体Goal保持ACTIVE。

2026-10-27 数据准备续进：新源[开发角色](research/outputs/coindefect_development_selection_v1/README.md)、[540图物化与完全重复门槛](research/outputs/coindefect_development_materialization_v1/README.md)和[四臂图像级强基线](research/outputs/coindefect_baseline_v1/README.md)均已冻结并通过合成数据测试，均未接触真实图像。必须依次取得完整发布者校验、无危险的元数据清单和重复审计通过回执才能执行基线；物理对象/近重复及确认资格仍待核。

2026-10-27 预执行来源复核：原CoinDefect基线v1.0尚未运行，发现其预检未强制独立对应原ZIP与冻结角色；保留v1.0，新增[540成员独立审计](research/outputs/coindefect_materialization_audit_v1/README.md)和[强制审计的基线v1.1](research/outputs/coindefect_baseline_v1_1/README.md)。合成端到端测试通过，真实数据仍未读取；有完整校验且审计通过后才可运行v1.1。

2026-10-27 主线继续：按用户最新直接指令，CoinDefect有界续传仅作后台支线，不作为现有数据筛查前置。已冻结并在kliang-server/kgliang033启动[锚点条件四方向局部残差筛查](research/outputs/anchor_edge_screen_v1/README.md)：沿用中心1NN锚点、候选四方向差分、参考邻域错配/单独残差/局部均值/四视角对照，固定600前向、无训练、3 seed及误报漏报与粗网格AP门槛；预检通过。远端 `/data/disk1/home/kgliang033/runs/luna_anchor_edge_screen_v1_20261027`，外层PID 1198173，日志 `logs/attempt01.log`。PID为启动时刻快照，实际状态以后续核验为准。PNI/N-pad已研究邻域信息，本候选新颖性待核；失败仅停止固定候选，Goal持续。

2026-10-27 锚点方向残差结果：600前向完成，候选FP/FN 2.67/18.67 对K4的3.00/16.33，粗网格AP 0.54591 对0.58177，未达固定门槛；672基线精确重放、36数值核验和独立算术/图公式审核通过。停止固定版本。用户要求的旋转×亮度组合作为下一固定开发候选，先只用正常图做幅度与饱和检查；简单TTA作为基线不宣称创新。CoinDefect续传因临时DNS失败停于207/565，失败回执保留，主线不等待。

2026-10-27 用户指定组合TTA：线性亮度增益±5%与±10%在正常图新增饱和门槛未通过，原结果保留；单一gamma 0.9/1/1.1在相同正常图门槛通过，gamma同时改变亮度与对比，非物理调整照明方向。已冻结并启动[四臂比较](research/outputs/rotation_gamma_tta_v1/README.md)：原图、四旋转、三gamma、4×3组合，共用12视图；224开发/校准图×12加376参考，3064前向，按各臂相同32正常图分别校准，报告成对图像AUROC/AP与FP/FN和成本，不宣称定位或新颖性。kliang-server隔离目录 `/data/disk1/home/kgliang033/runs/luna_rotation_gamma_tta_v1_20261027`，外层PID 1199349，评分日志 `logs/attempt01.log`；运行时状态须实时核验。CoinDefect先前DNS失败已归档；DNS恢复后采用新冻结v2从207已核分段继续，外层PID 1199602，仍非已验证数据，不影响主实验。

2026-10-27 旋转×gamma四臂完成：[结果](research/outputs/rotation_gamma_tta_v1/README.md)与[配对数据](research/outputs/rotation_gamma_tta_v1/attempt01/analysis/paired.json)已归档。组合相对四旋转FP/FN均3.00/13.67每48，288个图像/seed决策无变化；macro image AUROC +0.002894、AP +0.001646，查询前向12对4，固定FN改善门槛未过，停止此固定组合。144次距离检查最大差1.163e-6、1次索引不同；672原图及672旋转分数逐一精确重放，独立评分算术通过。图像级开发筛查，无定位或独立确认结论。继续其他有依据的候选，Goal ACTIVE。

CoinDefect有界续传v2因HTTP 504停止于271/565完整分段；失败回执保留，完整发布者校验尚不存在，主线不受影响。

2026-10-27 视角交互CPU筛查：[固定交互与错配/单因素/简单融合](research/outputs/rotation_gamma_interaction_v1/README.md)基于已封存12视角分数，0新前向。候选FP/FN 3.67/15.67，对16校准纯旋转3.67/13.00；AUROC 0.90278对0.92361，7/13固定门槛失败。672矩阵、6720分数和120指标独立复算通过，停止固定候选；不改权重或后选单因素结果。继续机制不同的候选；Goal ACTIVE。

2026-10-27 跨视角参考来源筛查：[固定方案](research/outputs/rotation_source_consistency_v1/README.md)在原K4中心检索后，比较四个逆旋转位置的最近参考文件ID一致性；对照半网格错位、原图、四视角分数均值、对齐均值与纯来源不一致。与先前单视角的每参考距离中位数失败不同；与VisionAD、SCoNE相关，新颖性未建立。预检通过并在kliang-server/kgliang033运行，外层PID 1201282，隔离根 `/data/disk1/home/kgliang033/runs/luna_rotation_source_consistency_v1_20261027`，日志 `logs/attempt01.log`；1272前向、无训练、四类已曝光开发数据、三seed，固定误报漏报及网格AP门槛。PID为启动时快照，运行状态以后续核验为准；不使用确认数据。

2026-10-27 跨旋转来源筛查结果：[固定筛查](research/outputs/rotation_source_consistency_v1/README.md)完成1272前向，候选FP/FN 3.33/18.33，对K4的3.00/16.33及四旋转3.00/13.67；粗网格AP 0.54977，对K4的0.58177及错位对照0.56670，7/10门槛失败。三个基线各672分数精确重放，48次距离/索引检查与144来源网格独立算术通过；停止该固定版本，不调权重。CoinDefect有界v3从271核对分段继续，启动PID 1201673，实际状态须实时核验。Goal保持ACTIVE，继续不同有依据机制。

2026-10-27 条件双向锚点筛查：按用户要求继续现有VisA/MVTec开发主线，冻结[查询→正常锚点→查询前景的反向竞争差额](research/outputs/mutual_anchor_gap_v1/README.md)，比较原K4、半网格错位、二值互近邻及既有四旋转，固定600前向、零训练、三seed与图像/粗网格门槛。FUN-AD及已有循环一致性研究构成相关先例，本方案的新颖性未建立。kliang-server隔离根 `/data/disk1/home/kgliang033/runs/luna_mutual_anchor_gap_v1_20261027`，启动外层PID 1203652，日志 `logs/attempt01.log`；实时状态以核验为准，结果须等待封存和独立审计。CoinDefect作为后台开发准备，不阻塞主线且尚未运行模型。

2026-10-27 双向锚点结果：[固定筛查](research/outputs/mutual_anchor_gap_v1/README.md)完成600前向，候选FP/FN 3.33/16.67，对K4 3.00/16.33、错位3.00/16.33、四旋转3.00/13.67；粗网格AP 0.58299对K4 0.58177，3/12门槛失败。672基线精确重放、24距离检查无索引分歧、72指标和144网格独立算术审核通过；停止固定版本，不调权重。继续探索其他机制，Goal ACTIVE。

2026-10-27 像素纹理互补筛查：[LBP正常参考与四旋转固定融合](research/outputs/lbp_complement_screen_v1/README.md)CPU完成，0新模型前向；候选FP/FN 2.00/19.67，同16校准四旋转6.67/11.33，32校准四旋转3.00/13.67，LBP单路0/46.67，6/11门槛失败。24距离网格、3360分数、72组指标和11门槛独立算术审核通过；不覆盖原历史、不调权重，停止固定候选。已曝光开发样本，仅图像级，继续机制不同的候选；Goal ACTIVE。

2026-10-27 像素粘贴监督筛查：冻结并启动[正常图前景局部复制粘贴、DINO固定特征分类头](research/outputs/pixel_paste_head_v1/README.md)，与此前特征高斯噪声头不同；比较线性、半数配对标签交换、K4及四旋转，合成监督有CutPaste/DRAEM先例，不声称新颖。固定480前向、14400次头部更新，GT标签在评分封存后读取。kliang-server隔离目录 `/data/disk1/home/kgliang033/runs/luna_pixel_paste_head_v1_20261027`，启动外层PID 1205054，日志 `logs/attempt01.log`；PID仅为启动快照，实时状态须核验。实际效果等待封存、分析及独立审计。

2026-10-27 像素粘贴监督结果：[固定筛查](research/outputs/pixel_paste_head_v1/README.md)完成480前向、14400次更新；主MLP FP/FN 0.67/41.67，对K4 3.00/16.33、四旋转3.00/13.67，线性2.67/40.67、标签交换MLP 2.00/43.00；四类中三类粗网格AP下降，未达预设门槛。128正常图粘贴像素独立重建、864图、36模型哈希、60指标和432粗网格AP审计通过；未独立重训练，固定候选停止。继续其他机制，Goal ACTIVE。

2026-10-27 锚点gamma方向机制筛查：冻结[v1.2协议](research/outputs/anchor_gamma_direction_v1/protocol_v1_2.json)并在kliang-server/kgliang033启动，外层PID 1205952、隔离根 `/data/disk1/home/kgliang033/runs/luna_anchor_gamma_direction_v1_2_20261027`、日志 `logs/attempt01.log`。候选在原始K4最近邻锚点选定后用该参考token配对gamma方向扣除半量投影能量；同预算原K4、全局方向、半网格错位方向和top-8局部正常散布rank-1 PCA，以及full8/四视角强对照。NFAD有空间选择抑制，SPARC有逐位置子空间，IDEAL已有最近邻局部PCA和部分残差投影；只检验指定锚点干预方向与正常散布/错位是否不同，不作新颖性结论。v1.1预检因缺文件在0前向停止并保留失败，v1.2在任何评分前按近先例加入PCA控制；365前向、0训练，17门槛、开发数据，运行状态以后续核验为准。

2026-10-27 锚点gamma方向结果：[v1.2固定筛查](research/outputs/anchor_gamma_direction_v1/README.md)365前向完成；候选FP/FN 3.67/15.00，同预算identity 4.33/15.33、错位4.00/15.33、IDEAL启发局部PCA 2.67/15.33、四旋转3.00/13.67，粗网格AP 0.56090低于局部PCA 0.56215；5/17门槛失败。672 identity分数精确重放，12距离检查和84指标/144网格/17门槛独立算术通过；只为开发筛查，停止固定候选。v1.1预检失败和IDEAL/NFAD/SPARC先例纠偏保留；继续不同机制，Goal ACTIVE。

2026-10-27 匹配参考像素干预筛查：[固定协议](research/outputs/matched_patch_intervention_v1/protocol.json)已冻结并在kliang-server/kgliang033启动，外层PID 1206508、隔离根 `/data/disk1/home/kgliang033/runs/luna_matched_patch_intervention_v1_20261027`、日志 `logs/attempt01.log`。每个查询K4最高分token使用匹配参考的同token 14×14像素替换并重新编码，测原锚点残差下降；比较同一参考的半网格错位替换、原top1%、最高token、full8、四查询旋转。参考替换、反事实及合成修复已有先例，具体候选是匹配源相对错位源的可证伪关联，不声明新颖或真实修复；固定1615前向、0训练、16门槛、无独立确认。实际状态以运行核验为准。

2026-10-27 匹配块干预结果：[固定筛查](research/outputs/matched_patch_intervention_v1/README.md)完成1615前向，候选FP/FN 1.33/30.00，对identity K4 4.33/15.33、同源错位1.67/32.67、四旋转3.00/13.67；AUROC 0.85359对K4 0.90220及错位0.85417，8/16门槛失败。672基线精确重放，24像素修改重建、672位置记录和84指标独立算术通过；该固定版本停止，不调权重或块大小。继续其他机制，Goal ACTIVE。

2026-10-27 同参考局部位移筛查：[固定筛查](research/outputs/reference_displacement_v1/README.md)完成271前向，候选FP/FN 3.00/16.00，对identity 4.33/15.33、错位3.67/15.33、四旋转3.00/13.67；粗网格AP 0.53949对identity 0.55563，6/15门槛失败。672基线精确重放，144关系网格、84指标及15门槛独立复算通过；固定版本停止。用户建议的正常局部干预响应反演作为下一优先候选，先做原图分组正常数据迁移门，Goal ACTIVE。

2026-10-27 用户建议的正常干预响应反演已采纳并启动：[冻结协议](research/outputs/normal_response_inverse_v1/protocol.json)在正常图拟合局部输入→输出响应核，验证不同原图和不同编辑族的编辑位置反演；包含raw、Gaussian、matched filter和同列范数错位控制，分别检查特征漂移、固定参考锚点及重新检索距离变化。RISE、SPDL、PCU、PatchGuard及反卷积均有相关先例，不声明创新；原图按角色分开且字节/像素无重复，采集组独立性未知。kliang-server隔离根 `/data/disk1/home/kgliang033/runs/luna_normal_response_inverse_v1_20261027`，外层PID 1207617、日志 `logs/attempt01.log`；448前向、无训练、无异常图或GT读取。合成迁移门不等于真实缺陷定位或确认；实际状态以实时核验为准。

2026-10-27 用户建议的正常干预反演门结果：[固定正常迁移筛查](research/outputs/normal_response_inverse_v1/README.md)完成448前向、零真实异常/GT读取，7/11门槛失败：固定锚点inverse/raw均99.22%，重检索均97.66%，未比直接最大值提升；四类中无类改善，部分9×9响应覆盖低于50%。重检索与固定响应中位cosine 0.98881，平均索引切换4.99%；12核、96次独立反演和384预测指标审核通过。固定版本停止，不在真实异常数据上试该配置；不能推论其他反演方法都无效。继续不同有证据机制，Goal ACTIVE。

2026-10-27 参考源条件色度筛查：[固定协议](research/outputs/anchor_chroma_residual_v1/protocol.json)已在kliang-server/kgliang033启动，外层PID 1208207、隔离根 `/data/disk1/home/kgliang033/runs/luna_anchor_chroma_residual_v1_20261027`。以原K4匹配锚点为对应、每参考源前景中位色差为中心、局部Lab色度残差补充DINO；检验与全局中位中心、未中心、错位色度、亮度、原K4及四旋转对照，固定271前向、零训练和19门槛。色彩恒常性及低层/深层融合已有先例，差异仅为匹配源条件中位中心，不声明新颖或物理光照；实时状态以核验为准。Goal ACTIVE。

2026-10-27 参考源条件色度结果：[固定筛查](research/outputs/anchor_chroma_residual_v1/README.md)271前向完成，候选FP/FN 3.67/15.00与全局中心相同、四旋转3.00/13.67；粗网格AP 0.557839低于全局中心0.557847，6/19门槛失败。288图/seed决策与全局中心相同；207/2688源组使用预设fallback。672基线精确重放，144网格、108指标、19门槛独立算术通过；固定版本停止，不扫颜色或系数。继续独立机制，Goal ACTIVE。

</details>
