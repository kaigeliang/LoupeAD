# 当前接手：D048 RDR完整完成，NO_GO（2026-10-23）

先读[完整八臂结果](../research/outputs/course_p3_rdr_v1/README.md)、[机制结论](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md)、[复现说明](P3_RDR_REPRODUCTION.md)。576主行、90细节行、2000次配对bootstrap、24案例和独立核验完成。clean FP57→47但FN367→411；R4独立NN四条件均少于R6的FP/FN。当前固定对应机制不支持，S1 NO_GO，S2/S3未运行，不自动继续搜索或换臂。

用户授权的batch8/chunk2048接续保留原143退出，最终预测exit0；细节单图汇总字段名冲突的原失败日志/源码及修复回执均保留。完成状态以completion_receipt.json和postprocess_final_receipt.json为准，不能只看初始post_exit的diagnostics1。所有分数/阈值保持冻结，原960图为development。旧结果/报告/写作/Overleaf不变；D047设计NOT_RUN为历史状态。最终课程报告整合和提交未执行。

# 当前接手：D046 RHPM完整完成，NO_GO（2026-10-23）

先读[完整结果](../research/outputs/course_p3_rhpm_v1/README.md)、[机制结论](../research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md)、[复现说明](P3_RHPM_REPRODUCTION.md)。六类三seed九臂四条件648行、2000次配对bootstrap、24案例和全部独立核验完成。clean FP57→49但FN367→377；bright FP70→43但FN399→447。区域留出相对全图共享无可靠额外收益，按原规则停止，S2/S3未运行；不自动重启或扩大搜索。

服务器预测exit0、postprocess_resume_exit complete/0；最初postprocess的143为2→4worker主动恢复，原日志保留。当前无本任务实验进程。旧D035–D043、report/、writing与Overleaf不变；原960图仍是development。以下设计阶段NOT_RUN为历史记录。

# 当前接手入口：D045查重与RHPM设计完成，实验未启动（2026-10-23）

先读[查重与贡献边界](../research/outputs/literature_review/p3_novelty_20261023.md)及[区域留出光度匹配方案](P3_REGION_HELDOUT_MATCHING_PLAN.md)。有界变换匹配、正常扰动子空间与防自解释一般原则已有先例；新候选只主张具体区域外状态选择设计，尚未验证新颖性/效果。固定九臂、六类三seed、同正常预算、停止条件与成本已设计，本轮没有实现或GPU运行。旧960图是development；C7不代表NFAD完整复现，区域留出不提供DINO特征独立保证。

## D044研究记录（历史）

用户要求不局限A–F继续寻找方向；最新见[研究记录](../research/outputs/literature_review/beyond_af_20261023.md)。优先候选为正常子空间/局部统计几何、正常光照变化解耦，FastRef与正常重建另列条件。A保留强对照，尚未选定新实验。以下D043结果继续有效。

用户授权的六类三个seed、四条件A–F有限矩阵已完成。先读[完整结果](../research/outputs/course_p3_af_v1/README.md)、[方向结论](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)与[复现说明](P3_AF_REPRODUCTION.md)。1512主指标行、72组AD-B2强对照、576拒判行、7项检查、完整数值/来源/GT可见性审计、实测成本和24例实际视觉复查齐全。pipeline和后处理均exit0，score先冻结后评价；旧结果、报告和写作不变。

新输出research/outputs/course_p3_af_v1，原始数组/日志runs/course_p3_af_v1。本轮已按固定矩阵结束；不要覆写冻结结果。研究优先A，其Recall/定位明显改善，但相对强AD-P仍多6个FP、亮光误报和成本偏高，不推荐直接替换。D/F为可靠性控制、E为成本控制；后续改进和组合未运行。不要自动扩参数、normal池、模型、12类或384正常审计。原件回核与D042设计NOT_RUN为历史。

## D042设计与课程目标回核（历史）

先读[P3 A–F筛选方案](P3_AF_SCREENING_PLAN.md)、[README状态](../README.md)和[TASKPLAN最新节](../TASKPLAN.md)。用户要求A–F都尝试后再选择深入方向，并重新核对报告目标。原件全文/SHA与p.2/4/5实际视觉回核已完成：Part 3为Robustness & Reliable Decisions；主指标未提升也须给受控消融和失败分析，不能把旧工程涨分门槛当课程评分条款。

D035/D037/D040三轮结果和D041诊断均已完成；D042新增六方向仍为NOT_RUN。当前下一步是精确执行协议及实现/审计，然后完成A多尺度、B前景bank过滤、C synthetic轻量head、D冻结融合扰动评价、E压缩、F三态拒判的有限矩阵。全部backbone冻结，C只训练轻量head；保留同normal预算、异常检测能力、定位、seed/类别及成本。D041的50→203扩量延后保留，不再作为唯一主线。不能用旧相近pilot充作A–F完成；当前没有新GPU、forward或训练回执。

以下按历史阶段保留，不覆盖D042的当前范围，也不将已暴露development评价称独立确认。旧报告/写作/Overleaf及冻结结果不修改。

## 历史接手入口：D037 正常热点校正固定实验已完成

先读[本轮完整结果](../research/outputs/course_p3_hotspot_v1/README.md)和[复现说明](P3_HOTSPOT_REPRODUCTION.md)。用户授权执行D036且允许GPU；本轮用现有缓存完成AC与AD K4三个seed、六类、16 scalar划分及主+4空间划分，没有新forward/训练/GPU。H未达到目标，C只有有限AC排序/定位收益，均未通过整图主划分及稳健性目标；按固定停止条件结束，不自动追加参数搜索或GPU实验。

AC P/C/H Recall为74.00/73.33/55.83%，AD三seed均值为79.61/77.28/65.89%。C的AC I-AUROC92.63→93.19%，macro FPR3.33→3.00%，但FP总数仍12、FN156→160；不能称控制误报下减少漏检。C的AC Pixel AP31.26→32.27%、AUPRO@.05 72.70→73.74%，同时小区域命中下降、AD区域覆盖退化。H的主要失败包括逐位置尺度过小、热点被放大/有效响应相对减弱；观察支持失败诊断，不证明唯一因果。

18项测试、848640项分数/决策、3624阈值及960+2304类别臂指标独立复算通过；120份空间fit与6240对主派生图逐像素复算误差0。像素9行分桶精度失败已按原计划用全量exact排序修复，63行保留通过核验的histogram；失败记录和所有原图/分数保留。案例、保护文件、跨机器SHA和最终状态见visual_review_receipt.json、server_audit.json及completion_receipt.json。全部结果仍是已暴露development benchmark，未成为独立确认。

D036设计文档和D035首轮原件保持冻结；其NOT_RUN是授权前历史，不覆盖D037结果。此前D035和D036已推送1902ece、28a6861；当前代码/结果的保存状态以Git及完成回执为准。旧report/、写作和Overleaf没有改动。

先读[首轮结果](../research/outputs/course_p3_readout_v1/README.md)。按D034原定规则完成AC与AD K4三seed全六类、六臂CPU消融；旧map只读，未训练/forward/GPU。AC净少99个FN但宏FPR+1.17pp且chewinggum/fryum各+6pp；AD平均降低FPR，Recall差的CI跨0。完整独立核验、配对区间、逐类、案例、成本与回执同目录；P1/其他K迁移与备选未运行。以下D034为设计阶段历史，候选NOT_RUN描述不覆盖D035完成回执。

用户要求“根据p12结果设计P3的改进方案”。先读 [P3_IMPROVEMENT_PLAN.md](P3_IMPROVEMENT_PLAN.md)：正常校准的global/local image readout为主候选，AC主验证、AD及P1迁移；ECC光照归一化残差为独立备选。现有CSV的CPU交叉统计与normal-fit/threshold设计清单在research/outputs/p3_design_20261022/，不是候选结果。新算法实现、候选推理/训练、GPU、独立确认均未执行。后文D026–D033是历史和已完成基线，出现AC NOT_RUN等旧描述时不得覆盖D033真实结果。

D031持续目标已经完成模型/指标/报告素材验收，完整结果research/outputs/course_p1p2/REPORT_READY.md、逐项证据REQUIREMENTS_AUDIT.md与verification_receipt.json。六类P1模板/ECC和AE、AD四shot三seed双轨、AC双轨、全部指标/成本/图/20例实际视觉审查已齐。代码与产物分支work/required-p1-p2；最终推送和跨机器SHA见completion_receipt.json及Git分支。旧报告/写作/归档/pins/99项保护文件保持原样。后续Part3、新模型训练、ReMP补训、发布/提交须按用户新任务执行；当前不自动续跑GPU。复现命令docs/COURSE_REPRODUCTION.md；原始map/checkpoint/log在新服务器runs/course_p1p2_v1。以下为历史设计与pilot记录。


先读[跨模型共同诊断](COMMON_DIAGNOSIS.md)。用户最新澄清整体范围仍是跨模型共同诊断；“先AD”只限定首个pilot。下一项是其他可运行模型的原生阶段诊断与共同失败比较，AC原生诊断不依赖AD上采样成功。下文D026–D028为已完成pilot的设计/授权/结果记录，不再把“AC仅后续迁移”当总体任务顺序；历史旋转/扩模型实验参数也不自动恢复。本次范围纠正未启动新GPU。

此前用户要求：完成 Guide to Start 的十篇基础阅读后，把前期扩展文章与模型重新阅读并加入统一综述。当前为 22 篇 primary papers，supplement / 版本不重复计数。
随后用户授权主备方向选择与最小诊断设计，建议见 `research/outputs/literature_review/direction_selection.md`；仍禁止启动 GPU。
最新授权阶段导出、固定基线和评估接口的合成CPU准备；交接为 `research/outputs/spatial_cpu_prep/README.md`。PR-Net本地未找到全文后按用户指示跳过，重叠边界单列；没有获得真实推理/训练授权。
之后用户要求调整插件与执行顺序（D023/D024）：三层输出、strict-K 轨、Part 1 迁移宿主、诊断只依赖开发子集 E0a 并设3个工作日上限、E0 全量与数据闸门并行；见 direction_selection.md §二A–二C、§四。这些是设计，不是运行授权。
随后 D025 把主方向改为特征层上采样（跟进 AnomalyDINO 后续方向，direction_selection.md §〇），后处理降为对照与回退。
此前D026设计：仅更新文档，先收敛为AnomalyDINO K4/seed17最小验证；固定原生bank、query-only ×2，M0–M4包括同W score-map与672高分辨率控制。E0a仅AD，不含AC/LOO；E1修正因果推断，E1+E2在未来缓存就绪后合计≤3工作日。AC冻结迁移、双侧bank上采样、shift-stitch和L2/L3后置。以direction_selection.md §〇/§四为准；旧D023–D025冲突设计不再是当前执行指令。
当前D027新命令已允许在HPC补齐接线并执行D026的M0–M4，最多单张A800/30分钟；只读原开发/校准范围，数据/源码/权重先核验。D027现已完成，D028判当前M2接法开发集NO_GO；先读research/outputs/ad_upsampling_d027/README.md与verification_receipt.json。不得把该单次负结果泛化为所有上采样无效，也不自动继续AC/全量E0。仍不训练、不解码confirmation。

1. 阅读 `AGENTS.md`、`docs/COURSE_REQUIREMENTS.md`、`TASKPLAN.md` 和 `docs/DECISIONS.md`。
2. 当前文献入口为 `research/papers.json`；综述、证据、来源及阅读范围见 `research/outputs/literature_review/`。
3. 逐篇区分：研究问题、监督/数据预算、方法与评分路径、作者实验、作者明确局限、我们的推测。
4. 综述应讲清 normal-only learning、patch embeddings、nearest-neighbor anomaly scoring、image/pixel metrics，比较技术路线，而非堆砌摘要或跨设置排行榜。
5. 识别已有 masking/rotation/coreset/synthesis/local-global fusion/calibration，不能直接重命名成创新。
6. 当前总体任务为D029跨模型共同诊断，D026的AD最小验证（§〇，M0–M4）已完成；后处理回退与参考增强备选均DEFERRED，不自动接续。旧CPU检查未覆盖AnyUp/同W桥；先区分静态接入可行性、诊断与真实效果，D027已允许必要接线和本最小范围执行。
7. 旧计划/审查/模型筛选已归档，记录原路径及哈希；已有准备代码和资产保留原位置，不自动恢复执行。

仅D027限定的HPC最小推理获准；不训练、不扩大confirmation，不自动导出报告PDF。
不执行建库脚本：私人仓库已存在。后续更新采用正常分支提交，不覆盖或强制推送。

验收：10 篇基础 + 12 篇扩展均有来源/阅读范围/逐篇分析、横向比较和重叠边界；归档能恢复；报告未提交修改保持原样；已有 preflight 有效。阅读扩展不等于恢复其模型准备或执行计划。
