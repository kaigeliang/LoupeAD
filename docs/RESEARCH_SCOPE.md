# 当前研究范围：必做基线优先

**D030优先（2026-10-22）：先完成课程Part 1两种正常建模基线、统一评估、Part 2 AD六类全shot/seed与AC对照，细项见[必做清单](REQUIRED_P1_P2.md)。** 远端main的e46d168采用此顺序；其“没有任何结果/只有CPU”未反映研究分支的AD pilot与新服务器，整合时已纠正。

跨模型共同诊断继续作为基线失败分析框架；先分别诊断原生路径，再判断共享与特有机制。D026–D028只限定已完成AD pilot，不替代课程基线，也不作为AC原生诊断的前置。旧共同诊断记录见[共同接口计划](COMMON_DIAGNOSIS.md)。后文文献范围与首个pilot设计为历史上下文，不改变此优先顺序。

本次用户允许开始必做内容：必要基线实现、正常图AE与既有foundation模型推理；不由此扩为新foundation模型训练、ReMP补训或新候选大权重。先建立六类课程数据协议并保留旧开发/确认身份，本次未解码旧confirmation。

更新：2026-10-21。以用户最新要求为准：课程基础文献与前期扩展文章共同构成 Literature Review。

基础部分覆盖十篇：MVTec AD、PaDiM、PatchCore、DRAEM、CutPaste、DINOv2、AnomalyCLIP、AnomalyDINO、EfficientAD、MVTec AD 2。
VisA 原始论文和课程任务书作为已保存的项目上下文，不增加为本次十篇覆盖计数。
新增重新阅读的 12 篇：ReMP-AD、APRIL-GAN、WinCLIP / WinCLIP+、MuSc、AA-CLIP、AdaptCLIP、SubspaceAD、TokenCLIP、LogSAD、SPDL、RobustFSAD、Contamination-aware DINOv2。总计 22 篇 primary papers；PatchCore supplement 不重复计数。新增逐篇分析和跨路线比较见当前 extended_review.md，历史原件仍不变；不自动成为必须运行的模型池。

本轮回答：如何定义正常、正常信息以什么形式保存、局部证据如何变成整图判断、数据预算如何影响比较、哪些问题有原文证据、哪些只是待验证推测。
输出为中文统一综述、22 份逐篇分析、证据表、方法比较和来源/阅读范围记录。具体原文页码已记录，不声称所有附录逐行精读；VERIFIED 仅指来源支持，实际模型效果仍 NOT_RUN。

长期目标仍是通用改进插件；当前执行设计以D026为准：先AD K4/seed17、固定原生bank、query-only ×2的五臂最小验证。M0 native / M1 bilinear-query / M2 AnyUp-query / M3 same-W-score / M4 672原版高分辨率；RGB/normalize/mask/几何和端到端成本固定并披露。LR-H06已收窄为条件性空间重分配假设，不能由native score不可分推断特征信息丢失或GO。
D023–D025保留设计沿革，双宿主、A0–A5与旧GO规则已被替代。E0a仅AD；E1+E2从未来原生缓存及一致性就绪起合计≤3工作日。AC插件迁移仅在规则冻结后另行决策；AC原生共同诊断不受AD有效性条件限制，bank 2×2/等容量控制及shift-stitch/×4/LOO/L2/L3均后置。后处理回退与参考增强DEFERRED，不自动启动。全量E0与Part 1保留独立课程义务和授权/数据闸门。
D026为设计记录；D027已授权并接好AnyUp/same-W桥、核验权重，已完成HPC四类AD五臂（GPU13249485、CPU13249486），D028判当前M2接法开发集NO_GO；结果以research/outputs/ad_upsampling_d027/回执为准，不代表独立确认或普遍无效。课程外近邻仍单列，新静态代码审查feature_upsampling_review.json不增加22篇全文计数。
AnomalyDINO和AnomalyCLIP的评分路径已作静态核对并接合成接口；历史CPU准备时真实编码未执行；D027现已完成AD最小GPU诊断，AC真实demo仍未运行。
阶段导出、七个固定控制与评估接口现已完成合成CPU准备，旧pinned接口保持原样。真实缓存接线和CUDA平台仍待后续核验，不把CPU合成结果当VisA效果。PR-Net仅完成预览级重叠；按用户新指示，本地无全文则跳过精读。
如再扩模型，应由要检验的机制和方法差异决定，并保留强简单基线与冻结参数后的迁移检验。

研究问题不预设答案。已有正常参考/校准/query/confirmation 清单不变，有标签开发数据不可重新标成独立确认集。
AD的D027指标已运行并核验；AC真实推理NOT_RUN，ReMP完整推理BLOCKED，跨模型共同结论尚未形成。CPU资产检查不能代表检测效果。详见TASKPLAN和AGENTS。
