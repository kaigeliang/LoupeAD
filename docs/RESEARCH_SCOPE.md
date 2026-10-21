# 当前研究范围

更新：2026-10-21。以用户最新要求为准：课程基础文献与前期扩展文章共同构成 Literature Review。

基础部分覆盖十篇：MVTec AD、PaDiM、PatchCore、DRAEM、CutPaste、DINOv2、AnomalyCLIP、AnomalyDINO、EfficientAD、MVTec AD 2。
VisA 原始论文和课程任务书作为已保存的项目上下文，不增加为本次十篇覆盖计数。
新增重新阅读的 12 篇：ReMP-AD、APRIL-GAN、WinCLIP / WinCLIP+、MuSc、AA-CLIP、AdaptCLIP、SubspaceAD、TokenCLIP、LogSAD、SPDL、RobustFSAD、Contamination-aware DINOv2。总计 22 篇 primary papers；PatchCore supplement 不重复计数。新增逐篇分析和跨路线比较见当前 extended_review.md，历史原件仍不变；不自动成为必须运行的模型池。

本轮回答：如何定义正常、正常信息以什么形式保存、局部证据如何变成整图判断、数据预算如何影响比较、哪些问题有原文证据、哪些只是待验证推测。
输出为中文统一综述、22 份逐篇分析、证据表、方法比较和来源/阅读范围记录。具体原文页码已记录，不声称所有附录逐行精读；VERIFIED 仅指来源支持，实际模型效果仍 NOT_RUN。

长期目标仍是通用改进插件。用户已授权主备选择：建议主方向为正常校准的局部异常证据保留，备选为来源可追踪的参考增强准入；具体候选算法、共享机制、模型池和有效性未成立。详见当前 direction_selection.md。
按 D023/D024 调整：插件分 L1 map、L2 image readout、L3 OK/NG/UNCERTAIN 三层，各自固定对照与 go/no-go；“K reference +32 calibration”轨之外另设 strict-K 轨（K≥2 用 leave-one-reference-out，K=1 与 AC 只用固定参数）；AD / AC 为开发宿主，模板差分 / AE / PatchCore 只作冻结规则后的迁移宿主。诊断只依赖开发子集原生运行 E0a，最多3个工作日；Part 2 全量运行 E0 与其数据闸门并行。备选参考增强准入改为 DEFERRED。
按 D025 再调整：主方向改为特征层上采样，跟进 AnomalyDINO 的后续方向（LR-AD06、LR-H06）；上述三层后处理设计降为对照（A5）与 E1 判 PIVOT 时的回退方案。课程外近邻（FBFT、TinyAD 等）只在 direction_neighbor_screening.json 划定新颖性边界，不计入 22 篇。
AnomalyDINO和AnomalyCLIP的评分路径已作静态核对并接合成接口；真实demo/编码尚未执行，真实诊断仍等GPU命令。
阶段导出、七个固定控制与评估接口现已完成合成CPU准备，旧pinned接口保持原样。真实缓存接线和CUDA平台仍待后续核验，不把CPU合成结果当VisA效果。PR-Net仅完成预览级重叠；按用户新指示，本地无全文则跳过精读。
如再扩模型，应由要检验的机制和方法差异决定，并保留强简单基线与冻结参数后的迁移检验。

研究问题不预设答案。已有正常参考/校准/query/confirmation 清单不变，有标签开发数据不可重新标成独立确认集。
所有实验指标 NOT_RUN；CPU 资产检查不能代表检测效果。详见 TASKPLAN 和 AGENTS。
