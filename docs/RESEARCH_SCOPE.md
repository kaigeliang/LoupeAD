# 当前研究范围

更新：2026-10-21。以用户最新要求为准：先回到课程推荐文献的 Literature Review。

当前覆盖十篇：MVTec AD、PaDiM、PatchCore、DRAEM、CutPaste、DINOv2、AnomalyCLIP、AnomalyDINO、EfficientAD、MVTec AD 2。
VisA 原始论文和课程任务书作为已保存的项目上下文，不增加为本次十篇覆盖计数。
ReMP-AD、APRIL-GAN、SubspaceAD 等旧扩展阅读保存在历史归档；暂不作为当前必须运行的比较对象。

本轮回答：如何定义正常、正常信息以什么形式保存、局部证据如何变成整图判断、数据预算如何影响比较、哪些问题有原文证据、哪些只是待验证推测。
输出为中文综述、逐篇分析、证据表、方法比较和来源/阅读范围记录。

长期目标仍是通用改进插件。尚未决定具体接口、失败机制、算法名称、模型数量或主备方向。
下一步先把 AnomalyDINO 和 AnomalyCLIP 原版代码/评分路径与文献对齐；GPU 推理另等命令。
如再扩模型，应由要检验的机制和方法差异决定，并保留强简单基线与冻结参数后的迁移检验。

研究问题不预设答案。已有正常参考/校准/query/confirmation 清单不变，有标签开发数据不可重新标成独立确认集。
所有实验指标 NOT_RUN；CPU 资产检查不能代表检测效果。详见 TASKPLAN 和 AGENTS。
