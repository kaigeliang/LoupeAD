# 当前接手入口：基础与扩展文献综述

用户最新要求：完成 Guide to Start 的十篇基础阅读后，把前期扩展文章与模型重新阅读并加入统一综述。当前为 22 篇 primary papers，supplement / 版本不重复计数。
随后用户授权主备方向选择与最小诊断设计，建议见 `research/outputs/literature_review/direction_selection.md`；仍禁止启动 GPU。
最新授权阶段导出、固定基线和评估接口的合成CPU准备；交接为 `research/outputs/spatial_cpu_prep/README.md`。PR-Net本地未找到全文后按用户指示跳过，重叠边界单列；没有获得真实推理/训练授权。
之后用户要求调整插件与执行顺序（D023/D024）：三层输出、strict-K 轨、Part 1 迁移宿主、诊断只依赖开发子集 E0a 并设3个工作日上限、E0 全量与数据闸门并行；见 direction_selection.md §二A–二C、§四。这些是设计，不是运行授权。
随后 D025 把主方向改为特征层上采样（跟进 AnomalyDINO 后续方向，direction_selection.md §〇），后处理降为对照与回退。
这是对当前工作顺序的调整；不是批准此前三模型/五模型推理计划或新算法。

1. 阅读 `AGENTS.md`、`docs/COURSE_REQUIREMENTS.md`、`TASKPLAN.md` 和 `docs/DECISIONS.md`。
2. 当前文献入口为 `research/papers.json`；综述、证据、来源及阅读范围见 `research/outputs/literature_review/`。
3. 逐篇区分：研究问题、监督/数据预算、方法与评分路径、作者实验、作者明确局限、我们的推测。
4. 综述应讲清 normal-only learning、patch embeddings、nearest-neighbor anomaly scoring、image/pixel metrics，比较技术路线，而非堆砌摘要或跨设置排行榜。
5. 识别已有 masking/rotation/coreset/synthesis/local-global fusion/calibration，不能直接重命名成创新。
6. 当前主方向为特征层上采样（§〇），局部异常证据保留降为对照与回退，备选参考增强准入（DEFERRED）；先按设计验证机制是否存在。候选算法/最终模型池需诊断后决定，不恢复旧计划，本轮不实现算法。
7. 旧计划/审查/模型筛选已归档，记录原路径及哈希；已有准备代码和资产保留原位置，不自动恢复执行。

不真实 encoder forward，不训练，不启动/排队 GPU，不扩大 confirmation，不自动导出报告 PDF。
不执行建库脚本：私人仓库已存在。后续更新采用正常分支提交，不覆盖或强制推送。

验收：10 篇基础 + 12 篇扩展均有来源/阅读范围/逐篇分析、横向比较和重叠边界；归档能恢复；报告未提交修改保持原样；已有 preflight 有效。阅读扩展不等于恢复其模型准备或执行计划。
