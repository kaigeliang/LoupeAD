# TASKPLAN

更新：2026-10-21。22 篇统一综述和主备选择已完成；主方向CPU接口与合成检查完成，真实诊断等待GPU命令。
用户要求先回顾文献并清理仓库；旧三模型/五模型执行计划暂缓，通用插件目标保留。

| ID | 工作 | 状态 | 验收 |
|---|---|---|---|
| LR01 | 清单、原文版本、作者与来源哈希核对 | DONE | research/outputs/literature_review/source_manifest.json |
| LR02 | 十篇论文的方法/实验/局限阅读与关键图表查看 | DONE_WITH_EXPLICIT_READING_SCOPE | 综述十份内嵌阅读卡；reading_log.json 列实际页码，非全部附录逐行精读 |
| LR03 | 概念解释、横向比较、已有工作与待验证问题 | DONE_REVIEW_ONLY | research/outputs/literature_review/README.md、comparison.csv、evidence_ledger.csv |
| CL01 | 清理前完整源码/研究/报告快照 | DONE | repo 外 project/_repo_backups/；cleanup_receipt.json |
| CL02 | 旧计划/旧结论/扩模型资料可恢复归档，统一当前入口 | DONE | research/archive/20261021-before-course-review/archive_manifest.json |
| CL03 | 保留资产与报告、验证链接/来源哈希/旧 preflight | DONE_READ_ONLY_VALIDATION | research/outputs/literature_review/cleanup_receipt.json |
| EX01 | 重新定位前期扩展论文/模型并核对原文 | DONE_WITH_EXPLICIT_READING_SCOPE | 12 篇扩展 + PatchCore supplement，不重复计数 |
| EX02 | 更新统一综述/证据/来源/比较与重叠边界 | DONE_REVIEW_ONLY | 不恢复旧推理或模型准备计划 |
| EX03 | 完整性验证、保护已有报告并提交 | DONE | 22 primary / 27 sources / 73 evidence；46 archive + 18 report hashes不变；无 GPU/训练/真实 forward |
| DS01 | 根据22篇选择主方向/备选，明确近邻与停止条件 | DONE_DESIGN_ONLY | direction_selection.md；LR-H04/H05均UNVERIFIED；不宣称新颖性成立 |
| SP01 | 补阶段导出、固定基线、几何/校准/评估/报表接口 | DONE_CPU_INTERFACE | 新spatial模块；保留旧pinned接口；无自适应插件 |
| SP02 | 合成CPU检查与已有pins验证 | DONE_SYNTHETIC_ONLY | 29项、72缓存roundtrips；preflight仍WAIT；实际效果NOT_RUN |
| SP03 | PR-Net全文寻找与重叠核查 | PARTIAL_PREVIEW_FULLTEXT_SKIPPED_BY_USER | 本地105份PDF首页未命中；按用户“没有就跳过”；已确认宽泛重叠，精确算法未排除 |
| NEXT01 | 在文献框架下核对 AnomalyDINO/AnomalyCLIP 原版 demo 与评分路径 | STATIC_SCORE_PATH_CHECKED_REAL_DEMO_NOT_RUN | synthetic adapter bridge已核对；尚未运行真实demo |
| NEXT02 | 主方向：AD/AC固定样本逐阶段对照原版/无平滑/弱平滑等 | WAIT_FOR_USER_GPU_COMMAND | 接口CPU就绪；GPU runner接线/环境/编码预算尚需核验；无真实特征，先确认共享可恢复损害 |
| NEXT03 | 主方向满足门槛后才设计候选；不满足时评估参考增强备选 | DIRECTION_SELECTED_IMPLEMENTATION_NOT_STARTED | 正常预算/强简单控制/未见方法迁移/独立确认分开；新增PR-Net等仅检索线索 |

## 保留的真实准备状态

- 私人 GitHub 仓库已经建立；main/dev 初始化 SHA 为 `7bbeea5ceedce229b6b5b0d9da122a88a7973391`。
- AnomalyDINO：DINOv2-S/14 权重、固定开发数据、旋转来源追踪代码已 CPU 准备。
- AnomalyCLIP：backbone 与 MVTec-trained prompt 权重曾 CPU 严格加载；没有 encoder forward。
- ReMP-AD：已有代码/数据/共享 backbone/合成接口准备；官方任务投影缺失，不能完整运行，暂不追查或补训。
- CPU 合成检查历史为 16 + 17 项；不代表任何算法效果或通用性。
- 96 开发 query、128 正常校准、47 参考并集，271 图片和 48 masks 保持原样；2066 confirmation 只预留元数据。
- 已有报告与 Overleaf 模板保留，Method/Experiments 未完成；本轮不修改、同步或导出报告。

## 当前边界与后续课程任务

真实图像/文本 encoder forward、推理、训练、GPU 启动/排队全部不执行。
通用插件是长期目标；已建议主备研究优先级，当前没有共享失败机制、跨模型收益或创新成立的实验结论。
后续仍需满足课程三个 Part、VisA 1/2/4/8-shot 至少三次参考选择、完整指标/误差分析与成本记录。
截止日期/硬件尚未确认，不自设排期。旧完整任务表和写作交付记录见归档的 TASKPLAN.md。
