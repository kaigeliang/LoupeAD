# TASKPLAN

更新：2026-10-21。22 篇统一综述和主备选择已完成；主方向CPU接口与合成检查完成，真实诊断等待GPU命令。
同日调整：插件扩展为 map / image readout / OK-NG-UNCERTAIN 三层，增加 strict-K 轨与 Part 1 宿主；开发诊断（E1）只依赖开发子集原生运行（E0a），设 3 个工作日上限；Part 2 全量运行（E0）及其数据闸门与 E1 并行。详见 [direction_selection.md](research/outputs/literature_review/direction_selection.md) §二A–二C、§四。
再次调整（D025）：主方向改为特征层上采样，跟进 AnomalyDINO 提出的后续方向（direction_selection.md §〇）；原后处理方向降为对照（A5）与回退方案。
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
| DS02 | 插件扩展到 readout / 决策层，strict-K 轨，Part 1 宿主，诊断时间上限 | DONE_DESIGN_ONLY | direction_selection.md §二A–二C、§四；仍无实现、无运行 |
| DS03 | E1 改为只依赖开发子集 E0a；E0 全量与数据闸门并行 | DONE_DESIGN_ONLY | direction_selection.md §四；D024 |
| DS04 | 主方向改为特征层上采样（跟进 AnomalyDINO 后续方向）；后处理降为对照与回退 | DONE_DESIGN_ONLY | direction_selection.md §〇；LR-AD05–07、LR-M204、LR-PC05、LR-DI04、LR-H06；近邻表 feature_upsampling_screening；D025 |
| LR04 | 针对新方向回读课程四篇相关段落，读 FBFT 全文（arXiv v2 HTML）与 TinyAD 推理代码 | DONE_WITH_EXPLICIT_READING_SCOPE | 课程四篇写入证据台账（DINOv2 新增 p.15）；FBFT / TinyAD 及其余近邻只有摘要或代码级覆盖，记入近邻表，未入台账 |
| NEXT01 | 在文献框架下核对 AnomalyDINO/AnomalyCLIP 原版 demo 与评分路径 | STATIC_SCORE_PATH_CHECKED_REAL_DEMO_NOT_RUN | synthetic adapter bridge已核对；尚未运行真实demo |
| NEXT02a | E0a：开发子集原生运行。4类96 query+128校准；AD K=4/seed17（原版旋转）及4张 reference 的 LOO 评分；AC 一次；导出 native/prepost/post 与原生 image score，并缓存 AD/AC 的 native patch tokens 供 E2 离线加密 | WAIT_FOR_USER_GPU_COMMAND | 前置：GPU授权、runner接线到 spatial/stages.py、原生一致性smoke；不解码 confirmation，不需新校准清单 |
| NEXT02 | E0：Part 2 全量原生运行。AD 12类×K1/2/4/8×seeds17/29/43，AC 12类各一次；记录时间/显存/bank 大小；与 E1 并行 | WAIT_FOR_USER_GPU_COMMAND_AND_DATA_GATES | 数据闸门两项需用户决定（confirmation 只读聚合指标的解码规则；另8类各32张校准清单在解码query前冻结）；开发类同配置须与 E0a 逐值一致；U/V 导出范围按存储预算定 |
| NEXT03 | E0′：Part 1 模板差分与 normal-only AE 实现，导出 U/V 阶段 | PLANNED | AE 训练另需授权并单列训练预算；用了 K 以外正常图则不进 strict-K 轨 |
| NEXT04 | E1：证据丢失定位（只用 E0a）：按 token 足迹分组比较 native grid / U / V 上的组件信号；后处理对照为辅 | PLANNED_AFTER_E0A | E0a 缓存就绪后最多3个工作日（证据定位2天、后处理对照1天），到期记 GO/PIVOT/NO-GO 至 DECISIONS；GO=两宿主各≥5个≤1 token 组件、≥2类在 native grid 已不可分；PIVOT 转后处理回退方案 |
| NEXT08 | 核对上采样器（AnyUp 优先，FeatUp/JAFAR/LoftUp）对 DINOv2 ViT-S/14 与 CLIP ViT-L/14-336 的可用权重与许可证 | PLANNED_STATIC_ONLY | 只读代码与模型卡，不下载大权重、不运行；E2 前置条件 |
| NEXT05 | E2：GO 时在开发集跑 A0–A5（native、bilinear 特征、shift-stitch×2、上采样器、672/≈896 输入、最佳后处理控制）及同规模 bank 对照；PIVOT 时按后处理回退方案设计候选 | PLANNED | 须在计算量对齐时赢 A4 才称收益；报告 bank 大小、时间、显存；按缺陷大小的累积四分位 AUPRO 与 ρ（引用 FBFT）；A2/A4 额外编码需 GPU 授权 |
| NEXT06 | E3：冻结后迁移到 PatchCore（若上采样器支持），再一次性评估 confirmation；补足 ≥20 FP/FN 分类 | PLANNED | Part 1 方法只作 baseline；confirmation 评估另需授权；报告 full test 与 confirmation-only 两套数字 |
| NEXT07 | 备选参考增强准入 | DEFERRED | 仅主方向与后处理回退均 no-go 且剩余时间允许时启动，不与主方向并行 |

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
截止日期/硬件尚未确认，不自设日历排期；E1 的3个工作日是相对 E0a 缓存就绪的工作量上限；粗估从 GPU 授权到 GO/NO-GO 约3.5–5个工作日（接线与一致性1–1.5天、E0a 编码不到半天、E1 至多3天），未在真实环境验证，截止日确认后按剩余时间等比压缩。旧完整任务表和写作交付记录见归档的 TASKPLAN.md。
