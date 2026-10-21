# TASKPLAN

**D029范围纠正：整体任务是[跨模型共同诊断](docs/COMMON_DIAGNOSIS.md)，AD五臂只是首个pilot。下一项是补齐其他可运行模型的原生诊断并作同样本/组件/阶段比较；AC原生诊断不以AD上采样有效为前提。当前共同比较未完成，D028不构成整个研究的NO_GO。下列D026–D028限定描述首个pilot，不替代总体范围。**

更新：2026-10-21。22篇统一综述和原有spatial阶段/几何/固定控制合成CPU检查已完成；D027五臂已在HPC运行并完成CPU评估；D028判当前M2接法开发集NO_GO。
**已完成的首个pilot设计D026（执行授权D027）：AnomalyDINO K4/seed17单宿主、固定原生bank、query-only ×2；五臂M0–M4见[当前方案](research/outputs/literature_review/direction_selection.md) §〇/§四。E0a不含AC/LOO，E1+E2在未来缓存就绪后合计≤3工作日。**
D023–D025为设计沿革；与D026冲突的双宿主GO、A0–A5及LOO/决策层顺序不再执行。AC插件迁移、bank双侧扩张、shift-stitch后置；共同原生诊断继续作为整体任务，不自动恢复归档实验参数。全量课程E0保持独立、非最小验证前置；D027已获单张A800/30分钟的HPC最小推理授权，GPU13249485与CPU13249486均COMPLETED/0:0；结果见research/outputs/ad_upsampling_d027/，当前M2接法NO_GO。

| ID | 工作 | 状态 | 验收 |
|---|---|---|---|
| CD01 | 补齐可运行模型原生诊断与同样本/component/阶段比较 | INCOMPLETE | AD已有四类单seed输出；AC真实推理NOT_RUN；ReMP缺任务权重BLOCKED；不以AD插件成功作前置，见D029 |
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
| NEXT01 | 在文献框架下核对 AnomalyDINO/AnomalyCLIP 原版 demo 与评分路径 | AD_NATIVE_RUN_AC_NOT_RUN | AD四类原生数值检查已通过；AC仍只有静态/合成接口核对 |
| DS05 | 按审查收敛AD最小验证，补因果边界、同W对照、bank/normalize/几何/成本与停止规则 | DONE_DESIGN_ONLY | D026；D026时仅设计，随后由D027完成；LR-H06未获支持 |
| NEXT08 | 固定AnyUp原版源码、checkpoint/许可及RGB/token/同W接入规格 | DONE_FOR_D027_RUN | 固定源码/3.5MB权重SHA及隔离环境；合成和224次真实同W检查通过，不等于工业AD有效 |
| NEXT02a | E0a：仅AD K4/seed17，四类96 query+128校准；原生bank/旋转/pre-mask/masked/U/V、原始tokens和RGB几何；不含AC/LOO | DONE_HPC_DEVELOPMENT | 4类原生数值检查通过，完整缓存与ID/几何已导出；confirmation解码0 |
| NEXT04 | E1：覆盖/mask/native/空间处理定位；native不可分不等于特征丢失或GO | DONE_CPU_STAGE_DIAGNOSIS | component_stages.json；覆盖/mask/阶段数据保留，未把弱score归因为特征丢失 |
| NEXT05 | E2：固定原生bank，M0 native / M1 bilinear-query / M2 AnyUp-query / M3 same-W-score / M4 672原版高分辨率 | DONE_DEVELOPMENT_NO_GO_M2 | AUPRO@5% 88.11→75.00；image AUROC91.15→82.81；完整结果与取舍见D028，不自动扩arm |
| NEXT09 | E2b：必要时query/bank 2×2与等容量bank控制 | DEFERRED | 仅AD初步有效后另定范围，计入coreset选择成本 |
| NEXT06 | E3：冻结AD规则后核对AC迁移，再独立confirmation一次性评估 | DEFERRED | AC沿用实际518/[24]与global head边界；修改规则算新开发；运行/解码另获授权 |
| NEXT02 | E0：Part 2全量原版AD 12类×K1/2/4/8×seeds17/29/43，AC各一次 | WAIT_FOR_USER_GPU_COMMAND_AND_DATA_GATES | 独立课程任务；原confirmation规则和另8类校准闸门保留；不为E1/E2前置，不自动并行启动 |
| NEXT03 | E0′：Part 1模板差分与normal-only AE | PLANNED | AE训练另获授权、单列预算；只作课程baseline |
| NEXT07 | 后处理回退、参考增强备选、shift-stitch、×4、其他上采样器、LOO/L2/L3 | DEFERRED | 最小验证结束后再决策，不因NO_GO/PIVOT_MAP自动启动 |

## 保留的真实准备状态

- 私人 GitHub 仓库已经建立；main/dev 初始化 SHA 为 `7bbeea5ceedce229b6b5b0d9da122a88a7973391`。
- AnomalyDINO：DINOv2-S/14 权重、固定开发数据、旋转来源追踪代码已 CPU 准备。
- AnomalyCLIP：backbone 与 MVTec-trained prompt 权重曾 CPU 严格加载；没有 encoder forward。
- ReMP-AD：已有代码/数据/共享 backbone/合成接口准备；官方任务投影缺失，不能完整运行，暂不追查或补训。
- CPU 合成检查历史为 16 + 17 项；不代表任何算法效果或通用性。
- 96 开发 query、128 正常校准、47 参考并集，271 图片和 48 masks 保持原样；2066 confirmation 只预留元数据。
- 已有报告与 Overleaf 模板保留，Method/Experiments 未完成；本轮不修改、同步或导出报告。

## 当前边界与后续课程任务

D027只允许HPC上的AD开发集M0–M4接线与推理/评估；训练、AC/其他模型、全量E0与confirmation继续不执行。
跨模型共同诊断是当前总体任务，通用插件是待诊断支持的改进目标；当前仅有D027单宿主开发结果，没有共享机制、跨模型收益或创新成立结论。后续不自动启动新GPU任务。
后续仍需满足课程三个 Part、VisA 1/2/4/8-shot 至少三次参考选择、完整指标/误差分析与成本记录。
截止日期/硬件尚未确认，不自设日历排期或未经实测的GPU耗时估计。D026的3个工作日是未来E0a缓存及一致性就绪后E1+E2合计工作量上限，D027已于当日完成评分与评估，无需用满该上限；到期按BLOCKED/INCONCLUSIVE/实际结论收尾，不加样本/模型延长。旧完整任务表和写作交付记录见归档的TASKPLAN.md。
