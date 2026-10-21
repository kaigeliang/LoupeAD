# TASKPLAN

更新：2026-10-20。负责人：项目组 / 接手研究的 Codex。
截止日期、硬件预算尚未确认；本文件不采用前期聊天中未经确认的 21 天排期。

## 状态

| ID | 任务 | 依赖 | 当前状态 | 验收产物 |
|---|---|---|---|---|
| R00 | 建立研究范围与证据规范 | 无 | DONE（初始化包） | README、AGENTS、scope、任务书 |
| R01 | 创建私人远程仓库并核验推送 | 授权 CLI | DONE | [真实仓库](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection)，private/main；main与dev初始化SHA7bbeea5ceedce229b6b5b0d9da122a88a7973391 |
| R02 | 核验课程原件及所用版本 | 原始 PDF | DONE（deadline待通知） | research/outputs/course_source_audit.md |
| R03 | 创建 Overleaf 报告模板（用户单独授权） | 课程 PDF | DONE | [在线模板](https://www.overleaf.com/project/6ad7572ac00afff52bf57a72)、report/main.tex、report/PROVENANCE.txt；本地与在线编译成功 |
| R04 | 撰写 Introduction / Related Work 初稿 | 原始论文定向核对 | DONE | report/sections/01_introduction.tex、02_related_work.tex、references.bib；research/outputs/writing_20261020/；已同步同一 Overleaf 项目 |
| R10 | 精读 AnomalyDINO 正文/补充材料 | R00 | DONE | research/outputs/papers/anomalydino.md |
| R11 | 精读 AnomalyCLIP 正文/补充材料 | R00 | DONE（OpenReview原件边界见卡） | research/outputs/papers/anomalyclip.md、version_comparison.md |
| R12 | 精读 ReMP-AD 正文/补充材料 | R00 | DONE（first-public date待核） | research/outputs/papers/remp_ad.md；正文+supp已取得 |
| R13 | 三模型官方代码静态审查 | R10–R12，可交错 | DONE（未运行） | research/outputs/code_audit.md、code_manifest.json |
| R20 | 相关工作检索与新颖性重叠检查 | R10–R12 | DONE（有界六篇审查） | research/outputs/related_work_overlap.md、search_log.md |
| R21 | 建立跨模型失败机制矩阵 | R10–R13 | DONE（假设未验证） | research/outputs/failure_matrix.csv、evidence_ledger.csv |
| R30 | 提出至多三个可证伪候选方向 | R20–R21 | DONE（3候选） | research/outputs/candidate_directions.md |
| R31 | 设计最小诊断实验与公平协议 | R30、R02 | DONE（仅设计PLANNED） | research/outputs/pilot_protocol.md、comparison_protocol.md |
| R32 | 给出主方向/备选与适用边界 | R30–R31 | DONE（诊断选择，不批准算法） | research/outputs/RESEARCH_DECISION.md |

R01已解除阻塞；研究在从dev建立的research/literature-audit分支。R10–R32为本轮文献/设计产物，不代表E1–E5实验完成。

R03 记录：2026-10-20 已读取课程原件 pp. 2–6 的结构与评价要求，原件 SHA256 见
`report/PROVENANCE.txt`。模板采用固定版本的官方 CVPR 样式、camera-ready 模式，
是 3 页的起始骨架，最终正文仍需扩展至 6–8 页（不含参考文献）。所有实验结果留空，
Part 3 未选定；参考文献仅按课程原件建立简略条目，最终元数据尚待审查。
该项不代表 R10–R32、课程报告、文献审查、实验或提交已经完成。

R04 记录：覆盖课程十篇推荐论文与 VisA 原始论文，补全 11 条引用。
定向核对方法、任务与数据描述并保留来源版本/证据 ID；未完成全文逐行阅读、
剩余局限、复现实验、ReMP-AD 或官方代码审查。Method 和 Experiments 未改，
结果仍为空；Part 3 等完整阅读与诊断后再定。R10–R32 状态不因此改为 DONE。
验收：Overleaf 在线编译 success；回读两节与引用逐字一致；Method/Experiments
与修改前逐字一致。本地 5 页草稿无未定义引用、警告或越栏，已目视检查。
交付回执：`research/outputs/writing_20261020/delivery_receipt.json`。
用户后续要求暂停 PDF 导出；本地报告导出和临时编译 PDF 已移至废纸篓。
下一阶段直接在 Overleaf 编辑，暂不导出本地 PDF，详见 D008。

## 研究闸门

### Gate A：证据是否足以讨论方向？

- [x] 三个核心模型都有完整阅读记录；无法取得的内容准确标为 BLOCKED。
- [x] 动机、已解决问题、剩余问题分栏记录。
- [x] 每个主要剩余问题都有具体原文/图表/代码定位；推测则明确标为假设。
- [ ] 训练数据、目标参考预算、辅助异常监督、权重来源已审查。
- [x] 已核对候选机制在原版中是否已经实现。

### Gate B：是否值得做共享模块？

- [ ] 至少两种模型存在机制层面的证据，而非只共享 FP/FN 表象。
- [ ] 给出模块所需信息：score-only、feature-access、reference-dependent 等。
- [ ] 不通过偷加目标数据或更多算力制造不公平收益。
- [ ] 与最近的已有模块有可描述的实质差异。
- [ ] 最小实验有明确的失败/放弃条件。

Gate B 未满足时，允许推荐受限适用范围或单模型方向；不得硬写通用性贡献。
文献只能支持假设，跨模型有效性最终仍需真实干预实验确认。

## 后续阶段（保留但当前不执行）

| 阶段 | 工作 |
|---|---|
| E1 | 数据 manifest、reference seeds、normal-only 校准协议和统一评估单元测试 |
| E2 | Part 1 classical/reconstruction baselines；Part 2 官方方法复现 |
| E3 | 在隔离开发数据上运行诊断 pilot，作 go/no-go 决策 |
| E4 | 实现通过诊断的 Part 3 改进；做消融、强简单基线和迁移测试 |
| E5 | VisA 全 12 类确认实验、误差分类、效率与鲁棒性分析 |
| D1 | 6–8 页报告、引用审核、Demo、公开代码和固定 Release |

## 更新规则

DONE 必须链接到已存在产物。实验 DONE 必须链接配置、日志和真实结果。
任何 scope 改变都在 `docs/DECISIONS.md` 记录理由和证据。


## 2026-10-20 研究交接

研究主方向C1为AnomalyDINO reference rotation的语义风险诊断；备选C2为small-defect的local→image路线审查。证据AD04/ADC01与AC03/ACC01；H01/H02尚未验证。
Gate A的监督来源已审查，但实际checkpoint lineage/样本manifest/大backboneSHA待固定，因此训练预算checkbox不全勾。
Gate B未通过：没有共享机制或跨模型迁移实证，不批准通用模块。P1/P2/P3全部PLANNED，未训练/未推理/未启动GPU。
未决事项见research/outputs/RESEARCH_DECISION.md；OpenReview原件、ReMP首次日期、权重/硬件/VisA数据manifest为后续核验项。


## 2026-10-21 P1 CPU准备（用户新授权）

|ID|任务|状态|回执|
|---|---|---|---|
|P1-C00|固定官方代码、权重与CPU依赖|DONE_CPU_ONLY|research/outputs/p1_cpu_prep/asset_pins.json、environment_receipt.json|
|P1-C01|冻结数据/参考/query/校准/确认清单并校验选中图片|DONE_CPU_ONLY|271图+48mask；selection_manifest.json、prepared_files.json|
|P1-C02|原版旋转/关闭旋转的来源追踪代码与CPU检查|DONE_CPU_ONLY|scripts/p1/、tests/test_p1_preparation.py；16项通过|
|P1-G00|CUDA主机环境与真实特征/分数最小诊断|WAIT_FOR_USER_GPU_COMMAND|未运行真实模型forward，未启动或排队GPU|

主比较仅A0/A1；A2/A3暂缓。CPU准备不改变H01的UNVERIFIED状态，不证明no-rotation已更好。
当前资产/预算/限制见research/outputs/p1_cpu_prep/README.md；真实检测指标仍NOT_RUN。


## 2026-10-21 三模型联合诊断准备（新授权，覆盖旧主备执行顺序）

最终研究目标：通用改进插件。先用共同数据和逐模型原生路径定位共享机制，不预先实现插件。
当前阶段 CPU_PREPARED_WITH_REMP_TASK_WEIGHT_BLOCKER：可完成的资产、数据视图、CPU结构与合成接口检查已完成；ReMP任务权重保持阻塞。
AnomalyDINO P1资产保留；AnomalyCLIP/ReMP-AD权重缺失只查官方，不训练。
所有真实encoder forward/GPU推理保持WAIT_FOR_USER_GPU_COMMAND。
进展与阻塞：research/outputs/three_model_cpu_prep/README.md。


|ID|三模型联合诊断准备|状态|回执|
|---|---|---|---|
|TM-C00|调整为通用插件目标与三模型共同逐阶段诊断|DONE_PLAN_ONLY|research/outputs/three_model_cpu_prep/README.md；旧C1/C2保留为机制分支|
|TM-C01|复用开发/校准/reference清单和官方loader兼容视图|DONE_CPU_ONLY|data_receipt.json；96开发+128校准+47参考并集，未新增/解码确认图片|
|TM-C02|AnomalyCLIP官方backbone与MVTec-trained prompt来源及CPU严格加载|DONE_CPU_ONLY|weights_receipt.json；prompt buffer与backbone一致；未encoder forward|
|TM-C03|ReMP-AD官方代码、backbone、投影结构与checkpoint来源检查|PARTIAL_BLOCKED_TASK_WEIGHT|official_source_search.json；无官方trained projection可取，未自行训练|
|TM-C04|统一分阶段记录、匹配来源、离线统计与future encoder接线|DONE_CPU_SYNTHETIC_ONLY|research/diagnostics/；真实特征/CUDA一致性未验证|
|TM-G00|指定CUDA环境、真实encoder导出与共同失败诊断|WAIT_FOR_USER_GPU_COMMAND|推理未运行，ReMP另有权重前置阻塞|
|TM-M00|通用插件设计、创新判别与三模型效果验证|NOT_STARTED|共享机制与简单基线先验证，不能从准备或同FN推出通用性|

当前研究入口以TM计划为准，不再按P1失败后才进入P2的串行主备顺序；不自动扩大到全量训练或12类确认实验。详见D014–D015。

TM-C04验收：统一接口17项、P1回归16项分进程通过；限制OMP/BLAS线程后合并33项通过。首个无该限制的合并进程原生崩溃保留日志；默认CPU验证入口已隔离进程。不是实际模型诊断结果。


## 2026-10-21 ReMP-AD 官方投影权重扩展查找

|ID|任务|状态|回执|
|---|---|---|---|
|TM-C05|作者主页/HF公开目录/论文与补充材料下载入口检索|DONE_BOUNDED_SEARCH_NO_CHECKPOINT|research/outputs/remp_weight_search_20261021/README.md、source_checks.json、pdf_link_audit.json|

公开入口范围内仍未找到可核验的MVTec-trained ReMP投影；TM-C03整体运行前置条件保持BLOCKED。
补充材料3页无文字URL/URL annotation/附件；正文只有原GitHub URL。HF三种ReMP命名变体在models/datasets/spaces均0结果；没有将同名作者或无关checkpoint当官方资产。
IIL实验室主页HTTP502是剩余访问限制，不声称覆盖其不可访问内容。未联系作者、未补训、未新增真实encoder/GPU调用。见D016。


## 2026-10-21 通用插件扩模型筛选（用户新要求）

|ID|任务|状态|回执|
|---|---|---|---|
|TM-C06|查更多模型的官方代码/权重入口/VisA与统一诊断接口适用性|DONE_STATIC_SCREENING|research/outputs/model_screening_20261021/；8仓对应7新增方法家族，含现有AD/AC共9候选|
|TM-P06|5核心方法的共同诊断与冻结插件迁移验证方案|PROPOSED_NOT_IMPLEMENTED|AD/AC + APRIL-GAN/PatchCore-K/SubspaceAD；另4条件扩展|
|TM-C07|新增3模型的权重下载CPU加载/VisA适配/接口接线|NOT_STARTED|本轮只筛选；不把元数据/源码可见当可运行|

APRIL官方MVTec-trained文件匿名HEAD200；SubspaceAD官方公开G-registers权重约4.55GB，原版672与30增强，成本另列；PatchCore原repo内置MVTec loader需接VisA。AdaptCLIP官方HF文件存在但gated401；WinCLIP实现需标注非原作者官方；MuSc须单列cohort轨；AA-CLIP任务权重未就绪。ReMP仍阻塞。
用户目标保留通用改进插件；建议AD/AC开发后冻结，在新增方法上检验迁移，并报告负结果。课程高分明确关注12类VisA/鲁棒性/公平消融/可视化，没有模型数量阈值或高分保证。本轮不下载完整新模型权重、不真实forward、不训练、不启动GPU、不访问新confirmation。见D017。
