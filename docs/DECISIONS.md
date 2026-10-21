# 当前决策记录

## 2026-10-21 · D018：先回到课程十篇推荐文献

用户要求“先阅读这些文献做一个 literature review，然后清理 repo 的旧内容和无用内容”。
本次以截图 Section 4 的十篇为范围，先理解方法与评估，再重新讨论诊断和改进。
通用插件目标保留；旧 C1/C2 主备顺序、三模型共同执行和五核心模型扩展均暂缓，不作为已确定研究结论。
新综述以原文重新核对，不把此前聊天或旧筛选笔记当证据。DINOv2 是 backbone，MVTec AD/AD 2 是数据集，不冒充独立 detector。

## 2026-10-21 · D019：可恢复清理与单一入口

清理前将所有研究、源码、报告及未提交修改快照到 repo 外 `project/_repo_backups/`。
旧决策、旧入口、三篇审查与候选主备、ReMP 搜索、扩模型筛选移入或复制到 `research/archive/20261021-before-course-review/`，逐文件记录哈希。
保留有效准备代码、数据、权重、源码 clones、环境和准备回执原路径。归档不是宣布历史证据错误，也不意味着以后永远不能复用。
重写 README/AGENTS/CODEX_START/RESEARCH_SCOPE/TASKPLAN 与当前文献注册表，避免多个互相冲突的“最新计划”。
report/ 与 writing_20261020/ 原样保留，旧写作改动的计划/决策内容也已保存到归档，不会丢失。
历史审查工具仅校验/写入历史归档；未来需要恢复时先重新授权范围和核验环境。

## 2026-10-21 · D020：扩展文献回到统一综述，不恢复旧执行计划

用户进一步要求“看完这十篇之后，把前面扩展的文章和模型再看一遍，加进综述”。
重新审读前期 12 篇独立扩展论文，与基础十篇共同构成 22 篇 primary papers；PatchCore 只补 supplement，WinCLIP / WinCLIP+ 计同一家族。阅读页码/图表和未读部分明确记录，不以旧笔记代替原文。
MuSc RsCIN 已有跨方法插件，SPDL 已有跨 CLIP 图细化，ReMP 已做模块迁移，SubspaceAD 已报告旋转负作用；这些必须成为创新审查的近邻，不把泛称“通用插件”当作新颖性。
区分实际剩余失败与被修复的消融问题、辅助训练 shots 与目标正常 K、独立 query 与测试 cohort、攻击者与防御者预算。保留负结果；所有项目实验继续 NOT_RUN。
现有归档和报告保持原样，只更新当前综述、来源/证据/比较、阅读记录与计划；不恢复模型下载/权重补训/推理计划。

## 2026-10-21 · D021：选择可证伪的主备研究优先级

用户要求结合22篇选主方向/备选、区分已有工作并设计最小诊断，明确不启动GPU。
建议主方向为正常校准的局部异常证据保留（LR-H04），备选为来源可追踪的参考增强准入（LR-H05）；均为OUR_HYPOTHESIS/UNVERIFIED，不宣称新颖性或收益成立。
主方向先用AD/AC原生阶段输出做同图受控空间处理诊断，保留强简单对照；它们的原生image heads不依赖Gaussian后图，第一轮主要看pixel localization。备选仅对reference-based方法声称潜在通用性，不硬套0-reference AC。
现有96开发query、128正常校准与confirmation边界保持。校准拟合/选阈值分离，明确额外正常预算与有限样本误报分辨率；开发标签只作诊断，不用来拟合normal-only规则或选阈值。
主方向简单基线已足够、缺乏跨模型共享损害或仅增FP时停止；即使换备选也需新的诊断证据。首轮AD/AC均作开发，后续冻结超参数并留未见方法和未见图片分别验证。
新增PR-Net、augmentation study、VisionAD只是有限检索范围的近邻线索，未冒充全文审读，不把22篇计数扩大或把新颖性审查说成穷尽。没有实现候选、真实forward、GPU作业或训练。

## 2026-10-21 · D022：主方向CPU接口准备与PR-Net阅读边界

用户授权阶段导出、固定简单基线、评估接口和合成CPU检查，GPU仍等命令。新增独立spatial模块，避免改写旧pins中的interface/evaluate/adapters及准备回执；不实现自适应候选。
导出native/pre-mask/逐层/prepost/post，保留原生image head；GT仅在评估时按原图component ID接入。区分full map frame与covered诊断，NOT_COVERED不静默消失；校准fit/threshold和query分离，AUPRO等区域权重、成对图片bootstrap与有限样本状态明示。
固定控制加入传统Laplacian，不冒充PR-Net EAR复现。29项合成检查、72次缓存回读通过，旧preflight/pins仍有效；真实forward、GPU、训练与confirmation解码均为0。
PR-Net公开预览已确认正常残差统计与边界细化重叠，但完整公式/消融无法访问。用户进一步指示“看看有没有保存没有的话就跳过”：本地105份PDF首页未找到全文（2份无法提取），因此跳过全文精读，保持PARTIAL_PREVIEW，不新增已读论文计数、不宣称重叠排除或新颖性成立。

## 2026-10-21 · D023：插件扩展到决策层，Part 2 全量运行先行

用户要求把以下调整写入 direction_selection.md 与 TASKPLAN.md：插件扩展到 image readout 与 OK/NG/UNCERTAIN，增加严格 K 预算变体与 Part 1 宿主，诊断设时间上限，Part 2 全量运行放在前面。
原因：只改 V 时 image 列与 FPR 不变；额外32张校准图会削弱 few-shot 表述；宿主越多、且不参与调参，通用性论证越强；Part 2 全量运行既是必交结果，也是诊断 maps 的来源。
插件定义为 L1 map / L2 readout / L3 决策三层，各自固定对照与 go/no-go；strict-K 轨 K≥2 用 leave-one-reference-out，K=1 与 AC 只用固定参数且不报阈值类指标；模板差分 / AE / PatchCore 只作冻结规则后的迁移宿主。
E1 开发诊断最多3个工作日，L1 no-go 先转 L2/L3，再不行则以受控消融和失败分析收尾；参考增强备选改为 DEFERRED。
E0 需用户另行决定 confirmation 解码规则与另8类校准清单；本决策不构成 GPU、训练或解码授权，没有实现或运行任何内容。

## 2026-10-21 · D024：诊断只依赖开发子集，全量运行并行

用户要求把 E1 改成只依赖开发子集（E0a），E0 全量和数据闸门与诊断并行，并同步各入口文档的状态描述。
原因：E1 只用已冻结的4类96 query与128校准图，不需要解码 confirmation 或新增另8类校准清单；让它等 E0 数据闸门会无谓推迟 go/no-go。
E0a 包含 AD K=4/seed17 与4张 reference 的 LOO 评分、AC 一次；E0 全量中开发类同配置须与 E0a 逐值一致，E1 期间插件诊断不读取开发子集以外的逐图结果。
开发集上 L2/L3 只判断“无明显损害、方向一致”，正式结论留到 E3；L1 逐组件分析是 E1 的主要依据。
README、RESEARCH_SCOPE、CODEX_START、AGENTS、research/outputs/README 的状态描述同步到 D023/D024。仍无 GPU、训练、解码授权，没有实现或运行任何内容。

## 2026-10-21 · D025：主方向改为特征层上采样，跟进 AnomalyDINO 后续方向

用户要求：按跟进 AnomalyDINO 后续方向的定位，把特征层上采样写进计划，把读到的证据写进证据台账与近邻表，后处理降为对照。
原因：用户希望干预进入模型而非只做后处理；针对性查重显示小缺陷动机、高分辨率 / 切块、由粗到细细化已被 FBFT、TinyAD、DCP-SFR、HiAD、MRF-AD、Tiled Ensemble、Fast-ZSAD 等覆盖，剩余空白是把特征上采样器接入 few-shot 检索式 AD。课程必读的 AnomalyDINO 已把“用 FeatUp 替换简单 upsampling + smoothing”列为后续方向（LR-AD06），并把 VisA 上 672 优于 448 归因于小异常区域（LR-AD05）。
设计：在冻结 backbone 的 patch tokens 与最近邻打分之间加密特征；A0–A5 对照（native、bilinear 特征、shift-stitch×2、上采样器、672/≈896 输入、最佳后处理控制）加同规模 bank 对照；须在计算量对齐时赢更高分辨率输入才称收益。宿主为 AD 与 AC；PatchCore 视上采样器支持作冻结迁移；Part 1 方法只作 baseline。E1 改为证据丢失定位，PIVOT 时回退到后处理方案。
证据：课程四篇新增 LR-AD05–07、LR-M204、LR-PC05、LR-DI04 与假设 LR-H06，DINOv2 阅读页补 p.15。FBFT、TinyAD 等没有本地哈希全文，按台账规则记入 direction_neighbor_screening.json 的 feature_upsampling_screening，未入台账。检索时 WebSearch 与 shell 网络不可用，经浏览器完成，以摘要为主，非穷尽。
未决：上采样器权重与许可证未核对；TinyAD 论文未找到。本决策不构成 GPU、训练、下载或解码授权，没有实现或运行任何内容。

## 不变的约束

GPU 推理等用户新命令，不真实 encoder forward、不训练、不补训缺失权重、不扩大 confirmation。
不自动导出本地报告 PDF，不修改 Overleaf，不提交 Canvas/arXiv，不改仓库可见性/账号/权限，不 force push。

## 未决事项

候选的具体形式、共享机制是否存在、简单控制是否足够、最终比较模型/额外预算、硬件、deadline、许可证。
主备优先级已建议；所有效果与新颖性仍未验证，全部模型效果 NOT_RUN。

历史 D001–D017 和原写作决定见 [归档决策](../research/archive/20261021-before-course-review/docs/DECISIONS.md)。
