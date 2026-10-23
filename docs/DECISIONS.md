## 2026-10-23 · D050：DPM执行、正常合成S0运行中

用户授权D049实现与GPU，允许使用全部空闲显存。实现六学习臂共享数据/初始化/1000步预算；已完成7项测试、1218原正常/参考输入核验、1500新缓存核验及18合成案例查看，生成3694有效组、排除1586组，新增16000 encoder forwards。真实S1八臂在S0 GO且独立审计通过后才运行，S2/S3仍条件性后置。当前尚无S0最终结果或真实FP/FN改善结论。

增亮饱和排除导致有效合成训练来源20/20/21/20/20/40，必须披露双向曝光覆盖不足。保持生成器、学习参数和固定步数不变。正常样本上验证masked-query与原式分数/梯度等价（FP32容差内），在完整配置边界接续并保留原退出/模型；另一个低秩点积展开调度更慢且有近似并列索引差异，不采用。详细执行、限制和条件性S1接口见[P3_DPM_REPRODUCTION](P3_DPM_REPRODUCTION.md)。旧结果、报告与写作保持。

## 2026-10-23 · D049：缺陷保留的度量适配设计（2026-10-23）

用户要求结合RDR与既往结果提出机制不同的新方案。完成[缺陷保留的度量适配DPM](P3_DEFECT_PRESERVING_METRIC_PLAN.md)：保留A双尺度，冻结DINO，训练对称低秩检索度量；同图正常/变光/局部编辑/编辑后变光四元组约束缺陷引起的分数增量，并控制正常高分尾部。ReConPatch/GLASS已有特征适配和合成监督，NTS已有正常尾部惩罚；创新仅为待验证的配对增量保护机制，不声称首次。

状态DESIGN_ONLY / NOT_RUN。拟八臂、六类三seed、S0源图与编辑族留出资格检查，再576行S1；M5唯一主候选，打乱配对、普通异常增强一致性、正常不变性和去尾部控制用于撤销错误归因。正常训练用途变化显式披露，阈值50图独立；尚无新实现/GPU/训练/分数。精确生成器、缓存与训练协议仍须在执行前冻结；S0/S1失败即停，S2/S3条件性后置。旧实验与报告不变。

## 2026-10-23 · D048：RDR固定八臂完成，停止当前版本

用户授权正常检查后完整六类三seed八臂及GPU，随后明确要求增大batch。最终576行主结果与90行细节定位完成，数值/来源复核通过。clean FP57→47、FN367→411、AUROC96.025→95.004%；R4独立NN在四条件FP/FN均优于R6。R6细节Pixel AP5.213%，自差分/打乱/source中心对照不支持预期贡献，故撤销当前固定对应有效性主张。按门槛NO_GO停止，不运行S2新扰动/S3预留384正常审计，不事后改选控制臂为成功方法。

batch8/chunk2048的144正常配置逐值一致，原143与恢复0分别保存；诊断字段冲突修复只影响补充统计序列化，原失败版本/日志保留。部署p95为同负载A的1.252倍，新增6148次encoder forward、训练0。完整结论见[RUN_CONCLUSION](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md)，复现见[P3_RDR_REPRODUCTION](P3_RDR_REPRODUCTION.md)。旧结果/报告/写作/Overleaf保持。

## 2026-10-23 · D047：新假设是参考条件细节响应，尚未运行

见[P3_REFERENCE_DETAIL_RESPONSE_PLAN](P3_REFERENCE_DETAIL_RESPONSE_PLAN.md)。A提供空间检出证据，RHPM提供适配压低误报但损害召回的反证；不继续光度/trim微调。HLGFA、CPR及DID等先例限制创新边界；候选核心为固定正常对应的细节响应差，而非“高低分辨率/二阶差分首次”。八臂将分辨率、单图响应、对应锁定及正常统计分离；若简单控制同样好就撤销复杂贡献。本轮仅研究与设计，不启动后续实验。

## 2026-10-23 · D046：RHPM固定九臂完成并停止

用户授权完整实现及GPU执行。六类K4三seed、九臂、四条件648行和全部必要核验完成，见[结果与停止决定](../research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md)。clean FP57→49/FN367→377，bright FP70→43/FN399→447；亮光排序/定位有条件收益，但召回下降。区域留出相对共享三条件平均Recall仅+0.019pp，未通过预定机制门槛，撤销当前区域留出贡献主张。C7未优于等秩随机投影，不声称光照解耦成立。按S1 NO_GO停止，S2/S3不运行；不扩大参数或事后换臂。CPU调度2→4worker恢复保留原日志，分数/阈值/科学源码无变化。全套结果已核验，课程报告整合/提交另行处理。

# 当前决策记录

## D045：不将已有有界匹配包装成创新；设计区域留出光度选择（2026-10-23）

用户：“那你先查一下有没有人做过类似的方法，明确我们真正的创新点，再把具体方法和消融实验方案设计出来。”本轮仅研究与设计。主来源核读证实tangent distance已有变换系数范围约束、FastRecon/FastRef已有分布约束query适配、NFAD已有正常配对扰动子空间和空间选择性保留。因此撤回将此前有界最小残差公式或正常扰动投影视为原创的可能表述，不将“反事实”当因果识别。

保留待证伪候选RHPM：K4每source的七档曝光族，四象限外trim75%选择共享状态，区域内评分；不能让被评分patch逐点挑最优状态。DINO全局attention仍存在，区域外距离拟合不等于信息独立。固定九臂对照区分bank扩充、共享选择、区域留出、稳健损失、范围与子空间；C7只为简化投影控制，非NFAD完整复现。若完整法不胜全图共享，则撤销区域留出贡献，不另选臂改名。

具体公式、同50fit/50threshold、每臂clean阈值重校准、648主配置、71source/最多4544参考view编码、条件性新扰动/384正常审计、误报漏检/定位/成本门槛见[P3_REGION_HELDOUT_MATCHING_PLAN](P3_REGION_HELDOUT_MATCHING_PLAN.md)。查重与版本/阅读范围见[研究记录](../research/outputs/literature_review/p3_novelty_20261023.md)。状态RESEARCH_COMPLETE / DESIGN_ONLY / NOT_RUN；无新实现、训练、GPU或性能结果。旧源码/回执/结果、report/、写作与Overleaf均未修改。

## D044：开放A–F之外的机制筛选（2026-10-23）

用户要求继续寻找更好的方向，不局限既有六方向。本轮完成主来源检索、代码可用性核查与本地失败证据复核，见[新方向研究](../research/outputs/literature_review/beyond_af_20261023.md)。当前为RESEARCH_COMPLETE / EXPERIMENTS_NOT_RUN；没有新GPU、模型、评分或训练。建议先检验正常子空间/局部统计几何及正常光照变化解耦；FastRef有实现前置，Dinomaly2正常重建为较高成本独立备选。原始RGB细节、中间层、reference代表性与组件关系另列。重新开放主线选择，A保留强对照，未宣称任何新方向胜过A或AD-P。

## 2026-10-22 · D043：授权执行A–F六类三个seed有限矩阵

用户明确：“按这个方案开始跑A-F，可以使用GPU，先完成六类三个seed的有限筛选，重点比较鲁棒性、误报漏检和成本，跑完再决定深入哪个方向。” 执行细化与固定预算见[P3_AF_EXECUTION](P3_AF_EXECUTION.md)，协议/代码/输入先冻结，新目录course_p3_af_v1。只训练C的24705参数head，foundation冻结；不扩K/normal池/模型，不因为中途结果追加候选或只留D。

预测流水线已exit0：18 banks、54head、13320个seed×image×condition raw记录，预测/合成阶段8880次新DINO、2880次新AC image forward；全部scalar分数和正常阈值先冻结，再统一评价真实GT。7项必要检查通过，原图/旧缓存审计、1631 RGB逐像素比较与600 GT哈希通过。当前72组CPU评价、成本与独立复核/案例还在收尾，未形成最终方向决定；后续状态见TASKPLAN和新完成回执。

共享GPU不终止其他项目，计时的并发进程记录保留。12份固定synthetic例已视觉检查，部分PCA proxy包含背景/边界；作为生成器限制记录，不据此中途改图/阈值/参数。旧D027/D035/D037/D040/D041结果和工程门槛保持，课程目标澄清不改判旧失败。

### D043完成（2026-10-23）

六方向固定矩阵已完成，预测/后处理exit0；72项×21臂共1512组主指标、另72组预定AD-B2强对照、576拒判、7项必要检查、32760旧分数/13320 raw/53280派生方程及2016 FAISS点复算通过，六类AC oracle误差0；31个独立地图配置精度检查后使用全量exact。24案例/22原图与12 synthetic实际agent视觉查看，GT可见性审计没有发现整图异常完全裁出；所有结果仍是已暴露development。

优先深入A，原因是其相对原生AD Recall+6.11pp、Pixel AP+4.46pp、FP/FN82/375→63/265，并改善原始小GT命中和联合TP；但相对更强AD-P是FP57→63、FN367→265，且bright FPR16.37%高于AD-P6.19%，加上约双倍延迟/3.25倍bank，不能称完整控误报目标通过或推荐直接替换。D保持较稳分类误报，E25以75%bank压缩近似保留精度，F以明确coverage代价降低accepted风险；B/C分别保留召回损失或有限收益/生成位置限制。完整优先级与停止状态见[RUN_CONCLUSION](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)。本轮结束，不自动执行后续A组合、额外normal、12类或发布提交。

## 2026-10-22 · D042：回核课程目标，先覆盖A–F再定深入主线

用户要求A–F都尝试再看效果，并核对报告要求是提分还是鲁棒性。原任务书全文/SHA及p.2/4/5视觉回核完成，SHA为 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`。Part 3原题为Robustness & Reliable Decisions；要求具体失败模式与至少一项有依据的改进，主指标未提高时须受控消融/失败案例。image/pixel指标、实际FPR、seed与效率仍必报；课程没有规定本项目旧工程门槛中的增幅或12/16通过数。

当前转为[六方向有限筛选](P3_AF_SCREENING_PLAN.md)：A双侧多尺度、B前景bank过滤、C synthetic轻量head、D既有融合的固定扰动评价、E coreset压缩、F OK/UNCERTAIN/NG。六类K4三seed、相同normal预算、clean与光照/平移、保留异常检测/定位及成本共同评价。D不再预定为最终主线，D041扩量校准延后保留。A–F全部尝试来自用户当前研究范围，不伪称任务书强制六项全做。

本轮为要求回核与设计完成，新实验/forward/训练/GPU尚未运行。后续先冻结精确执行协议与数据/缓存/几何前置；C只训练轻量head，全部backbone冻结。旧D027/D035/D037/D040/D041原件与预设失败判定保持，不能借目标澄清事后降低旧门槛或改称成功，也不以旧相近pilot替代未跑方向。report/写作/Overleaf及公开/提交状态保持。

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

## 2026-10-21 · D026：收敛为 AnomalyDINO 最小验证，修正机制与对照

用户授权：“按你说的把方案改一下，先做 AnomalyDINO 的最小验证，把这些问题和对照补进文档，暂时不跑 GPU。”本轮仅文档与静态来源核查，不实现或执行验证。

D026取代D025的双开发宿主、A0–A5与native不可分即GO；更早双宿主/LOO/L2/L3顺序仅保留历史。主问题收窄为LR-H06：粗特征仍有可利用差异时，RGB引导的query特征重分配能否改善小缺陷定位与成本折中。native score不能定位信息丢失层，作者开放方向也不保证我们介入位置有效；不预设恢复消失信息。

首轮固定AD K4/seed17和四类既有开发/校准ID，reference bank保持原生、query-only ×2。五臂为M0 native、M1 bilinear-query、M2 AnyUp-query、M3与M2完全同W的score-map refinement、M4短边672原版高分辨率。固定RGB几何/normalization、特征上采样后L2归一化、native mask投影和末端σ4；记录top1%网格/取整、原图GT覆盖和NOT_COVERED。M4是端到端强控制，bank/mask等差异披露，不冒充单变量同缓存消融。

同W控制用于判断是否真需要介入feature层；不能换成另一种guided filter。优先核对官方AnyUp paper checkpoint及原版attention，不自动切其他权重/上采样器或倍率。静态固定源码与6条观察见feature_upsampling_review.json（UP-C01–06）；bank扩张风险、弱score多重解释与O(Nq Nb D)成本仅作假设/推导（UP-H01–04）。代码仓LICENSE/权重URL已找到，不等于已下载、验哈希或核清全部权重/依赖许可；不增加22篇全文阅读计数。

E0a仅AD，不含AC/LOO；E1只定位阶段，不以若干组件不可分证明机制，E2完成预注册五臂。E1+E2在未来E0a缓存及一致性就绪后合计≤3工作日；到期不足则BLOCKED/INCONCLUSIVE，不扩大样本/对照。以定位主指标、Pixel AP、正常FP/召回和成本联合判断GO_AD/PIVOT_MAP/NO_GO；M3已解释收益则降低feature层必要性主张。

只有AD初步有效后才考虑bank的2×2及同容量消融；冻结规则后再考虑AC迁移。AC实际配置为518输入/[24]，336px是权重名；不将其DPAM特征兼容性或global image head改善视为已知。shift-stitch、×4、其他上采样器、LOO/strict-K阈值和L2/L3暂缓。全量E0与Part 1仍为独立课程工作，不阻塞或由本最小验证自动启动。

同步direction_selection、TASKPLAN、README、CODEX_START、AGENTS、RESEARCH_SCOPE及当前产物入口，收窄证据台账LR-H06。保留报告、归档与旧CPU/资产回执。所有效果NOT_RUN；未真实forward、未启动/排队GPU、未下载权重、未训练或解码confirmation。后续执行仍等待用户新命令。

## 2026-10-21 · D027：用户授权在 HPC 运行 AD 开发集最小验证

用户新命令：“你去hpc跑一下gpu看看吧”。本命令覆盖D026中“暂不跑GPU/不实现接线”的阶段边界，允许完成必要接线、核验公开AnyUp权重、建立隔离环境，并执行已定M0–M4；不要求用户重复批准同一范围。仍不训练、不跑AC/全量E0/LOO，不触碰confirmation或现有DDQ/其他作业。

HPC隔离根为`/hpc2ssd/JH_DATA/spooler/aiaa4220_015/aiaa3201-ad-minimal`，SSH别名hpc-diag-long。新建Python3.11/PyTorch2.5.1 CUDA12.1环境以满足AnyUp原生API，不修改共享DDQ环境、不替换RMSNorm或改第三方源码。只上传已冻结的开发资产与对应源码，传输包SHA256为`bc9f7e4079d82be21789d2d66b2362bc10badf0c9192deed1fa8dbf6b680935e`；后续自有runner修订另记源码哈希。

首轮单张A800、Slurm分配、30分钟上限；DINO最多720图像forward（预期704），AnyUp最多230次（预期224），内部推理wallclock上限1500秒。debug分区当时受root账户MaxJobsPerAccount限制；常规A40申请13249471因Priority且无启动预测，连同依赖评估13249472在运行前撤回。改用可申请的emergency_gpu/QOS同名、单张A800（13249485，CPU评估13249486）；只根据队列调整硬件，看GT前五臂固定，不更改配额或既有作业。CPU指标评估独立afterok依赖作业，避免评估时继续占用GPU。

实现新增独立ad_upsampling模块及run/analyze入口，原有pinned代码和资产回执不变。M3使用M2同一次attention；合成checkpoint/桥检查输出变化0，四项CPU不变量检查通过，向量化exact tied-score指标在合成有ties/连续分数上与旧评估器一致。AnyUp paper checkpoint来自作者release，3540612字节，SHA256 `9d035c0f27114a6f32bdd3d8ed93b6cd39dad4b8f8bf94e69fddbfbf022901b2`；CC BY 4.0项目许可记录于固定源码。

实现按每类首图通过原生数值smoke后，对冻结全部开发/校准范围一次性导出五臂；E1覆盖/mask诊断与E2收益归因在全部评分后CPU统一进行，不根据GT挑图或更改方法。

正式推理前核对原生分数/图与官方FAISS/末端处理的数值误差，每类首张图容差2e-5；每张检查W行和、非负与特征重建。候选、指标及分辨率看GT前固定。高分辨率控制不预称成本匹配；首轮像素指标仅点估计，像素bootstrap尚未计算，不能宣称显著性或通用收益。实时作业号、环境、完成/失败、指标与核验回执放入research/outputs/ad_upsampling_d027/；未有完成回执前不得标实验成功。

## 2026-10-21 · D028：D027完成，当前M2接法开发集NO_GO

证据为OUR_EXPERIMENT，技术执行/文件核验VERIFIED；效果只限本次四类、K4/seed17开发pilot，像素bootstrap未计算，不是独立确认或全VisA结论。详见[完整结果](../research/outputs/ad_upsampling_d027/README.md)与verification_receipt.json。

GPU 13249485与CPU 13249486均COMPLETED/0:0；单张A800分配11分31秒，CPU评估3分3秒。704 DINO +224 AnyUp forward，1120评分记录；训练0、confirmation解码0。四类官方路径数值检查和224次同W重建均通过，主结果JSON已与远端SHA256比对。

M2的macro AUPRO@5%由M0 88.11%降至75.00%，四类均下降；image AUROC由91.15%降至82.81%。Pixel AP由32.05%升至32.92%，不足以抵消主指标/读出损害；FP由2/48至3/48，TP由30/48至23/48。固定原生bank已核验，不能把本轮下降归因为bank扩张；M1也下降，尚不能分清feature混合/normalize/度量或AnyUp权重的各自贡献。

M3的Pixel AP为38.76%，AUPRO@5%为88.05%（与M0点估计接近），但image AUROC为87.33%、FP3/48、TP29/48；只有定位取舍，未支持整体收益或部署。M4 image AUROC92.53%、TP34/48，但FP6/48，AUPRO@5%86.89%，同样非无条件胜者。成本为首次带检查的原型时序，未预匹配且显存含共同驻留项，不据此宣称效率优势。

本轮结论：NO_GO_CURRENT_M2_ON_FROZEN_DEVELOPMENT_SUBSET。停止扩展当前AnyUp query-only接法，不自动启动AC迁移、bank扩张、其他倍率/上采样器、全量E0或新GPU作业。M3保留为定位线索，不自动改成新主线。LR-H06不升级为成立，也不把单次负结果推广为所有特征上采样无效。原有报告/归档/CPU准备回执保持原样。

## 不变的约束

D027授权范围外的GPU任务仍等新命令；不训练、不补训缺失投影、不扩大或解码confirmation。

## 2026-10-21 · D029：纠正整体范围，继续跨模型共同诊断

用户澄清：“我们现在不是做全部模型的共同诊断吗”。D026的“先做AnomalyDINO最小验证”仅指定首个pilot，不是把整体研究改成AD单模型项目。此前将AC仅列为AD有效后的冻结迁移，混淆了原生诊断与插件迁移，收窄过度；此依赖只适用于插件迁移，不适用于其他模型原生诊断。D029覆盖当前入口中把AD最小验证等同整体目标的表述；D026–D028实验记录和负结果保留。

整体顺序改正为：各模型原生路径诊断→同样本/原图component/阶段比较→区分共享与特有失败→受控干预和通用改进检验。已有接口覆盖AD、AC、ReMP；历史扩展候选与22篇综述不自动等于已准备的运行池，具体状态见[共同诊断计划](COMMON_DIAGNOSIS.md)。AD四类单seed输出已完成；AC真实推理NOT_RUN；本次本地核对AC权重文件存在，ReMP约定任务权重文件仍缺失，其完整推理保持BLOCKED。缺权重不阻塞其他可运行模型，也不自行补训。

D028的NO_GO仅约束当前AD的M2接法，不能推出所有模型共享该失败、所有特征上采样无效或整体诊断结束。本次更新任务范围和依赖，没有启动新GPU作业、修改已有回执/报告、训练或解码confirmation。
不自动导出本地报告 PDF，不修改 Overleaf，不提交 Canvas/arXiv，不改仓库可见性/账号/权限，不 force push。

## 未决事项

候选的具体形式、共享机制是否存在、简单控制是否足够、最终比较模型/额外预算、硬件、deadline、许可证。
主备优先级已建议；所有效果与新颖性仍未验证，全部模型效果 NOT_RUN。

历史 D001–D017 和原写作决定见 [归档决策](../research/archive/20261021-before-course-review/docs/DECISIONS.md)。

## 2026-10-22 · D030：整合远端必做优先计划与已有实验

用户：“先整合吧……可以开始先完成我们报告要求里面必须要完成的内容……先和我说……p1和p2是什么”。先回核任务书，再以课程Part 1/2优先顺序整合计划；本次不将“先解释要求”扩大成立即启动所有训练和正式评估。

源提交：origin/main e46d1685ffc3f65456f687cf996ee1b4233f47a1（该分支标D006，与研究分支决策编号分开）。远端计划从7bbeea5分叉；不是在研究分支最新成果之上修改。先备份未提交文件并本地checkpoint，再合并，保留全部已有源码/结果/综述及99项受保护文件。

采纳：必做Part 1配准差分/normal-only AE、统一评估、Part 2 AD六类×四shot×三随机参考及AC对照；约11/11 Gate P3依据实际基线选扩展。远端时间表原文另存docs/REMOTE_REQUIRED_PLAN_20261022.md；日期尚未本次独立回核LMS。

纠正：保留本地D027四类单seed实际结果，不称“无代码/无任何实验”；新服务器有一张A6000 48GB，不能再按“只有CPU”排任务。PDF哈希和类别键已有核验，R02不重复TODO。历史p1_cpu_prep是阶段名，不是课程Part 1经典方法实现。

原件本次全文提取并视觉查看pp.3–5，SHA与旧记录一致。课程允许替代roadmap，但当前选原推荐路线；AC在原件叫Zero-Shot Alternative，本组计划纳入，不能冒充原件独立强制评分条款。既有四类开发不等于课程六类；新manifest不覆盖旧数据分区或将开发图重标为独立确认。

当前完成计划整合/原件核查；尚无新服务器模型环境、六类正式结果、AE训练或新GPU运行。本次未改报告/历史pins/归档，也未解码confirmation、同步Overleaf或提交/公开任何内容。详见docs/REQUIRED_P1_P2.md和TASKPLAN.md。

## 2026-10-22 · D031：用户授权持续完成新服务器P1/P2与阶段推送

目标原文：“在前面给的服务器上完成p1和2的所有内容并达到可以写进报告的标准 适时进行推送”。覆盖原有pilot以外的必要GPU推理、normal-only紧凑AE训练、六类数据与公开既定权重部署、完整评估/图表和当前分支推送。Part3、ReMP补训、发布/提交仍不属于此目标。

冻结新六类协议与manifest：官方1cls.csv，训练/正常验证/正常校准/测试分离；每类100校准+64验证；AE训练总2261，测试960。AD四shot×三seed，random reference嵌套无放回，主轨统一448square；另保留官方AD短边448与AC518原生轨，禁止混称同分辨率。P1固定4正常模板和normal-onlyAE，正常验证MSE选checkpoint，测试标签不调参；AC披露辅助异常训练及独立global head，校准100图作为额外预算轨。

目标包括完整课程官方测试评估所需图片/mask读取，旧confirmation文件仍受保护，旧开发sample保持已暴露身份；含它们的课程benchmark不可作为Part3独立确认。阈值finite-sample normal order statistic，FPR带Wilson区间；主图像指标精确，像素使用65536-bin streaming并与131072-bin核对（差异>0.001必须进一步审查），不冒充exact。三随机reference报告sample std。

环境安装在用户目录，失败记录：系统venv缺ensurepip；初选uv旧版本无3.11.17资产，采用官方Python3.11.14 standalone；服务器外网慢，改传本地缓存并验SHA。旧报告、归档、pins和D027结果保留。本决策是授权与协议记录，不是实验效果或完成证明。

## 2026-10-22 · D032：全配置评分完成，保留固定敏感性与未完成验收

服务器pipeline已完成模板/no-alignment六类、AD两轨全部K/seed、AC common448/native518与六类AE训练/预测。所有AE达到预定150 epoch cap，按normal-val MSE选checkpoint，累计训练wall1079.67秒；不以达到上限宣称收敛，也不根据测试表现追加训练。AC两轨六类同encoded-tensor评分核对最大误差0，AD两轨逐类FAISS一致性回执保留。正式全量CPU指标仍运行，隔离成本、exact pixel子集核对、20例视觉审查和REPORT_READY未完成；本条不是完成声明。

固定48正常图合成敏感性：ECC的clean/translation FPR均2/48，无配准从3/48升至14/48；dim/bright时ECC26/48和21/48，AE40/48和42/48。只能解释此固定合成扰动，不是自然分布泛化或Part3独立验证。所有clean-normal阈值和模型固定。图经实际视觉检查；REPORT_METHODS记录预算、训练上限、原生/共同输入和指标近似边界。旧报告及99项保护哈希本次复核不变；10个课程实现测试通过，文献/旧资产来源校验通过。

## 2026-10-22 · D033：P1/P2六类全部完成至可写报告

实际完成29全数据配置/174类别配置，AD common/native每档三随机reference、AC双轨、模板ECC/no-align与六类normal-only AE。全部image/pixel指标、mean±SD、效率78类别配置624计时query、576条固定光照/位移诊断及20例逐例视觉审阅已齐全。结果入口REPORT_READY.md/REPORT_METHODS.md/RESULT_INTERPRETATION.md，逐项证据REQUIREMENTS_AUDIT.md。

全量45240预测与数组身份/哈希、normal-only阈值、独立image指标重算、macro aggregation和28080次嵌套bank图/score不增检查通过；image误差0、monotonic violation0。像素42个exact子集误差最大0.0002380574，主65536-bin与131072-bin敏感性均通过。报告审计在90510个base输入stat不变时复用已成功的全量内容审计，另核对CSV/表/成本/20例与原记录及最终PNG哈希；不是省略第一次全量核对。旧报告及99项保护哈希、旧D027与来源审计保持。最后跨机器SHA与Git推送见completion_receipt.json。

主要结果：共同448 AD K4 I-AUROC95.58±1.06%、P-AP48.59±0.42%、PRO@.30=95.62±0.10%；AC89.13%/31.26%/90.36%；AE84.86%/9.68%/63.00%；ECC69.53%/17.01%/46.12%。保留不同预算、150 epoch cap、native几何/平滑差异、实际FPR、GT364/2078区域缩放消失及48已暴露/912旧reserved身份边界。P1/P2完成不等于Part3、ReMP推理/共享因果机制、整篇报告/公开/提交完成；不自动启动下一轮GPU。

## 2026-10-22 · D034：依据P1/P2结果设计P3读出改进

用户：“根据p12结果设计P3的改进方案”。本轮完成方案设计和已有portable CSV的CPU交叉重聚合，不解释为候选执行或GPU命令。详见[P3_IMPROVEMENT_PLAN](P3_IMPROVEMENT_PLAN.md)。

同图统计：AC218个image FN中125个local-positive，其中113个至少触及一个原始GT区域；13个image TN也local-positive。raw OR使Recall63.67→84.50%，但macro FPR5.33→8.78%；它是未重新校准的事后逻辑计算，不是候选效果。AD K4三seed也有15/44/23个FN且local-positive/GT-hit；P1对应信号更少。来源SHA、逐类数据、正常划分设计见research/outputs/p3_design_20261022/。

建议主候选固定原生score与final map，使用50正常fit对global/local-max做median/IQR标准化，取max融合；另50正常threshold按第49顺位校准。native、map-max、top1%、平均融合为强简单控制，全部同阈值预算；旧100正常阈值结果原样保留仅作context。AC主验证、AD全K/seed和AE/ECC检验边界；公式冻结后各宿主重新拟合正常统计，不宣称同参数数值或未见图片确认。预算为K+100（AC也使用target-normal adaptation），不冒充strict-K/zero-shot ranking。

P3目标是在控制实际FPR的同时改善image recall，map保持不变，不能声称pixel定位改善。若简单局部读出已足够或仅AC获益，按实际边界报告；不扩大为通用新算法结论。旧AnyUp负结果保留。ECC光照归一化残差为独立备选，需要保留颜色缺陷召回与clean性能，不自动运行。现有960图全部属于P3开发证据，不重新分割包装成独立测试。

本轮未改旧P1/P2协议/结果、report/写作、历史pins或Overleaf；无候选分数、模型forward、训练、GPU、发布/提交。方法实现与效果状态均NOT_RUN。

## 2026-10-22 · D035：授权P3首轮缓存消融实现与执行

用户要求按方案实现P3，先用现有缓存跑AC和AD K4三个seed消融，观察控制误报下的漏检变化。覆盖normal-only拟合/校准、CPU缓存核验/读出、六类固定臂、成对bootstrap/案例与成本；本轮限定四配置，不自动迁移P1或其他K、备选、GPU、新训练或独立confirmation。D034设计原件保持，执行协议独立绑定源文件SHA；100正常分成50 fit/50 threshold，原生100阈值仅作context。候选test结果不选择超参，全部960图片维持development身份。

### D035执行结果：完整固定消融，保留未通过门槛

6240缓存map内容哈希、12480源文件stat不变通过；先冻结score，再进行四配置×六类×六臂评价。5个针对性测试通过；独立Python分位数/公式复算37440个分数与决策、144类别臂sklearn指标，最大score误差0。2000次同图跨arm/seed配对bootstrap完成。无新forward/训练/GPU，旧P1/P2与D027/报告受保护。

OUR_EXPERIMENT：相同50-normal阈值预算下，AC B1→P I-AUROC89.13→92.63%、Recall57.50→74.00%、FPR2.17→3.33%；救回128FN但丢失29TP，新增8FP但消除5FP。Recall差CI[12.67,20.34]pp，FPR差CI[−1.11,3.39]pp；预设FPR增加≤1pp未通过，chewinggum/fryum各增加6pp。相对local-max B2，P少1pp宏FPR同时少1.67pp Recall，是明确取舍。

AD三seed平均B1→P FPR7.91→5.41%、Recall79.17→79.61%、I-AUROC95.58→96.02%；Recall差CI[−0.94,1.95]pp，不宣称可靠减少漏检。单seed Recall变化−0.33/+0.33/+1.33pp全部保留。平均融合B4及top1%/local-max控制均保留，不事后替换主候选。旧100-normal阈值B0仅context，不能把校准划分变化算作方法贡献；所有指标仍是development evidence。当前首轮实验完成，但P3迁移/整篇报告/发布未完成，不自动扩到其他K、P1或备选。

## 2026-10-22 · D036：推送P3首轮，设计正常热点校正

用户：“你先把我们刚刚完成的内容更新上远端 然后制定下一步可以改善的计划”。先重新通过37,440个score/decision及144行指标独立复算、5个测试和完成回执SHA，再将43个相关源码/设计/结果/交接文件推送到私人仓库work/required-p1-p2：1902ece5a851c4008acdbdf6a59588a228c2f4dd。保留标准CSV的CRLF及所有冻结哈希；旧报告、写作、原始数据/权重不纳入本次提交。

新设计docs/P3_NEXT_STEP_PLAN.md：固定16个normal 50/50划分只作校准敏感性诊断，不选最好split；唯一主候选H用50张fit正常地图的逐位置median/IQR及共享尺度下限校正local响应，再沿用原max融合与独立50-normal阈值。新增简单对照C只减正常位置median，其余原控制完整保留。主划分不变，另外固定4个空间划分作image敏感性；不按类/seed搜索参数。

AC以H相对P提升AUROC至少0.5pp且Recall不降/FPR不升为新目标，并保留原相对B1门槛与逐类误报检查；Pixel AP/AUPRO单独判断，AD三seed只支持实测达到的迁移范围。负值派生图必须使用正确数值范围评价，原图不改、整图决策不用于gate地图。全部960test已暴露；64 validation normals没有AC/AD现成缓存，不假称独立确认或零成本验证。

本次仅提交/同步完成成果与制定计划，新候选实现和实验均NOT_RUN，不启动训练、GPU、其他K/P1迁移或报告提交。

## 2026-10-22 · D037：用户授权执行正常热点校正

用户：“开始下一步吧可以使用gpu”。执行D036有上限的固定矩阵，GPU使用获准但现有缓存足以实现，不新增模型forward/训练。服务器初始有372GB空闲磁盘、约29GB可用内存；检测到另一项目正在预检，当前采用两CPU worker且CUDA_VISIBLE_DEVICES为空，避免争用设备。该状态只说明本轮启动检查，不代表长期设备空闲。

实现独立p3_hotspot模块、评分/流程/整图/像素评价脚本及独立空间与portable核验脚本，不修改旧冻结源码或报告。50-normal空间median/IQR、共享分母下限、C/H、scalar fit、50-normal第49顺位均按D036；主派生图使用float64，不裁负值或>1数值，原始缓存只读。原六臂逐值复现、双bins和exact像素子集是必须的数值核查。

服务器18项测试通过（旧readout5+hotspot8+pixel5），流程PID650615，日志runs/course_p3_hotspot_v1/。16个scalar划分已完成冻结和评价，空间主矩阵执行中。此条为授权/启动记录，不预报效果或工程目标通过；完整结论待固定矩阵、独立复算、案例复核及源保护检查完成。

### D037完成：H/C整图改进NO_GO，保留C的有限定位收益

固定16个scalar划分和主+4个空间划分全部完成。AC P→C I-AUROC92.63→93.19%、macro FPR3.33→3.00%、Recall74.00→73.33%；FP总数仍12，救回4FN但丢失8TP，FN156→160。C的macro误报下降来自类别分布变化，不可写成总FP减少。AC H Recall55.83%、FPR4.33%，救回12FN但丢失121TP；Recall差−18.17pp，条件95%区间[−21.33,−15.00]pp。AD均值C/H相对P Recall−2.33/−13.72pp，均为可信召回损失，三seed明细保留。

AC C/H主划分均未过完整门槛；四辅助划分C仅1个通过，H为0。原标量P的16划分AC macro三指标通过13/16，加入逐类误报退化约束后6/16；原校准下误报结论不能被单一划分夸大。重复划分不作为独立重复。

AC M/C/H Pixel AP31.26/32.27/27.21%、AUPRO@.05 72.70/73.74/65.79%；C达到原数值定位门槛，但Pixel AUROC及AUPRO@.30退化，≤196等效像素小区域任意命中57.42→56.15%，没有无损定位证据。AD平均C的AP小增0.36pp而AUPRO@.05下降3.22pp；H的AP48.59→17.49%、AUPRO@.05 81.64→43.68%。H部分正常位置IQR和共享下限为0，只剩epsilon，造成极端尺度；该观察支持失败诊断，不把低背景FPR单独算成功。

数值核验：18项测试通过；独立复算848640项scalar score/decision、3624阈值、960空间+2304稳定性类别臂指标；主6240对派生地图约25.05亿像素值和120个fit逐元素误差0。原B0–P 37440个分数决策精确复现。AD H的9个类别行均匀分桶误差超0.001，原流程如实停止；独立精度协议将这9行全图全像素exact排序，另外63行保留已验证histogram。原失败行、子集误差、source/derived/score/fit均保留，没有修改方法或放宽容差。精度修复仅完成评价。

63个固定案例在12页中实际agent视觉复查，逐图观察与GT/coverage/决策对应，未把独立色条下暗色视为无响应。费用为共享CPU warm读出p95约0.85–0.87ms，主派生缓存18.66GiB；无新forward/训练/GPU。按D036停止规则结束固定实验，不自动追加参数、K、P1或训练。完整结果、命令和来源/跨机器/保护回执见course_p3_hotspot_v1与P3_HOTSPOT_REPRODUCTION.md；当前是development evidence，不更新旧报告/写作/Overleaf或宣称独立确认。
