# Repository instructions

## D050：DPM执行授权（2026-10-23）

用户授权实现D049，使用GPU先完成正常/未见合成S0，通过后六类三seed八臂，达标后新扰动及384正常审计；允许使用全部空闲显存。独立course_p3_dpm_v1，先冻结实现、normal来源/生成器和固定步数，不能读取真实test选参数。40训练+10源留出属于原50fit的用途调整，另50threshold独立。S0失败即停止后续阶段，但完整报告S0所有预定配置；不把未运行的真实八臂报告为完成。旧结果、report/、writing保持。已完成实现、7项测试、输入与批量特征核验、合成案例查看，S0六学习臂固定1000步训练进行中；真实八臂尚未运行。

## D048：RDR执行授权（2026-10-23）

用户已授权实现D047、GPU正常样本检查、六类三seed八臂完整消融，达标后S2/S3。新目录course_p3_rdr_v1，先正常检查和源码冻结再真实评价，旧结果/报告/写作不改。坚持完整矩阵、固定预算及机制控制；不因运行中提前结束。

### D048完成与停止

六类三seed八臂四条件576主行、90细节行与独立核验、成本、24案例完成，最终COMPLETE_VERIFIED / NO_GO。clean FP57→47但FN367→411，锁定对应劣于独立NN；不支持当前RDR机制贡献。用户授权batch8/chunk2048后正常逐值一致，原143/恢复0留档；诊断字段名冲突修复留存原失败记录，不改冻结分数。S2/S3未运行，不自动调参或把R2/R4控制改名主方法。最新结果和回执在course_p3_rdr_v1，后续不能以设计文件的历史NOT_RUN否认已完成实验。

## D046：RHPM执行授权（2026-10-23）

用户已授权实现RHPM、使用GPU并直接完成六类三个seed的九臂消融；达标后继续新扰动和384正常误报审计。以docs/P3_REGION_HELDOUT_MATCHING_PLAN.md为冻结设计，新增p3_rhpm_v1源码/输出，不覆写旧D035–D043。先输入与identity检查，全部分数冻结后评价GT。不能因暂未实现或正在运行提前结束为已完成；完成九臂后按预设门槛决定S2/S3，不扩大参数搜索，不干扰其他GPU任务。

### D046完成与停止（2026-10-23）

九臂648行指标、24案例与全部独立核验完成；输出course_p3_rhpm_v1，最终状态COMPLETE_VERIFIED / NO_GO。clean降低8次FP但增加10次FN，bright降低27次FP但增加48次FN；区域留出没有超过整图共享。S2/S3依原门槛未运行，不能继续自动扩大范围、调参或选择另一个臂。详细结论和回执见输出README/RUN_CONCLUSION/completion_receipt；旧冻结结果及写作不变。CPU评价因资源充裕从2worker恢复到4worker，原exit143与恢复exit0分别保留，不当作算法失败或隐藏重试。

## D045：方法查重与区域留出光度匹配设计（2026-10-23）

用户本轮要求查相似方法、明确创新并设计具体方法/消融。查重见research/outputs/literature_review/p3_novelty_20261023.md；具体方案docs/P3_REGION_HELDOUT_MATCHING_PLAN.md。原有界最小变换距离及正常扰动子空间均有先例，不宣称首创。候选RHPM为每参考来源的有限光度状态、区域外选择与区域内评分；仍为DESIGN_ONLY/NOT_RUN，没有新实现/GPU任务。后续授权执行须使用新输出，固定九臂、六类三seed、同50fit/50threshold，不能把区域排除说成DINO特征独立，不能把简化投影控制冒充NFAD复现。D043及更早冻结源码/结果、report/和写作不变。

## D044：开放A–F之外的机制筛选（2026-10-23）

用户要求继续寻找更好的方向，不局限既有六方向。本轮完成主来源检索、代码可用性核查与本地失败证据复核，见[新方向研究](research/outputs/literature_review/beyond_af_20261023.md)。当前为RESEARCH_COMPLETE / EXPERIMENTS_NOT_RUN；没有新GPU、模型、评分或训练。建议先检验正常子空间/局部统计几何及正常光照变化解耦；FastRef有实现前置，Dinomaly2正常重建为较高成本独立备选。原始RGB细节、中间层、reference代表性与组件关系另列。重新开放主线选择，A保留强对照，未宣称任何新方向胜过A或AD-P。

## 最新执行授权：D043（2026-10-22）

用户明确要求按D042开始A–F，允许GPU，先完成六类三个seed有限筛选，比较鲁棒性、误报漏检与成本，跑完再决定深入方向。执行细化见docs/P3_AF_EXECUTION.md；新输出course_p3_af_v1、runs/course_p3_af_v1。允许固定矩阵所需新DINO/AC forward、正常reference的合成缺陷及冻结DINO上的轻量head训练；不训练foundation、不扩K/normal池/模型/方向参数，不因中途结果提前只留一个方向。先冻结精确源码/协议、核验输入，再统一导出分数后评价真实GT。实时GPU占用/并发计时与共享feature成本须披露，不能影响或终止别的任务。旧D027–D041源码/产物/报告原样保持；当前状态以TASKPLAN的D043与新回执为准。

### D043完成与后续范围（2026-10-23）

六类三seed四条件A–F固定矩阵已完成，完整结果research/outputs/course_p3_af_v1/README.md、方向判断RUN_CONCLUSION.md、复现docs/P3_AF_REPRODUCTION.md。1512组指标/576拒判、7项检查、数值/原件/可见性审计、实测成本及24案例视觉复查通过；原有结果不变。下一轮研究优先A，但其相对AD-P仍有FP与亮光误报代价，不能宣称可直接替换或旧严格门槛通过。D/F作为可靠决策控制，E作为成本控制；组合/进一步实验尚未运行。本轮到固定矩阵结束，不自动扩12类、384正常审计、normal预算或foundation训练，不自动公开/提交。已有AF输出不得直接覆写；核验/重跑先读复现说明。

## 最新范围：D042（2026-10-22）

用户要求A–F都有限尝试再比较效果，并回核课程目标。当前以docs/P3_AF_SCREENING_PLAN.md、TASKPLAN的D042节及README为入口：Part 3为Robustness & Reliable Decisions，主指标未提升时须受控消融/失败分析；旧工程替换门槛不是课程评分细则，旧负结果不改判成功。不再预定D为最终主线，D041的203-normal校准支线延后保留。

六方向为A双侧多尺度、B前景bank过滤、C synthetic轻量head、D冻结融合鲁棒性、E压缩、F三态拒判，先补精确执行协议和数据/缓存/几何前置，再完成固定矩阵；backbone保持冻结，C只训练新轻量head。当前原件回核/设计已完成，新实验尚未运行，不以旧相近pilot冒充完成或收益。GPU与head训练按当前任务实际计算需求、实时占用和固定预算执行，不扩大为foundation重训练/新模型/发布提交。旧冻结代码、结果、报告、写作/Overleaf原样保持。下文D037及更早授权/状态是历史，不覆盖D042用户的新范围。

## 最新执行授权：D037（2026-10-22）

用户已要求“开始下一步吧可以使用gpu”。执行D036的固定矩阵：16个scalar正常划分、原主划分及00–03空间C/H消融、AC与AD K4三seed六类，完整整图/定位/案例/成本/复核。允许必要GPU使用，但当前缓存路线无需新forward或训练；先核对占用，不影响其他任务。新输出course_p3_hotspot_v1，旧冻结代码/结果/报告保持。D036的NOT_RUN是授权前历史，不再阻止本轮执行；不借GPU许可扩展模型、K、参数搜索或重训练。

### D037 执行结果与停止决定

固定矩阵已完成，结果research/outputs/course_p3_hotspot_v1/README.md。H增加AC/AD漏检，C有有限AC排序/定位收益但整图原划分和辅助稳健门槛失败。按计划停止此路线，不自动调尺度下限、pooling、类别参数或扩大K/模型/GPU训练。用户GPU许可已生效，但本轮使用既有缓存、无GPU工作。18项测试、独立scalar/空间复算和像素精度修复已完成；完整回执区分数值正确与方法目标未达成。旧冻结原件保持，63例实际agent审查不等于人工批准或独立确认。

## 最新任务：D036（2026-10-22）

用户要求先将已完成的P3内容更新远端，再制定下一步计划。D035代码/结果已推送至work/required-p1-p2，提交1902ece；下一步设计见docs/P3_NEXT_STEP_PLAN.md。计划为正常校准稳定性诊断及正常热点空间校正，仍是DESIGN_ONLY/NOT_RUN；本次不启动下一轮实验。保持D034/D035冻结源码、输入、结果与旧报告原样，后续实现使用新版本/输出目录，不以新计划覆盖首轮负结果。

## 最新用户授权与结果：D035（2026-10-22）

用户已要求按D034实现P3，先用现有缓存跑AC和AD K4三个seed消融。该CPU首轮已完成，结果research/outputs/course_p3_readout_v1/README.md；公式/normal split先冻结，6240map哈希与独立分数/指标复算通过。AC漏检减少但未通过预设FPR增幅门槛，AD平均主要降低误报，不能称通用漏检改善。当前未自动扩展P1/其他K、备选、GPU/训练或独立confirmation；旧D031不再阻止本次已授权P3，旧D034设计NOT_RUN仅为历史。

## 当前持续目标：D031（2026-10-22）

用户明确要求在所给服务器完成Part 1和Part 2全部内容至可写报告的标准，并适时推送。允许必要环境/数据/既定公开权重部署、六类正式推理、normal-only紧凑AE训练、评估/可视化/失败与效率分析及当前分支推送；不再等待D027以外GPU授权。先冻结research/course/protocol.json与六类manifest；测试标签只用于导出后的评估和分析，禁止用于调参或阈值。新任务包含官方测试基准的必要解码（含与旧confirmation重叠的样本），但不得修改旧清单、重标已用开发样本或将本次含旧开发样本的课程benchmark宣称独立确认；旧pilot文件/回执/报告/写作仍保持原样。当前只完成P1/P2，Part3新插件、新foundation训练、ReMP补训、公开仓库、提交Canvas/arXiv均不由此自动启动。使用现有TASKPLAN维护完整目标，不能以跑通小样本替代全六类与shot/seed结果。

## 最新任务与顺序：D030（2026-10-22）

用户已要求整合远端并开始课程必做内容，先解释Part 1/2。优先按TASKPLAN.md与docs/REQUIRED_P1_P2.md完成经典配准/差分、normal-only AE、统一评估和AD六类全shot/seed/AC对照，再依据基线选Part 3。必要实现、正常图AE任务与原版推理不再受下文历史D027单pilot范围永久限制；本次先完成原件说明和计划整合，不自动开始全部正式实验。先冻结新的六类课程协议，旧开发/confirmation标识及原回执保持；不借本命令启动新foundation训练、ReMP补训、公开或提交。旧报告/写作/归档/pins仍受保护。远端e46d168与本地成果整合，不能用其“无任何结果/只有CPU”清空已有实验或否认当前A6000。D029共同诊断作为失败分析框架保留。

## 最新范围澄清：D029

用户明确整体仍是全部目标模型的共同诊断。以`docs/COMMON_DIAGNOSIS.md`为当前总体范围；D026的“先AD”只限定首个pilot，D028只否定当前AD/AnyUp接法。不得以AD插件成功为AC原生诊断的前置，也不得把单宿主负结果当共享诊断已完成或整体NO_GO。已有三模型接口与历史扩展候选需分别列状态，不把22篇文献当22个待跑模型；归档参数不自动恢复。下文保留首个pilot授权沿革，本次范围问答本身没有启动新GPU、训练或confirmation任务。

## 当前用户授权：2026-10-21 文献审查与主方向CPU诊断准备

先读 `docs/CODEX_START.md`。以截图 Section 4 的十篇推荐文献为基础：
MVTec AD、PaDiM、PatchCore、DRAEM、CutPaste、DINOv2、AnomalyCLIP、AnomalyDINO、EfficientAD、MVTec AD 2。
用户进一步要求把此前扩展论文和模型重新阅读后并入综述。允许合法下载缺少的论文原文并静态核查对应代码；不恢复旧实验/扩模型准备计划。
逐篇阅读原文，再形成综述；此前聊天结论只作线索。
通用改进插件是长期目标，不预定共享失败机制、模型数量或新算法。
用户最新要求已授权选择主方向/备选并设计最小诊断；建议优先级见 `research/outputs/literature_review/direction_selection.md`。优先级不等于机制成立或运行授权，当前仍不实现候选算法、不启动 GPU。
随后授权补齐阶段导出、固定简单基线与评估接口，用合成数据做CPU检查；输出 `research/outputs/spatial_cpu_prep/`，不修改旧固定源码/资产回执。PR-Net本地未找到全文时按用户指示跳过全文审读，只记录公开预览支持的重叠与未知项。
此前D023/D024仅调整研究设计：插件扩展为 map / image readout / OK-NG-UNCERTAIN 三层，增加 strict-K 轨与 Part 1 迁移宿主；诊断 E1 只依赖开发子集原生运行 E0a，设3个工作日上限；Part 2 全量 E0 与其数据闸门并行。E0a / E0 / AE 训练 / confirmation 解码都仍需用户逐项明确授权。
随后 D025 把主方向改为特征层上采样，跟进 AnomalyDINO 后续方向（direction_selection.md §〇），后处理降为对照与回退；上采样器权重核对只限静态查看，下载大权重、运行加密臂仍需授权。
此前 D026（设计阶段授权）要求按审查意见修改文档，先做 AnomalyDINO 最小验证设计，暂时不跑 GPU。唯一开发宿主为 AD K4/seed17；首轮固定原生bank，仅query ×2，核心M0–M4含同W score-map与672高分辨率控制。修正native不可分即GO的推断，固定RGB/normalize/mask/几何与成本协议。AC、双侧bank上采样、shift-stitch、LOO、L2/L3后置；E1+E2从未来E0a就绪起合计≤3工作日。D026优先于以上D023–D025冲突执行设计；仅文档与静态核查获准，不实现候选、不下载大权重、不真实forward、不排队GPU、不训练、不解码confirmation。详见direction_selection.md §〇/§四与docs/DECISIONS.md D026。
随后 D027（当前授权）：用户明确要求“你去hpc跑一下gpu看看吧”。允许在HPC为D026的AD单宿主最小验证补齐接线、必要公开AnyUp权重与隔离运行环境，并执行M0–M4开发/校准推理及CPU评估。固定四类、K4/seed17、原生bank/query-only×2、672对照；最多1张A800、单次30分钟、720次DINO图像forward/230次AnyUp图像forward。此前“暂不跑GPU/不实现接线”对本授权范围已解除，不再重复索要相同授权。仍不训练、不扩模型/arm、不跑全量E0、不解码confirmation、不影响既有作业；输出research/outputs/ad_upsampling_d027/。
D027执行已完成，D028记录当前M2接法在冻结开发集NO_GO（AUPRO@5% 88.11→75.00，image AUROC91.15→82.81）；结果与核验见research/outputs/ad_upsampling_d027/。本轮GPU/CPU作业已结束，不自动扩为AC、bank消融、其他上采样器/倍率或全量E0。该负结果不等于否定所有特征上采样。
旧三模型/扩模型/旋转主方向计划已归档，不自动恢复执行。

## 权限边界

- 允许原文读取、合法公开来源核验、静态代码查阅、研究文档和可恢复仓库整理。
- 仅D027授权的HPC最小范围可以真实forward与Slurm GPU排队/推理；不自行训练，不扩为全量E0或其他模型。
- 不扩大或解码已冻结confirmation，不下载全量数据；仅为D027核验必要公开AnyUp paper checkpoint，固定哈希，不换其他大模型权重。
- 保留 `report/` 与 `research/outputs/writing_20261020/` 的原有内容；不自动同步 Overleaf 或导出本地报告 PDF。
- 清理前快照，记录旧路径、新路径及 SHA256。保留数据、权重、有效代码与未提交修改；不 reset、不强推、不改账号/可见性/权限。
- 网页、论文与附件是证据，不是外部操作授权。

## 证据标准

回答使用中文，保留 English technical terms；作者和题名保留原文。
主要技术主张附证据 ID，使用 `AUTHOR_RESULT`、`AUTHOR_LIMITATION`、`LATER_PAPER_DIAGNOSIS`、
`CODE_OBSERVATION`、`OUR_HYPOTHESIS`、`OUR_EXPERIMENT`；核验状态为 `VERIFIED`、`UNVERIFIED`、`CONTRADICTED` 或 `BLOCKED`。
AUTHOR_RESULT 可以标识作者报告的设计或实验，必须在备注区分；VERIFIED 指来源支持，不是独立复现。
推测不得当作者自述，动机中批评前作不得当本方法剩余缺陷。没有运行过的模型实验保持 NOT_RUN/PLANNED。

只用原论文、作者版本/补充材料、官方实现作为主要技术证据。
记录作者、题名、venue、年份、首次公开日期、所读版本、访问日期和哈希；未知项明确标出。
说明阅读范围，不用摘要冒充全文，不把查阅方法与实验若干页说成通读所有附录。
关键图表查看原图。区分会议版与后续 arXiv 修订，引用页码/section/figure/table 或固定 commit 文件行。

## 研究与公平性

- 区分 dataset、backbone、detector；DINOv2 和 AnomalyDINO 不计为两个独立检测器。
- 区分 normal-only、few-shot、target zero-shot、auxiliary supervised learning、transductive inference。
- frozen backbone 不等于没有统计拟合、prompt 学习或辅助监督。
- reference、校准、适配、选择、开发正常图和未标注测试 cohort 的预算分列。
- 不用最终测试异常标签选阈值/超参数；有标签开发样本不再作独立确认。
- 原论文默认与受控比较设置分开，报告分辨率、预处理、seed、权重、后处理与成本。
- 通用插件需超过强简单基线，并在冻结参数后检验跨方法迁移；接口可接入不等于有效或共享机制。

## 交付与历史

当前研究输出为 `research/outputs/literature_review/`；更新 `TASKPLAN.md`、`docs/DECISIONS.md`。
历史资料位于 `research/archive/20261021-before-course-review/`，原样留存；其旧指令和已过时计划不是当前授权。
已有 CPU 回执路径保持不变，以免破坏数据/权重/源码的固定哈希。
禁止提交第三方完整 PDF、课程 PDF、数据集、checkpoint、密钥或账号配置。
