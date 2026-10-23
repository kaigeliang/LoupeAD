# TASKPLAN

## D050：DPM执行授权（2026-10-23）

用户授权实现D049，使用GPU先完成正常/未见合成S0，通过后六类三seed八臂，达标后新扰动及384正常审计；允许使用全部空闲显存。独立course_p3_dpm_v1，先冻结实现、normal来源/生成器和固定步数，不能读取真实test选参数。40训练+10源留出属于原50fit的用途调整，另50threshold独立。S0失败即停止后续阶段，但完整报告S0所有预定配置；不把未运行的真实八臂报告为完成。旧结果、report/、writing保持。已完成实现、7项测试、输入与批量特征核验、合成案例查看，S0六学习臂固定1000步训练进行中；真实八臂尚未运行。执行细化见docs/P3_DPM_EXECUTION.md。

### D050持续执行检查点

实现/预检已推送dev `a79db98`，真实S1尚未运行。初始训练PID813849的candle_17已完成，保存后转masked后端；调度记录与143退出保留。masked训练PID818967的candle_29也已完成；选中参考梯度后端通过六类六臂正常数值/梯度核验后已无损接续，当前训练PID821133从candle_43继续。两个已完成checkpoint的SHA及0丢弃更新回执已核验；之后完整训练→S0评价→独立审计。最终以s0_selected_exit.json和18份training回执为准，不能仅凭PID或进度判完成。

本线程每15分钟heartbeat id=dpm（DPM 完成与结果核验）负责后续检查、必要工程修复、条件性S1/S2/S3及最终完整结果。正常训练不重复通知；全部结果核验并提交推送dev后停用。若S0失败，交付完整S0负结果且S1/S2/S3明确未运行。S1脚本已准备，只完成导入和门槛拒绝检查；GO后仍需正常数值核验再封存真实分数。TAI四卡正在同步训练，当前不在那里启动任务。保持冻结源、旧输出、report及writing不变。

## D049：缺陷保留的度量适配设计（2026-10-23）

用户要求结合RDR与既往结果提出机制不同的新方案。完成[缺陷保留的度量适配DPM](docs/P3_DEFECT_PRESERVING_METRIC_PLAN.md)：保留A双尺度，冻结DINO，训练对称低秩检索度量；同图正常/变光/局部编辑/编辑后变光四元组约束缺陷引起的分数增量，并控制正常高分尾部。ReConPatch/GLASS已有特征适配和合成监督，NTS已有正常尾部惩罚；创新仅为待验证的配对增量保护机制，不声称首次。

状态DESIGN_ONLY / NOT_RUN。拟八臂、六类三seed、S0源图与编辑族留出资格检查，再576行S1；M5唯一主候选，打乱配对、普通异常增强一致性、正常不变性和去尾部控制用于撤销错误归因。正常训练用途变化显式披露，阈值50图独立；尚无新实现/GPU/训练/分数。精确生成器、缓存与训练协议仍须在执行前冻结；S0/S1失败即停，S2/S3条件性后置。旧实验与报告不变。

## D048：RDR六类三seed八臂完整完成，NO_GO（2026-10-23）

固定576行主结果、90行clean细节单图、2000次paired bootstrap、24案例/21张原图及全部独立核验完成。clean FP57→47但FN367→411；bright FP70→57但FN399→452，R6相对R4在四条件FP/FN均更差。三条件平均Recall相对自差分仅+0.259pp且CI跨0，相对独立NN−1.463pp，相对打乱参考−1.333pp；不支持锁定对应贡献。细节单图Pixel AP5.213%，完整地图基本保留base，联合TP1318→1286。

正常前置通过：12次L重放差0、72次排除自身全部旋转的LOO；全部分数先封存后评价。用户中途授权batch8/NN chunk2048，144正常配置双视图663552 token的索引/距离差0，保留8711条、续跑4609条；原143退出与恢复exit0均留档。细节诊断输出字段冲突已修复并完整重跑，原失败源码/日志/退出记录保留；分数和阈值不变。

7项测试、6639输入/5008H/13320raw及旧AF产物hash、72点float64oracle、source中心、R0/R1全部分数阈值、576×6 image指标独立复核通过。部署p95 R6/R1=1.252；新增6148次forward，无训练。完成[结果](research/outputs/course_p3_rdr_v1/README.md)、[结论](research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md)、[复现](docs/P3_RDR_REPRODUCTION.md)。S1失败，S2新扰动及S3预留384正常图审计NOT_RUN_PRESET_GATE_FAILED；不扩大搜索、不事后换臂改名。旧报告/写作/冻结结果/Overleaf不变。

## D047：转向参考条件细节响应（设计，未运行）

结合D043与D046，停止RHPM微调；提出[参考条件细节响应RDR](docs/P3_REFERENCE_DETAIL_RESPONSE_PLAN.md)：原始672与448降质后672配对，在粗视图锁定正常对应，比较双方细节响应差。新增查重发现HLGFA已覆盖跨分辨率一致性、CPR已有级联检索，故只保留具体参考条件评分为待证伪贡献候选，不能宣称首创。固定八臂576行方案，显式native672、自差分、独立对应、打乱参考控制；保持normal预算与条件性审计。当前DESIGN_ONLY，无新实现/GPU/分数；旧实验封存不变。

## D046：RHPM六类三seed九臂全部完成，NO_GO（2026-10-23）

用户授权固定九臂完整执行，已完成648行主指标、216行旧强控制、2000次成对bootstrap及实测成本。全部13320预测先封存后评价；六项测试、5079输入hash、36identity预检、1296 NN点/72投影点/18整图留出独立复算、39960原始证据hash及648×6图像指标复核通过。72像素工作项完成，647指标行通过分桶检查、1行按预设规则全量exact修复，24案例/22张原图及总览图实际查看。预测exit0，CPU评价2→4worker主动恢复后的最终exit0；原143记录保留。

clean FP57→49、FN367→377、AUROC96.025→95.968；bright FP70→43、FN399→447，Recall差95% CI[−3.778,−1.556]pp。C3相对C2的clean/dim/bright平均Recall仅+0.019pp，四条件CI均跨0；C6及C8对照不支持留出/配对投影特异性贡献。p95成本1.576倍，新增5048次DINO forward、训练更新0。

完整[结果](research/outputs/course_p3_rhpm_v1/README.md)、[结论](research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md)、[复现](docs/P3_RHPM_REPRODUCTION.md)。S1未达标，按设计停止RHPM v1，S2新扰动与S3预留384正常审计均NOT_RUN_PRESET_GATE_FAILED。不扩参数、不事后改选赢家；旧冻结结果、report/、writing和Overleaf保持。最终课程报告整合/提交未执行。

## D045：查重、贡献边界与具体消融设计（2026-10-23）

用户要求先核查相似方法再明确创新。完成[查重记录](research/outputs/literature_review/p3_novelty_20261023.md)、11项分级来源元数据和[RHPM具体方案](docs/P3_REGION_HELDOUT_MATCHING_PLAN.md)。经典tangent distance已有系数边界；FastRecon/FastRef已有受约束query适配，NFAD已有配对扰动干扰子空间及局部证据保护。原公式不作为原创，候选贡献收窄为有限光度状态的区域外选择/区域内评分，不能宣称首次或理论保证。

| 工作 | 状态 |
|---|---|
| 经典/近期主来源查重及反例审查 | DONE_RESEARCH；全文方法核读与摘要线索分别标记，缺失哈希/日期显式列出 |
| 离散状态、每source共享、区域留出公式与失效边界 | DONE_DESIGN |
| 同预算九臂、六类三seed四条件648主配置及条件性后续 | DONE_DESIGN；固定S0/S1/S2/S3及停止规则 |
| 新实现/新reference forward/GPU/新分数与真实评价 | NOT_RUN |
| 新扰动验证、384正常审计、未暴露数据确认 | CONDITIONAL / NOT_RUN；正常审计不能证明异常召回 |

复核现有K4 reference并集71张，七状态加宽范围九状态最多4544次参考view编码；需新特征，不能称全缓存。query缓存先核hash后复用，部署成本必须包含多状态检索。新候选不覆盖D043强对照及负结果。

## D044：开放A–F之外的机制筛选（2026-10-23）

用户要求继续寻找更好的方向，不局限既有六方向。本轮完成主来源检索、代码可用性核查与本地失败证据复核，见[新方向研究](research/outputs/literature_review/beyond_af_20261023.md)。当前为RESEARCH_COMPLETE / EXPERIMENTS_NOT_RUN；没有新GPU、模型、评分或训练。建议先检验正常子空间/局部统计几何及正常光照变化解耦；FastRef有实现前置，Dinomaly2正常重建为较高成本独立备选。原始RGB细节、中间层、reference代表性与组件关系另列。重新开放主线选择，A保留强对照，未宣称任何新方向胜过A或AD-P。

## D043：A–F六类三个seed有限筛选完成（2026-10-22至2026-10-23）

用户授权GPU并明确要求按D042执行全部六方向，完成后再选深入路线。固定实现见[执行说明](docs/P3_AF_EXECUTION.md)，不扩充normal池或K。18 banks、54 head、13320 raw预测、全部21臂×四条件×六类×三seed及F拒判评价已完成；预测/后处理pipeline均exit0。结果见[完整报告](research/outputs/course_p3_af_v1/README.md)、[方向结论](research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)。

| 阶段 | 当前状态 |
|---|---|
| 精确协议、源SHA与必要数值检查 | DONE；execution_protocol.json及7项检查 |
| 原图与旧缓存输入审计 | DONE；input_audit.json/input_inventory.json.gz |
| A/B/E bank构建、压缩与C synthetic head | DONE；18 banks、54 heads；计算/内存/来源记录齐全 |
| 六类三seed clean与三种扰动完整预测 | DONE；run_p3_af_pipeline.sh exit0 |
| 冻结所有分数与正常阈值后独立CPU评价 | DONE；72工作项、1512主指标行、72组AD-B2强对照、576拒判行；31独立地图配置按预设精度协议用全量exact |
| fresh成本实测 | DONE；单模型、AC、联合模型和F dispatch分开测；并发限制披露 |
| 独立复核、案例与六方向比较 | DONE；32760旧分数、13320 raw、53280派生方程、2016 CPU NN点、六类AC oracle；24案例/22原图实际查看 |

服务器A6000，其他训练进程会退出/重启，不终止其他任务。单进程allocator24%、4CPU线程、nice10；共享计时和独占状态按实测记录。额外审计1631份RGB cache与原图逐像素一致、600份GT只hash不解码通过。12份固定synthetic样例已实际查看，部分PCA proxy保留背景/边缘，不能将其视作真值前景，也不据此中途调生成器。

服务器 `/data/disk1/home/kgliang033/projects/aiaa3201`，Python `/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。pipeline_exit/postprocess_exit均为complete/0；audit_p3_af_visibility已完成，未发现整张异常图因本次平移完全失去GT。额外数值检查通过，visual_review_receipt已记录24例真实查看，旧输入与11008新feature内容复核通过。已有结果不得直接重跑覆写；先读[复现说明](docs/P3_AF_REPRODUCTION.md)。D042的NOT_RUN为历史设计状态。

方向决定：优先深入A的空间检测收益及亮光误报/成本。相对原生AD_B1，A Recall+6.11pp、Pixel AP+4.46pp、FP/FN82/375→63/265；相对强AD-P却是FP57→63、FN367→265，亮光FPR16.37% vs6.19%，尚非无代价替换。D/F保留可靠性控制，E25的75% bank压缩保留成本价值，B/C按各自局限保留负/有限结果。后续A改进或组合未运行，不自动扩大矩阵/normal池/12类/384正常审计。

## D042：按课程目标完成A–F有限筛选后再选主线（2026-10-22）

用户要求A–F都尝试，并重新核对报告是要求提分还是鲁棒性。原件全文/SHA及p.2/4/5实际视觉回核已完成：Part 3为Robustness & Reliable Decisions，至少一项有依据的改进；主指标未提升时须受控消融和失败案例。AUROC/AP/FPR、定位、seed与效率仍必报。此前严格涨分/替换门槛不是课程评分细则，旧失败判定保持。

当前执行计划为[六方向有限筛选](docs/P3_AF_SCREENING_PLAN.md)，不再预定D或50→203校准为唯一主线。A多尺度/B前景bank过滤/C synthetic轻量head/D既有融合扰动评价/E coreset压缩/F三态拒判都须给出有上限的同条件结果，再决定深入方向。六类K4 seeds17/29/43、共同normal预算、clean与光照/平移、异常检测保留及实际成本一起评价。D041校准扩量延后保留；不覆盖旧冻结协议、结果或报告。

| 步骤 | 状态 |
|---|---|
| 原件目标、评价与主指标不提升条款回核 | DONE |
| A–F固定小矩阵与公平性/鲁棒性评价设计 | DONE_DESIGN |
| 精确执行协议、数据/缓存/几何审计与实现 | NOT_RUN |
| A–F全部有限实验、三seed、完整clean/扰动/定位/成本评价 | NOT_RUN |
| 六方向比较后选择深入路线及12类评价 | NOT_RUN |

当前仅设计完成，无新forward、GPU或head训练。A的双侧尺度、B的bank过滤、C的synthetic训练、E的压缩、F的uncertain不能分别由旧上采样/空间校正/AE/K曲线/校准分析冒充。后文D037及更早记录为历史，不覆盖本节当前范围。

## D037：P3正常热点校正固定实验完成（2026-10-22）

用户授权开始下一步并允许GPU。本轮直接使用现有缓存，模型forward/训练/GPU均为0。结果见[完整报告](research/outputs/course_p3_hotspot_v1/README.md)；工程目标失败与执行完成分别记录。H明显损害召回；C未满足控制误报同时减少漏检，仅保留有限AC排序/定位收益。按预设条件停止，未追加搜索或扩大矩阵。

| 步骤 | 工作 | 状态 |
|---|---|---|
| S0 | 协议/来源/17固定normal split与保护哈希 | DONE；原主划分+16 sensitivity |
| S1 | 16 scalar划分完整稳定性诊断 | DONE；复用同图，不是独立重复 |
| S2 | 正常热点C/H核心与必要测试 | DONE；18项旧/新测试通过 |
| S3 | 主划分四配置六类完整整图/定位指标 | DONE；63 histogram行+9 full-exact行，原精度失败保留 |
| S4 | 固定00–03空间敏感性与独立复核 | DONE；主6240对map、120 fit、848640 score/decision通过 |
| S5 | 固定案例/成本/完整结论与停止决定 | 63例/12页实际agent视觉复查；最终回执见输出目录；NO_GO_IMAGE_GAIN |

## D036：推送首轮成果与下一步计划（2026-10-22）

首轮实现及完整结果已推送到work/required-p1-p2，提交1902ece5a851c4008acdbdf6a59588a228c2f4dd。新设计见[P3下一步计划](docs/P3_NEXT_STEP_PLAN.md)：先诊断固定16个正常划分的校准敏感性，再以正常热点校正局部分数为唯一主候选，增加仅减背景的简单对照；仍用AC及AD K4三seed、现有缓存。计划规定完整公式、原划分加4个空间敏感性划分、排序/误报/召回及定位目标和停止条件。新实验NOT_RUN，本次只完成同步与设计。

## D035：用户授权P3首轮缓存消融（2026-10-22）

按D034公式实现并执行AC common448、AD common448 K4 seeds17/29/43，全六类、B0-context/B1/B2/B3/B4/P。复用既有缓存做CPU只读核验与scalar读出；不新增模型forward、不训练、不扩到P1/其他K或备选。先冻结代码/normal split/score，再评估标签；核心目标是在控制FPR同时减少FN。本轮已完成：6240缓存/12480源文件核验、四配置六臂六类、2000次成对bootstrap和CPU成本。独立复算37440个score/decision与144类别臂指标通过，结果入口[首轮报告](research/outputs/course_p3_readout_v1/README.md)。P相对B1：AC Recall+16.50pp/FPR+1.17pp（超过预设+1pp，且两类+6pp）；AD平均Recall+0.44pp（CI跨0）/FPR−2.50pp。不宣称预设目标通过或通用漏检改善。

## 历史设计：依据P1/P2设计P3（D034，2026-10-22）

设计交付见 [P3改进方案](docs/P3_IMPROVEMENT_PLAN.md)。主候选为同一宿主内normal-calibrated global/local image readout，固定原生score与map，正常fit50/threshold50分离，保留native/map-max/top1%/平均融合/max融合控制。AC是证据最明确的主宿主，AD全部K/seed及P1检查迁移范围；不预称共享机制或通用收益。独立备选为ECC光照归一化残差。

设计阶段已有CSV交叉统计：AC218个FN中125个local+，其中113个有宽松原始GT区域命中，同时13个TN会被raw OR误报。来源哈希/逐类数与设计normal清单在research/outputs/p3_design_20261022/。随后候选实现/评分已由D035完成，状态见下表；原设计文档因已冻结而保留历史NOT_RUN标识。原960测试图均属于后续P3开发证据，不重标为独立确认。

| ID | 工作 | 状态 |
|---|---|---|
| P3-D0 | 既有P1/P2同图FN/local+/GT-hit与FP代价重聚合 | DONE_CPU_DESCRIPTIVE |
| P3-D1 | 具体公式、固定消融、正常预算、评价与停止规则 | DONE_DESIGN_ONLY |
| P3-E1 | 服务器缓存核验与独立scalar特征导出 | DONE_VERIFIED_D035 |
| P3-E2 | 六类AC/AD-K4主实验与成对指标 | DONE_VERIFIED_D035，未通过全部原工程目标 |
| P3-E3 | 冻结规则后的P1迁移、AD其他shot/seed与效率 | PLANNED_NOT_RUN |

## 持续执行目标（D031，2026-10-22）

在新服务器完成Part 1配准/差分与normal-only AE、Part 2 AD六类四shot三seed及AC对照，生成可写报告的完整指标、均值/标准差、效率、图和至少20个已审查FP/FN，适时推送。当前协议已冻结：research/course/protocol.json；六类manifest位于research/outputs/course_p1p2/manifest.json。960官方测试图；每类100正常校准、64正常验证，AE正常训练共2261图。主比较common448；原版AD448短边与AC518单列，披露几何差异。

当前阶段（D033，2026-10-22）：六类P1/P2模型、全部29配置/174类别指标、三reference seeds的shot曲线、78类别成本配置/624计时query、576条固定扰动记录、20个已视觉审查FP/FN及报告素材均已完成。全量45240预测/数组哈希与28080嵌套bank图/分数检查通过（image指标独立重算误差0，monotonic violation0）；报告/表/案例与原始记录对应检查通过。结果入口research/outputs/course_p1p2/REPORT_READY.md；最后本地/远端哈希和推送回执见completion_receipt.json。旧报告/99项保护文件保持原样。

更新：2026-10-22（D030）。当前优先完成课程Part 1、统一评估和Part 2；依据真实基线失败再选Part 3。用户已要求先整合并开始必做工作，本次首先完成计划整合与原件回核。

D030整合时快照：当时已有22篇综述/CPU接口及D027四类AD pilot，课程六类完整基线尚未开始；该历史状态已由D031/D033完整执行结果更新，pilot仍单独保留。

## 当前必做任务

| ID | 任务 | 状态/验收 |
|---|---|---|
| INT01 | 合并origin/main e46d168与研究分支、保护本地成果 | DONE_PRESERVED；正常merge与保护快照，99项保护哈希最终不变 |
| R02 | PDF原件/六类类别键映射 | DONE_VERIFIED；2026-10-22回核SHA与pp.3–5；见docs/REQUIRED_P1_P2.md |
| C01 | 新服务器接入与资源 | DONE_RUNTIME_VERIFIED；隔离Python3.11.14/63包，A6000；真实CUDA/来源回执 |
| E1 | 六类课程manifest、normal-only训练/校准、K1/2/4/8与seeds17/29/43、旧开发/确认隔离 | DONE_FROZEN；manifest、protocol、数据暴露/重复审计与4805个原始文件SHA核验通过 |
| E2 | 统一image/pixel指标、区域积分限制、FPR、计时/显存与缓存协议 | DONE_VERIFIED；29配置/174类别完整image/pixel指标，42个exact像素子集oracle及全部raw记录核对 |
| P1a | 配准/手工差分 | DONE_VERIFIED；六类ECC/无配准对照、固定形态学操作mask、配准/扰动/失败与成本分析 |
| P1b | normal-only卷积autoencoder | DONE_VERIFIED；六类normal-only AE、正常val选checkpoint、训练曲线/预算/150 epoch cap及完整评分 |
| P2a | 官方路径单样本/小范围smoke | DONE_REAL_GPU_PARITY；AD双轨逐类FAISS误差<2e-5，AC双轨逐类同encoded评分误差0 |
| P2b | AD六类×K1/2/4/8×至少三次reference selection | DONE_VERIFIED；六类×K1/2/4/8×seeds17/29/43，common/native双轨；mean±SD/逐类/shot曲线 |
| P2c | AC zero-shot对照 | DONE_VERIFIED；AC双轨全六类，披露MVTec辅助监督、global/local head与额外正常校准预算 |
| P2d | 基线失败/面积分组与跨模型阶段诊断 | DONE_FOR_COURSE_BASELINES；20例六类四方法已视觉审查、原始GT面积分组/GT缩放审计、global/local差异表；不宣称ReMP推理或共享因果机制完成 |

六类为candle/capsules/cashew/chewinggum/fryum/pipe_fryum。DINOv2是AD骨干，不另计一个detector；ReMP完整推理缺权重，不阻塞课程基线。完整要求见[必做清单](docs/REQUIRED_P1_P2.md)。

## Part 3与时间表

origin/main的新计划要求约11/11依据基线失败设Gate P3；11/18和11/25展示、12/11 23:59提交（日期来源为远端计划，本次未回核LMS通知）。逐周原文见[远端计划快照](docs/REMOTE_REQUIRED_PLAN_20261022.md)。

六类基线现已就绪，D034已依据REPORT_READY、RESULT_INTERPRETATION和同图交叉统计形成[P3设计](docs/P3_IMPROVEMENT_PLAN.md)。当前主候选为正常校准的global/local读出；小缺陷空间处理、参考选择保持未启动。D028当前AD/AnyUp接法负结果保留，不自动复跑或扩臂。跨模型诊断继续服务于后续验证，不以通用插件成立作为课程Part 1/2的前提。

本次仅整合计划/回核原件，未启动新GPU、训练、下载或confirmation解码。用户“开始必做工作”覆盖后续必要基线实现/normal-only AE任务；不得将早期仅限D027的授权叙述误作永久禁止必做工作。新课程测试split/协议先完成记录，不以计划整合为旧confirmation解码回执。保留报告/写作原样，不自动同步Overleaf、导出PDF、公开或提交。

---

# D026–D029任务记录（历史pilot范围）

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
