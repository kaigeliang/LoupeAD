# 从课程报告到 CVPR：真实错误、研究问题与证据

范围依据：2026-10-24 用户要求在满足课程报告的基础上向 CVPR 发展，并确认开始。本文维护目标、研究问题、证据要求与推进条件；实际进度、负责人、分支和下一步只维护在 [TASKPLAN](../TASKPLAN.md)。课程原要求见 [COURSE_REQUIREMENTS](COURSE_REQUIREMENTS.md)，所有既有实验从[结果索引](../research/outputs/README.md)进入。

2026-10-29按用户“先理清楚，再从真实误报漏检找方向”的要求，新增§3.1–3.5问题表、零forward核查、近邻审计和下一步区分实验；历史实验原结论保留。CVPR 是研究目标，不是已形成的贡献或录用承诺；尚未选定投稿年份。新方法实验仍须单独冻结协议与资源安排。

## 1. 一个项目，分阶段验收

| 阶段 | 要回答的问题 | 验收产物 | 后续关系 |
|---|---|---|---|
| C：课程交付 | 三个 Part 是否完整、比较是否公平、结果能否复现和解释？ | 核验后的基线、至少一项有依据的改进及消融/失败分析、报告、代码与 Demo；外部提交单独核验 | 按课程和已约定的十二类范围完成，不等待研究成功 |
| R：研究可行性 | 是否存在可重复、已有方法未充分解决的具体问题？ | 一页研究命题、最接近工作表、能区分竞争解释的关键实验和反证 | 不通过就保留负结果并调整问题，不阻塞课程 |
| P：论文证据 | 新见解或方法能否在严格比较和独立数据上成立？ | 固定方法与预算、强对照、独立确认、适用范围/成本/失败边界及可复现产物 | 根据证据成熟度决定投稿；完整矩阵本身不等于论文贡献 |

课程报告可复用研究中的受控诊断，但不能把 development 上的选择过程写成独立验证。论文可复用课程基础设施与真实负结果；新增贡献须另外论证。

## 2. 课程交付的验收清单

下表给出验收条件和资料位置，不复制任务运行状态。十二类是本组已选择的扩展范围；课程规定的共同六类与本组扩展必须明确区分。

| 范围 | 验收内容 | 可复用证据与验收入口 |
|---|---|---|
| Part 1（必做） | 配准/手工差分、normal-only convolutional AE；披露训练、验证、校准数据及 no-alignment 对照 | [六类报告素材](../research/outputs/course_p1p2/REPORT_READY.md)、[必做清单](REQUIRED_P1_P2.md) |
| Part 2（必做） | AnomalyDINO/DINOv2，K=1/2/4/8、每个至少三次参考抽样、mean±std；AnomalyCLIP 作为已选 Alternative，解释辅助监督和几何差异 | [六类验收](../research/outputs/course_p1p2/completion_receipt.json)、[方法与预算](../research/outputs/course_p1p2/REPORT_METHODS.md) |
| 十二类扩展（本组承诺） | 新六类完整矩阵、旧六类复用 lineage、旧/新/十二类汇总、指标与效率独立复核 | [新增基线入口](../research/outputs/course_p1p2_visa12_v1/README.md)、[数据审计](../research/course/visa12_v1/README.md)；启动或恢复回执不能代替完成回执 |
| Part 3（必做） | 具体失败模式、至少一项已实现改进、受控消融和解释；没有指标收益时如实分析 | [A–F 结果](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)、[裁块研究](../research/outputs/p3_crop_boundary_v1/README.md)；旧 NO_GO 不因写作而改判 |
| 指标与案例（必做） | Image AUROC/AP/FPR，Pixel AUROC/AP/AUPRO及积分上限，参考抽样波动、成本、至少20个分类整理的FP/FN | [六类报告素材](../research/outputs/course_p1p2/REPORT_READY.md)提供可复用表图；十二类解释须对应新交付的完整分母与样本 |
| 报告与复现（必交） | 6–8页CVPR正文、引用与公开代码准备、数据/权重/运行说明、Demo及规定打包 | [课程交付要求](COURSE_REQUIREMENTS.md#最终交付原件-p-2)；保留原报告，在已授权独立写作副本整合 |
| 公开与提交（单独验收） | 公共GitHub、arXiv、Canvas与Demo交付各有实际回执 | 仓库准备/本地稿/编译通过均不等于公开或已提交；日期与办理流程以正式通知核对，本文不新增截止日承诺 |

ReMP-AD 与最新论文对照属于研究比较范围，不能擅自升级为课程原件的额外必做条款。课程写作继续遵循已约定的基线核验条件；若基线尚缺交付，先列明缺项，不用研究诊断填补正式主表。

## 3. 首个研究问题与现有证据

### 3.1 当前边界与计数口径

目标仍是少量正常参考下的工业图像异常判断和像素定位，保留课程P1/P2及P3失败分析。现报告把连续图像分数`s`、连续地图`A`、图像判断`G`、像素mask`B`及最终`G×B`分开；研究必须沿这条链归因。小型adapter、合理训练不是禁止项，正常参考、拟合、校准、辅助监督与选择预算须分别披露。不可用测试异常标签挑参考或校准阈值。

首轮问题表是 `OUR_EXPERIMENT / VERIFIED（保存表重放）`；随后原流水线空间重建见§3.5，不是新方法结果。全部数据已暴露于development；GT仅用于错误诊断。**观测次数≠独立原图数，阈值化地图为空≠表征没有缺陷信息，any-hit≠完整定位或因果归因。** 两套流水线分别计数：

- P1/P2 common448：960原图＝600异常＋360正常；每个配置单独评价，AD的3个参考seed不增加独立图像数。额外正常校准预算为原协议100张/类。
- P3 HiFusion（HF）：同960原图×3 seeds×4 conditions＝11,520判断，其中7,200异常、4,320正常；50 fit＋50 threshold。HF与P1/P2不能互换FN总数、阈值或方法名。

本轮[机器回执](../research/outputs/real_error_audit_v1/receipt.json)保留输入SHA、共同漏检ID、全部K4→8翻转和分解。P1/P2源表SHA256为`04f46f10d471555ac347105bffe25d4af694a1a93adffb00bc92635eb00084de`；根端与独立agent分别复算一致。只重放分数/组件侧车，未重新编码RGB、地图或GT。本轮额外目视核对P1/P2 failure页4/5及HF atlas页11/22，共16条图册记录，属于模型复核，非人工Gold。

### 3.2 真实误报与漏检问题表

下表“缺失证据”是需要解决的问题，不是已认定的原因。ID省略共同的`Data/Images/`，A/N分别表示Anomaly/Normal。

| ID / 问题 | 已核实现象与代表ID | 已排除的误读 / 仍缺什么 | 证据 |
|---|---|---|---|
| E1 多类模型共同真实FN | P1/P2：模板、AE、AC及AD-K4全部3seed共同FN **28/600原图**；六类分布11/5/2/4/4/2。AD自身全部3seed FN为66。candle/A/031、037等在共同集合内 | 不是只挑一个弱模型；但共同失败不等于共同机制。低对比、GT尺度、表示、匹配和阈值仍可能不同 | [逐图预测](../research/outputs/course_p1p2/tables/per_image_predictions.csv.gz)、本轮回执`p1p2` |
| E2 持续FN的地图层分解 | HF **908/7,200次FN、156原图**：819像素图空；89非空，其中27命中small、39仅large、23无GT交集。23/600原图全部12次均FN。candle/A/033全部12次空图；capsules/A/027,s17,bright有small-hit却是FN | 27次已有局部命中应检查image gate；819次只能称无超阈值区域，不能称encoder抹掉信息。需连续GT区域响应、正常尾部和匹配来源 | [HF逐次表](../research/outputs/local_response_diagnosis_v1/gate_results/paired_observations.csv.gz)、回执`hf` |
| E3 图像TP掩盖小缺陷漏定位 | HF含small的TP共3,386次，其中**644无small-hit**：396仅large、148阳性图无任何GT交集、100空图。capsules/A/030,s17,clean为TP，但GT bbox[110,88,114,95]与预测blob[101,87,110,97]零交集 | 644次不是图像FN；大缺陷代偿、GT外报警和阈值不足不能合并成“弱缺陷压制”。先看响应位置及token→地图坐标链 | HF逐次表；[matches](../research/outputs/local_response_diagnosis_v1/map_extract/matches.json.gz)、[blobs](../research/outputs/local_response_diagnosis_v1/map_extract/blobs.json.gz) |
| E4 正常FP有空图与真实热点两类 | HF **407/4,320次FP**：163空图、244非空图，后者311个blob。pipe_fryum/N/006,dim,s43与N/228,bright,s43有超阈值纹理热点；弱真缺陷A/021、030、033、034也仅略高于阈值 | 不能仅按峰值、面积或是否有blob分开真缺陷与正常纹理；旧形态/外环描述尚无稳定跨类区分。需匹配正常外观、尺度、亮度的对照 | HF逐次表；[blob标签](../research/outputs/local_response_diagnosis_v1/blob_comparison/blob_gt_labels.csv.gz)、[atlas11](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_11.png)、[atlas22](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_22.png) |
| E5 image gate可凭空删除已存在定位 | HF→top-only：274次TP→FN；含small242次/64原图。**244条丢失组件raw命中像素完全不变**。candle/A/054,s17,clean,component1仍是4像素命中 | 这里可明确归因gate；不能据此做“恢复丢失特征”论文。pixel-supported AND门又减少163FP、增加188FN，简单AND/去max已失败 | [组件变化](../research/outputs/rank_error_bridge_v1/results/small_component_changes.csv.gz)、[撤销报警](../research/outputs/local_response_diagnosis_v1/gate_results/revoked_alarm_ids.csv) |
| E6 地图层也存在真正损失 | LoCrop→HiCrop的1,179条small组件报告命中损失中，**1,170条candidate raw-hit=0**，9条仍有raw-hit。candle/A/016,s17,bright,component1：67→0命中像素 | 与E5不同，但特征细节、上下文、匹配及各自像素阈值同时变了；不能直接叫高分辨率破坏表示。需逐层连续响应及阈值归因 | 同上组件变化表；本轮回执`small_component_losses` |
| E7 仅改校准预算也有相反条件效应 | EA50→EA203固定E_mean分数及Amulti地图：clean FP45→40，bright FP70→90，shift FP50→53；每条件1,080正常判断。bright新增例candle/N/0011,s17 | 这是normal阈值集/顺位变化，不能归因encoder；更多校准图不保证每个shift的FPR下降。需正常尾部来源而非再调阈值 | [EA逐图配对](../research/outputs/course_p3_ea_calibration_v1/evaluation03/paired_images.csv)、[固定对照契约](../research/outputs/course_p3_ea_closeout_v1/controls.json) |
| E8 问题不只“小目标” | P1/P2 C19 candle/A/067（AE）、C02 candle/A/094（模板）是较大低对比表面FN；C14 cashew/A/075（AD）为细小斑点FN。原始2,078个GT组件另有364个在448 nearest栅格化后消失 | 大低对比与微小缺陷可能原因不同；364是标签组件损失，不是364图像FN或RGB信息损失。必须保留native GT可见性及共同448评价 | [案例与说明](../research/outputs/course_p1p2/failure_cases.json)、[GT栅格化表](../research/outputs/course_p1p2/tables/mask_resolution_summary.csv) |
| E9 增加正常参考造成部分样本退化 | 同seed K4→8：**21次TP→FN/20原图**，同时78次FN→TP/69原图；12次FP→TN、14次TN→FP。21次均score与threshold同时下降，score降得更多。capsules/A/041,s17的margin +0.019528→−0.005449 | 总体FN338→281，不能说更多参考总体更差。至少7次原TP本已像素图空；必须先排除“消除GT外正常热点使碰巧TP消失”，再谈真实缺陷被正常支持吸收 | P1/P2逐图预测；本轮回执`k4_to_k8` |

E5/E6是两种已分开的输出损失；E2/E3/E4是目前最需要解释的真实错误。E1、E9给出了可冻结的诊断样本身份，但**选择出的失败组不能用来单独报告方法提升**。成功样本、正常对照及完整cohort仍须保留。

E9执行前资格核对：P1/P2 [manifest](../research/outputs/course_p1p2/manifest.json)中的18组class×seed均满足K4参考ID是K8前缀。[准备代码](../scripts/course/prepare.py)使用同一排序前缀；[推理代码](../scripts/course/run_baselines.py)在同query特征/foreground keep上计算各参考距离，再对所选参考取min。根端及独立agent另核回执四份输入SHA与Git原始blob一致；后续重建的数值核验及空间边界见§3.5，冻结证据不变。

### 3.3 由问题表筛出的研究方向

**优先验证一个问题：正常参考增加时，为什么部分真实缺陷变得更难检出？能否让正常模型扩展覆盖范围，同时保留对真实缺陷的区分能力？** 暂称“缺陷可检出性约束的正常参考建模”，状态为 `OUR_HYPOTHESIS / UNVERIFIED`，不是已经成立的新算法或CVPR立项。

E9提供了比泛泛“few-shot不稳定”更具体的起点：21次新增FN无法用阈值上升解释。§3.5重建进一步找到5次真实GT区域any-hit损失，但不能将21次都称为缺陷被正常patch吞掉。以下两种解释可以并存，仍须保留混合或无法归因的记录：

1. **真正的缺陷证据下降：** 新增合法正常patch与GT处异常patch混同，使局部异常间隔下降。
2. **原先是碰巧报对：** K4的图像报警来自GT外的正常热点；K8正确降低热点，暴露出原本就没有检测到缺陷。

后者若占主要部分，会削弱“保护K4缺陷证据”的总体动机，仍须单列剩余GT内损失的数量、大小与重复性。不能用21次图像翻转代替局部因果证据。对参考不足推高正常尾部的路径，另在其他seed/样本中检查；本次K4→8的18个class×seed阈值全部下降，不能继续拿“阈值升高”解释这21例。

可能形成贡献的地方是**找到可从合法信息估计的支持质量或表示学习目标**，超越单纯覆盖正常空间，同时改善真实异常间隔和罕见正常的误报。仅把`m=s−τ`写成`Δm=Δs−Δτ`、报告K增大有退化、增加参考加权/投票，都不足以构成新贡献。正常数据本身不能无条件指明未来任意缺陷；需要明确结构假设或辅助监督。若采用合成缺陷或adapter训练，必须验证真实缺陷迁移、披露预算，并与普通增强/adapter对比，不能宣称无条件normal-only保证。

| 其他问题家族 | 本轮决定 | 理由 |
|---|---|---|
| 图像与区域一致的可靠决策（E2/E3/E5/E7） | 作为所有候选的评价契约；暂不单独立项 | 简单AND/OR、max/top与校准已有大量近邻；旧对照已证明减少FP可能取消真实图像检出。需要新的局部证据才有方法动机 |
| 正常纹理与弱缺陷的表征区分（E1/E4/E8） | 保留为次优先问题，先做真实失败归因 | 28共同FN是具体入口，但既有DCP-SFR、normal-subspace和adapter方法已覆盖宽泛目标；当前没有证据指定哪一种新表示应当有效 |
| 裁块/高分辨率/注意力局部化（E6） | 不作为新主线 | 既有裁块、ContextNormal、局部信息路径等负结果保留；单改模块名不构成新依据 |

### 3.4 最近工作排重：哪些不能再称新

2026-10-29定向审计；以下时间与“已覆盖内容”来自作者/正式来源，属`AUTHOR_RESULT / VERIFIED（来源支持）`；第三列为我们的研究判断。未独立复现作者模型。范围为指定章节或摘要，非所有论文全文精读；没有检索到同名方法不等于新颖性证明。

| 最近工作 / 来源与阅读范围 | 已覆盖内容 | 本方向还必须证明的区别 |
|---|---|---|
| [Human-in-the-Loop Memory Correction](https://arxiv.org/html/2608.17775v1)，2026-08-18预印本；§III-B3、IV-I1 | 已讨论真实缺陷接近合法正常bank条目，以及删除正常邻居导致FP的两难 | 不可声称首次发现“正常参考吸收缺陷”；须超越人工反馈/删除条目，且目标可在声明的监督下获得 |
| [Hyper-FSAD v2](https://arxiv.org/html/2605.10628v2)，首投05-11、v2 08-12；理论部分/Theorem1 | sparse matching及正常覆盖与异常间隔的分离条件已有分析 | 不能把假定的异常margin写成仅由正常数据可认证；需要实际可估计目标和真实缺陷证据 |
| [CleanCon](https://arxiv.org/html/2608.23295v1)，08-24预印本；§6.3/7/8、App.D.6及[官方README](https://github.com/jw-chae/cleancon) | 污染训练池下，memory纯度/来源数/覆盖与实际检出效用并非同一排序 | 本项目使用官方标注正常的支持集；这一区别本身仍不够，必须在干净支持设定中定位机制并解决效用目标 |
| [ConceptADapt](https://arxiv.org/html/2608.05743v1)，08-06预印本；方法部分 | support normal concepts、动态attention、LoRA以及异常重建shortcut已被处理 | 泛称“适配normal concepts并保护缺陷”不新；机制、监督和同预算收益须具体区分 |
| [SPARC](https://arxiv.org/html/2608.18585v1)，08-19预印本；方法及局限讨论 | 少量verified-normal部署图的按位置nuisance子空间投影；正常变化与缺陷方向可能重叠 | 不再把“去光照子空间保护微缺陷”当空白；本项目也不能从此前toy photometric结果推出通用校正路线 |
| [Certification Limits](https://arxiv.org/html/2610.00236v1)，arXiv标首投09-23；§3.2–3.5及实验协议 | 支持样本/类别数、正常校准可认证性和跨分布风险边界 | 控制正常错误率不是缺陷检出能力保证；统一阈值理论本身不足以解决E1/E9 |

原§4及§4.1的DCP-SFR、RAID、CostFilter-AD、UniVAD和校准先例继续有效。**当前只有一个值得做区分实验的问题，没有通过新颖性与方法有效性双重审核的CVPR方案。** 这是阶段结论，不是“整个领域已经做完”。

### 3.5 下一项验证及退出条件

**同族迁移定向核查收束（2026-11-02）。** [首读结论](../research/outputs/crossworktree_direction_audit_v1/SAME_FAMILY_CLOSEOUT.md)。53e83c1冻结后完成60原头完整正常池重放，7220行、143.45秒CPU，原预测误差0，10868项审核；47共同困难例联合image/GT峰值成本≤10%同族4/跨族0，均macaroni2。41/47单类型仅同族训练源含同名标签；两来源同含scratch的3例联合命中0。完整六类类型名称交集只有scratch，主要困难类型无法在此池内做跨族同名匹配；并未排除类型/形态混杂。故保留同族迁移阳性，但不晋级CVPR方法方向，不继续路由或源组合搜索；公开辅助监督诊断符合范围，不等于报告完整K/seed方法交付。

**同族异类等预算迁移诊断阳性（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/same_family_transfer_protocol.json)与runner在34d589a先冻结；[结果](../research/outputs/crossworktree_direction_audit_v1/same_family_transfer_result.json)、[复核](../research/outputs/crossworktree_direction_audit_v1/same_family_transfer_audit.json)。补原within/cross-family之间缺失的同族异类对照：按类别名分macaroni与PCB，排除目标类别及同编号fold，固定hash取20正常+20异常源图；原30目标fold、unit384特征、source-only标准化、ridge=.01及评价保持。30个新头，CPU37.06秒，零encoder/GPU；旧cross-family结果原字节读取。

macaroni1/2、pcb1/2/3/4同族异类mean token AP为.37489/.33786/.24259/.32132/.27872/.34086，较跨族提高31.83/26.87/15.90/24.70/21.82/28.46pp，6/6超过预设10pp。600异常中折内正常rank≤10%的image count93→300、GTmax count17→202，诊断门通过；不是部署FPR或基线真实修复数。2593项采样隔离/旧行连续性/正常rank/汇总检查通过，最大误差5.55e−17；未独立ridge重拟合。该证据排除了训练图数作为这一次差距的唯一解释，未匹配缺陷类型/形态，不证明正常外观因果。已有DFTGL/局部源选择先例，不能把同族选择直接当创新；下一步先对齐共同漏检及实际源类型覆盖，不启动路由或重启去均值/残差STOP。

**相位/小波候选先例筛查（2026-11-02）。** [来源与范围](../research/outputs/crossworktree_direction_audit_v1/frequency_phase_prior_qualification.json)：既有局部Gram谱STOP不等于Fourier相位无效，但[PHOT作者PDF](https://perso.esiee.fr/~aigerd/phot.pdf)摘要已有纯相位表面缺陷检测；[WE-PaDiM官方README](https://github.com/BioHPC/WE-PaDiM)已有DWT子带特征选择；[WDAM v1 §3.2–3.3](https://arxiv.org/html/2603.02964v1)已有四子带可学习注意力及逆DWT重建。因此仅以相位/小波突出缺陷的泛化提案不晋级；这是先例边界而非实测失败，不启动参数搜索。PHOT未全文图审、WE-PaDiM未代码审，WDAM只读相关方法文本；不声称同预算可复现或性能等价。零新模型前向/GPU，原负结果保留。

**ResAD实际骨干尺寸与资格收束（2026-11-02）。** [结构回执](../research/outputs/crossworktree_direction_audit_v1/resad_backbone_shape_audit.json)：作者固定timm0.6.12在Python3.11导入时触发MaxxVitConvCfg mutable-default错误；未改作者代码，隔离cache安装0.6.13，并核验resnet.py/features.py与0.6.12字节相同。随机WRN、zero RGB224、一次CPU前向得到256×56²、512×28²、1024×14²，1.04秒。结合原train调度实验证实默认batch32/N_batch8192的flow组数12/3/0。非预训练准确率复现，未核验全部依赖等价；VQ/constraintor照常更新，不把整个粗尺度称为未训练。validate.py69–98及114–150静态读取显示各尺度参与评分，未量化最终影响。

**决策：默认ResAD++暂不作为合格强对照启动60轮训练。** 先前目标GT选模、裁剪损失和本次flow调度均要求显式受控改版；修补工程不是创新。源资格审核至此收束，后续若具体候选确需此对照，再冻结无目标GT选模、保全视野、完整flow更新及成本的改版协议；不将默认实现不足作为新方法优势。下一筛选回到47共同高重叠失败及全正常对照寻找有区别于既有负结果/先例的可检验信息来源，保留原预算和STOP。

**ResAD源内容身份复核（2026-11-02）。** [当前服务器回执](../research/outputs/crossworktree_direction_audit_v1/resad_source_identity_result.json)重新读取5354源图像及1258 mask，共6612文件，SHA全部与既有MVTec manifest一致；与冻结1202 VisA开发图像SHA集合无精确字节重叠。CPU四线程14.69秒，无新解码/encoder/GPU；目标SHA沿用冻结协议，本轮未重读目标图片。非近重复/语义同一性检查，不覆盖全部VisA身份，不是模型有效性。源内容一致性关口通过；实际骨干形状、视野保持、完整flow更新和目标GT隔离选模仍待形成有界运行协议。

**ResAD++ flow 调度检查（2026-11-02）。** [CPU回执](../research/outputs/crossworktree_direction_audit_v1/resad_flow_dispatch_audit.json)从固定0afc30e源码抽取未改动train函数，用可微dummy decoder及替代loss/boundary辅助函数验证正常mask路径：给定batch32、56/28/14尺寸、N_batch8192，epoch0和10的decoder调用/更新均12/3/0，与整除循环一致。实际timm骨干尺寸尚未实测；不是完整flow训练、异常loss验证或性能结论，VQ/constraintor不在检查范围。probe首次缺math导入失败已记录并修正。60/100epoch按现有源数量及drop_last分别9480/16160训练batch；不据此估计耗时。暂不启动全量ResAD；下步核实实际特征形状及源内容身份，只有形成有界且目标GT隔离的对照协议后才运行。强对照资格审核不能算新方向获支持。

**ResAD++源监督及裁剪视野核查（2026-11-02）。** [源码/输入范围审核](../research/outputs/crossworktree_direction_audit_v1/resad_input_scope_audit.json)在同一0afc30e读main.py、datasets/mvtec.py/visa.py、classes.py、utils.py和extract_ref_features.py相关路径：MVTec→VisA的seen/unseen类别分开，前10epoch正常train流，随后MVTECANO读取源train+test（含源异常及mask）。这是额外源监督，不因目录名test就等于VisA目标泄漏；跨数据集字节去重尚未做。源参考从train/good用未排序os.listdir加randint有放回抽样，无显式排除当前normal query，故可重复/自匹配；未量化效果，不当新颖贡献。

`00c755a`先封存scripts/research/preflight_resad_inputs.py，再运行[CPU输入预检](../research/outputs/crossworktree_direction_audit_v1/resad_input_preflight_result.json)：源15类目录3629 train正常、467 test正常、1258源异常，关联mask无缺项，仅目录与存在性检查、未全源hash/decode。第一轮误查上一级data/mvtec_ad显示0，进入raw后确认数据齐备，不能把目录层级误判为数据不可用。600目标mask逐份原SHA核验，按作者Resize(int224,nearest)+CenterCrop224实作：resize消失0、中心crop完全消失7、部分裁掉23；完全丢失均macaroni2。47优先难例中macaroni2/051全失、另4例部分损失。此为mask几何检查、非RGB语义可见性或模型检测结果；5.85秒CPU、零encoder/GPU。

1207项源/协议hash与保存几何算术复核通过，未另写插值实现或人工审图。后续须分别声明作者裁剪视野与全视野受控版本，不能将7例裁除后的无GT评价当原任务收益；也不能把预处理修正当CVPR创新。现有venv缺timm/FrEIA、检测头未取得，尚未装环境、下载骨干或启动训练。先冻结源隔离选轮次、输入身份与有界资源preflight，再决定强对照成本。目标ACTIVE，无新方法GO。

**峰值汇聚前提与ResAD强对照资格（2026-11-02）。** [GT峰值诊断](../research/outputs/crossworktree_direction_audit_v1/common_miss_peak_audit.json)核验649份旧缓存（47异常+602正常）SHA；native32、angle0 DINO最近邻距离中，47共同高重叠例只有3例GT最大值的正常峰值重叠≤10%，整图最大值则5例。不是完整旋转/PCA/smoothing后的AD复现，GT峰值是oracle，完整正常池含历史校准；不据此排除利用新空间/特征信息的方法。仅说明当前没有充分依据把“换峰值聚合”作为下一创新；不与正常池不同的类别内监督probe数值直接比较。

[ResAD官方源码资格](../research/outputs/crossworktree_direction_audit_v1/resad_strong_control_qualification.json)固定[0afc30e](https://github.com/xcyao00/ResAD/tree/0afc30e97cd340d80bd11ee9bcfdb6da50014d8d)：README明确当前为改进ResAD++，不是NeurIPS2024精确实现。读取README、main.py训练/测试/选模路径及文件树；main.py173–238每轮在unseen目标类测试，并在目标pix_AUPRO改善时保存checkpoint。此默认选模不符合本项目目标异常标签隔离；未复现作者分数，不推测其影响幅度。默认100epoch、README建议约60epoch；源normal/anomaly两条数据流和mask可见，loader具体来源还需审核。224px WRN骨干亦不同于现有448DINO。

官方HF目录列ResAD-data.zip与brats.zip；只读取434052462字节ResAD-data.zip末1MiB，HTTP206范围正确、866中央目录项、均位于data前缀，无checkpoint扩展名。README/仓库文件树亦未找到训练头下载；不声称所有外部发布都不存在。未下载全包或解码图片，ImageBind链接只是骨干。本轮因此具备源码入口、尚无现成合格检测器；后续如采用，先核源数据/参考身份、固定独立于目标GT的训练轮次、预算与正常运行点，再运行有界preflight。强对照不是新方向；零新模型forward/GPU，目标ACTIVE。

**形变候选去重与编辑配对数据资格（2026-11-02）。** 本轮停止继续堆同类病例统计，复筛“从正常参考学习允许形变”的候选；本地既有geometric_topology_prior_audit已覆盖配准分布、变换先验及正常校正，属恢复旧先例，不重启几何Jacobian配方。[本轮来源记录](../research/outputs/crossworktree_direction_audit_v1/edited_pair_projection_qualification.json)另核查[CPMP作者SSRN摘要](https://ssrn.com/abstract=6986033)，索引posted2026-06-23，direct landing403；只读索引摘要/元数据，未读全文、图或源码。作者描述用多模态编辑器在MVTec-AD/VisA生成及修复缺陷，共1816编辑图并含pair/mask/prompt，学习多分支特征到正常流形的投影。因此通用编辑配对＋正常投影不是空白。

定向题名/作者/GitHub/HF检索未定位可核验的数据下载、源图身份表或checkpoint，**不能把论文写有数据集等同公开数据已经可用**，也不声称作者绝无公开发布。MVTec-only辅助子集、VisA目标泄漏隔离、编辑局部性/配准、许可及训练预算均未验证；编辑pair不等于同实物真实缺陷前后因果配对。本轮不下载训练、不声称性能负结果；无新GPU/encoder/fit。未来若获得公开payload须先重新做来源资格，不能沿用旧MIRAGE被排除的目标源图。47例只是病例优先级、完整评价预算及所有旧STOP保持，目标ACTIVE，无方法GO。

**共同漏检的运行点与分数区分能力再分离（2026-11-02）。** [统一正常池回执](../research/outputs/crossworktree_direction_audit_v1/common_miss_operating_point_audit.json)对68个共同no-alert病例重算每种原评分的正常排名。先核实旧六配置与APRIL正常图路径集合完全相同（六类共602图），再按类别采用同一完整正常池。读取probe_april_transfer.py:43–109确认learned-map只逐图计算一次，fold进入阈值阶段，故该臂跨fold原分数可作描述性排序；并不外推到不同fold重新训练的ridge头。

68中21例至少一种原评分的正常重叠≤10%，47例全部>10%。47分布mac1/2、pcb1/2/3为4/16/8/10/9，单类型chip13/crack2/scratch3/spot1/melt10/missing10/bent5、混合3。APRIL在完整同类正常池下只有1例≤10%，只取同fold约20正常时是11例；两种分母与逐图结果均保存，不能把小池排序当更强区分能力。1429项路径、旧整数排名、另法sorted/bisect排名复核通过，零新forward/GPU/拟合。全部正常池含历史校准正常，因此是经验重叠、不是独立FPR认证；21例也不构成可部署恢复，因为逐图选评分使用oracle。

下一机制优先解释47例的跨正常分数重叠；这是病例优先级，不是新验证集或只在47例上报收益。未来方法仍须冻结完整异常/正常评价及已检出缺陷保护，旧600异常和正常预算不因子集而缩减。不得将该47例宣称“表征无信息”，也不为21例重调目标异常标签阈值。目标ACTIVE，尚无方法GO。

**将辅助读出错误重新对齐真实基线失败（2026-11-02）。** [逐图交集与来源审核](../research/outputs/crossworktree_direction_audit_v1/transfer_failure_alignment_audit.json)以完全相同600异常路径连接旧六配置、等预算跨族ridge、APRIL及公开类型；3000项六配置/AD持续漏检、APRIL分数与GT分数阈值判断复核通过。六配置包含三AD seed、合计四种架构，不是六独立模型；APRIL另有不同骨干、辅助监督与fold校准，不能把交集写成同预算比较。

此前407张AUC>.5/AP<.1的跨族尾部病例中，248张至少有一个旧配置同时alert且GT any-hit，58张旧六配置全部no-alert，加APRIL后46张仍全部no-alert。全部600则为377张有旧配置alert+GT hit、87张六配置no-alert、68张再加APRIL仍no-alert。此前六例尾部审图仅macaroni1/001仍属于后一交集；其余五例不能据辅助ridge失败就称为各模型共同瓶颈。单图择优是oracle组合、GT any-hit不是完整定位，也不代表某一个可部署算法覆盖所有248/377例。

68共同no-alert分布macaroni1/2、pcb1/2/3为8/18/11/12/19，pcb4无；61单类型为chip14、scratch6、crack3、spot2、melt17、missing13、bent6，混合7另记。该描述性交集只用于研究病例优先级，未创建新的通过门槛、重选阈值或新测试集；no-alert不等于表征没有证据。melt连接等旧失败配方已回查，不能因新交集重启。**后续不再仅围绕辅助线性头自造的误报继续改模型；候选需对原任务共同难例有机制证据，并同时纳入正常成本及已检出缺陷保护。** 本轮零新forward/GPU/训练，持续目标ACTIVE，无方法GO。

**固定非线性读出对照STOP，不能外推所有非线性模型（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/nonlinear_readout_protocol.json)和scripts/research/probe_nonlinear_readout.py先在`32cc3f5`冻结：原60个within/cross-family模型、40图预算、测试身份、source-only标准化、ridge=.01及384拟合系数全部不变；只将单位特征换为固定seed17 Gaussian投影后的384维ReLU，隐层不训练，不扫seed/width/ridge。该对照用于约束线性诊断的解释，不声称新方法或完整非线性强基线。

[结果](../research/outputs/crossworktree_direction_audit_v1/nonlinear_readout_result.json)：跨族AP相对线性增量mac1/2、pcb1/2/3/4为+0.694/−2.490/−2.314/−1.104/+1.563/+5.779pp，1/6达到预设5pp，未达4/6，且两个类别超过允许2pp下降；正常排名≤10%例数image93→94、GT17→15。固定映射STOP。类别内AP全部下降2.05–6.11pp，因此不能据这一较弱映射反推非线性表达无用，更不能把线性失败写成特征缺失或所有generalist模型失效。60模型CPU48.91秒、零新encoder/GPU。

[复核](../research/outputs/crossworktree_direction_audit_v1/nonlinear_readout_audit.json)2562项训练/测试身份、原协议/结果/源码哈希、saved-row正常排名及汇总计算通过，最大误差1.11e−16；单assistant另一段计算，未独立refit/token预测。初次本机投影哈希检查失败已记录：本机NumPy2.4.6与服务器1.26.4重生成矩阵仅1/147456元素不同，差5.55e−17，具体平台/库根因未隔离；在原服务器环境重生成后与原实验projection SHA逐字节一致，保存replay数组身份。未修改fit/score/门槛或通过调容差掩盖哈希失败。旧STOP保留，目标ACTIVE；本轮没有可晋级的新方法。

**高分正常尾部空间审图（2026-11-02）：正常产品结构混淆，非方法GO。** [协议](../research/outputs/crossworktree_direction_audit_v1/transfer_tail_review_protocol.json)与scripts/research/review_transfer_tail.py在`e2f2348`先冻结：每类从既有AUC>.5/AP<.1集合按路径取首张异常，并取同fold最高image-score正常对照。6个旧跨族线性头按原40图/ridge重拟合，12图所有保存score/AP/AUC等与旧值差<1e−12；6.61秒CPU、零新encoder/GPU。[回执与审图](../research/outputs/crossworktree_direction_audit_v1/transfer_tail_visual_review.json)保存6panel/12map哈希、逐图坐标与原分数；18产物SHA和54项保存数组检查通过。实际看过全部六组RGB：绿色为GT相交token，红色为异常图top10非GT token，黄色为正常图top10token，非阈值检测框。

选中mac1/2的高分非GT区域主要为正常切口、端部及曲边；pcb1/2/4为印字、焊点、元件周围和板边，正常图也可见相似响应；pcb3另混有透明LED、板边/阴影/背景区域。60个选中非GT高分token有55个离GT超过一格Chebyshev距离（逐类10/10/10/10/7/8），不能仅用紧邻GT扩散解释其空间位置，但ViT上下文感受野的因果影响未排除。超过各图GT最大分数的非GT token数依次46/7/87/51/35/7，明确存在高分干扰。此为按分数条件选择的6异常+6正常案例，不是全局比例、物理因果或人工标注验收；GT用于诊断选点，不是部署信号。单纯外部背景抑制不足以覆盖这些例子，不据此重启已撤回部件代理或已停止背景方案。后续候选应提供区分正常结构与真实破坏的新证据并对正常成本验证，目标ACTIVE。

**跨族分数方向核查与相对响应先例（2026-11-02）。** [saved-row诊断](../research/outputs/crossworktree_direction_audit_v1/transfer_sign_audit.json)核对旧等预算结果SHA，600异常逐图配对：跨族token AUC<.5为100例，类别内为4例；六类跨族中位AUC依次.847/.834/.841/.764/.702/.692。407例同时AUC>.5且AP<.1。因而整体排序方向反转不是这批线性读出的主导现象；AUC/AP差异与高分正常尾部、类别不平衡相容，但没有raw score-tail或物理纹理因果验证。GT仅用于事后诊断，无翻分数、重拟合、阈值或新门槛，不能推广到完整generalist模型。1800范围检查及逐类计数保存，单assistant复算；零新forward/GPU。

[LRAR资格记录](../research/outputs/crossworktree_direction_audit_v1/relative_response_prior_qualification.json)来自[出版社索引摘要/引言及section snippets](https://www.sciencedirect.com/science/article/pii/S0031320326017371)，直接访问403，非全文/实现审核。其PCL对比normal/abnormal prototypes，NRS以margin约束正常区域中的正常响应超过异常响应；因此普通相对原型对比/正常分支压制不能当新机制。目标异常参考是否必需、精确mask监督、源/目标预算与公开权重仍未核明。期刊期号为2027年2月，首次上线日期未核实，不将期号误作首发时间。当前不启动全局符号翻转或通用正常优势损失；继续寻找有区别的机制，旧STOP保留，目标ACTIVE。

**图像—掩码对应关系诊断通过，非方法GO（2026-11-02）。** 前一轮完成受控正常反例实验，属新增证据而非空转；本轮检查跨族失败前提中的类别内监督优势是否只由图像级/静态位置关联支撑。[协议](../research/outputs/crossworktree_direction_audit_v1/mask_coupling_protocol.json)和scripts/research/probe_mask_coupling.py在`b6bbbde`先冻结；30个原within训练集各20正常+20异常，paired与reassigned共60模型。仅在同类训练异常图之间按路径排序循环交换mask，保留完全相同的40张RGB、20异常mask集合及图像总权重，测试fold隔离、ridge=.01不变。单次固定置换不提供随机化显著性检验，所有图均development，监督诊断不是目标normal-only部署方案。

[结果](../research/outputs/crossworktree_direction_audit_v1/mask_coupling_result.json)：macaroni1/2、pcb1/2/3/4的paired/reassigned mean token AP分别.6924/.1642、.6328/.0809、.5763/.2604、.5017/.1905、.4325/.1805、.5235/.2986；差距22.50–55.19pp，6/6超过预设10pp、通过至少4/6的诊断门。**只支持图像特定mask对应关系对该读出重要，不证明RGB缺陷内容物理因果、非全部捷径排除、更不是新方法GO。** 交换会同时破坏图像特定几何与纹理关联；原前景/部件等因素仍可能混杂。

[输入复核](../research/outputs/crossworktree_direction_audit_v1/mask_coupling_input_audit.json)保留每个donor及缓存SHA：交换后原阳性位置平均保留率mac1/2为1.83%/.62%、PCB1/2/3/4为15.73%/9.76%/9.29%/26.17%；尤其PCB4不是完全移除真实监督。[结果复核](../research/outputs/crossworktree_direction_audit_v1/mask_coupling_audit.json)18305项预算、身份、mask集合、saved-row正常排名/汇总及paired臂与旧等预算结果逐行一致通过，最大误差1.11e−16；同assistant另一段计算、未独立refit或重建token预测、非人工验收。60模型CPU89.82秒、2404输出行、零新encoder/GPU，远端进程已结束。

下一选题应解释并解决“具图像特定监督价值的局部判据为何不能跨产品迁移”，而不能只提出消除静态位置模板或泛化背景去偏。此前signed residual、normal-anchor、normal-guided selection和简单加入目标正常的各自STOP不因本诊断重启；继续核查具体机制与公开可控证据，目标ACTIVE。

**目标正常反例纠正跨族读出：部分收益，固定配方STOP（2026-11-02）。** 用户授权持续选题后，以此前等预算跨族失败为动机，检验“源缺陷证据是否可被少量目标正常反例纠正”，不把该解释当已证实因果。[协议](../research/outputs/crossworktree_direction_audit_v1/normal_counterexample_protocol.json)和scripts/research/probe_normal_counterexample.py在`f321df9`先冻结；保留原20源正常+20源异常，分别增加4目标正常或4源正常，60模型/5 query folds，两臂同为44拟合图，固定ridge=.01、原图等权。目标异常不参与拟合；目标正常选择仅身份hash，排除当前query fold。公开VisA缓存，辅助源异常像素监督单独披露，不称纯normal-only或正式K4基线。

[结果](../research/outputs/crossworktree_direction_audit_v1/normal_counterexample_result.json)：macaroni1/2、pcb1/2/3/4的mean token AP增量分别+5.744/+3.319/−0.004/+12.977/+5.058/+4.972个百分点，仅3/6达到预设≥5pp、未达4/6门槛；PCB4接近也不改判。经验正常排名成本≤10%的image score例数102→189、GT最大分数例数18→66，说明存在局部收益；后者依赖GT、不是可部署召回，前者也不是独立正常校准FPR。当前固定配方STOP，不调权重/样本数/ridge救门槛，不把失败外推为所有目标正常适配无效。仅正常反例降低误报不证明“正常纹理”物理因果；尚无独立机制或CVPR方法GO。

60次CPU拟合64.04秒、零encoder/GPU、2404行。[复核](../research/outputs/crossworktree_direction_audit_v1/normal_counterexample_audit.json)2751项身份、预算、saved-row正常排名和汇总检查通过，最大误差8.33e−17；同assistant另一段计算，未独立重拟合或重建token预测，非人工验收。所有样本为已曝光development、单次确定性支持选择，5 folds不等于5独立reference seeds。正常反例/困难负例学习非新方法；补查[2304.02221v1摘要](https://arxiv.org/abs/2304.02221)已讨论源异常监督且目标无异常的适配、域条件解码与加权损失，只读摘要、未声称工业像素实现等价。旧DFTGL、InCTRL及hard-negative排重仍保留。持续目标ACTIVE；下一候选须有独立于简单负例训练的机制依据，不重启本配方。

**条件层间预测候选取消：恢复FBFT直接先例（2026-11-02）。** 旧[小缺陷诊断](../research/outputs/crossworktree_direction_audit_v1/failure_size_proxy_audit.json)已记录FBFT；本次不是发现新论文，而是补读[2407.04092v1 §3/Eq1–4](https://arxiv.org/html/2407.04092v1)。冻结ViT的两个层在相同patch位置通过两个共享MLP双向预测，只用同类正常图拟合，训练cosine loss、推理Euclidean残差相乘。由此可确认“正常数据学习层间变化、异常以条件预测误差显现”已被直接覆盖，不能当作区别于层融合的新贡献；仅换ridge、小骨干或少shot不足以成立。原文把contextualization/de-contextualization映射可逆性作为假设，不能引用成已证明的缺陷因果机制。此次只补读方法文字/公式，未审图或源码，未复现实验，也不改变此前publication资格边界。取消上一条中通用条件层间预测的候选保留状态，未启动新编码/GPU；已完成的真实失败诊断和所有STOP保持，目标ACTIVE。

**层选择/融合先例与公开实现资格（2026-11-02）。** [核查回执](../research/outputs/crossworktree_direction_audit_v1/layer_selection_prior_qualification.json)：ALF出版社索引摘要已有按响应分布估计每图每层权重，基于transductive MuSc；未读完整方法，不能声称同预算实现。FARAD官方README描述伪异常评价选层窗口、频率路由；固定commit9fe245e的main.py仅12行，AST确认调用main但无定义/导入，不能当可直接复现的层选择实现；未反编译pyc或运行模型。通用选层/融合已非空白。旧late2仅合成上下文机制且已失败，不能冒称真实缺陷逐层证据；1202缓存仅末层。更具体的条件层间变化需先排查单层/融合/特征预测先例并提出区别假设，当前未冻结新实验，零前向，无方法GO。

**正常/异常引导与残差代理先例边界（2026-11-02）。** [原文及源码回执](../research/outputs/crossworktree_direction_audit_v1/residual_guidance_supervision_audit.json)：NAGL v1已有正常/异常双分数及残差→query异常代理；官方commit5466edf的detection.py实际从目标test/type取异常参考并读mask，异常query按同目录选参考、正常query随机类型。query循环遍历该目录全部文件，所读评估路径未排除所选异常参考；未跑数据/权重，不声明论文分数膨胀幅度。VisA单异常目录不等于细类型oracle，须与MVTec区分。其额外目标异常、掩码、目录路由及参考查询重叠不符合本项目正常参考对照预算。HNQ-GAD的CVF官方摘要已提出残差引导support正常性代理；PDF403，仅摘要审读，不能声称实现同构。通用双引导/残差代理不是新贡献，监督设置不同也不自动成立创新。零新前向，无方法GO，继续筛选具体区别机制。

**完整空间标注先验对照（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/spatial_label_prior_protocol.json)及runner在6c09cc5冻结；[结果](../research/outputs/crossworktree_direction_audit_v1/spatial_label_prior_result.json)、[复核](../research/outputs/crossworktree_direction_audit_v1/spatial_label_prior_audit.json)。沿用等预算实验30个同类fold及每头20正常+20异常源图，构建32×32逐位置GT频率与每图正负平衡加权频率两臂，无平滑/移位调参。1202缓存哈希验证，零编码/GPU、CPU1.17秒。每类取两模板中更高mean AP作强对照：macaroni1/2、pcb1/2/3/4为.0724/.0187/.2104/.0913/.1042/.3849；局部读出差距.6200/.6141/.3658/.4104/.3283/.1387，预冻结≥.10且≥4/6条件实际6/6。pcb4静态位置规律明显，但仍不足以解释全部局部读出优势。两个模板在同fold所有正常/异常图输出相同，无图像级判别能力。4822项保存分数/独立分组rank AP/AUC与汇总核对通过，误差≤3.34e−16；未独立重拟合读出或复核原始像素。所有数据仍为监督development；排除的是这两个固定空间先验，不是图像条件位置伪线索或全部上下文混淆，无方法GO。

**正常参考引导的辅助源选择排重（2026-11-02）。** [原文回执](../research/outputs/crossworktree_direction_audit_v1/normal_guided_source_selection_prior_audit.json)：DFTGL预印本v1 §3.1.1/Eq1–3/Algorithm1已对每个源训练5epoch，以目标正常特征方差增量和median+N×MAD筛源；随后目标MixUp引导。已下载原PDF并固定SHA，阅读方法文字，未审图/代码；2025期刊版仅核对出版社索引方法摘要，全文403，版本差异未核实。AAAI2020 localized unsupervised instance selection的官方摘要也明确选择带标签源样本、结合未标目标；未读全文，不宣称工业像素实现同构。通用正常引导源选择不是空白；我们的异常监督读出设置不同，但还没有证据支持独立于正常分布选择的新准则，因此不为普通normal affinity启动矩阵扫查。零新训练/编码，目标ACTIVE，无方法GO。

**等预算scratch形态补充审图（2026-11-02）。** [选择/审图回执](../research/outputs/crossworktree_direction_audit_v1/budget_scratch_visual_review.json)：从83双侧有类型覆盖目标中，每类按路径取前2个不在旧scratch_semantics_review的样本，共10图，pcb4无剩余；不是全历史未见数据。20源RGB/mask哈希通过，实际查看10个GT框裁片与二值mask，初版低对比mask显示修正并保留哈希记录。观察到单弯线、宽亮带、多平行线及铜白混合密集痕迹；macaroni2/082的GT细曲线不应等同附近整条显眼亮带。缩放不同，不能凭图量化宽度；此现象也非标注错误证明。没有同缺陷跨材料或无缺陷配对，因此83例同名控制不能冒称形态控制，暂不立项材料条件适配。单assistant审图、非独立标注验收，零模型前向；旧STOP保持，下一机制需明确控制外观/标注范围。

**等预算实际源样本的类型覆盖复核（2026-11-02）。** [逐图覆盖回执](../research/outputs/crossworktree_direction_audit_v1/budget_transfer_type_coverage_audit.json)由scripts/research/audit_budget_transfer_types.py复现。不是复用整类类型列表：逐个读取60个冻结模型实际20张源异常图，连接公开类型文件名标签，保持模型/测试fold/正常对照不变。600目标中83张为单类型且两臂实际源集合均覆盖其类型，全部为scratch；同类AP逐图胜83/83。macaroni1/2、pcb1/2/3合格数16/18/14/14/20，同类减跨族mean AP为.542/.606/.630/.515/.477；pcb4仅1例，差.040，不能作类别推广。源scratch数量仍不同，同名不等于同形态/严重度/采集条件，未做像素类型QA，不能据此证明材料依赖。此为事后子集诊断，无新门槛、无重选样本/训练/GPU。旧全类同名类型诊断保留；本次新增的是对等预算实验实际源成员的覆盖检查。下一步需具体形态证据后再决定机制，不据类型同名直接设计新适配器。

**等样本预算跨族读出诊断完成（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/budget_matched_transfer_protocol.json)与runner在c33b816冻结；[结果](../research/outputs/crossworktree_direction_audit_v1/budget_matched_transfer_result.json)、[复核](../research/outputs/crossworktree_direction_audit_v1/budget_matched_transfer_audit.json)。每头20正常+20异常源图，同类来源排除目标fold；跨族来源按类均分。六类×五fold×两臂=60头，L2单位局部特征、source-only标准化、ridge .01；两臂使用完全相同测试图和fold正常对照。零新编码/GPU，CPU6线程69.43秒，2404预测行；6232项预算、身份、保存行正常成本及汇总复算通过，未独立重拟合或重建token预测。远端/本地SHA一致，进程已结束。

同类/跨族mean token AP：macaroni1 .6924/.0566，macaroni2 .6328/.0692，pcb1 .5763/.0836，pcb2 .5017/.0743，pcb3 .4325/.0606，pcb4 .5235/.0563；预冻结差距≥.10且≥4/6类的诊断条件实际6/6。支持“训练图数量不能解释全部迁移落差”，不支持把差距全部归因于类别本身：形态、正token数、来源多样性及采集组仍不匹配。所有数据为development且使用异常GT，非normal-only部署方法、非CVPR创新证据。后续优先寻找可区分形态/正常材料依赖的具体机制；旧同名类型子集、残差及去均值STOP不变，不做无依据的适配器扫参。边界/内部边缘路线回读仍无新增支撑，未重启。

**复杂背景合成PAD来源资格（2026-11-02）。** [发布包核查](../research/outputs/crossworktree_direction_audit_v1/pose_background_source_qualification.json)：作者README指向公开Figshare30521012 v4，CC BY4.0，ZIP873883394bytes。仅读取尾部1MiB和一个元数据条目，中央目录2440项，9类900训练图/1053测试图/433mask，测试有13对象×9视角文件编号。Amphibious相机JSON的100帧全为train/good，size/CRC通过；其他JSON及图像未解码，整包MD5未验证。论文§3.4背景在同对象视图内固定、不同对象间移动，未建立固定缺陷/视角的背景干预对；不能拿多视角文件名代替该资格。仅为公开合成辅助源，无方法GO，不启动GPU。PL-SCEA已在旧locality文献表中，本次重读不算新方向；late2及四角STOP保持。

**局部可读出证据边界复核（2026-11-02）。** [逐图配对复核](../research/outputs/crossworktree_direction_audit_v1/readout_locality_evidence_audit.json)由scripts/research/audit_readout_locality.py复现，600异常图及183持续漏检子集共3915项身份/常量对照检查。原token指标是同一异常图内GT与非GT比较，局部读出AP胜二次坐标先验584/600；整图均值重复臂AUC恒.5、AP为GT占比。因此空间常量的整图偏移不足以解释定位阳性，不能以此再开去偏移实验。整族留出AP胜坐标先验：macaroni1 96/100、macaroni2 95/100，pcb1–4分别24/23/16/14；跨族PCB局部证据弱，并非仅报警阈值问题。两种拟合的监督预算不同，不能把差值全部因果归于类别迁移；上下文相关空间伪线索仍未排除。正常成本池不同（fold内/全类），本次不直接比较FPR。零训练/编码/GPU，仅重析既有development，不是新方法阳性。下一步只追有独立公开控制的具体局部内容/上下文机制，保留所有旧STOP。

**正常锚点与跨类异常方向排重（2026-11-02）。** [原文核查](../research/outputs/crossworktree_direction_audit_v1/normal_anchor_transfer_prior_audit.json)：DE-CLIP §3.2–3.3已有跨类方向替换及正常均值锚点；Res²CLIP v1 §3.2已有query减正常参考、文本异常减正常、残差投影及可学习适配。不能把通用“去类别差异后迁移缺陷方向”作为新贡献。它们不证明本项目跨族失败已解决，也不证明所有DINO对齐算子相同。此次仅方法文本排重，未复现性能、未跑GPU；旧有符号残差、去均值及同名缺陷迁移负结果保持。后续先找能区分已有方法的具体失败条件及公开分组证据，再冻结实验；目标ACTIVE，无方法GO。

**局部特征谱差异固定探针STOP（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/local_spectrum_protocol.json)commit fe63144在运行前冻结；[结果](../research/outputs/crossworktree_direction_audit_v1/local_spectrum_result.json)、[复核](../research/outputs/crossworktree_direction_audit_v1/local_spectrum_audit.json)。固定3×3反射padding的unit-token邻域，中心化Gram特征值按trace归一；比较query与原最近正常token邻域的谱L1差。普通trace变化绝对差/9作为局部变化强度对照。K4 seed17 angle0全部1202图；normal d1 decile内每图等权比较GT token与正常图token。≥4/6类需谱AUC≥.55且同时超d1及trace对照≥.02，实际0/6。

条件AUROC（d1/trace/谱）：macaroni1 .58413/.52109/.50379，macaroni2 .59639/.54847/.52606，pcb1 .62260/.56894/.49607，pcb2 .56506/.45965/.55185，pcb3 .54409/.45989/.46520，pcb4 .53081/.48625/.48796。零encoder，共享query阶段GPU6.064秒（参考描述子准备未单独计时）、wall18.480秒、峰值79828992bytes。全部1202 d1/索引/GT与旧angle0结果相等；独立rank AUC及mean/gate共7419检查，最大误差4.29e−14。descriptor另以合成随机特征6位置（含四角）直接float64 SVD对照，最大误差1.43e−7；未独立重建真实全部Gram。停止该谱信号，不翻转符号/换窗口/挑特征值；不外推所有邻域关系无效。GaugeDefect已研究局部中心化特征框架与关系几何，此处不是其复现或首次关系建模创新。没有新检测器收益、没有held-out FPR结论；目标ACTIVE。


**ISP-AD重复采集配对资格未建立（2026-11-02）。** [回执](../research/outputs/crossworktree_direction_audit_v1/ispad_pair_identity_qualification.json)：作者[论文v2](https://arxiv.org/html/2503.04997v2)§3.2.5提到同缺陷可能在不同位置、ASM照明下重复出现；这不是同一实物缺陷前后配对。作者仓库commit cce20cdc及Zenodo concept14911042→version14911043实查。unsupervised.zip 425983226bytes，只读末2MiB（HTTP206范围验证），完整central directory1101707bytes/9439entries解析通过；未下载整包、未验整包MD5或解码PNG。目录无独立实物/重复缺陷pair manifest；顺序编号不能用于跨模态连接。CRC/大小验证提取changelog和license，未给配对信息；loader只验证图像-mask同stem。监督HDF5、PNG内嵌信息未查，不能声称所有潜在身份线索均不存在。

作者已披露ASM异常裁块边框伪影及裁剪建议；监督实验用test作validation亦见§4.2，不能照搬为独立确认。旧四角干预已经STOP，不以这项资料重启背景去偏或将已披露伪影包装成创新。该数据尚不能支撑我们所需的真实缺陷/采集变化成对验证；零模型运行，VisA目标不变，无方法GO。


**反向匹配竞争附加信号STOP（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/reverse_competition_protocol.json)在commit80e7f03冻结；[结果](../research/outputs/crossworktree_direction_audit_v1/reverse_competition_result.json)、[复核](../research/outputs/crossworktree_direction_audit_v1/reverse_competition_audit.json)。对query q最近参考r*，再找该参考在当前query图的最近token q*，regret=d(q,r*)−d(q*,r*)。同最近距离正常decile内，用正regret区分缺陷token与正常图token，每图等权；与旧gap实验的信号不同，保留旧STOP。全部1202图/24参考、K4 seed17仅angle0，零encoder。门槛≥4/6类conditional AUC≥.55且超同stratum距离≥.02，实际0/6。

距离/正regret条件AUROC：macaroni1 .58413/.54380；macaroni2 .59639/.49187；pcb1 .62260/.45318；pcb2 .56506/.52208；pcb3 .54409/.47779；pcb4 .53081/.43084。共享GPU5.063秒、总17.650秒、峰值168563200bytes。保存数组rank-AUC独立计算最大误差4.29e−14；1202图d1、最近索引与GT同旧angle0检索完全一致，未独立重建全部反向矩阵。无FPR/最终检测收益声明。正信号六类均弱于d1，停止，不翻转符号、不扫排除半径。HETMM互匹配与ReConPatch互近邻为已有先例；此探针只验证机制资格，不能主张互匹配首次创新。目标仍ACTIVE。


**IDEAL v3实现与CPS2D协议边界（2026-11-02）。** [IDEAL源码核查](../research/outputs/crossworktree_direction_audit_v1/ideal_v3_code_qualification.json)固定commit7198427；v3§3/4.1–4.4/C.4/D/G与源码确认NVE局部正常子空间消除已是先例，且附录接入正常参考方法。此次是旧normal_variation_eraser_prior_audit的版本/源码补充，不能算新方向。源码使用softmax加权近邻中心，论文Eq1为最近邻残差；实际复现必须区分。MIRAD分组不提供区别于该算子的机制，取消把通用normal-only PCA或单纯覆盖收益作为新方法验证的计划。

[CPS2D来源初查](../research/outputs/crossworktree_direction_audit_v1/cps2d_source_qualification.json)固定作者commit047e610；README称40产品/6缺陷、公开Drive仍注明partial。已看问题定义原图，seen/unseen样本符号不足以证明未见产品设计划分。ZIP116条，loader按query label_class取支持并读mask，活动12类配置与40产品映射未明确；不能直接当课程normal-only few-shot基线。CVF PDF两域直接读取403，未称全文审读；未下载数据或运行模型。保留MIRAD数据成果，继续找有具体机制及公开证据的候选，不因数据可用就立项。


**MIRAD全正常图案分组完成（2026-11-02）。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/mirad_normal_group_protocol.json)、[逐帧结果](../research/outputs/crossworktree_direction_audit_v1/mirad_normal_group_result.json)：单assistant检查15张contact sheets覆盖228正常训练图，记录307个对象、10个图案家族；149单对象、79双对象。新增A橙围裙动物和D红帽绿背带动物；镜像外观归同图案家族，不声明SKU或物理实物身份。背景165黑/41绿/12蓝/8黄/2不确定（122、124）；所有10家族都有黑绿蓝单对象图。零未知图案标签不等于独立标注准确率；尚无第二标注者。228源文件SHA/size/CRC共684检查通过，集合与预冻结228条完全一致。

这支持设计/背景分开控制的最小正常探针，但蓝背景每家族仅1–2单对象图，不能做可靠分组尾部阈值。全部228为development；不能混入独立确认，也不能把人工家族标签作为免费推理输入。未看异常测试像素/掩码、未运行检测器，未证明缺陷保留；VisA仍是报告主体。多对象需按全部家族排除泄漏，最初探针优先单对象，物理实物身份未知仍要披露。

原始来源初筛发现[IDEAL v3](https://arxiv.org/abs/2605.23231v3)摘要已提出normal-variation erasure与intrinsic deviation directions，并使用正常及异常参考；目前仅摘要审读，下一步读方法再决定最小探针，不能把“消除正常变化”或只改normal-only设定作为创新成立。目标继续ACTIVE，无CVPR方法GO。


**MIRAD整包目录与正常分组可行性（2026-11-02）。** [完整回执](../research/outputs/crossworktree_direction_audit_v1/mirad_archive_normal_qualification.json)：3402779062bytes下载完成，本地SHA `fe86e41428c2158384b5eea6c2f5cea503e45567c7c1856680036853fecbd7ff`；无作者整包hash，不能称作者hash验收。RAR解析6713entries/6526PNG：2398正常训练、654正常测试、1737异常测试和1737mask；每个异常文件按mask_文件名一一对应，计数与作者介绍一致。整包无非PNG文件，未验证所有压缩像素CRC或全部PNG内嵌元数据。

正常可行性检查预先按SHA256(mirad-normal-style-v1|path)排序，从rabbit_pendant/train/good228图抽16；仅解码这些正常图，16文件大小/CRC通过，均无额外PNG info键。审图支持花束图案跨黑/蓝/黄背景、旋涡脸图案跨黑/绿背景；5/16帧多对象，其中一帧同款两件。回执逐图记录视觉设计集合和背景，这不是物理实物ID、采集节点或光照标签，亦不是全类独立标注。16图已暴露为development，未解码异常测试图。

下一步可冻结正常设计/背景分组协议并检验标注可识别性，需把多设计同帧作为划分约束、披露正常人工标注成本；未见设计与采集变化应分别控制，不能仅随机划分或按背景替代node。数据现已能支持进一步资格检查，但没有模型收益或CVPR方法GO，VisA仍为主任务。原3.4GB包及16原图保留为实验来源，零GPU。

**MIRAD公开数据入口已实查，变体身份待核（2026-11-02）。** [来源/目录回执](../research/outputs/crossworktree_direction_audit_v1/mirad_source_qualification.json)固定作者仓库commit `3095b9177844a4344b13bba4c4878a0dba97ed5f`。论文数据说明与官方示例图显示多种合法设计变化；仓库仅README/LICENSE/六图，尚无逐图变体或节点manifest。官方Drive元数据为`MIRAD.rar`3402779062bytes；首次请求是Google大文件扫描提示，按其公开下载表单读取64KiB范围，HTTP206及Content-Range一致、RAR签名通过。无整包下载、无整体SHA声明。

RAR解析首20个命名条目均为building_block/ground_truth/combined/mask_000…019.png，全部位于已读prefix，无额外范围请求。仅此样本不能断言整包没有变体ID或其他元数据。该来源可继续核查“未见合法设计与缺陷”的问题，但需完整目录、正常数据的设计/采集分组、明确额外监督预算后才能冻结有意义实验；多对象、背景及设计变化可能共变。当前仅数据入口资格进展，零模型推理/GPU，无方法GO；不替换VisA主任务。

**ReinAD真实配对资格实查（2026-11-02）。** [源码与HDF5回执](../research/outputs/crossworktree_direction_audit_v1/reinad_pair_identity_qualification.json)核查作者项目链接代码commit `4eb5bffe07366dde96b92614202f5b0d01ee7108`，HF公开数据revision `cfdff64a23f293bf0d32fc53ac1898c470da5bfb`。下载最小train类别`cable_2.h5`（8343076 bytes），SHA与HF LFS一致。实际包含Images/Normal_0的100张、Normal_1的22张、Anomaly_0的39张及39张掩码；根属性仅category/split，检查到的各组/数组无额外属性。未读取图像像素或掩码内容，仅结构检查，不外推其余55类。

作者`utils.py:55-71`从类别正常图随机抽参考；`main.py:96-107`及训练loader传递类别而非实物身份。论文§3.1/§5.1相关文本也未给同一实物缺陷前后声明。因此contrastive pairs不能当作因果干预配对，Normal_0与Anomaly_0同块编号也不是对应关系。该公开资产可供辅助检测，但当前未资格化“真实缺陷变化与采集变化分离”的成对验证。没有新训练/GPU，VisA主体任务和旧负结果不变；继续寻找可验证机制，不把数据可下载写成研究GO。

**PCB4文字变化候选：固定OCR接口未通过（2026-11-02）。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/pcb4_ocr_feasibility_protocol.json)、[源码](../research/outputs/crossworktree_direction_audit_v1/pcb4_ocr_feasibility_runner.py)、[结果](../research/outputs/crossworktree_direction_audit_v1/pcb4_ocr_feasibility_result.json)。仅原16张normal-fit donor，SHA核对；原图0/90/180/270°，Tesseract5.5.2 English psm11，整图无裁剪/白名单/异常GT，统一token大写字母数字后精确FC75；64次CPU调用50.41秒，TSV先封存再关联原人工文字标签。两张positive均未识别（TP0/FN2），其余14张TN14/FP0；144项TSV哈希与独立解析检查通过。没有文字路由、屏蔽或新检测指标；不据此否定其他OCR模型，也不以GT裁剪追结果。

重新视觉检查并核对原panel SHA：Normal0952峰值落在FC75丝印，Anomaly045有紧邻75文字的小GT缺陷，因此“识别文字即抑制”缺少缺陷保护依据；板体/材料等共变仍未隔离。[OANet2403.11536v1](https://arxiv.org/html/2403.11536v1)方法及§4.1用OCR额外统计/文本特征和有监督分类，不直接覆盖本few-shot设定；[铭牌检测2503.03395v1](https://arxiv.org/html/2503.03395v1)§3.1/3.4/3.6及Algorithm1则已将MES预期字符串核验与ResVAE字符质量检测分开，内容与损伤分工本身有先例。本轮读上述方法文本，非全图表审阅或复现，不声称其数据公开。候选没有新方法GO，停止当前简单接口，不复活参考替换/条件校准已封存结论。

**Patch分散程度动机检查：STOP（2026-11-02）。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/patch_fragmentation_protocol.json)、[分析源码](../research/outputs/crossworktree_direction_audit_v1/patch_fragmentation_analysis.py)、[结果](../research/outputs/crossworktree_direction_audit_v1/patch_fragmentation_result.json)。复用600异常的448/32×32 GT占比及已有64个all-six normal-cost>10%困难标签，不改变原正常图成本或阈值。每类按GT总面积四分位分层，比较−max_patch_share与−面积识别困难缺陷的AUROC。macaroni1 .4267/.4571、macaroni2 .5167/.2832、pcb1 .4371/.5770、pcb2 .6573/.4902、pcb3 .5327/.4663；pcb4无困难正例不可评价。预定≥4/5类同时满足分散分数AUROC≥.60且超过面积≥.02，实际1/5，仅pcb2通过；不扫分箱、不改变信号方向。600文件SHA与36项AUC成对计数复算共636检查通过，零encoder/GPU。

这仅是否支持几何动机的诊断：GT分散也受形状、方向影响，四分位并非精确面积匹配，all-six困难也不是DINO单模型标签；不证明相位因果效应，不是GT-free检测器，未新测平移响应或正常FPR。此前stem线性互换实验也没有建立稳定缺陷特异模式，原STOP保留。文献方面，[Reviving Shift Equivariance](https://arxiv.org/abs/2306.07470)摘要已明确patch embedding、位置编码等影响平移性质；[Deep ViT Features官方补充§1](https://dino-vit-features.github.io/sm/assets/sm.pdf)明确以改变stride取得重叠patch。前者本轮读摘要、后者读相关文本，未复现；不能把普通平移融合/重叠token化包装为新方法。当前候选不晋级，继续寻找不同机制。

**参考审核删除身份实查（2026-11-02）。** [固定源码/发布树核查](../research/outputs/crossworktree_direction_audit_v1/reference_audit_identity_qualification.json)确认：作者提取脚本会写路径清单，但当前17个tracked文件中没有路径清单、特征或被删参考索引；结果CSV只记录删图数量。VisA加载器还会跳过当时不存在的文件，因此“官方split+seed”不能直接保证重建作者实际参考身份。原CLIP四层518与作者HF CLIP视觉特征不同，原DINOv2-S缓存也不等于作者DINOv2-L；不能把本地FC75排序当作其audit输出。

结论是证据不足，不是作者方法失败；保留作者PCB4多数改善的反证。当前宽泛“保护稀有正常以改进清理”不晋级，不为追逐该机制启动大规模复现。自行从公开数据重建实验是可行的独立条件，但必须先有可识别、非GT的区分机制及课程任务必要性；目前未满足。下一轮回到真实错误中的其他机制，目标仍ACTIVE，无新GPU。

**参考多样性与污染清理的区分：机制待验证（2026-11-02）。** [代码与作者CSV核查](../research/outputs/crossworktree_direction_audit_v1/reference_diversity_audit_qualification.json)固定作者仓库commit `463e891f264948142d576e502c1f5b912837262b`，[复算源码](../research/outputs/crossworktree_direction_audit_v1/reference_diversity_audit_reanalysis.py)只分析公开标量结果，没有新模型推理。作者audit为每patch对其他参考图mean5 L2，再取image max；median+1.5×1.4826×MAD阈值，最多删floor(.4N)，MAD极小时不删。因此不能拿本项目原CLIP四层1NN覆盖排名直接代替其LOO审核器。

统一取Setup B、无污染、N10/20、固定1.5倍率，与none成对，每backbone350cells：DINOv3/DINOv2/CLIP分别291/314/316cells有删图，135/153/164cells imageAUROC下降，119/122/113上升；总体均差−.00227/−.00323/−.00203。这是作者结果的新描述性聚合，不是独立复现、显著性检验或与作者其他scope headline矛盾。尤其PCB4五seed均差：N10分别+.0009/+.0036/+.0052，N20分别+.0002/+.0034/−.0011；多数改善，不能声称已证实清理破坏PCB4合法变体。

本地已知FC75正常变体补充参考有定位收益但图像召回代价，提供研究动机；公开CSV没有被删图片身份，无法把负效应归因为该变体或稀有语义。下一门槛是同一固定audit、明确reference身份的成对干预，同时检验真正污染与合法正常变化；在此之前不立“保留稀有正常”新方法，不以替换course可信正常参考设定制造问题。原先成像可观测性设想也尚无资格：mask面积/保留不证明RGB证据充分，ISDD出版商摘要已有主动成像方向，而现有公开配对资产未确认能支撑相同验证。当前无新GPU或方法GO。

**空间候选间隔诊断：STOP（2026-11-02）。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/spatial_candidate_gap_protocol.json)、[运行源码](../research/outputs/crossworktree_direction_audit_v1/spatial_candidate_gap_runner.py)、[结果](../research/outputs/crossworktree_direction_audit_v1/spatial_candidate_gap_result.json)、[复算与资源回执](../research/outputs/crossworktree_direction_audit_v1/spatial_candidate_gap_audit.json)。1202图（600异常、602正常），六类K4/seed17，仅0°参考，排除最佳候选同一参考内3×3位置后计算d2−d1；这明确是新受控条件，不是原八旋转基线复现。所有query与24个参考NPZ逐文件SHA核验、query/reference身份分离；零encoder，检索GPU共享计时8.01秒，总24.05秒，峰值110297088 bytes，任务已退出、显存释放。

正常图d1十分位分层，每层每图等权，GT只选择评价用缺陷token；小gap为预定异常方向。条件AUROC（d1 / −gap）：macaroni1 .5841/.4318、macaroni2 .5964/.4490、pcb1 .6226/.5261、pcb2 .5651/.5130、pcb3 .5441/.4604、pcb4 .5308/.4232。预定门槛为至少4/6类同时满足−gap AUROC≥.55且高于同层d1≥.02，实际0/6。停止该固定候选，不翻转符号、不扫分层数或排除半径。3735项保存数组哈希、排除规则和独立加权秩公式检查通过；AUROC最大误差4.39e−14，服务器/本地结果SHA一致。未独立重建全相似度矩阵；分层不等于精确匹配距离，因此既不能宣称已完全条件化，也不能否定所有歧义信息。

[Lowe原文§7.1](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)已明确比较最近/次近距离及排除同一对象对应的必要性（本轮仅读相关文本）。本实验只排除旋转与相邻位置重复，没有认证跨参考候选的语义身份；简单gap不能单独主张创新。下一阶段继续从剩余真实错误和原始文献寻找不同机制，不把该负结果反向包装成方法；目前仍无CVPR方法GO。

**多候选缓存资格实查（2026-11-02）。** [服务器回执](../research/outputs/crossworktree_direction_audit_v1/correspondence_cache_qualification.json)检查全部1202个匹配NPZ的archive目录，只有distance/index/residual三键；单例数组是1024个最近距离/索引与1024×384残差，没有top-k列表或全候选相似度，不能由旧argmin声称已测匹配熵。另对六类各一正常/一异常共12个固定字典序query文件核验原SHA及1024×384特征；这不是1202个query的全量payload复核。四参考×八旋转×六类共192个reference feature文件全部SHA一致，源路径记录；192视图只对应24张正常参考，不是192独立实物。

因此可以在不重新编码的情况下重算多候选检索，但当前仅数据资格通过，尚无误报/漏检增益。后续需先保持原1NN数值一致，再控制旋转副本和相邻patch重复、最近距离相同条件下的增量信息，并同时包含正常图。当前未选择entropy温度/top-k或改门槛，不将缓存可用当作研究GO。CPU文件检查，无新检索或encoder/GPU。

**候选位置歧义的资格边界（2026-11-02）。** [核查回执](../research/outputs/crossworktree_direction_audit_v1/correspondence_ambiguity_qualification.json)区分三种不同信息：既有跨seed报警分歧已STOP；[DINOv2不确定性论文v1 §3.3](https://arxiv.org/html/2510.13643v1)用20%测试标签校准Platt概率再求熵，并不是候选位置不确定性；[CFR官方摘要](https://proceedings.mlr.press/v306/guo26ai.html)处理RGB–3D一对多重建，不能仅因ambiguity一词便断言单RGB问题被覆盖。本轮前者读方法文本、后者仅摘要，不复现成绩，不导入异常标签校准。

构造性重复候选检查显示：距离[0.1,0.3,0.8]复制最佳候选为[0.1,0.1,0.3,0.8]，1NN与实际支持内容不变，但raw entropy改变、top2 gap归零。因此直接把候选熵/最近两点间隔当新增可靠性证据尚不合格；这只是数学反例，不证明真实数据上无用，也不是新贡献。后续需先查缓存是否保留argmin以外候选，并控制近邻空间重复、参考副本数和原始最近距离，才能在真实正常/FN上检验新增信息。不得复活已停止reference-disagreement选择器；当前无新模型前向、无方法GO。

**匹配/评分分离候选的直接先例核查（2026-11-02）。** [DeMuS固定代码回执](../research/outputs/crossworktree_direction_audit_v1/demus_interface_prior_audit.json)核查[官方仓库](https://github.com/evoLonation/DeMuS) commit93f587ed6b394f6ebabd2182213229c7c6adbed0。eval.py明确以matching features求top-k及softmax权重，再以相同索引取scoring features距离；同批排除自己后其余图均可作参考，默认跨参考取最小。train.py使用辅助缺陷mask，官方VisA配方为MVTec辅助训练、DINOv3-L16、512输入、batch4；不能与原固定K正常支持、DINOv2缓存当作同条件比较。release loader512/topk3与通用config518/topk5有区别；PCA背景mask默认None，不可误称必用。

因此泛化的where-to-match/how-to-score拆分已有直接实现，不能将其当新方向；把batch换成固定正常支持也不足以建立创新。本轮只读官方README和相关代码片段，未全文审读/复现论文指标。LFS跳过下载，仅取得361MB适配器的pointer；骨干需单独DINOv3授权资产，当前项目V3不可用状态未在本轮重查。不下载未知替代权重、不以随机adapter或DINOv2冒充复现。零前向，无方法GO；下一候选应提出超出这种双特征对应的具体可检验信息。

**有符号像素抵消诊断完成：固定方案 STOP（2026-11-02）。** 连接恢复后核实远端目录为空；再次scp失败后改用单连接传输同一冻结脚本/协议，CPU一次运行18.86秒完成，121图不变、零encoder/GPU。原失败记录保留于execution。[结果](../research/outputs/crossworktree_direction_audit_v1/signed_pixel_cancellation_result.json)与[审核](../research/outputs/crossworktree_direction_audit_v1/signed_pixel_cancellation_audit.json)：RGB unsigned→signed 的image AUROC 0.72228→0.83119，mean pixelAP 0.09778→0.09036，低成本目标7→8；reflectance为0.78317→0.82277、0.13977→0.18420、9→8。两种表示的三项严格联合门槛均失败，保留各项改善与代价，不称信号完全不存在。停止固定113窗口抵消，不扫窗口、不换缺陷集合。

94项保存输出审核通过：手算全部2020正负排序对、80个GT峰值正常rank、保存AP均值、低成本计数与联合门槛；未独立重算像素AP数组。数据仍是20个已暴露missing缺陷与101正常，不代表全缺陷任务或独立泛化。该诊断已完成，不再把NOT_RUN当当前状态；后续寻找不同的新信息，不继续同一差分的融合/尺度变体。

**位移双侧差分候选的固定诊断准备（2026-11-02；真实数据 NOT_RUN）。** [协议](../research/outputs/crossworktree_direction_audit_v1/signed_pixel_cancellation_protocol.json)、[runner](../research/outputs/crossworktree_direction_audit_v1/signed_pixel_cancellation_runner.py)、[执行状态](../research/outputs/crossworktree_direction_audit_v1/signed_pixel_cancellation_execution.json)固定原20缺件+101正常、已有RGB/R及ECC变换、113窗口，比较先绝对值后空间汇总与先汇总有符号残差后绝对值。三项联合门槛是image AUROC、mean pixelAP及固定10%正常成本的GT峰值命中均改善；否则停止，不扫窗口。普通低通差分本身不宣称创新，不能重启旧reverse-reference coverage/OT负结果。GT只用于评价，地图和整图搜索不使用GT。

本地AST及三种数值控制通过；完整窗口中移位正负差分抵消，但滑窗可截断一侧，整图最大值仍非零，故不能由玩具恒等式推断真实收益。服务器连续SSH关闭，末次set-e脚本在上传阶段失败，真实评价明确未启动，无活跃作业。已保留冻结脚本/协议及失败记录；下一次恢复连接后只执行该固定CPU诊断，180秒上限、零神经前向。不是候选通过或方法GO。

**正常峰值的对齐参考复核（2026-11-02）。** [回执](../research/outputs/crossworktree_direction_audit_v1/reflectance_aligned_peak_review.json)读取冻结template明细、原RGB与已有R数组并核验SHA，使用原ECC warp而不重拟合。三张selected normals均以0926作参考；复算R残差在保存峰值坐标的误差全部0。实际查看五列裁片：query RGB、aligned reference RGB、query R、aligned reference R、固定0–0.5色阶R残差。0320/0804峰值的query RGB约(0.14,0.47,0.22)，aligned reference约(0.09,0.08,0.07)，实图为绿色背景对应黑色部件，证实当前配准后的局部几何错配；不能进一步区分整板配准误差、相对部件姿态、透视或形状变化。0518两边均在黑色部件表面，未呈现同一物体/背景错配。

数值上三处R残差高于RGB，但表示尺度改变，不能以此证明物理反射率错误或缺陷证据损坏。三例不能统一归因为反光，也不能用屏蔽部件解决。当前新事实是同一高响应集合含几何与外观两类来源，需分别验证；通用重新配准/反射率融合本身不构成新方向。panel传输后SHA核验通过，模型前向0；一次SSH只读断连后重试成功，没有重复启动模型或改动冻结结果。下一步仅在能提出保留真实missing证据的具体区分检验时继续，否则退出该候选。

**搜索成本的正常峰值实图追踪（2026-11-02）。** [选择与审图回执](../research/outputs/crossworktree_direction_audit_v1/reflectance_search_peak_review.json)：按扩大已保存ROI搜索后新增正常超越次数选前三张，0320/0804/0518分别增加9/8/7次（是目标-正常比较次数，不是独立样本数），三者最大值都来自Anomaly048所映射ROI。实际查看RGB与保存反射率图的全图/112像素裁片；前两张峰值落在黑色圆头部件邻近背景，第三张落在部件表面，分解后黑色部件显著变亮。这个图没有对齐参考和残差图，不能据此区分分解伪影、正常外观变化、配准误差或平滑扩散，更不能宣称物理反射率已恢复。不得直接屏蔽该部件，因为真实missing缺陷需要它。源RGB与panel SHA记录、传输后panel核验通过；零新前向。当前仅定位了需要解释的正常证据来源，未建立新机制/方法；下步若继续必须读取对齐参考残差而非猜测物理原因。

**反射率局部正信号的搜索成本下界（2026-11-02；无新前向）。** 重读既有候选后，选择补齐 reflectance_evidence 的 GT-ROI 依赖，而非重启已停止配方。[下界回执](../research/outputs/crossworktree_direction_audit_v1/reflectance_search_cost_bound.json)绑定 reflectance_peak_result SHA：对每张正常图，将旧20例映射ROI的已保存峰值取最大；这个最大值不超过该正常图未知的整图峰值。保持原每例的同参考正常身份集合，比较原缺陷GT峰值，80个原局部rank精确复现，80个下界均不小于原值；全部ROI涉及101张正常图。

在固定描述性10%正常超越成本下，RGB原13/20低成本目标，搜索下界仅4个仍未被排除；reflectance原17/20变为最多11个；product与mean原17/20均变为最多7个。注意11/7是**尚可能满足整图成本的上界数量**，不是已实现检测数。单独报告全101正常比较，避免把扩大正常集合与扩大搜索区域混为一谈；同参考列已足以说明局部收益不能直接外推。旧反射率相对RGB的局部收益保留，不能以本下界声称它完全无效；但当前证据没有解决GT-free搜索，也没有新方法GO。两类图没有新增、阈值预算不变、零encoder/GPU；评价使用已暴露GT，只作机制边界诊断。下一步需具体解释新增高响应正常区域，并证明可在不丢缺陷的前提下区分，而不是继续换融合算子。

**压缩证据候选的最小数据核查（2026-11-02）。** [JPEG头信息回执](../research/outputs/crossworktree_direction_audit_v1/jpeg_header_qualification.json)记录服务器当前 visa12/raw 中实际可枚举的 macaroni1/2、pcb1/2/3/4 六类6616图，PIL只读头、不解码像素、不运行模型；逐路径唯一，全部使用同一非空quantization-table SHA，正常/异常一致，各类内部尺寸亦一致。因此“这批图正常/异常量化表差异驱动误报”没有数据支持。不是全部VisA十二类审计，不认证该目录为原始官方划分，不排除像素重复、早期重压缩或内容相关空间伪影；不能据头信息说压缩完全无影响。完整逐图头信息保存在cache及服务器回执，摘要绑定其SHA，原图未修改。

[原始出版页 MVTec-C / Robustness benchmark for unsupervised anomaly detection models](https://just.ustc.edu.cn/cn/article/doi/10.52396/JUSTC-2022-0165?viewType=HTML)摘要明确已有常见降质鲁棒性评估和用于减小降质特征偏移的FAM。此次仅摘要阅读，未复现。与已有frequency_novelty_screen的频域语义门控先例合看，通用加噪/重压缩扫描或频率分支不构成当前新方法；未建立本地真实FP/FN与伪影关联，故不启动训练/前向。该局部候选 NOT_QUALIFIED，总目标 ACTIVE；下一项须来自尚未解释的真实错误及新增信息，不继续纯输出融合。

**现有三读出的互补性筛查（2026-11-02；固定输出CPU诊断）。** [逐目标回执](../research/outputs/crossworktree_direction_audit_v1/dapo_fixed_readout_union_audit.json)绑定原评价文件SHA，689个可见类型目标身份一致；三臂各类别命中与上一预算回执18项全部一致，逐目标OR核验通过。固定共同正常阈值的三读出OR相对raw仅救回10个目标（450→460），正常误报36→52；89张多类型可见图全部类型命中51→52。这个OR仅表示三组固定二值决策的互补性，**不是所有连续分数融合或学习方法的性能上界**。

进一步用每臂正常图跨类型最大分数的经验rank统一量纲，取三臂最大rank分数，再按每类正常样本的10%预算阈值化（公式与严格比较见回执），得到443个目标命中、33/360正常误报；相对raw救4丢11，多类型全部命中48/89。因并列分数未用满预算，不能声称这是与raw的36误报完全等成本比较，不能推断raw支配该点，也不通过随机拆并列或扫阈值追平。所有正常样本仍同时定义和评估rank，只是development诊断；GT仅用于事后对应类型峰值评价。没有新的融合支持，三臂原STOP保持；零模型前向。下一候选需要新增可迁移信息而非仅重排这三组已有响应。

**条件类型定位的完整性与正常预算复算（2026-11-02；不重启 DAPO 路线）。** [机器回执](../research/outputs/crossworktree_direction_audit_v1/dapo_completeness_normal_budget_audit.json)从冻结 dapo_conditional_evaluation 的16050行复算，源SHA绑定。正常数实际为100/60/50/50/50/50，共360；初次固定60断言失败且未落盘，随后按实际分母维持10%预算。逐类型阈值各自10%时，所有类型 OR 的正常误报为 softmax 59/360、sigmoid 38/360、raw 36/360；所以原436/431/450个低成本类型命中不能全部解释成联合10%部署成本。用每类正常图的跨类型最大分数定义共同阈值后，三臂均36/360正常误报，条件目标命中391/429/450。历史逐类型计数完全复现，另以正常rank定义复算共同阈值命中，90项等式/分解检查通过。

在89张至少两种类型mask仍可见的图上，共同预算下 softmax/sigmoid/raw 的“所有可见类型均命中”为48/47/51，“至少一种命中”为74/73/77，三臂都26张只命中部分类型。这里“命中”只要求对应类型通道在该GT内有峰值，**不是缺陷实例完整召回、全区域覆盖或跨类型最大图的召回**；全部图仍为development。正常集合同时定义并度量阈值，只是描述性rank诊断，不是独立校准评测。可见不完整现象，但没有新增区分信号或方法因果证据，原混合缺陷专属路线 STOP 保持。零新前向，不调温度/词表/阈值预算；不把重新计数作为CVPR贡献。后续候选须解释这类弱目标为何与正常响应重叠，并在固定联合误报成本下胜过已有raw简单读出。

**正常配置候选的数据与输入边界（2026-11-02）。** 本轮核查 [LOCO 原论文 §3.1–3.2](https://link.springer.com/article/10.1007/s11263-022-01578-9)正文：splicing connectors 的线色/夹口数量对应、两端位置一致，juice bottle 的液体/标签对应，属于作者明确规定的合法性；因此公开数据确有真实组合约束，而不是必须重新采集。但这不证明少量支持图已覆盖这些规则，也不证明 VisA 当前失败属于同一机制。区分两项：未见布局是否满足已观测关系，与未观测任意关系究竟是否被允许。后者在没有额外先验时不能从相同支持样本唯一确定；这是输入可识别性推论，不是新实验或论文贡献。没有逐图正常配置分层、匹配的真实错误队列及正常误报控制前，不启动该候选。

同时核实新增直接先例 [SCAN / Beyond Common Sense（ECCV 2026，出版页摘要）](https://link.springer.com/chapter/10.1007/978-3-032-37032-7_26)：显式 inspection criteria、逐条推理监督与规则级 RL 已有工作。仅阅读原始摘要，全文付费预览未读，作者指标未复现。[官方仓库](https://github.com/tzjtatata/SCAN)本轮网页显示 README 与 Coming soon 项，未取得代码/数据；不据此断言其他渠道不存在。不能将手写目标类规则静默加入 few-normal 输入，也不能把 generic criteria prompting 当新方向。当前“未覆盖合法组合”提案维持 NOT_QUALIFIED，公开数据存在性通过不等于创新或有效性通过；本轮零前向，保留上一轮单边 OT 纠正及所有旧负结果。下一筛选回到 VisA 已有真实失误中尚未被简单对照解释的证据，不因 LOCO 可用而替换课程主任务。

**正常配置候选的文献资格核查（2026-11-02；非方法验证）。** 新筛选问题是“参考未覆盖的合法部件组合与错误组合能否区分”，目前仅为 OUR_HYPOTHESIS / UNVERIFIED，没有合法配置标签、真实对照队列或方法收益。不能把正常参考覆盖、部件计数、关系图或匹配本身重新命名为贡献。原始来源：[ObjectCore WACV 2026 官方摘要](https://openaccess.thecvf.com/content/WACV2026/html/Fucka_ObjectCore_-_Efficient_Few-shot_Logical_Anomaly_Detection_using_Object_Representations_WACV_2026_paper.html)已明确部件表示集合、与最相似支持图的二分匹配；本轮阅读官方摘要，全文 PDF 请求 403，未完成全文或代码审查。[Hypergraph Normal World Models v1 摘要](https://arxiv.org/abs/2606.25368v1)已提出正常数据学习计数/共现/空间关系，所报主要结果限 breakfast-box validation；本轮未复现，不把摘要当全面验证。

需要修正过宽的先例判断：[UniVAD v2 v1 §III-D](https://arxiv.org/html/2606.29714v1)先给双边边际约束 OT 定义，但实际 Eq.14 明确采用 masked row-softmax 的 one-sided transport relaxation。其结构约束和支持竞争构成相关先例，但**不能据此声称实际网络已严格执行双边容量守恒**，也不能反向将“改成严格 Sinkhorn”直接认定创新。旧 occupancy/transport 负结果继续保留，不重启。下一准入条件：先在公开数据中确认与 VisA 真实失败对应的合法配置变化及错误配置对照，且能定义不使用测试 GT 的区分信息；若仅依赖未观察配置的任意合法性假设，则信息不足，停止该候选。当前零新模型前向，无方法 GO；总体目标 ACTIVE。

**M²AD筛选对照的可证边界（2026-11-02）。** 重查旧响应结果仅固定少量试件，不具完整多模型预测，不能称发生排名反转。[CPU有理数核验](../research/outputs/crossworktree_direction_audit_v1/m2ad_selection_auc_bound.json)从原标记回执取47855保留阳性、2945剔除阳性，p=2945/50800。若每图分数固定且负例集合不变，pooled image AUC满足A_full=(1−p)A_keep+p A_drop，每方法绝对变化≤p≈.05797；两方法保留集差值>2945/47855≈.06154时，剔除组再差也不能反转完整集顺序。该界不适用类别宏平均、AUPRO、对象/视角聚合或重新归一化的transductive分数，也不证明实际有变化。作者约75%描述与这里阳性分母/聚合未对齐，不据此指称发布错误。筛选标记仍非独立可见性真值；没有新缺陷保护信号，不因计数启动全量实验或立项。

**异常远程影响候选排重（2026-11-02）。** 本轮回读locality_intervention_v1/README：8正常源图合成编辑、late2四组稳定性门槛全失败，不能换称真实缺陷外溢验证。[EfficientAD v2 §3.1](https://arxiv.org/html/2303.14535v2)正文明确描述长距离特征依赖可能使一处异常在远处触发异常特征，并采用33×33受限感受野PDN；§3.3另用全局分支处理逻辑异常。本轮只读相关正文/图注，未审图或复现实验。因此“限制远程污染/局部与全局分支组合”已有直接先例，不以换骨干或重新命名启动方法。当前缺真实缺陷配对因果证据；GT外热点也可能来自平滑、边界混合或原本正常变化，不能自行称halo。旧late2/ContextNormal停止状态不变，零新推理，未取得新方法GO。

**局部专家路由直接先例核实（2026-11-02）。** [同一资格回执](../research/outputs/crossworktree_direction_audit_v1/anomalymoe_interface_audit.json)追加[MoECLIP v1](https://arxiv.org/html/2603.03101v1)摘要/§4.2–4.4及官方`f9b2574`代码：将B×token展平，逐token gate/softmax/top-k；辅助mask分割损失训练，非normal-only。因此“整图路由改局部路由”直接排重，不能作为下一方法。README仅骨干权重链接，测试读取本地moe_epoch权重，当前树无checkpoint；不据此断言全网无权重。PromptMoE v1摘要已有image-gated提示词混合；搜索到的sprice134同名仓库题名/任务不同，不误认官方。未新训练/推理，继续筛选不同机制。

**集合归一化边界（2026-11-02）。** [原实现回执追加代数核验](../research/outputs/crossworktree_direction_audit_v1/anomalymoe_interface_audit.json)：两不变query分支分数A=(.9,.2)、B=(.5,.5)，分支范围原[1,1]时等权和A>B；加入仅扩第一分支范围至10的样本后变A<B。这仅证明融合前各分支集合缩放可以改变顺序，不是AnomalyMoE真实失败验证；融合后统一正仿射不会改变排名，二者必须区分。[Robust Statistical Scaling v3](https://arxiv.org/abs/2408.15874v3)本轮仅读摘要/版本信息，已有无标签鲁棒缩放与跨检测器分数可比性；普通固定校准修复不作CVPR新方向。该问题仅保留为后续评价控制，权重未取得的路由实验仍搁置，零新模型前向。

**AnomalyMoE分发核查收尾（2026-11-02）。** [原回执](../research/outputs/crossworktree_direction_audit_v1/anomalymoe_interface_audit.json)补齐全部5issue及评论、空release列表，未发现作者认可替代分发；两公开链接加download=1实测401。状态DEFER_REAL_MODEL_TEST_ASSET_NOT_ACQUIRED，不是方法NO_GO，也不是证明资源永久不可用。仅在有新可访问来源时恢复，不反复同链探测、不用随机权重或全训练替代。issue1作者已确认hard-count load项无直接梯度，importance项可导；该已知问题不当新颖性，不外推实际路由损害。切换其他资产可用的候选；持续研究目标ACTIVE。

**AnomalyMoE资产及读出边界（2026-11-02）。** [同一实现回执](../research/outputs/crossworktree_direction_audit_v1/anomalymoe_interface_audit.json)追加实查：两OneDrive链接HEAD/HTML为200，未取得checkpoint/mask文件，公开shares元数据接口均401；不把网页可达写成payload已验证，也不称链接已失效。官方模型对各expert的执行循环为`if True`，稀疏性在加权读出，不能推断减少expert计算；可供未来同前向路由反事实，但尚无真实结果。train.py收集包含VisA的各类正常训练数据，不是K-shot配方，具体checkpoint训练清单仍待核。test.py使用strict=False加载，未来必须逐键审核。保留有界真实地图对照候选资格，不以下载问题启动完整训练或改用随机权重；下一步查官方替代分发，尚无方法GO。

**专家路由实现资格补查（2026-11-02）。** 旧类型oracle/分歧margin负结果已核，不重启普通融合。新读[官方代码回执](../research/outputs/crossworktree_direction_audit_v1/anomalymoe_interface_audit.json)，AnomalyMoE固定`c612630`：models/anomalymoe.py用最终CLS产生整图top-k权重；test.py:392–446汇总整类测试地图后各分支全局min-max，再按每图分支最大路由权重融合，raw地图此前已加权。故评价含无标签测试集合依赖，不能当单图归一化，亦不能误称读取异常标签。局部缺陷可能被整图专家选择漏掉仍只是OUR_HYPOTHESIS；还须排除该归一化混杂。README公开checkpoint及component mask链接，尚未验证payload/训练来源，不启动50k迭代训练或宣称few-shot复现。下一步仅核模型与mask可得性，再判断有界真实地图对照是否可行；没有新方法GO。

**四张AP损害的原图与类型审查（2026-11-02）。** [审查回执](../research/outputs/crossworktree_direction_audit_v1/pcb4_ap_loss_family_review.json)保存4RGB/GT及6正常参考/供图SHA；五面板全部模型审阅。原公开tar中pcb4/image_anno.csv核实018=damage、045=scratch,missing、093/094=extra，与所见芯片损伤、缺接口、新增R400/棕色元件相符。不能将该图级标签直接映射mask原始值。全100图按原标签连接，含extra30图仅2图AP下降、28图上升；纯extra分层见回执，避免混合类型掩盖该检查。两例都在左侧近接口位置，为可见共同点，但未查全体位置分布或匹配来源；不据此宣称位置导致损害。原图说明损害并非统一表面纹理机制，也不支持“新增元件普遍受参考覆盖损害”。不扩大新算法或重启既有空间/运输STOP；仍需独立信号，尚无方法GO。

**尺度排除改变归因，停止普遍损害解释（2026-11-02）。** [固定排名诊断](../research/outputs/crossworktree_direction_audit_v1/pcb4_rank_ap_protocol.json)将每臂每图转为midrank/N，保留ties；[201图CPU结果](../research/outputs/crossworktree_direction_audit_v1/pcb4_rank_ap_decomposition.json)0.72秒、原AP误差0，100图净变化及贡献恒等式逐项回读通过。GT内负贡献由raw81图变为5图，均值由−.02532变+.06582；GT外正贡献96图，均值+.06031，总AP收益仍+.12612。101正常的跨臂排名相关中位.99004。故原raw分量不能作为“多数缺陷证据受损”的尺度稳健证据，不以其训练保护模块。四个AP下降图018/045/093/094仍下降；额外052内贡献负但净AP微升.000326，仍是GT辅助描述。排名变换不是图像报警方法，也未证明所有效应只是统一缩放；实际排序改善/下降均保留。停止扩大普遍掩盖机制，无跨类别重复性或GT-free区分支持，不改原STOP、选择预算或门槛。

**pcb4正负贡献分解（2026-11-02）：** [执行前固定诊断](../research/outputs/crossworktree_direction_audit_v1/pcb4_ap_decomposition_protocol.json)限定原201地图、120秒CPU、零新forward；[结果](../research/outputs/crossworktree_direction_audit_v1/pcb4_ap_decomposition.json)实际0.63秒，逐地图SHA通过、200项sklearn AP与原保存结果误差0，100图双顺序对称贡献恒等式回读核验。保持旧32网格any-positive GT，分别仅替换GT内/外分数形成两个oracle混合图，再平均两种替换顺序的边际AP变化。GT内贡献81/100为负，均值−.02532；GT外贡献100/100为正，均值+.15144，合计+.12612。四个AP下降病例为018/045/093/094，均GT内负贡献大于外部正贡献，不等同此前区域阈值损害清单。101完整正常地图亦纳入：只有26图max降低，mean变化中位+.00592，不能泛称所有正常分数下降。**混合图不是可实现模型干预；跨臂统一尺度变化也可产生分量异号，尚不能推出缺陷信息丢失或GT-free selector。** 下一必要核查是分数尺度解释/强简单对照，不扫donor、阈值或复活旧centering配方。无方法GO。

**正证据重审：pcb4参考覆盖不只是阈值效应（2026-11-02）。** [保存分数逐图复算](../research/outputs/crossworktree_direction_audit_v1/pcb4_threshold_free_reaudit.json)核验三臂完整同身份101正常+100异常，重新聚合逐图pixel AP并以全部10100异常/正常分数对重算image AUROC。marked比baseline的AP为96升4降，平均+.12612、中位+.11190；比unmarked为95升5降，平均+.12038、中位+.10950。image AUROC依次baseline .96257、marked .97218、unmarked .96347。故应保留覆盖带来连续排序收益的阳性证据，不能以重新校准贡献较大否定全部收益；原阈值报警98→93及正常FP10→9亦保留。此为已暴露队列的保存行复算，未重算地图AP，不是新独立实验。额外16训练正常筛选预算、单一donor/产品、难正常选择先例及095反例继续限制主张；普通参考选择不晋级CVPR方法。下一候选须解释并预测覆盖有益与缺陷混同的边界，先找到可迁移的GT-free信息，不能换donor扫结果。

**跨层与正常敏感度先例补查（2026-11-02）。** 本轮先查历史，确认§3.5后文已筛过跨深度匹配，不重启相同提取。DCP-SFR官方PDF仍403，仅保留已核实摘要范围。补读 [Flownomaly v1](https://arxiv.org/html/2610.32964v1) §3.5、Appendix A.3公式S3–S5：作者已用正常支持的残差Jacobian随机方向增益除以正常残差上尾选择恢复时间。因此“正常敏感度/误报噪声比选参数”也须作为已有强对照，不能直接作为新意；该比值不提供真实缺陷方向的保证，是本文推断而非实测失败。原有§3.5结构缺失记录已读其B.4，不能将同一失败重新当新证据。本轮无新推理，无新增方法结论；后续候选先查全部历史机制及回执，再作外部检索，避免重复筛查。

**Register 高范数候选资格筛查（2026-11-02）：不晋级。** 原始论文 [Vision Transformers Need Registers v1](https://arxiv.org/html/2309.16588v1) §2.1 正文报告所测 DINOv2 仅 Large/Huge/giant 出现该类 outlier，不能直接外推到本项目 `dinov2_vits14_pretrain.pth`。本轮阅读该节正文/图注，未另作图像审阅。[Vision Transformers Don’t Need Trained Registers v1](https://arxiv.org/html/2506.08010v1) 摘要、§3.2及Appendix A.6已有推理期神经元干预与无需训练register；通用修正不是新方法。现有 [LayerNorm 审计](../research/outputs/crossworktree_direction_audit_v1/layernorm_norm_audit.json)仅194正常视图的post-LN特征，不能验证内部高范数机制；其范数可恢复结论也不否定pre-LN机制。状态为 LOCAL_CAUSAL_EVIDENCE_UNESTABLISHED / GENERIC_FIX_HAS_PRIOR，并非证明ViT-S绝无outlier。本轮未运行新推理，不重启既有locality干预STOP；继续不同机制筛选，无方法GO。

**下一候选资格筛查：遗漏真实失败的实例化评价（2026-11-02）。** [InsA/先例回执](../research/outputs/crossworktree_direction_audit_v1/insa_completeness_prior_screen.json)核验公开三seed六JSON及SHA。UniSpector v1 Appendix A.1/A.2明确去正常、去Other、8连通域转实例并过滤宽或高<1%边长，使用缺陷视觉提示。三个划分各1167图、67类、1931标注，与数据卡71类/2131标注有口径差异待解；prompt/query路径无交集，均无正常图。原六类600异常缺同25图：4/25为原六配置共同FN，保留575图中24共FN；这是描述性关联，非尺寸过滤因果。不能直接替换原报告评价或称正常few-shot；连通域不是独立物理实例认证。Sample-Centric MTL v1 §3.1已有样本级/像素池化评价讨论，单独提出完整性指标不新。[600图原生掩膜尺寸重放](../research/outputs/crossworktree_direction_audit_v1/insa_geometry_result.json)已完成，保留各mask SHA：按原标注值分8连通域时24/25遗漏图无区域通过1%宽高规则，575保留图全部有通过区域；二值并集则21/25，说明不能冒称精确重现作者转换。四张六配置共漏candle051/054/059、fryum028均在尺寸过滤集合。剩余candle044的value8有18×15、34像素区域通过；原CSV包含Other，但尚未证实value8语义，不能硬归因。[四图可见性审阅](../research/outputs/crossworktree_direction_audit_v1/insa_omitted_visibility_review.json)已完成16源SHA、全部6组件与8张原K4seed17正常图/5面板检查。同一助手GT知情审阅：candle051/054/059红褐斑在448双线性缩放后仍可见；fryum028的95像素色差邻接强高光，1像素区域无法可靠解释，正常参考也有高光。局部正常只用前2参考同归一坐标，未配准；全图显示全部4参考。不能称缩放完全抹除或全部标注噪声，也不能据肉眼可见证明部署可分。旧尺寸/实例/对比度STOP保持；[颜色先例筛查](../research/outputs/crossworktree_direction_audit_v1/color_complement_prior_screen.json)已读ComAD v1 §3.2.2：作者明确DINO会混淆相同语义不同颜色部件，加入CIELAB a/b部件均值特征与面积作正常近邻比较。它不是微斑定位的已证实解法，但足以排除“语义特征补颜色”的宽泛新颖性；本地灰度对比度/实例配方STOP不重启。微斑可见性仅作诊断保留，回到不同机制筛选，不启动颜色融合扫参，无方法GO。

**未归属像素与命名处理资格（2026-11-02）：** [原生几何/固定五图审阅](../research/outputs/crossworktree_direction_audit_v1/conditional_type_missing_geometry.json)逐图重新核原mask SHA及旧缺失像素数。3187缺失像素中，距原GT外边界≤1/2/5像素为745/1264/1969；距类型并集≤5像素2788。故不能全部归因于一像素边缘。上一结果缺失比例>1%的五图全审阅：capsules056/057有原缺陷区域内部界面窄条，pipe_fryum045有裂口附近分叉；仅看每图最大遗漏连通区，不冒称全区域人工标注。

后续条件评价可将`原GT减类型并集`显式置为类型归属未知，不作为目标类型负样本、不按邻近像素补标签；原全缺陷GT与90图队列保持。需在新协议披露忽略面积/覆盖率，尚未运行指标。MultiADS v1 Table13列Leak/Holes，可为新协议采用`capsules leak_mask→leak`、`cashew hole→holes`提供名称依据；这是显式规范化，不改作者文件或历史结果。目前数据可支持带未知区域的类型选择诊断，尚无模型增益/新颖性证据。[MultiADS官方代码资格核查](../research/outputs/crossworktree_direction_audit_v1/conditional_baseline_qualification.json)固定commit `90e4ebfb`：推理已有逐类型softmax概率图和层间求和，普通指定类型通道选择已被覆盖；训练使用源域类型/二值mask，不能称normal-only。当前仓库树无权重文件、Releases为空、README只给本地checkpoint路径；尚未排除其他官方发布渠道。未运行模型。下一关审DAPO后续工作与权重来源，再决定混合缺陷条件鲁棒性是否有独立价值；softmax分母效应本身不构成新方法。 后续DAPO v1 §11.6 Eq11已用独立sigmoid(缺陷−正常)做图像多标签并报告类型误报；不能把该处理作为新意。官方issue2链接HF权重，固定revision `7dbf61f5`的epoch_1下载SHA匹配，CPU安全读取通过（见同一回执）。其多类型测试入口与LearnablePrompt构造参数不一致，且VisA词表不含leak；下一步先对齐接口/权重维度与显式标签映射，未做模型前向。 [接口与全90图词表审计](../research/outputs/crossworktree_direction_audit_v1/dapo_interface_vocabulary_audit.json)确认权重文本深度12；CPU用合成CLIP结构元数据实例化官方三个可训练模块，strict加载全部匹配（不是CLIP推理）。显式别名映射后，57/90图仍有至少一个类型未在官方产品通道中：leak17、leak_mask1、scratch1、crack38次。不可将缺通道算作模型漏检或共存干扰。下一步冻结覆盖全部原始类型的适配提示词与推理对照，保留全部90图及正常对照；适配版与原论文复现分开，未获得方法证据。 另核实官方多类型脚本遗漏encode_image的feature_layers，且按单specie_name将二值GT整体赋类，不能直接评混合类型。已冻结[960图三臂诊断](../research/outputs/crossworktree_direction_audit_v1/dapo_conditional_diagnostic_protocol.json)：600异常/360正常，90混合图全保留；完整类型softmax、独立sigmoid与原始相对分数同条件对比，无训练/调参，最多962图前向含2图smoke。[两图真实前向回执](../research/outputs/crossworktree_direction_audit_v1/dapo_smoke_result.json)已通过：四层各1369token、candle八通道均有限；13.28秒含构建，峰值2.19GB，shared条件，未做方法评价。原版CLIP哈希匹配，三个模块严格加载；独立环境timm从0.6.12调整为0.9.16解决Python3.11导入兼容。实际preprocess短边518后中心裁剪，下一关掩膜同几何及裁剪缺陷保留审计；2/962前向已用，[全600异常图裁剪审计](../research/outputs/crossworktree_direction_audit_v1/dapo_crop_audit.json)统计694类型mask：无源空/缩放消失，5类型全裁、15部分裁，4图全缺陷不可见，混合图capsules058亦受影响。全960队列保留，空目标只从无定义的定位指标单列，不把裁剪损失当表征失败。[固定编码执行回执](../research/outputs/crossworktree_direction_audit_v1/dapo_encoding_execution.json)记录源码SHA与PID1510401，已核实启动；保存四层原始logits供同条件三臂复算，[960图编码回执](../research/outputs/crossworktree_direction_audit_v1/dapo_encoding_receipt.json)已完成：176.93s、峰值2.12GB，身份集合/唯一性与冻结960图完全一致；GPU已释放，未重复编码。CPU评价PID1510946已核实运行，逐分数文件SHA校验和三臂指标待完成，[三臂完整结果](../research/outputs/crossworktree_direction_audit_v1/dapo_conditional_evaluation.json)与[复算/结论](../research/outputs/crossworktree_direction_audit_v1/dapo_conditional_metrics_audit.json)已完成：CPU331.34s，16050行齐全、2067正常排名复算通过。逐图AP先类型后类别macro为softmax .3891 / sigmoid .3890 / raw .4247（非论文pooled AP）；混合目标对其他缺陷AUC同macro .5054/.4846/.5238。689可见类型目标中正常排名代价≤10%为436/431/450，≤5%为406/413/415。产品/类型/面积同层各≥3图仅9层，平均混合减单类型AP约−.0022/−.0048/−.0025，不能支持共存特异干扰，更非因果。raw简单分数增益不作创新；停止当前共存特异方向，不扩提示词/阈值/权重。所有development与裁剪限制保留，下一步回到新候选筛选。

**逐类型mask内容核查（2026-11-02）：可用但非完整划分。** [内容回执](../research/outputs/crossworktree_direction_audit_v1/conditional_type_mask_content.json)从固定HF版本读取1,514,169字节连续ZIP区段，依据既有中央目录解压并CRC核验全部1389份类型mask；不是全包SHA验证。90混合图的184份mask均非空、同图尺寸一致，无完全相同的类型对，每个类型都有独有像素。21图有类型间交叠，最大两两IoU约1.004%；不能假定标签互斥。capsules046的原文件确为`leak_mask.png`，语义别名尚未合并。

[原始VisA tar逐图并集核查](../research/outputs/crossworktree_direction_audit_v1/conditional_type_union_audit.json)：49/90逐像素一致，41图有合计3187个原GT阳性像素未被类型mask覆盖，无新增GT外像素；5图缺失超过原GT面积1%，最严重pipe_fryum045为879/16148=5.44%。本轮记录每张原mask SHA，未重哈希整tar或核RGB身份，不将未归属像素擅自分配给某类型，也不把它们直接改成正常负样本。此差异尚未定位为边缘标注误差或漏类型，需要叠图核查。原90图全部保留，不挑49张替代冻结队列；训练/指令评价尚未启动，数据资格不等于方法GO。

**混合缺陷下的指令选择性：问题资格，未立项（2026-11-02）。** [来源与90图清单](../research/outputs/crossworktree_direction_audit_v1/conditional_mixed_defect_qualification.json)回读原六类600异常的既有类型连接：90图多类型，86图双类型、4图三类型，六类计数11/19/8/36/4/12（candle/capsules/cashew/chewinggum/fryum/pipe_fryum）。这只是路径标注共存，不证明干扰因果或模型失败。raw `hole/holes`、`leak/leak_mask`语义未统一，不能直接生成相反指令标签；本轮未读取逐类型mask像素。

[TGAD v1 §3 Eq1/排除规则](https://arxiv.org/html/2606.01992v1)已研究请求部件选择，但使用精确tag-set阳性、完全不相交阴性，排除部分重叠；§4.2也已比较前景筛选及其定位损害。因此普通prompt切换/前景门控并不新。当前尚可检验的问题是有其他真实缺陷共存时，请求A的定位是否被B干扰；这里类型选择不等于其部件选择。[MultiADS](https://arxiv.org/html/2504.06740v1)已有多类型分割，简单通道选择必须作为强对照，不能把任务更名当贡献。下一关先核逐类型像素与别名，再审直接先例和可执行基线；无新模型、无方法GO。旧物理共存干预STOP不重启，原VisA全缺陷评价保持，条件任务只作辅助研究。

**旋转增强遮蔽候选排重（2026-11-02）：** [来源与本地范围核查](../research/outputs/crossworktree_direction_audit_v1/rotation_augmentation_prior_screen.json)读取[SubspaceAD v3 §4.3/附录G](https://arxiv.org/html/2602.23013v3)：作者直接比较transistor正常参考旋转增强，1-shot图像AUROC96.6→89.1、4-shot PixelPRO72.7→64.4；为AUTHOR_RESULT，未复现。故“增强将方向性缺陷纳入正常”不是未被研究的贡献。本地24参考记录各含8角度，但赢得匹配的角度身份不等于移除增强的反事实损失；此前query180°对照固定bank，也不回答该问题。统一角度约束又与已测参考一致聚合接近，目前没有独立新信号，不启动旋转移除/角度门控扫参。此为新颖性筛查，不证明本地无增强伤害；零新评分/encoder，继续选题。

**通道顺序与迁移失败诊断（2026-11-02）：固定配方STOP。** `c342f4d`保存[拟合前已写入并上传的协议](../research/outputs/crossworktree_direction_audit_v1/residual_order_protocol.json)。[VOD v1 §3.1–3.2](https://arxiv.org/html/2606.14475v1)已提出绝对残差通道降序排序，因此不是本项目创新；实际只读摘要和上述方法范围，未复现完整adapter/合成异常参考。此次复用K4seed17单位DINO残差与全部1202图，abs/sorted-abs/distance三臂共享两产品族holdout、源端标准化与等权ridge .01；目标GT仅评价，全部development，无目标拟合、编码器或GPU。

[完整结果](../research/outputs/crossworktree_direction_audit_v1/residual_order_result.json)在900秒CPU预算内完成；[3606行重聚合审核](../research/outputs/crossworktree_direction_audit_v1/residual_order_audit.json)重算正常峰排序和冻结门槛，距离标量1202行四项可用指标与旧实验误差0。183持续漏检中，abs/sorted/distance达到≤10%正常峰代价的数目为11/19/18；排序相对distance仅多1，未达到多10门槛。六类排序token AP均低于distance，因此要求同时胜两对照.05的类别数为0，未达4。排序胜弱abs对照不足以支持新信息价值；当前固定诊断停止、不扫排序/拟合参数、不扩源类别救结果。不据此否定VOD整套算法或所有分布对齐方法；未独立重拟合，审核限已保存预测与旧标量一致性。科学目标仍ACTIVE，下一候选必须提供超出距离幅度的独立信号。

**RAD重复正常与因果资格收尾（2026-11-02）：** [全1224正常记录核验](../research/outputs/crossworktree_direction_audit_v1/rad_pair_control_audit.json)得到1224个唯一(instance,view)键、无同键重复、无完全相同文件；18实例均覆盖0–67，train59/test9视角不重叠。这是不同视角，不能充当同视角正常重复。官方`validate_instance(require_poses=True)`仅检查位姿文件存在，不验证所有图覆盖；论文v3 §IV-B明确3D基准用COLMAP估计位姿，不能将当前JSON当机器人真值。停止用此masked包识别纯缺陷因果响应；不推断作者所有资源都没有重复拍摄，不下载5.85GB包救当前假说。

替代的“对应正常图辅助缺陷监督”也不能直接立项：[NAGL v3摘要](https://arxiv.org/abs/2510.00495)已用正常/异常参考残差迁移；[DifferAD-R1 v1 §III-C/D](https://arxiv.org/html/2606.16601v1)有双图差异定位和检索正常参考后筛选干扰主导配对的流程。后者是筛选配对，不是真实前后重复控制。未复现两者，亦不声称它们已检验精确配对对比检索配对；目前没有足够的新机制与增益证据，不启动泛化残差训练。持续选题ACTIVE，RAD保留为可选观察性资源。

**RAD公开配对资源资格（2026-11-02）：** [内容核查](../research/outputs/crossworktree_direction_audit_v1/rad_content_qualification.json)固定官方repo `b9b489a`、HF `5eed55a`，公开masked包SHA与作者清单一致、全部ZIP CRC通过。重算4047 RGB，其中2823异常均有同实例同编号正常文件、mask均非空；18份位姿文件各仅59正常train帧，没有异常/test位姿。每缺陷类型按路径SHA固定一对图，四对视觉上姿态近似，但未证实像素配准、同一实物缺陷前后或正常重复采集。作者论文v3 §III-A描述对应正常视角辅助标注；不等于独立物理可见性真值。小包已背景处理，不能直接将非GT差异视为采集噪声。此资源补充了可核查的正常/异常编号对应，下一关是原始配对与重复正常控制资格；先不训练，不宣称新方法。HF许可为other、代码MIT不覆盖数据。VisA单图主任务保持，通用多视角融合旧路线不重启。

**PCA掩膜网格实现审计（2026-11-02）：** [源码与toy核验](../research/outputs/crossworktree_direction_audit_v1/pca_mask_topology_audit.json)确认PCA输出1024×1，中心区域临时reshape未改变后续mask形状，cv2膨胀/闭运算实际作用于token序列；行尾会连接下一行开头，真正上下邻居未参与。`2393459`冻结[全1202图CPU核查](../research/outputs/crossworktree_direction_audit_v1/pca_mask_grid_result.json)，原PCA、seed0、阈值10及符号规则不变，只比较形态学前reshape。所有缓存SHA通过、原展平实现与官方函数1202逐位一致；所有图mask改变，但600异常在两臂都至少保留一个GT token，不能解释为全部缺陷证据被背景掩膜删光。正常保留比例增加4.9–8.5pp；PCB1/2/3/4的平均GT面积保留率分别增约.71/.61/1.04/.05pp，面食几乎不变。本轮未做距离评分或阈值评价，增加正常保留也可能提高FP；不改历史结果，不将实现修正包装成新颖方法。后续[冻结评分核查](../research/outputs/crossworktree_direction_audit_v1/pca_mask_score_protocol.json)与[全1202图结果](../research/outputs/crossworktree_direction_audit_v1/pca_mask_score_result.json)复用经SHA核验的距离缓存，CPU 38.00秒，无encoder、拟合或阈值重校准；原分数最大误差3.19e-7。原阈值下TP364→389、FP49→63；六类AUROC五降一升，PCB3例外。183持续漏检恢复14个image alerts，但仅凭报警不能断言缺陷定位恢复。新增保留GT的12个持续漏检中仅1个恢复image alert，且12个的native32 GT最高距离响应均未增加（容差1e-6）；不能把整图报警恢复归因于新增GT证据。此为实现修正的行为变化，尚无方法收益和创新支撑，到此关闭，不扩参救结果。

**原正常参考评分的旋转对照（2026-11-02）：** `99e6c4b`冻结[缓存验证](../research/outputs/crossworktree_direction_audit_v1/pcb1_nn_rotation_result.json)，重读200原图/180特征与K4seed17八角度32768-token库，逐份SHA通过；调用原PCA mask函数、阈值10、seed0及top10聚合，200原图评分与历史值误差0。零编码器、400次NN评分，共享A6000约6.55秒、峰值100.8MB。原mask图像AUROC .8996→.9222、AP .9012→.9115，固定历史阈值FP10→12、TP70→75；native32 token AP .4965→.4842。无mask AUROC .8487→.8643；它使用原mask阈值的报警仅为诊断交叉值，不是独立校准。原检测器没有呈现监督探针的整体崩塌，故不能以probe结果论证原AD主要受姿态捷径支配；这不证明所有姿态/类别不变性，也不把旋转增益改写为方法收益。pixel AP是native32诊断、非原平滑full-resolution指标。关闭该配置的probe失败迁移假设，不重校准、不新增角度/骨干搜索；没有方法GO。

**PCAD合成包内容收尾（2026-11-02）：** [完整回执](../research/outputs/crossworktree_direction_audit_v1/pcad_synthetic_content_audit.json)通过作者公开下载页取得169,094,002字节ZIP，全部成员CRC通过并保存本地SHA256（非作者公布SHA）。五产品各288张、共1440PNG，全部no-defect路径；无其他文件，故本包无CAD、部件标注、姿态侧车或缺陷配对图。每产品哈希固定一图审阅，仅支持正常完整装配体多视角渲染观察。源码`format_dataset_regular.py:264–271/360–369`还会跳过投影后空缺陷mask，不能把格式化数据当作独立物理可见性标签。关闭“直接由该合成包训练部件缺失配对”的提案；结论限本包，120.72GB原始CAD和真实final未检查，不断言所有资源都无此信息。尚无区别于既有几何/部件方法的可迁移目标，不为泛化设想启动大包生成或训练。零GPU、无方法GO。

**PCAD部件监督来源核查（2026-11-02）：** [源码与目录回执](../research/outputs/crossworktree_direction_audit_v1/pcad_source_qualification.json)固定[作者仓库commit](https://github.com/tmdt-buw/pcad-dataset/tree/64dbff78a79fd4d44f93b14d90d0f6e0ed028ddb)。`defect_masks.py`从meta components与给定location/exchange标签生成部件区域，不能视为无GT部件发现；`render_synthetic.py:198–199`跳过非no-defect，未证明已发布正常—异常渲染配对。作者Drive目录列出原始120.72GB、final3.91GB、synthetic169MB和lighting887MB文件；仅目录读取成功，合成包canonical fetch以Transport closed失败，无下载完成或后台句柄。实际CAD资产、配对身份、装配关系和数据许可尚未核验。该入口只作辅助监督资格核查，不重启泛化几何蒸馏STOP，也不将CAD可用性当创新；VisA仍无目标CAD，迁移价值必须单独验证。零GPU、无方法GO。

**正常跨批次检索停止（2026-11-02）：** `7a981bb`冻结109正常、排除同批次候选，比较RGB32 MSE与灰度梯度单位向量距离，均允许四个直角旋转，不配准/平移/裁块。[218条结果](../research/outputs/crossworktree_direction_audit_v1/pcb_ind_normal_retrieval_result.json)CPU约1.3秒；全部跨批次约束复核通过。[固定8图审阅](../research/outputs/crossworktree_direction_audit_v1/pcb_ind_normal_retrieval_review.json)两臂各4/8粗布局匹配，低于预先7/8门槛，边缘没有新增成功。多槽环孔、方形孔垫、细折线被匹配为其他结构；常见铜边角易匹配。这不是总体准确率估计，也不证明库中绝无合适参考，但当前配方不满足后续配对资格。保留STOP，不调参数或扩encoder搜索救它；不以数据存在替代可迁移机制证据，不启动通用hard-negative训练。下一候选回到其他真实失败机制。

**同批次板面配对资格（2026-11-02）：** `d58f2be`在看图前固定训练集八类各一异常与同batch-side正常，排除所有val/test批次，以路径哈希选图，未按分数/GT位置优化配对。[八对审图回执](../research/outputs/crossworktree_direction_audit_v1/pcb_ind_pair_review.json)：多数正常/异常布局不同，铜毛刺示例均为多槽环孔结构但姿态/裁切仍不同；不能解释为同位置或同实物前后对照。八类可选异常数88/55/16/14/210/129/1/3，最后short/open极少，类别重叠不可相加。该结果否定“batch-side即可隔离缺陷”的资格假设，不否定所有公共数据可用性。下一步若继续，先检验normal-only结构匹配及普通检索对照，不用GT挑模板；通用困难负例/模板检索既有先例不包装成创新。无训练、无新推理、无方法GO。

**PCB-IND包内核查（2026-11-02）：** [完整内容回执](../research/outputs/crossworktree_direction_audit_v1/pcb_ind_content_audit.json)验证101,336,845字节官方MD5与全部ZIP CRC，classes.json为论文所述八类；4,789图COCO/YOLO字节完全一致。YOLO框5932、COCO5931，唯一数量差异为val/5799_t_038.jpg的5对4；未擅自修标。空标注train/val/test分别115/3/9；批次交集train–val54、train–test63、val–test8。初版分析误把目录前缀算入batch导致假零交集，已保留失败脚本并改basename复核。批次交集不等于同实物或图像重复，但官方test全部9正常来自train已出现批次，不能称批次独立FPR验证。[固定12图审阅](../research/outputs/crossworktree_direction_audit_v1/pcb_ind_visual_review.json)显示铜边、孔缘、转角的正常粗糙/亮边；仅视觉线索，未建立与VisA可迁移机制。后续需源组隔离及真实缺陷同条件对照，框标注不当像素GT，无GPU与方法GO。

**新辅助数据入口（2026-11-02，资格审核中）：** [PCB-IND记录](../research/outputs/crossworktree_direction_audit_v1/pcb_ind_qualification.json)已核实[Zenodo正式API](https://zenodo.org/api/records/19723114)与CC-BY-4.0声明，101,336,845字节包正在下载，尚未完成MD5及内容核验。[论文Methods/Data Records](https://www.nature.com/articles/s41597-026-07684-4)描述人工确认的AOI困难正常及批次文件名；[官方GitHub README](https://github.com/gnmtdt/PCB-IND)类别表与论文/Zenodo不一致，不能混用。候选问题是正常结构边界与缺陷的混淆，只有数据入口而非新方法。先核对空标注、批次隔离、固定审图；裸板框标注不能替代VisA装配板像素评估。通用hard-negative训练已有先例，不重启旧损失/中心化STOP；不声称物理前后配对。零GPU。

**配对地图分解与路线边界（2026-11-02）：** `1827088`冻结CPU分析，重读原始/旋转缓存和固定模型并校验SHA，200图无新增前向。[结果](../research/outputs/crossworktree_direction_audit_v1/pcb1_pose_map_decomposition_result.json)：将旋转地图逆转对齐后，差图常数分量能量占比中位数正常.2270、异常.1062；仅6/100正常、2/100异常超过.5。对齐地图Spearman中位数.3330/.4296，Pearson .5173/.7103。200图正交能量恒等式复核误差<1e-12。故拒绝“主要为统一分数偏移”的解释；定位AP相近不代表逐像素地图不变。不能由此复活旧image-centering STOP，也不能将监督探针的方向敏感性直接归到原normal-only AD。

本轮新查[Rotation-Robust Anomaly Detection Based on Inverse Projection Error](https://www.jstage.jst.go.jp/article/jjspe/91/5/91_597/_article/-char/en)（2025，官方摘要）：normal-only PCA子空间重建残差已用于旋转鲁棒异常检测；未核查完整实验或实现，不等同我们的配对诊断，但阻止把泛化的正常姿态子空间方案称为新颖。[Unsupervised pose-agnostic visual anomaly detection in realistic industrial scenes](https://journals.sagepub.com/doi/full/10.1177/10692509261425164)（2026，摘要/§1–3.1）：已有SplatPose+整合、合成LEGO复杂背景与姿态设置，假设均匀照明；其3D多视图预算不等于课程K-shot单图设置，资源下载资格未核查。本条线目前只支持诊断问题，不支持方法GO；关闭统一偏移解释与泛化姿态去除提案，不追加旋转/骨干/阈值搜索。后续候选需来自其他真实失败机制，并先核查公共数据与最近直接先例。

**冻结读出的180旋转干预（2026-11-02）：** `87bcf41`冻结[协议](../research/outputs/crossworktree_direction_audit_v1/pcb1_pose_intervention_protocol.json)。原同类五折探针未保存系数，按原数据/公式重建10模型，400行五指标误差0后固定；无旋转数据拟合。205次前向（200旋转+5原图校验），共享A6000约15.92秒、峰值117MB，输入SHA核验。[结果](../research/outputs/crossworktree_direction_audit_v1/pcb1_pose_intervention_result.json)：local正常倒向68/68旋转升分、正向32/32降分，中位差+.311/−.267；global分别67/68升、30/32降。五折平均image AUROC local .982→.7905，global .970→.407；local异常平均token AP .6269→.6405。原图5份特征一致性通过，400原始图像分数与旧预测一致。这支持冻结监督读出对整幅旋转有方向一致的敏感性，且图像分离退化不等于局部缺陷排序消失；整幅旋转同时改变物体、背景和光照方向，未隔离纯姿态因果。不是原normal-only AD的干预，不推出其失败机制；普通旋转增强或校准不成为新颖方法。本轮诊断阳性、方法GO仍未成立。下一步先检验配对地图变化是否主要是图像级偏移，明确尚缺的机制；不能直接重启已STOP的中心化配方。

**完整朝向核查（2026-11-02）：** `07f7f17`冻结200图协议，10个仅编号面板审阅后先保存[逐图标注](../research/outputs/crossworktree_direction_audit_v1/pcb1_pose_visual_annotations.json)，再连接标签和代理分数。[完整结果](../research/outputs/crossworktree_direction_audit_v1/pcb1_pose_visual_result.json)：正常文字倒向/引脚上68、正向/引脚下32；异常倒向4、正向95、不确定1（索引74引脚不可见）。199可判图中代理15错，均将真实正向判倒向；不重新调代理。200源SHA已核验，零GPU。这支持开发队列存在朝向—标签关联；同一助手且已暴露部分图，不是独立盲审，不能证明监督探针依赖朝向，也不能解释原AD漏检。下一步候选检验为冻结探针的原图/180旋转配对响应，正常异常同时评价、GT同步旋转、零重新拟合；必须先冻结预算与停止条件。普通旋转不变性不作为创新主张；本轮无方法GO。

**朝向线索审核（2026-11-02）：** `d2480d4`冻结全pcb1 100正常/100异常RGB64模板0/180比较，204源SHA核验、CPU6.48秒。[结果及审图](../research/outputs/crossworktree_direction_audit_v1/pcb1_orientation_audit.json)：代理180判定正常27/100、异常85/100，但按标签×代理角度取最小/最大距离差的8图中2图错判，均为小间隔；不能把代理计数当真实姿态分布，也不据此估计随机准确率。现场重读原DINO四份180参考NPZ，SHA/1024×384/有限值全通过；源码161/182–184明确旋转并拼接参考，原库8角度含180。因而拒绝“原AD没见过180朝向”的解释，停止当前RGB代理、不调配准救它。该事实不证明模型完全旋转不变，也不证明监督读出用了朝向；后续若研究采集捷径，必须有全队列真实姿态标注及干预证据。无新方法GO、零GPU。

**12图划痕语义核查（2026-11-02）：** [审图与源文件回执](../research/outputs/crossworktree_direction_audit_v1/scratch_semantics_review.json)核验12图/12mask/24正常参考共48文件SHA，六面板全部审阅。面食为浅色不规则擦痕/条带，PCB为白、浅蓝或铜色细线；正常对照亦有浅色弧形纹理、丝印、走线与反光。当前只有外观异质性观察，没有经过匹配局部正常对照的独立区分信号，不重启通用亮度/纹理配方。pcb1两异常与四正常参考朝向相差约180度，是待查混杂而非总体或因果结论。新查[ScratchSim v1](https://arxiv.org/html/2607.27065v1)摘要/引言/§3.1已有材质与划痕交互渲染；toy-car资源承诺acceptance后发布、grip不公开，本轮未验证可下载资源，不能作为现成公开配对数据。无方法GO；下一步优先检查朝向观察能否在完整pcb1队列成立及旧旋转参考是否已覆盖，再决定是否值得研究，不能直接把旋转增强包装成创新。

**跨产品族读出的类型覆盖复核（2026-11-02）：** [1200臂×图/12分层回执](../research/outputs/crossworktree_direction_audit_v1/transfer_type_overlap_audit.json)复用冻结预测，不拟合新模型。原2/183结果指macaroni与PCB整**产品族**留出，不是缺陷类型留出。两族共享名称仅scratch；纯scratch为macaroni34、PCB50图。原局部读出AP分别.0893/.0367，GTmax正常排名成本≤10%分别1/34、0/50；去均值AP.0686/.0765，计数仍1/34、0/50。因此不能仅以目标缺陷名称未见解释旧失败；也不能推断同名缺陷物理机制一致或全部监督迁移无效。[MultiADS v1](https://arxiv.org/html/2504.06740v1)§4.2.4已有缺陷superclass合并，§5.5.1/Table2已有seen/unseen类型讨论；通用类型监督不是新方向。下一步按[固定12图清单](../research/outputs/crossworktree_direction_audit_v1/scratch_semantics_selection.json)检查跨材料同名scratch的可见差异，先确认具体可迁移证据，尚未运行审图或新增方法；既有线性/残差STOP不变。

**正常覆盖识别的强简单对照（2026-11-02）：** `ec7ccaf`冻结[16训练正常图排序](../research/outputs/crossworktree_direction_audit_v1/pcb4_normal_coverage_rank_protocol.json)，仅原rawCLIP最大分数降序、不读外观标签；20forward/19.37秒shared、峰值2.76GB。[结果及保存地图复核](../research/outputs/crossworktree_direction_audit_v1/pcb4_normal_coverage_rank_result.json)：两个FC75 donor0907/0863即第1/2，1.84325/1.54427，非FC75最高1.29812。16图SHA/峰值/排序核查通过，非独立encoder复现。因此本池的缺失外观已可由原异常分数找到，无需新路由信号；0907尚未替换评价，不能套用0863的检测结果。[HETMM v3](https://arxiv.org/html/2303.16191v3)§3.3/Algorithm1已用密集中心及难正常原型保持覆盖；[ContCore作者页](https://jungyg.github.io/ContCore_page/)已有固定memory贪心扩展/压缩，虽不同于静态整图K4，也排除泛称覆盖选择为新贡献。停止把“发现遗漏正常外观”单独立项。剩余缺口是如何区分覆盖与缺陷混同，但本轮未获得新信号；下一轮需换到有额外可识别信息的具体问题，不能继续把普通参考选择改名。

**全正常子群审计（2026-11-02）：** `b7f70a5`先冻结[101图协议](../research/outputs/crossworktree_direction_audit_v1/pcb4_full_normal_variant_protocol.json)，核对全部源图SHA，审阅不显示分数的9面板，保存[外观标签](../research/outputs/crossworktree_direction_audit_v1/pcb4_full_normal_variant_annotations.json)再连接冻结三臂结果。[结果](../research/outputs/crossworktree_direction_audit_v1/pcb4_full_normal_variant_result.json)：FC75可见9图/其余92图，baseline误报9/9与1/92，marked为5/9与4/92，unmarked为9/9与1/92。此前20极端图不能估计子群率，本次覆盖全101图，但同一assistant及此前暴露不构成独立确认；外观共变不等于丝印因果。分组校准每折只有7–8张FC75正常图，沿用ceil(.9*(n+1))次序统计需第8–9项，超过n，标准保形规则为无穷阈值；不能以零报警冒充可靠改进。[ICLR2025 Conditional Testing](https://proceedings.iclr.cc/paper_files/paper/2025/file/99d303dd12761464e1ecc612627b1693-Paper-Conference.pdf)摘要/引言/§2.1已有localized calibration与条件异常检测，FDR不等同各子群FPR。结论是可重复的本队列问题证据，普通分组校准不晋级。下一关核查少数正常外观的覆盖诊断/参考选择是否存在区别于已有方法的可迁移信号；暂不新增方法或改旧门槛。

**同标注值重复性核查（2026-11-02）：** [机器回执](../research/outputs/crossworktree_direction_audit_v1/pcb4_value7_replication_audit.json)汇总原始 value7 的42图/301连通区域：baseline、marked、unmarked 区域命中53/68/56，至少一处命中图21/27/24。marked相对baseline新增16区域、丢失1区域；图级区域命中新增7图、丢失仅095。正常FP仍10/9/10。该值官方语义未确认，不能称同类缺陷；碎片也非独立缺陷。095保留为反例，但未得到重复的家族损害证据，因此不以它单独推进新方法。下一轮转向筛选正常子群间报警预算失衡是否为可重复问题，先审已有校准/条件异常检测先例；普通分组阈值不算创新，当前仅候选问题、未冻结或运行新方法。

**095芯片表面损伤与同部件匹配线索（2026-11-02）。** [四丢失区审图/095匹配回执](../research/outputs/crossworktree_direction_audit_v1/pcb4_chip_trace_review.json)已核4RGB/GT、两区域面板与一匹配面板SHA。045/079为丝印附近细痕，044为邻近丝印的小型102标记元件，095为芯片顶面较大深色粗糙区域；这些是可见外观，不把原mask值擅自映射官方类型。

`5c43ebd`冻结095追踪，7forward/18.43秒，三臂原评分地图误差0。正确二值value7的37网格baseline峰，四层新增最近邻均来自0863芯片表面，距离各下降；旧层24曾匹配接口，其余旧层为芯片邻域。095原32网格丢失峰GT覆盖约1的证据保持；37网格解释位置不冒充精确32峰/感受野。

这一病例支持“看起来部件更对应的正常参考也可能降低真实表面异常得分”，不支持仅靠纠正错部件匹配解决。尚未隔离纹理、反光、材料及上下文效应，不能直接包装为纹理增强/度量学习新方向。下一步须寻找能在正常图对照下区分该表面变化的独立信号，并核对既有高频/残差STOP，避免改名重试。目标ACTIVE，无新方法GO。


**原生标注分区核查：045接口原先就漏检，另定位到095候选损伤（2026-11-02）。** [045分区](../research/outputs/crossworktree_direction_audit_v1/pcb4_component_audit.json)保留原始类别值：value2共254像素/10连通区，value3共41341像素/1连通区。两分区叠图实际审阅，value3位于缺失接口；其原/marked/普通替换峰1.29944/1.29156/1.30360，三者都未过各自阈值。丢失命中属于value2的80像素小区，不能解释成接口由命中变漏检。类别值未擅自映射官方缺陷名称。

[全100图分区审核](../research/outputs/crossworktree_direction_audit_v1/pcb4_all_component_audit.json)按各非零值内部8连通、不筛面积，得到522区。原/marked/普通替换命中129/173/135；逐图等权区域命中比例.34881/.48822/.37685；全部区域均命中的图17/26/19。300项“区域命中任一即原图GT命中”核验通过，正常FP仍10/9/10，未改原32网格支持或阈值。此为事后描述，不作为新冻结门槛，也不是原生像素精度或实例级真值定义。

新增48、丢失4区域；[全部4例下一审图清单](../research/outputs/crossworktree_direction_audit_v1/pcb4_component_loss_selection.json)为045/value2、044/value5、079/value2、095/value7。095区域17703像素，原/marked峰所在单元GT覆盖均约1，峰1.55377→1.29960；比045更适合核查真实缺陷证据损伤，但尚未看该区域内容，不预先命名或宣布因果。无新encoder/GPU，目标ACTIVE，方法GO未成立。


**更正045的结构损伤解释（2026-11-02）。** `fc49f7c`冻结三病例匹配追踪，[回执与复核](../research/outputs/crossworktree_direction_audit_v1/pcb4_match_trace_review.json)：9forward/17.95秒，三图三臂原评分地图误差0。正常0952/0923及045的修正37网格峰，新增参考均提供FC-75附近匹配。原32网格045 GT峰由9个37网格单元线性贡献，重新构造37→518→32最大误差9.54e−7；最大两项下降贡献.21239/.13407，对应GT覆盖仅3.295%/.651%。可视图显示这些单元在丝印附近，并非缺失接口主体。

**撤回“045已证明接口结构证据受损”的强解释**；保留原评价定义下GT命中丢失及全部计数。大部分面积不含GT并不证明特征因果上忽略缺陷，但当前不足以隔离接口证据。初版新增37网格可视化曾直接缩放0/2/3类别mask，丢失微量覆盖；本轮已改为先二值化再float32 AREA，旧评价源码本来正确，旧指标不变。初版脚本/图/回执作为失败记录保留，正确版本为`*_binary_gt`，均在`cache/pcb4_reference_swap/`及原远端根。三张修正面板SHA通过，045修正图及两张正常原图已审，正常图不依赖GT。

下一步先核细粒度区域及mask组成，判断粗网格“命中”是否确实落在目标缺陷，而非以此现象直接提出保护模块。此前覆盖诊断PASS保持；结构损伤因果未建立，新方法GO未建立。


**正常变化消除的直接先例已核（2026-11-02）。** [核查与代数检查](../research/outputs/crossworktree_direction_audit_v1/normal_variation_eraser_prior_audit.json)：[IDEAL v1](https://arxiv.org/html/2605.23231v1)§3、4.1–4.4及附录D/G文本表格已读，未审图/代码/定理证明。完整框架需目标异常参考及其mask，但附录D已有NVE接入normal-reference方法，因此“只用正常参考的局部PCA残差消除”不能作为新差异。

Eq4的正交投影P=UUᵀ满足‖(I−αP)d‖²=‖d‖²−α(2−α)‖Pd‖²；CPU三向量检查通过，α=.8时平行分量范数保留.2，正交分量不变。仅是算子性质，不是论文真实失败复现；本地045来自参考替换，未测其缺陷残差与P的关系，不能移植因果解释。排除通用正常子空间去噪立项，仍需不同于既有匹配/投影的可测结构缺失证据。未训练或改旧结果；目标ACTIVE。


**参考替换得失拆分与六病例核查（2026-11-02）。** [四格事后核算](../research/outputs/crossworktree_direction_audit_v1/pcb4_swap_tradeoff_accounting.json)：旧地图/旧阈值为FP10、图像TP98、GT65；旧地图/新阈值为10/100/85；新地图/旧阈值为5/81/67；新地图/新阈值为9/93/82。18新增GT命中全部可在旧地图/新阈值下命中，只有6在新地图/旧阈值下命中；不能将+17解释成新获得的缺陷证据。交叉格不是按其自身地图正常分布校准的合法新方法，也不是据GT选择阈值的授权；只用于解释，原门与结果不改。

[六例原图复核](../research/outputs/crossworktree_direction_audit_v1/pcb4_swap_loss_visual_review.json)全纳入5图像报警丢失和1定位丢失，6RGB/GT SHA与两面板SHA通过。5图像丢失原先GT均低于旧阈值，故旧报警由GT外区域支撑；其中4例AP上升、094下降，不能据此取消图像漏检代价。045可见接口整体缺失，GT峰1.71610→1.32354，新阈值1.42413，仍有GT外报警；这是缺陷证据受损实例。六例均有FC-75外观，但包含部件缺失、元件变化、接口表面与板角缺损等，不能把丝印当缺陷标签。

覆盖诊断的预设PASS保留，整体方法GO仍未成立。下一问题具体收窄为覆盖正常外观时如何保留缺失结构证据，必须超出既有ObjectCore/SAM-LAD/参考覆盖控制，不能据此重启旧匹配配方。未新跑encoder或改阈值；源码、原图渲染与结果均保留原路径。


**同K4正常外观覆盖诊断通过预定定位门槛，但存在图像检出代价（2026-11-02）。** `b6dff2c`冻结协议、`9531eca`冻结producer；[执行回执](../research/outputs/crossworktree_direction_audit_v1/pcb4_reference_swap_receipt.json)207forward、42.49秒/shared、峰值2.980GB，201张baseline地图最大差0、原决策变化0。完整地图先封存后读GT。原K4/FC-75替换/普通替换的[结果](../research/outputs/crossworktree_direction_audit_v1/pcb4_reference_swap_result.json)分别为：正常FP10/9/10（101）；异常图像TP98/93/97（100）；GT定位65/82/70（100）；mean pixel AP .4032/.5294/.4090。marked相对两对照分别+17/+12定位、FP−1/−1，通过原门槛；仅为固定参考覆盖干预阳性，不是新算法或CVPR GO。

阈值影响必须披露：保持原阈值时三臂GT命中65/67/73、正常FP10/5/10；因此主评价82包含按原规则重新校准带来的变化，不能说地图本身新增17定位。pixel AP改善与阈值独立，但不能证明丝印是原因。[另法审核](../research/outputs/crossworktree_direction_audit_v1/pcb4_reference_swap_audit.json)重读201地图、重算603臂的峰值/GT峰/校准决策，并按分数ties分组积分重算AP，最大差2.22e−16；非独立encoder复现。相对baseline新增18/丢失1定位，丢失者045；5张图像报警消失为014/047/072/088/094，没有新增图像TP。不能隐去这一代价，也不能由主门通过声称整体改善。

本轮GPU已释放，只余原他人uvicorn进程。源码与audit保留`cache/pcb4_reference_swap/`，远端`runs/pcb4_reference_swap_20261102/`。下一关先审丢失病例和正常误报转移，区分消除缺陷外高分与压低真实缺陷；随后才考虑能否形成超出普通参考覆盖的新机制。额外16训练图的人工外观筛选、单类别开发队列、局部文字/整板共变及无独立确认限制保持。目标ACTIVE，未修改原门槛、阈值规则或报告。


**正常参考替换资格与固定对照（2026-11-02，尚未推理）。** [选择](../research/outputs/crossworktree_direction_audit_v1/pcb4_variant_donor_selection.json)从原normal_fit剔除K4后的50张中，按固定salt路径哈希取16张，与完整1202图评价队列无身份交集；16原图SHA均通过。[审图](../research/outputs/crossworktree_direction_audit_v1/pcb4_variant_donor_review.json)见2张FC-75，固定取字典序首张0863，另取不含者0075作对照。额外筛选16训练正常图必须披露，不冒称随机4shot或实体来源独立。

[冻结三臂协议](../research/outputs/crossworktree_direction_audit_v1/pcb4_reference_swap_protocol.json)：原K4、用0863替换0761、用0075替换0761，保持K4；原101正常+100异常全纳入。原CLIP脚本只存评分地图，不能用这些地图重构新参考距离，需最多207次新forward，先做201张baseline parity再评价。主门为marked相对两对照各至少新增3个GT定位命中、正常FP增量各≤2，保持原折/校准规则；不得换donor或阈值救回。整板替换只测正常外观覆盖，不能隔离丝印因果或建立新颖性；原局部干预与缺陷保护问题仍未解决。状态NOT_RUN，无方法GO。


**pcb4正常外观与高分关联得到小样本支持（2026-11-02），非方法GO。** `f307c96`固定的高10/低10正常图全部原图SHA核验通过，按文件名排序渲染五张不显示分数/分组的面板，先保存[逐图观察](../research/outputs/crossworktree_direction_audit_v1/pcb4_variant_visual_annotations.json)，再与分组连接。[结果](../research/outputs/crossworktree_direction_audit_v1/pcb4_variant_visual_result.json)：FC-75可见为高组9/10、低组0/10；剔除此前两张已暴露高分图后为7/8对0/10，无不可辨样本。审阅由同一assistant完成，不是独立人工或完整盲法；高低极端开发样本不能估计总体比例，未计算显著性或更改阈值。

这支持继续核查参考未覆盖的正常外观，而非直接学习忽略丝印：可见芯片字样和板面细节也共变，未确认制造版本身份。没有encoder干预、真实缺陷保护或跨类收益，不能宣布CVPR候选成立。下一关区分局部文字与整板外观效应，干预需同面积非文字区域控制和异常保护；不能只加参考后以性能改善声称新颖。原图及五面板保留在`cache/normal_peak_review/variant/`，panel SHA在观察文件中；原协议/旧STOP不变。


**pcb4正常外观覆盖线索，尚非因果或方法收益（2026-11-02）。** [核查与后续固定正常对照](../research/outputs/crossworktree_direction_audit_v1/pcb4_variant_visual_protocol.json)：下载原K4参考并逐张核验原协议SHA，实际审阅四图。此前高分正常0952/0923的峰邻域都有FC-75丝印；四参考未见该丝印，0428另见HW-168。仅为可见外观差异，未验证产品版本身份，元件/姿态/反光仍可能共同变化。冻结原pcb4正常队列按max减本折阈值的高10/低10图，下一步不显示得分、仅记录FC-75可见/缺失/不可辨，保留两张已暴露病例。该对照只判断关联，不改阈值、不读异常GT、不以参考覆盖或通用正常变化抑制称新颖。未运行新encoder；尚无方法GO。


**任务相关性泛化提法排重（2026-11-02）。** [原始文献核查](../research/outputs/crossworktree_direction_audit_v1/task_relevance_prior_audit.json)：[Echo v1](https://arxiv.org/html/2501.15795v1)已将正常参考检索、MMAD缺陷知识、GPT-4o相关信息筛选及人工审阅结合；本轮读摘要/引言、§3.1–3.4与§4.1文字，未看图/运行代码。其定位属于MMAD问答评价，不据此推断像素定位收益。[FOCT](https://openreview.net/pdf?id=Uu8wjUFvkZ)检索索引中的原稿§3.1/3.2/4.2–4.4片段已覆盖前景感知记忆与在线query更新；直接PDF访问遇浏览器检查，未冒称全文审阅。在线query预算与固定参考不同。故不将“语义判断是否值得报警”或前景匹配单独立项；当前需要可输出像素证据、能区分物内正常变化且无目标缺陷知识泄漏的具体机制，尚未建立。未启动新检测实验；旧STOP保留。


**真实正常峰值视觉核查完成，未产生方法GO（2026-11-02）。** `33ae9ff`冻结[选择规则](../research/outputs/crossworktree_direction_audit_v1/normal_peak_visual_selection.json)：六类各取正常max减本折阈值最高两张，以及GT含全局峰但未报警者中pixel AP最高一张，共18张；不看图后换样本。[渲染回执](../research/outputs/crossworktree_direction_audit_v1/normal_peak_visual_receipt.json)记录原RGB/mask/map核验与裁块；[视觉复核](../research/outputs/crossworktree_direction_audit_v1/normal_peak_visual_review.json)逐例记录观察，六张面板及脚本/选择文件SHA本地复核一致。面板在`cache/normal_peak_review/panels/`，远端`runs/normal_peak_review_20261102/`保留复现证据。

12张正常高峰邻域中，7张位于背景纹理、浅色线或板外黑色物体附近，5张位于产品元件、丝印或边缘；六张异常对照分别包含小深色点、板上浅色痕迹、缺失元件位置、焊点和接口边缘。这是模型峰值处的观察，不是物理成因、标注错误或总体发生率。GT仅用于选择诊断异常及显示；32×32峰单元不是精确感受野。普通背景抑制不能覆盖全部观察，之前背景donor干预STOP仍有效，不因此重启。下一步需要先找能同时区分任务外异常外观与物内正常变化的独立可测信号，并排除现有前景/部件方法；当前没有充分支持的新候选。


**逐图共同偏移的简单控制STOP（2026-11-02）。** `0adbf86`冻结[协议](../research/outputs/crossworktree_direction_audit_v1/image_offset_protocol.json)：原1202图、rawNN/APRIL两地图，不改特征/参考/折；每张32×32地图减自身float64中位数，不clip或缩放，再按原同类其他折正常max/90%阶次/strict规则校准。原地图1202文件SHA及2404峰值全匹配，零encoder/GPU/训练，CPU1.82秒。此为普通统计控制，不是新颖方法；不会因结果再换percentile或加尺度项。

[结果](../research/outputs/crossworktree_direction_audit_v1/image_offset_result.json)：rawNN持续漏检GT命中45→43/183，全异常315→308/600，正常FP62→59/602；持续组macro差−1.044pp，条件固定阈值95%bootstrap区间[−3.920,+1.631]pp，正常差−0.500pp、区间[−1.497,+0.497]pp，全异常差−1.167pp。未过冻结的持续组lower≥3pp及全异常非劣−1pp门槛。APRIL描述性对照持续44→44、全异常203→205、正常FP57→56；不能择取这一微小变化称方法有效。所有类别保留，目标GT仅用于评价原峰的代数变换。

[审核](../research/outputs/crossworktree_direction_audit_v1/image_offset_audit.json)通过排序取中位数、严格名次重算2404行决策、独立整数索引重采样/手动分位插值，区间最大差1.73e−18；不是另一次特征/GT推理。减常数在精确算术下保持图内排序/峰位置，改变跨图排名，但本次未改善所需端点；不证明所有图像条件校准或全局干扰不存在。源码保存`cache/image_offset_probe/`，远端路径见回执，原缓存/阈值不覆写。下一机制需有不同的证据，不重启这套归一化配方。


**episodic校准候选边界（2026-11-02）。** [原文与标量核验](../research/outputs/crossworktree_direction_audit_v1/episodic_calibration_prior_audit.json)：[Transfer Neyman–Pearson](https://proceedings.mlr.press/v258/kalan25a.html)正式AISTATS2025页面确认，本轮读arXiv v1 §3–4.1及Theorem1/Remark2，未审证明/代码。其§3.2共享正常分布μ0，Eq7–8显式使用目标异常样本风险；不能直接套到本项目目标异常GT仅评价、跨类别正常分布变化的设置，也不能仅凭设置差异宣称新颖。[Meta-XB v1](https://arxiv.org/html/2210.03067v1)读§III-A–D、Assumption1及引言：soft quantile/pinball、sigmoid、softmin构成的跨任务校准训练已有。其per-task有效性对校准/测试抽样取概率、依赖exchangeability，不是固定校准集的条件FPR或召回保证；未审图/附录证明/代码。

**只学分数尺度不能修复当前排序。** 对组内统一严格递增f，正常第k阶次变为f(τ)，故f(s)>f(τ)与s>τ等价。原rawNN/APRIL的2404行以固定f(s)=3s+7重放，2404阈值重建、3604报警/GT命中决策和1200正常峰重叠排序均不变。未覆盖改变特征、非单调映射、制造ties或不同聚合，不能泛称全部校准无效；没有新预测/训练或覆盖旧阈值。这排除仅episode正比例/偏移校准作为修复机制。下一方案必须提出有证据且能改变相对排序的可迁移信号，普通NP/meta/softquantile损失本身不足立项。


**少数高分正常是否支配漏检（2026-11-02，事后下界诊断）。** [结果与逐例记录](../research/outputs/crossworktree_direction_audit_v1/normal_tail_concentration.json)保留原两评分及全部样本，针对87/121个GT内存在全局峰但未报警的记录，计算仅在假想中移除最高分校准正常图时，首次使GT峰严格超过原90%分位数规则所需的最少数量。两组min/median/max为1/13/67、1/13/72，63/87与93/121例需超过5张；校准集原规模80或81。直接截断排序数组并逐次重算阶次，与严格低于GT峰的正常计数公式在208例全部一致。

这是使用GT和事后知识的最有利删除下界，**未实际删除图像、改变阈值或产生新的检测结果**。5张仅描述性标记，无预注册显著性检验。不能解释为这些正常图污染、误标或属于同一采集组，也不能否定少数正常变化因素造成广泛高分。此结果排除“剔除一两张困难正常图即可普遍解决”的简单修复入口；既有数据预算/正常控制和所有STOP保持。下一机制仍需解释并改善跨图分数重叠，不能靠删难正常来制造收益。


**跨图峰值可分性复盘与训练先例筛查（2026-11-02）。** [诊断及来源](../research/outputs/crossworktree_direction_audit_v1/cross_image_tail_screen.json)绑定原rawNN/APRIL两评分结果，覆盖完整600异常/602正常，不只选失败病例。至少一个全局峰在GT内的异常数为348/313，其中仍未报警87/121；两组的GT峰被同类其他折校准正常图最高分超过的比例中位数均22.5%。183持续漏检开发组对应41/31例。等峰可能同时出现在GT外，不称唯一定位或完整分割；AP≥0.5仅事后分层，87/121例中分别42/53例满足。原正常FP62/57（各602分母）不变。4808严格阈值决策检查、1200正常阈值重建和1200直接计数/bisect排序重叠复算通过；零新预测/训练，不将校准集重叠当独立未来FPR。这支持分数可分性问题，不能证明训练损失导致漏检。

再次核对旧710记录的参考混用负结果，不重启单参考约束/占用统计。[UniVADv2 v1](https://arxiv.org/html/2606.29714v1)本轮读引言及§III–IV-A相关文本公式：明确处理局部合理但整体错误的组合，Eq14为作者明示的单边row-softmax松弛，不是严格双边Sinkhorn；还包含episode门控与异常/正常patch排序训练。泛化一致性/OT/可靠性门控不新，辅助异常监督与目标异常支持须分开。

转查跨图分数训练：[DevNet](https://arxiv.org/abs/2108.00462)只核作者摘要，topK MIL偏离学习已有；尝试v3HTML404，不声称全文读过。[DevPrompt v1](https://arxiv.org/html/2601.15453v1)读§3.1–3.4/4.1–4.2，明确难正常patch、topK和偏离目标；公式有异常标签项而实验称normal-only，具体实现监督尚未核实。[tapAUC v2](https://arxiv.org/html/2502.11570v2)读§3.1–3.3至Eq3，困难负例子集及成对平方hinge已有，作者异常标签选阈值不符合本项目目标正常校准条件。三者均未复现；不能把一般hard-negative/MIL/partialAUC训练当新贡献。目前只有问题支持，没有区别于这些先例的可迁移机制，不启动换损失训练。


**正常上下文选参考资格检验STOP（2026-11-02）。** `fd84162`冻结[协议](../research/outputs/crossworktree_direction_audit_v1/context_predictability_protocol.json)：六类602正常查询/24个原K4参考、身份不交叠，所有RGB SHA通过；128方形RGB切8×8格，目标格不参与选择。各臂统一用其余63格估计参考对应RGB均值偏移；比较四参考均值、全局余格最近参考、相邻3×3环最近参考，另报仅评价可用的目标oracle。无encoder、注册、训练或异常输入，CPU131.87秒。

[结果](../research/outputs/crossworktree_direction_audit_v1/context_predictability_result.json)：邻域路由相对全局路由宏平均MSE降低8.24%，但相对四参考均值增加6.18%；pcb1/2/3分别比均值差10.47%/7.88%/5.79%。预设同时胜两个对照至少5%、四PCB均不恶化门槛失败，停止此固定RGB规则，不扫邻域/分辨率或追加异常检验。均值可能平滑细节，正常MSE不是缺陷保留或检测收益；无配准的失败不否定语义上下文模型。[审核](../research/outputs/crossworktree_direction_audit_v1/context_predictability_audit.json)核对154112保存误差项的聚合及八格独立RGB重放，最大差1.33e-16；八格改变目标后参考选择与预测不变。仅验证缩放格子排除，双线性边界的原图像素混合仍在，不能称严格原图因果隔离。

[InTra v2](https://arxiv.org/html/2104.13897v2)本轮读摘要/引言/§3.1及§3.2开头，未审图或代码；嵌入前遮除目标、带位置上下文预测早已有先例。此次结果只淘汰廉价RGB路由，不产生新颖性或方法GO。脚本/数组保留`cache/context_predictability/`与回执所列服务器目录，下一筛选不能把同一配方改称结构预测后重启。


**跨家族复盘与下一问题筛选（2026-11-02）。** [残余清单](../research/outputs/crossworktree_direction_audit_v1/residual_failure_inventory.json)绑定四输入SHA，复算116个六评分均无GT命中病例。54例事后最佳GT峰/原正常阈值≥0.9，26例事后最佳pixel AP≤0.1；其中14例带missing标签（116例中共有32例带该标签）。低AP集合用逐臂排除法交叉核验一致。六臂是相关评分变换，不是六个独立架构；0.9/0.1为事后描述切点，AP受缺陷面积影响，不能证明编码器无信息或推断全数据集失败比例。此次不新增FPR、前向或训练。

下一待核假设是**正常上下文是否能确定局部应有结构，以及这种歧义能否在不看缺陷GT时识别**；目前仅问题优先级，不是方法GO。[Hypergraph Normal World Models v1](https://arxiv.org/html/2606.25368v1)本轮读摘要、§1–3.8及§4.1开头文本公式，未审图/代码或复现：固定空间超边、余弦关系、位置对角高斯统计及校准能量和已经覆盖一般正常结构建模。不能用“正常世界”“关系评分”“不确定性缩放”名称立项。之前GT位置、SLIC区域、ComAD/CSAD及ObjectCore排重仍适用；尚缺具体区别于这些方法的可识别性机制与正常控制，未冻结新实验。持续搜索ACTIVE，不为低AP组重启旧STOP配方。


**TSHRNet固定预处理最小检验STOP（2026-11-02）。** 官方433,911,387字节归档已完整下载，ZIP CRC、四权重SHA及CPU严格加载通过；[资格回执](../research/outputs/crossworktree_direction_audit_v1/tshrnet_qualification.json)保留原256×384拼接失败和256方形通过。`19685d7`冻结[真实图协议](../research/outputs/crossworktree_direction_audit_v1/tshrnet_probe_protocol.json)：官方短边256双线性、保持长宽比，反射填充至256倍数再裁回；与同缩放输入对照，模型不接GT/前景掩膜。

[结果](../research/outputs/crossworktree_direction_audit_v1/tshrnet_probe_result.json)：三个亮缺陷GT区域灰度局部对比度保留比例0.487/0.630/1.016，前两者未过0.90门槛；四正常整图最大局部响应比例1.064/0.723/0.980/0.672，仅2图满足至少10%降低。三个暗斑比例1.299/0.979/1.114，完整保留不掩盖亮斑损失。联合门槛失败，不换checkpoint/填充或调参数。10真实+1合成填充shape检查，核心8.48秒CPU、零GPU/训练。此为10development图的对比度代理检验，不是检测AP/FPR或物理分解真值，也未证明所有去高光无效。

[另法审核](../research/outputs/crossworktree_direction_audit_v1/tshrnet_probe_audit.json)从10保存数组以显式高斯核卷积、积分图GT汇聚复算20指标，最大误差8.21e−8，3页哈希与视觉核查完成；部分正常表面色调明显改变。源码、权重、原始失败回执、输入和预测均保存在`cache/tshrnet_qualification/`，无临时目录遗留。当前无方法GO，下一候选需独立机制及缺陷保护证据，不能将重建残差直接包装为新信号。

**高光分解强对照来源资格（2026-11-02）。** [TSHRNet ICCV2023](https://arxiv.org/html/2309.06302v1)已读摘要/引言及§3.1–3.4文本公式，未看图或复现；其重建监督及过度去除局限说明不能直接把残差当缺陷。[资格记录](../research/outputs/crossworktree_direction_audit_v1/tshrnet_qualification.json)固定官方源码`3aeb48ae2e95f9fa546be5fde7e62db63ba8e255`及文件SHA：四网络前向只依赖RGB/预测，但官方评测loader需要GT七元组，保存图乘object_mask，直接照搬会引入不合适的掩膜条件。默认256输入需要同分辨率resize-only对照。

官方SSHR checkpoint60归档链接已做1KB HTTP206探针，ZIP总长433,911,387字节；完整权重/CRC/加载仍未验证。下一步仅作为已有方法强对照资格检查，先核验归档，再冻结亮暗缺陷保护与正常代价试验；不能把去高光或物理分解本身宣称创新。无模型前向/GPU，旧多照明、亮度配方STOP不变，当前无方法GO。

**spot正常局部对照资格完成（2026-11-02）。** `1641377`冻结[200正常图协议](../research/outputs/crossworktree_direction_audit_v1/spot_normal_control_protocol.json)，固定颜色前景/腐蚀8、sigma3灰度残差，各取亮暗极值；[回执](../research/outputs/crossworktree_direction_audit_v1/spot_normal_control_receipt.json)核对200原图SHA、产出400裁块。[4页视觉复核](../research/outputs/crossworktree_direction_audit_v1/spot_normal_control_review.json)可见正常深色小点、白亮点及大量管口/沟槽反光；不是人工标注或发生频率估计。

[事后同统计重叠核查](../research/outputs/crossworktree_direction_audit_v1/spot_contrast_overlap.json)：三个暗缺陷负响应被同类正常极值超过的数量1/0/8（各100正常）；三个亮缺陷正响应为36/56/82。说明简单对比度已保留部分暗斑证据，亮斑仍有混淆。异常GT允许落在正常前景规则外，比较不对称，不能当部署FPR/召回。白斑041连未腐蚀颜色掩膜都仅覆盖8.49%GT；不能把正常颜色支持直接用作缺陷保留掩膜。此项仅诊断，无新方法GO、不调sigma/颜色、不重启旧配方。唯一源码保留服务器，已清理本轮临时副本；零GPU。下一假设必须解释亮缺陷与正常高光的区别且保留缺陷支持，不能泛称颜色过滤或增强。

**六spot剩余漏检内容核查（2026-11-02）。** [固定选择](../research/outputs/crossworktree_direction_audit_v1/spot_visual_selection.json)、[渲染回执](../research/outputs/crossworktree_direction_audit_v1/spot_visual_receipt.json)及[逐例复核](../research/outputs/crossworktree_direction_audit_v1/spot_visual_review.json)覆盖全部6单spot残余及既有4正常对照。2页异常已视觉检查；正常页与上一轮已检查页SHA一致。033/034/039是暗斑；049/026/041为黄亮或白亮局部标记，不支持统一暗污点假设。049与033 raw-CLIP粗网格AP分别0.645833/0.7，已有排序证据而无报警；026有图像报警但GT未命中。12项同类正常max≥GTmax的经验计数经直接统计及排序二分核对，不是部署FPR。零新encoder/GPU。

当前只补全失败类型内容，未形成方法GO。下一步先盘点固定正常集中的可比表面标记，避免只用正常整图或背景高响应替代局部正常对照；若提出新统计，须在完整single-spot家族验证两种亮暗方向，并包含普通局部对比度/颜色强对照。旧频率/亮度融合STOP保持，不因换标签重启。

**IPAD实际权重资格核查（2026-11-02）。** [资格记录](../research/outputs/crossworktree_direction_audit_v1/ipad_source_qualification.json)新增38,875字节权重SHA与Git blob校验，CPU `weights_only=True`读取元数据，未启动CLIP/DINO或GPU。实际19异常类、无normal，与README的20类含normal不符；加载器以实际class_names为准。元数据指向MVTec，base1258（类别/属性两路加和一致）、旋转后5032、mosaic1006、每epoch6038、epoch50；这些是checkpoint自述，不等于训练独立复现。固定源码树59项未截断，未找到逐图manifest/训练实现，不能证明逐样本隔离，也无证据断言VisA泄漏。

分类器在19异常属性间softmax，Stage2取top1概率；它是条件属性置信度，不能直接当normal-vs-abnormal概率。**直接用属性置信度补漏检的配方停止资格推进**，不添加normal prompt或调阈值救回，不将项目宣称无效。训练来源/普通负例校准/候选覆盖及相对APRIL新增证据均未建立，完整方法实验NOT_RUN。后续选题应提出区别于现有二元异常监督与属性命名的机制；当前无方法GO。

**连续性候选排重及属性分支代码资格（2026-11-02）。** [GaugeDefect v1](https://arxiv.org/html/2609.13282v1)本次补读§3.4–3.8公式：局部框架、正交传输、闭环差及按网格位置正常均值/标准差校准均明确，泛称“正常参考约束特征连续性”不立项；[旧排重记录](../research/outputs/crossworktree_direction_audit_v1/failure_family_rescreen.json)已补读范围，不冒充图/代码或独立性能复现。M−1方差式在K1需明确替代，但简单修补不是新颖性。

[IPAD公开项目](https://github.com/lookie14/IPAD-Interpretable-Physical-attribute-based-Anomaly-Detection)提供候选后的属性分类；[固定源码资格](../research/outputs/crossworktree_direction_audit_v1/ipad_source_qualification.json)锁定`3b79e30687db7c2d6fedca69b1ff376799678ae6`，核查stage2与selector并执行原函数AST空候选分支。Stage2不新增原始bbox；但top-k默认至少选一个，因此不能从无报警推断无候选，也不能据空分支说整体方法无效。训练注释称MVTec来源，具体身份隔离仍未知；不下载权重/不运行GPU。下一步若继续属性证据，必须先确认训练来源并检查固定预算候选覆盖，不能只给已有报警换标签就声称补回漏检。当前没有方法GO。

**六裂纹/两破损内容与正常对照完成（2026-11-02）。** [选择](../research/outputs/crossworktree_direction_audit_v1/crack_broken_visual_selection.json)覆盖六相关评分共同无GT命中的全部8例及两类既有raw-CLIP最高/最低正常共4例；[渲染](../research/outputs/crossworktree_direction_audit_v1/crack_broken_visual_receipt.json)核对原RGB/GT/地图SHA，3页已模型视觉检查。[复核](../research/outputs/crossworktree_direction_audit_v1/crack_broken_visual_review.json)指出：裂纹含弱细缝、亮接缝及沿正常同心沟槽的粗糙亮片；两broken是局部小孔/破损，非整体断裂。正常同样有明亮沟槽和开口边缘，最高响应可在背景。不能据类型名预设暗线、横切或轮廓拓扑改变。

macaroni1/075两评分均有图像报警但GT未命中；macaroni2/005 APRIL GTmax/tau=0.99542、粗32格AP=0.52036，不能声称无表征证据。同类100正常max≥缺陷GTmax的16项直接计数与排序二分一致：raw-CLIP范围18%–100%，APRIL10%–100%，属于事后经验重叠而非部署FPR。无新forward/GPU；下一关口仅审查正常参考条件下沟槽连续性是否存在区别于既有matching/filtering的可检验假设，不直接将纹理增强/拓扑包装成新方向。没有方法GO，旧负结果不重启。

**多照明响应统计最小检验STOP（2026-11-02）。** `959660b`冻结[协议](../research/outputs/crossworktree_direction_audit_v1/m2ad_response_protocol.json)，以原40图计算亮度标准差、sigma3最强局部对比度及去均值多灯响应方向差；不拟合、不用GT生成评分。[结果](../research/outputs/crossworktree_direction_audit_v1/m2ad_response_result.json)：两划痕方向差AP为0.000612/0.000171，均低于标准差0.002498/0.001304及局部对比度0.001597/0.001725。以各缺陷GT分数中位数作事后诊断，方向差的正常像素超越比例88.17%/85.27%，也比两对照高；此量不是部署FPR。固定联合门槛两例均失败，不扫sigma、不新增掩膜救回，不推广为所有光照表征无效。[审核](../research/outputs/crossworktree_direction_audit_v1/m2ad_response_audit.json)核对42输入SHA、6个另法AP和12个排序超越比例；未独立重算地图。唯一运行/审核源码与地图保存在`cache/extended_failure_screen/m2ad_scratch/`，零GPU。下一步转查六个单crack及两个单broken持续漏检的真实内容和正常对照，先查已有暴露/负结果，不预设新方法。

**公开多照明划痕内容资格通过，方法未成立（2026-11-02）。** `b901b5b`冻结选择和下载代码；[内容回执](../research/outputs/crossworktree_direction_audit_v1/m2ad_scratch_content_receipt.json)记录55,264,509字节、40RGB与2GT，CRC/SHA通过；[像素回执](../research/outputs/crossworktree_direction_audit_v1/m2ad_scratch_pixel_receipt.json)保留渲染时状态，后续[视觉复核](../research/outputs/crossworktree_direction_audit_v1/m2ad_scratch_visual_review.json)完成3页检查。Holder两划痕与两正常试件、view090、全部10灯，不按detectable选样；001细线在不同灯下明显程度改变，正常边缘/反光也强烈变化。4个独立试件不是40个独立样本，非缺陷前后配对；同视角不证明亚像素配准。GT裁图仅展示。

[AFRD](https://arxiv.org/abs/2406.04573)已有多灯特征融合/反向蒸馏，[SAGR](https://experts.mcmaster.ca/scholarly-works/4007816)已有外观与光度立体几何一致性；本次网页核查为摘要级，不冒充全文复现。当前仅支持数据可用，不能宣称多灯teacher新颖或可迁移单RGB。下一门槛是先提出区别于亮度、方差、局部对比度及这些先例的可证伪统计，再冻结正常对照检验；没有独立假设就换方向，不以数据下载成功触发训练。原负结果保持，选题ACTIVE、无方法GO。本轮零GPU/模型前向；渲染唯一源码保存在资格cache，临时目录已清理。

**剩余10单scratch及正常对照已审（2026-11-02），未形成新方向。** [选择清单](../research/outputs/crossworktree_direction_audit_v1/scratch_visual_selection.json)包含全部10缺陷和四类raw-CLIP最高/最低响应正常各一，共18RGB/10GT；[渲染回执](../research/outputs/crossworktree_direction_audit_v1/scratch_visual_receipt.json)逐输入SHA核对，3页均已模型视觉检查，非人工标注。[逐例复核](../research/outputs/crossworktree_direction_audit_v1/scratch_visual_review.json)：八张意面划痕为弧形/碎片亮线，邻近合法沟槽；两PCB划痕邻近白色丝印。正常macaroni2/0484背景亮线、pcb1/0306背景深色标记附近有高NN响应，但这不构成因果证明或总体误报估计。GT裁图只展示，不进入推理。

原始NN有4/10图像报警而无GT命中，不能统称完全漏报；085的粗32格PixelAP为0.789但未过阈值，不能称没有表征证据。全部同类正常max≥缺陷GTmax的经验比例，rawNN为13%–88%，APRIL为29%–100%；20项用排序二分另法核验，不是部署FPR。所有10的原始RGB/mask及冻结分数保持，零encoder/GPU。

[FreqPrompt-AD原文](https://link.springer.com/article/10.1007/s44443-026-01084-9)这次已读§3.1–3.7、4.2，较原摘要级核查更完整：高斯残差分位归一、语义二次门控、全局方向移除、正常原型及融合均已明确；未看图/代码或复现。其FP讨论以正常patch语义低响应为条件，不是无分布误报保证。[排重记录](../research/outputs/crossworktree_direction_audit_v1/frequency_novelty_screen.json)已更新。**不把高频增强+语义/材质门控重新立项，也不重启旧背景/亮度配方。** 这批案例只提供更强对照下的失败证据；下一方向须有区别于这些先例的可检验条件，目前继续公开数据选题，无CVPR方法GO。

**仿射度量与等维降维对照收尾（2026-11-02）：固定方案STOP。** `c3d5cca`冻结[五臂协议](../research/outputs/crossworktree_direction_audit_v1/april_metric_protocol.json)。[权重CPU检查](../research/outputs/crossworktree_direction_audit_v1/april_weight_spectrum.json)四层rank768、条件数128.57–155.61，不能把权重谱当数据协方差或缺陷证据。[真实结果](../research/outputs/crossworktree_direction_audit_v1/april_metric_result.json)：原始/仿射/去偏置/行空间/固定随机768维的persistent GT命中依次45/2/2/39/42（183），正常FP62/56/59/57/60（602），图像TP401/163/162/394/400（600）。主比较行空间−随机宏平均命中差−1.735个百分点，条件95%CI[-4.356,+0.239]，未过预定+3个百分点门槛；FPR差−0.5个百分点、CI[-1.662,+0.498]。状态NOT_SUPPORTED，不扫维数、种子、奇异值或训练。

[审核](../research/outputs/crossworktree_direction_audit_v1/april_metric_audit.json)33230地图/决策、3000另法AP通过，1202原始/仿射重放误差0；未独立重跑encoder/bootstrap。162.286秒含CPU分解及模型加载、1226imageforward、峰值3.390GB/shared，GPU已释放。去掉方向缩放后恢复大部分近邻检出，**度量失配是实质性解释；没有学到的子空间优于普通等维降维的证据**，不据此断言完全无信息损失或所有监督无用。完整范围、审计源码远端路径及SHA在[资格记录](../research/outputs/crossworktree_direction_audit_v1/inctrl_baseline_qualification.json)。

新先例[Do Words Matter? v1](https://arxiv.org/html/2610.34610v1)，2026-10-25预印本：本轮读§3–5、6.5、7，未审附录证明/图。已研究固定二元锚、可旋转适配器下的尺度等价和多类别Gram几何，以及冻结迁移的适用边界；作者明确干扰机制未测、种子接近并非正式等价检验。因此泛称文本几何/保留几何不是新方向。

**下一失败入口：** 事后合并上述五种相关评分与文本臂，183旧持续漏检中116仍全部无GT命中，其中77也全部无图像报警；单类型missing28、melt26、chip20、scratch10、bent8、crack6、spot6、broken2，混合类型10另记，不重复计数。它们不是六个独立模型。全部10张单scratch及正常对照已审，见本节顶部；此选择不是验证集/新颖性或方法GO，不重启missing/melt/chip旧配方。

**投影空间普通近邻诊断完成（2026-11-02）。** `ed784db`冻结[协议](../research/outputs/crossworktree_direction_audit_v1/april_projection_protocol.json)，同1202查询/24参考、四层、正常五折阈值，将同一APRIL仿射投影同时用于query与reference，再以FP32余弦近邻评分。[结果](../research/outputs/crossworktree_direction_audit_v1/april_projection_result.json)：投影NN/原始NN/文本评分在183持续漏检中的GT命中2/45/44，正常FP56/62/57（602），图像TP163/401/241（600）；投影NN六类persistent median PixelAP均下降。主比较宏平均命中差−23.996个百分点，条件95%CI[-30.705,-17.392]；FPR差−1个百分点、CI[-3.667,+1.820]。原预设增量门槛NOT_SUPPORTED，不调参救回。

[独立审核](../research/outputs/crossworktree_direction_audit_v1/april_projection_audit.json)19938决策/地图检查、1800另法AP通过，1202原两臂重放最大误差0。核心135.845秒、1226image forwards、峰值2.924GB/shared，结束仅原服务占卡；审计源码保存在服务器资格根`audit_projection.py`，SHA及来源见[资格记录](../research/outputs/crossworktree_direction_audit_v1/inctrl_baseline_qualification.json)。没有重跑bootstrap/独立encoder。**可支持的是既有余弦近邻几何在学习投影后明显变差，不是信息不可逆消失**：同一投影的文本评分仍命中44张。无随机等维投影或去偏置控制，不能将全部损失归因监督训练。后续五臂控制已完成，见本节顶部；普通保留原特征/几何蒸馏不作为新方法。

原文排重边界：DCP-SFR正文仍403，未采用第三方方法总结；[REF-CFA原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Gao_Anomaly-Related_Residual_Fields_for_Cross-domain_Anomaly_Detection_CVPR_2026_paper.pdf)此次仅检索索引p35622§3.2B/C、3.3、4.1，目标异常污染混合数据训练另一个扩散score并对齐场统计，不等同K4正常参考推理。该设定差异不是我们方法的新颖性证据。当前ACTIVE，无新方法GO。

**APRIL同主干真实缺陷对照已完成（2026-11-02）。** `be82f11`冻结[协议](../research/outputs/crossworktree_direction_audit_v1/april_transfer_protocol.json)，1226次图像forward覆盖1202张development查询及24张正常参考；没有训练。采用官方原精度逐层求和，固定正常五折阈值，不使用官方cohort minmax融合。[结果](../research/outputs/crossworktree_direction_audit_v1/april_transfer_result.json)：183持续漏检中，APRIL学习分数/同CLIP最近邻/旧DINO距离的GT命中为44/45/17，正常FP为57/62/60（分母602），图像TP为241/401/307（分母600）。主比较宏平均命中差+0.535个百分点，条件bootstrap区间[-8.176,+8.783]个百分点；FP差区间[-3.837,+2.327]个百分点。状态INCONCLUSIVE_OR_HARM_NOT_EXCLUDED：FP保护通过，但未建立预设3个百分点增量；不能解释成证明零效果。区间以已拟合阈值为条件，不包含校准估计不确定性；DINO主干/分辨率不同，不能作同预算因果结论。

[独立复算](../research/outputs/crossworktree_direction_audit_v1/april_transfer_audit.json)19938项地图/决策及1800项另法AP通过，最大AP误差3.33e-16；未重跑encoder或bootstrap。首次审计末尾路径序列化失败日志保留，修复后全程重跑通过。四张结果后选择的macaroni1分歧图已视觉检查：异常000学习分数命中、004最近邻命中；正常0100学习分数在物体内误报、0011最近邻在背景左侧误报。仅是选择案例，不是普遍机制证据。结束GPU只剩原服务PID1165478/510MiB。

**下一候选筛选问题：跨产品辅助监督是否选择性压低可迁移缺陷证据。** OUR_HYPOTHESIS / UNVERIFIED；先区分学习投影、文本读出和正常阈值三种来源，不能从上述总分比较直接归因训练。普通多层融合、尺度选择、保留原特征已有先例，不能作为创新。同特征读出分解已完成，见本节顶部；目前不训练、不扩参、不将简单CLIP替换或两臂融合晋级。持续搜索ACTIVE，无新方法GO。

**跨数据集学习对照已具可运行接口（2026-11-02，尚非效果验证）。** [资格记录](../research/outputs/crossworktree_direction_audit_v1/inctrl_baseline_qualification.json)：AdaptCLIP现有凭据HEAD返回403/GatedRepo，未接受新条款；改用APRIL-GAN官方`f13b8a6`的MVTec权重，12,597,583字节与Git blob一致，CLIP主干SHA已核对。先冻结`c976ab6`的[两正常图协议](../research/outputs/crossworktree_direction_audit_v1/april_gan_smoke_protocol.json)，[smoke](../research/outputs/crossworktree_direction_audit_v1/april_gan_smoke_result.json)4次forward、23.74秒、峰值2.68GB，重复误差0，保存地图SHA/形状/极值另行读回一致；结束仅原uvicorn占卡。此处逐层概率转FP32求和，官方直接原精度累加，因此只证明接口，不宣称逐值官方复现。其few-shot图像融合另含测试cohort minmax，后续须显式区分部署评分；不暗用测试分布归一化。APRIL是监督线性投影+文本锚，不冒称复杂非线性残差模型；完整正常/真实缺陷对照已完成，结果见本节顶部，尚无新方向GO。

**学习型强对照资格及批次身份检查（2026-11-02）。** [资格回执](../research/outputs/crossworktree_direction_audit_v1/inctrl_baseline_qualification.json)：InCTRL固定`2a08559`，官方Drive只返回trained_on_visa.zip，不准作未见VisA迁移；v2固定`a15449a`仅README/LICENSE。先冻结`e02f1b5`后执行[CPU轴身份检查](../research/outputs/crossworktree_direction_audit_v1/inctrl_batch_axes_result.json)：9组合、18索引计数另法复算，batch>1的层/shot轴reshape混合样本；batch1全通过。默认train16/test1，故不能据此声称默认测试失效；未运行作者模型/权重，未测真实性能。下一强对照AdaptCLIP官方代码有MVTec→VisA及图像/像素输出，HF固定`e9f5c06`但gated=auto，权重未取得；只作候选对照而非创新，仍需预算、样本身份及模型资格冻结。旧重复占用/部件匹配不重启，无新方法GO。

**几何迁移宽泛候选停止（2026-11-02）。** [续查回执](../research/outputs/crossworktree_direction_audit_v1/geometry_transfer_source_screen.json)补读CMDIAD v3方法、RGB结果、跨模态不对称分析与限制：其问题已包括可迁移信息及幻觉几何失效，不能把上一轮的收窄措辞当作独立贡献。作者归因不是信息不可恢复的证明；我们也未复现。最终出版PDF仅取得引言文字，下载403，未视觉核图，不混用版本。尚未建立不同的干预或GT-free可靠性信号，故停止该宽泛候选，不为此启动训练/申请数据。注意力局部化已有本地停止版本，亦不改名重启；下一方向尚未选定，持续筛选目标保持。

**几何辅助候选排重（2026-11-02，未运行模型）。** [来源筛查](../research/outputs/crossworktree_direction_audit_v1/geometry_transfer_source_screen.json)：RGB/预测深度后融合已有AutoVI先例；CMDIAD v4摘要已明确多模态训练、少模态推理，因此通用“几何蒸馏到RGB”不新。Real-IAD D³官方页的伪三维来自四方向照明，不能视为单目预测；HF下载有申请条件，当前未取得payload。PSAD官方README提供光源方向与Woodham法线和下载链接，实际内容资格未过。下一候选仅为“可迁移表面线索与虚假几何证据的区分”，先审最接近方法与数据身份；若无法提出区别于普通蒸馏/单目深度的可证伪对照则退出。VisA单RGB及公开数据约束保持，尚无研究GO。

**普通仿射在真实zipper上的保护检查（2026-11-02）：联合门槛失败。** [冻结协议](../research/outputs/synthetic_utility_screen_v1/affine_real_protocol.json)/源码`73045d9`使用既有K4seed17正常参考、20正常校准、完整119异常+32正常test（development），512RGB、四参考逐像素RMS残差取min；同一ECC affine配置将正常参考变换到query，失败预设identity回退但本次684/684收敛。原图/仿射两臂的图像max正常校准阈值分别.835294/.824755；分数图全部保存后才读GT。

[306.09秒CPU结果](../research/outputs/synthetic_utility_screen_v1/affine_real_result.json)：FP5/32→0/32，TP26/119→11/119；七类型median pixelAP全部提高，例如fabric_border .09099→.20980、squeezed_teeth .02765→.06293，故不能称配准普遍抹掉定位证据。预设各类型AP损失≤.02通过，但TP至少增加5未过，联合判定`JOINT_PROTECTION_CRITERIA_NOT_MET`。不通过调阈值/换读出来挽救；也不把此不同实物RGB比较当生成前后因果效应或VisA模型结果。

[保存地图审核](../research/outputs/synthetic_utility_screen_v1/affine_real_audit.json)重读并核SHA，342个max及342报警决策一致，每类型首例共14个AP用另法tie ranking复算通过；未独立重跑ECC或全119 AP。远端`runs/affine_real_zipper_20261102`保留maps、GT前分数和回执；零GPU/encoder。结论是普通配准具有定位/误报与报警召回的取舍，尚无可靠合成监督修复或超越简单对照的创新，持续搜索ACTIVE。

**普通仿射强对照（2026-11-02）：正常控制通过，非方法GO。** [协议](../research/outputs/synthetic_utility_screen_v1/affine_control_protocol.json)/源码`82d95d6`先冻结：原15正常源图512bilinear、已知旋转2°/scale.98/平移(8,−6)，对照原15生成配对；统一ECC affine identity init/100次/eps1e−6/gauss5，不重试、无GT拟合。[CPU结果](../research/outputs/synthetic_utility_screen_v1/affine_control_result.json)30fits/4.84秒，13/15正常变换同时满足误差≤1px且中央448RGB MSE下降≥80%，超过12/15资格门槛；carpet ECC失败、leather误差3.60px及下降46.46%保留。合成grid/zipper误差下降85.98%/84.13%，不能当缺陷保护或检测收益。

[保存warp复算](../research/outputs/synthetic_utility_screen_v1/affine_control_audit.json)58个MSE以float64另算通过，未独立重优化ECC；[两例视觉检查](../research/outputs/synthetic_utility_screen_v1/affine_control_visual_review.json)grid弯曲线仍可见、zipper轮廓更接近但中央变化仍可见，非像素/分数保护验证。该结果要求未来方法必须胜过普通仿射对照，不能把去除大范围变化本身当创新。下一步需核实实际缺陷残留的独立支持与新机制；不自动扩参/训练，持续目标ACTIVE。

**对齐先例及真实边缘缺陷保护边界（2026-11-02）。** [核查记录](../research/outputs/synthetic_utility_screen_v1/alignment_prior_and_protection.json)补读IJCAI2025官方自动提取正文§3.1–3.3/4.2：双分支图像/掩码去噪与对齐正则、生成反馈辅助分割已存在；其训练用真实图像mask，区别于当前black-box合成后处理，但设定差异不自动构成创新。公式未解码、PDF仍未取得、未审图表或复现。另按字典序取真实zipper/fabric_border/000，图像与GT SHA均匹配课程manifest；已视觉确认两侧轮廓的布料破损被GT标注。因此不能仅按边界位置统一删除监督。此为保护反例，不是实际配准抹除率，也不是之前配对白边异或规则的误删实测。下一步需区分全局共同位移与局部破损并设正常变换控制；零训练，无研究GO。

**生成附带边界变化的定量证据（2026-11-02，单例development）。** 先冻结`17bfe19`固定RGB各通道>240、逐行左右边界连通白区，source仅bilinear到生成尺寸。[zipper结果](../research/outputs/synthetic_utility_screen_v1/zipper_border_result.json)：发布mask45809像素，其中27411（59.84%）位于源/生成白边异或区域；中央半高同类重叠14143/29179。[另法行跨度复算](../research/outputs/synthetic_utility_screen_v1/zipper_border_audit.json)相同。此为边界代理，不是缺陷GT，不证明变化无害、不估计全库比例或下游监督损伤。

[作者代码范围核查](../research/outputs/synthetic_utility_screen_v1/change_producer_scope.json)固定`b27ae7b`：G-DINO/shared helper作同位置归一化特征差、空间均值消除、范数及minmax；已读路径未见几何warp，未穷尽postprocessing/依赖，更非发布流程复现。IJCAI2025图像—掩码对齐工作官方索引已描述对齐正则/去噪loss对应性，但全文下载失败；不将普通配准或掩码对齐包装为新颖性。零训练/encoder；仍需缺陷保护与独立可辨识信号，持续目标ACTIVE。

**合成源图对照完成（2026-11-02）。** [源图回执](../research/outputs/synthetic_utility_screen_v1/content_source_receipt.json)15份正常源图均与既有MVTec manifest SHA一致，非生成器摄入哈希证明；[三联图审阅](../research/outputs/synthetic_utility_screen_v1/content_source_review.json)看完15例。wood/toothbrush确实出现大范围纹理/刷毛变化，不能按mask面积直接判错；zipper源图与生成图边界位置不同且mask包含右侧条带，构图副变化是待验证解释。官方代码固定`b27ae7b`的binarize_heatmaps.py:359–371将高响应写为255，当前代码路径不是反色，但不证明发布mask生产流程。未反色、未修标或训练。下一步需区分预期缺陷与伴随非缺陷变化；普通变化检测/质量筛选已有先例，尚非新方向GO。

**MIRAGE内容资格检查（2026-11-02）：解码通过，像素监督暂不准入。** [预先固定子集](../research/outputs/synthetic_utility_screen_v1/content_subset_protocol.json)在下载前提交`265b2fe`，每类按源路径和生成路径的固定哈希取1例，共15类；非按图挑选。[下载回执](../research/outputs/synthetic_utility_screen_v1/content_subset_receipt.json)保留固定revision、30文件SHA/尺寸/掩码取值；[模型视觉审阅](../research/outputs/synthetic_utility_screen_v1/content_subset_review.json)看完三页15对，部分局部暗损伤与mask位置接近，但多例接近整物体掩码，tile/wood近全图，zipper有右边条带。尚未取得原始正常源图对照、核明mask极性/生产约定，不能直接判作错误或当可靠GT训练；不自动反色/筛图挽救，不估计全库错误率。下一步查源图对应与官方mask约定；零模型训练，持续搜索ACTIVE。

**辅助合成来源范围澄清（2026-11-02）。** [MVTec来源元数据核查](../research/outputs/synthetic_utility_screen_v1/auxiliary_source_qualification.json)读取MIRAGE固定revision的7500行生成日志（15类各500），逐源路径分组；只支持另立MVTec辅助监督→VisA设定，不能将此前目标K-shot空组/不足扩大为所有辅助来源不可用。源图/掩码内容及数据许可未完成资格确认，未训练；MVTec也不能同时称未见评价集。DPA v1 §III-A/III-B1已有跨产品异常概念解耦、保留/去除/添加配对任务及类型兼容过滤，且正常对应图来自inpainting而非物理损伤前态。泛化的合成迁移不是新颖性，下一关是固定子集内容/源身份核查及具体机制，不因7500行元数据晋级。

**参考token重复占用诊断：固定配方STOP（2026-11-02）。** [协议](../research/outputs/crossworktree_direction_audit_v1/collision_probe_protocol.json)/源码`16aba2c`先冻结：完整1202开发图、原5折，每类仅其他折正常图估计32768个参考token的平均占用；query分数为log((占用+1)/(正常均值+1))，对照原占用及已保存cosine距离，不合并旋转坐标、不读GT拟合。此为诊断，不重启反向覆盖或全局OT方法。[结果](../research/outputs/crossworktree_direction_audit_v1/collision_probe_result.json)CPU8.48秒、2404输入哈希通过、零encoder/GPU。183持续FN的六类median pixel AP：surprise为.00885/.00694/.01679/.01615/.01499/.04861，distance为.16934/.20597/.13899/.14902/.12687/.18829；0/6达到比两个对照高.05，距离保护失败。同折正常图max排名成本≤10%的数量surprise31、原占用24、distance46，差−15；不是GT命中或实际阈值修复数。冻结联合门槛失败，不调整平滑/方向/旋转合并挽救。

[另法汇总审核](../research/outputs/crossworktree_direction_audit_v1/collision_probe_audit.json)复算18中位数汇总与549个持续FN正常排名；非独立索引或occupancy重建。重复占用本身可能来自正常纹理、背景及量化，该负结果只排除此固定统计，不能否定所有容量约束方法；UniVAD v2/既有ObjectCore先例亦不能重新包装为新颖性。持续搜索ACTIVE，无方法GO。

**真实变化迁移初筛（2026-11-02）。** [来源核查](../research/outputs/crossworktree_direction_audit_v1/change_transfer_prior_audit.json)：PCD官方真实场景配对排除光照/拍摄变化，但未下载、不等于工业损伤配对。CosimNet摘要已有语义变化与拍摄扰动对比学习；AD-Copilot v2 §V-A已有通用变化数据预训练比较编码器后迁移工业领域。因此宽泛迁移动机不启动训练。MLLM与本项目像素检测仍有差异，不推断所有具体方案已被覆盖。零新前向，持续搜索ACTIVE，无方法GO。


**物理成像与真实前后配对的数据资格（2026-11-02）：未取得可晋级输入。** [原始来源回执](../research/outputs/crossworktree_direction_audit_v1/physical_pair_source_qualification.json)记录本轮两个不同来源，不把标题/摘要当数据资格。起初考虑反向参考匹配，经本地结果核对已属停止路线，未重启；随后转查材质/反射与真实配对。

ICTPolarReal v1（2026-03-26）§3–4及相关§5描述受控光照/偏振实测和RGB到物理分量的模型；虚拟偏振本身已有作者方法。[作者项目页](https://jingyangcarl.github.io/ICTPolarReal/)当前写完整数据待发布、提供sample；官方README固定commit `ddc0abd206dbf83255d6956e5885fea7a84be458`（GitHub连接器核验）说明默认约400MB的一视角346光照配对仅为功能样例，不足以训练高质量模型。未下载样例、未启动其100000step脚本；没有将其当作已公开完整训练集或真实缺陷前后配对集。数据集可用于光学先验并不等于已经证明缺陷保护或本任务新颖性。

2021《Scratch Detection Based on Image Reconstruction Using Ideal-Image-Pair Dataset of Just before/after Defect Occurrence》[期刊原页](https://www.jstage.jst.go.jp/article/jjspe/87/12/87_1020/_article/-char/en)，DOI10.2493/jjspe.87.1020；相关IWAIT版本DOI10.1117/12.2591009单列，不假定版本相同。下载期刊PDF SHA23e943d58c98a586036ea99f254caf94d3de5a66095ed1797232cfc76a664bd2，正文扫描图无法文本提取，实际视觉审阅pp1021/1022/1026/1027。§2.2说明为避免试件移动，以0.1mm细线模拟划痕，而非在训练配对中实际划伤材料；§4.3另用刀划伤10块铝板、每块20种拍摄，共200异常与200正常测试。故本轮先前基于标题的“真实划伤前后配对”判断已撤回：训练是实拍物理代理配对，真实测试并未确认为本任务所需的公开身份配对队列。原页supplementary为0，查阅页面未找到数据下载，不推断永久不公开，未联系作者。

本轮是来源/可行性核查，零encoder/GPU、未构造新检测分数；不能据此宣称所有物理方法失败或不存在合格公开数据。保留旧PIAD/M2AD及成对响应负结果，不用不可得完整数据支撑立项。继续寻找有已发布输入且能验证真实缺陷保护的不同机制。PDF/四张审阅页和固定README保留ignored cache，仅移除本轮无有效正文的临时文本提取文件。


**几何拓扑直接先例与坐标资格（2026-11-02）：不进入原始池化Jacobian检测配方。** [原文核查](../research/outputs/crossworktree_direction_audit_v1/geometric_topology_prior_audit.json)进一步读取NeurIPS2021《Spot the Difference: Detection of Topological Changes via Geometric Alignment》§2.2–4.2相关方法/训练段落：已有配准分布、逐像素似然与变换先验、双向共同坐标评分及Eq7正常对照校正；其比较器也包括log²绝对Jacobian determinant。未复现作者代码，未审实验结果表/附录，医学训练预算不等于VisA K4。通用“拓扑异常+正常校正”不是新贡献。

冻结producer `27fc9d2`仅读602正常图已保存的最近邻索引，不读异常GT、不运行encoder/GPU。[坐标资格结果](../research/outputs/crossworktree_direction_audit_v1/match_coordinate_support.json)：每图32×32网格中961个左上/右/下三点邻域，共578,522个；三点同reference-view的比例逐图中位数：macaroni1 .1561、macaroni2 .2149、pcb1 .1150、pcb2 .1061、pcb3 .1582、pcb4 .1322；混用不同reference-image分别 .8314/.7393/.8632/.8522/.8200/.8221。保持相同reference而只跨旋转者另列，不将其与不同实物参考混淆。参考视图顺序绑定原匹配源码/receipt，所有602缓存SHA通过。[保存计数另法审核](../research/outputs/crossworktree_direction_audit_v1/match_coordinate_support_audit.json)602身份、1806分区等式与6组总计通过，非另一次逐token索引计算。

代数反例：恒等三角形(0,0),(1,0),(0,1)行列式1；后两点换成32网格的180°旋转坐标而不逆变换时，坐标为(0,0),(30,31),(31,30)，行列式−61。此为抽象坐标反例，不是OpenCV旋转数值复现。逆旋转只统一同一参考图的视图，不能自动建立不同参考实物之间的语义坐标。即使三点同view，正常图仍有负/零det，可能来自最近邻量化/重复纹理，不代表物理折叠。

因此本轮没有缺陷识别或收益结果，也不声称所有空间一致性方法无效；排除的是将多参考离散索引直接当连续形变场的动机。若未来重访，须先建立共同对应坐标及普通配准强对照。当前不为挽救这一配方加配准/扩参，转向下一项不同机制；搜索ACTIVE，无CVPR方法GO。


**四角信号的来源资格（2026-11-02）。** [1202图编码/采集元数据](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_metadata.json)由冻结脚本`fedb199e`提取并核验原图SHA：同一类别正常/异常的尺寸、JPEG量化表、采样、progressive及ICC签名完全相同；无EXIF/拍摄时间标签，无文件SHA完全重复。[另法汇总审核](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_metadata_audit.json)1202身份/12组通过。该结果排除这批图片的简单尺寸/编码参数标签差异，不能排除更早的处理历史、相机/光照、近重复、同实物或批次混淆。作者README的data description/preparation没有给出采集组ID；未把编号当时间，未声称完整原论文不提供信息。

[双供图四角干预协议](../research/outputs/crossworktree_direction_audit_v1/corner_intervention_protocol.json)及源码`e5ab98e`先冻结：完整1202图，每图选同类别、不同fold的一张正常/一张异常供图，以固定哈希选择，不依赖分数/GT；448 resize后只换四个16×16角落，其余像素逐图assert完全不变。同标签供图保留为编辑对照。目标是原有监督全局DINO探针，不是AnomalyDINO，也不训练新干预头。原图分数先做1202项parity，固定12图检查encoder parity；预算2416forward/600秒/2GiB峰值。供图标签用于诊断，非normal-only部署。硬粘贴接缝仍是解释限制，不能由此直接推出自然采集条件的因果效应。[完整结果](../research/outputs/crossworktree_direction_audit_v1/corner_intervention_result.json)：2416forward、163.89秒shared A6000、峰值117,189,120字节，12encoder parity最大差0，1202原图头分数差2.96e−11。正常/异常两组的“异常供图分数−正常供图分数”中位数，以原始该类OOF分数std归一：macaroni1 .0417/−.1962，macaroni2 .0029/.0230，pcb1 .0444/.0271，pcb2 .2123/.0321，pcb3 −.1526/.1200，pcb4 .0076/−.0174。预设两组均≥.05且≥3类，实际0类，判定`TINY_CORNER_RECIPE_STOP`。不降低门槛、不扩大换图范围挽救此配方。

必须区分“无效应”和“未通过方向性门槛”：分数确有变化，例如pcb3异常换正常四角的绝对变化中位数为原std的.517，pcb2正常换异常四角为.277；但两类查询的供图标签方向不一致。完整图像AUROC原始/正常供图/异常供图：pcb2 .934/.897/.838，pcb3 .930/.834/.896，其余类别变化较小。它们不能直接归因于自然采集标签偏差，硬粘贴与背景一致性破坏仍未分离。四角关联诊断保持，不宣称所有背景因果效应不存在，也不推广为AnomalyDINO结果。

[独立审核](../research/outputs/crossworktree_direction_audit_v1/corner_intervention_audit.json)用sklearn SVD重拟合30头，3606原图/干预预测最大差1.13e−13，2404供图身份、12组方向性统计、18项AUROC与晋级判定核验通过；非独立encoder/像素编辑重跑。远端`runs/corner_intervention_20261102`保留head、供图身份及原始/干预global vectors，SHA在结果中，GPU退出后仅原其他用户常驻uvicorn保留。当前“背景标签捷径”不升级为方法研究，持续搜索保持ACTIVE。

下一候选初筛回到跨位置匹配的空间结构，但不把泛化的拓扑保持当新颖性：[NeurIPS2021原论文](https://papers.nips.cc/paper/2021/file/7867d6557b82ed3b5d61e6591a2a2fd3-Paper.pdf)本轮实际读取摘要、§1–2及§2.2开头，已提出借助配准检测拓扑变化，采用条件VAE与变换先验、在细胞/脑影像验证；后续§3–4.2方法及正常坐标资格已在本节顶部完成核查；原始池化Jacobian未进入检测实验。


**四角原始RGB诊断（2026-11-02）：通过后续核查门槛，尚非方法GO。** 动机是检查此前全局特征图像分类阳性是否伴随缺陷外的标签相关信息，不能用整图ViT背景token证明这一点。[冻结协议](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_protocol.json)与producer `1044fb5`：完整600异常/602正常、原五折、448 bilinear RGB，固定四个16×16角落池化的54维RGB直方图/均值/标准差，对照同维整图颜色；每类训练折标准化，ridge λ=.01、60次拟合。标签用于监督诊断，不是normal-only few-shot方法；全体仍为已暴露development。

[结果](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_result.json)CPU85.96秒、零GPU：

| 类别 | 四角OOF AUROC | 整图颜色OOF AUROC |
|---|---:|---:|
| macaroni1 | .8332 | .9584 |
| macaroni2 | .7645 | .9309 |
| pcb1 | .8953 | .9052 |
| pcb2 | .8982 | .9560 |
| pcb3 | .8133 | .8527 |
| pcb4 | .8288 | .9814 |

预设门槛是≥3类四角OOF AUROC≥.80、平均fold AUROC≥.75且四角零GT重叠；实际五类通过，macaroni2未过，不改门槛。[独立sklearn SVD重拟合审核](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_audit.json)60模型/2404预测最大差4.42e−13，1200正常成本排名与24项AUC/AP复算通过。[原RGB另法提取与内容回执](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_content_receipt.json)1202图bincount/二阶矩描述子差0；600异常mask投影到更宽20px原生角落仍零GT交叠。RGB/mask来源SHA均核对。原脚本的最近邻448 mask检查与后续原生扩大范围检查分别保留。

[六张完整角落接触表的模型视觉审核](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_visual_review.json)已完成，24张固定按路径选取的全图提供上下文；角落呈绿/灰/黑纹理底材，未见明显主体部件，但有小亮点/痕迹。不把接触表观察冒充人工逐像素背景标注。PNG保留远端`runs/corner_rgb_visual_20261102`及本地ignored `cache/corner_rgb_visuals`。全部角落仅占448输入约0.51%，统计特征不含物体内部的直接空间内容。

**可支持的问题：缺陷外背景外观与正常/异常标签有关联。** 尚不能断言拍摄批次、压缩、重复来源或缺陷本身的间接效应是哪一种原因；image-disjoint不是source-group-disjoint。四角分类没有定位能力，不能据此否定旧局部token AP阳性，也不能断言原AnomalyDINO或全局特征读出依赖该线索。[原始文献初筛](../research/outputs/crossworktree_direction_audit_v1/corner_rgb_prior_screen.json)仅核查摘要/引言可访问片段：WACV2024 CFA已有背景去混淆，OpenReview匿名稿已有representation/reliance区分，后者完整工业实验尚未读、发表资格未核。通用背景抑制不是新颖性结论。

**后续核查已完成，见本节顶部元数据与双供图干预。** 四角相关性阳性保留，但固定干预未过方向性门槛，不晋级背景标签捷径方法。未验证原AnomalyDINO依赖，不训练背景分类器作为改进，不重启已停止普通mask/光照投影路线。持续搜索ACTIVE，CVPR方法GO未建立。

**局部重叠视觉归因与照明控制入口（2026-11-01）：** [固定视觉方案](../research/outputs/crossworktree_direction_audit_v1/local_overlap_visual_protocol.json)源码`67534c3`，选050及同参考43正常中局部峰最低/最高各3；[7峰原环境重放](../research/outputs/crossworktree_direction_audit_v1/local_overlap_visual_receipt.json)误差均0。[视觉记录](../research/outputs/crossworktree_direction_audit_v1/local_overlap_visual_review.json)显示0569反光条带、0654反光与连接边缘差异、0804局部连接边缘主导高响应；050的峰也在焊盘附近。只支持可见贡献线索，不证明反光导致全部17正常重叠，不在这6张极端正常上拟合新公式。

新检索的[M²AD原论文](https://arxiv.org/html/2505.10996v1)及[公开HF](https://huggingface.co/datasets/ChengYuQi99/M2AD)提供同试件视角/照明条件。[实际元数据资格](../research/outputs/crossworktree_direction_audit_v1/m2ad_metadata_qualification.json)：固定revision `05abc5d`、无门禁、Apache-2.0声明，下载1.10MB jsons.zip核查998试件×120配置=119,760图；按(class,Good/NG,object_name)无train/test交叉、无重复配置。与论文999/119,880相差一试件，原因未明，不能静默补齐。9,080张来自缺陷试件但image_anomaly=0，需区分物体缺陷与该视图可见性。[有界实图回执](../research/outputs/crossworktree_direction_audit_v1/m2ad_content_receipt.json)实际读取29,843,997字节；Motor/Dice/Holder目录与元数据逐路径一致，因此论文计数差尚不能归因于这三个压缩包漏列元数据。[像素资格检查](../research/outputs/crossworktree_direction_audit_v1/m2ad_pixel_qualification.json)核对20张1024×1024 RGB和1张共用mask的SHA、解码及尺寸；固定正常000/异常bending_1_036、view000的十种照明可见反光变化，无明显大幅姿态变化，但未证实像素级配准。十个mask路径实际指向同一文件，且mask含灰度边缘，不能称十份独立标注一致；评估二值化需核对官方实现。当前仅BOUNDED_CONTENT_QUALIFIED_NOT_METHOD_GO，同试件多照明不是缺陷前后配对。下一步核查官方mask语义及照明不变性先例，再冻结正常数据控制，不用这两个已查看试件做独立确认；VisA主任务不变。

**官方语义及下一候选边界：** [代码/元数据审核](../research/outputs/crossworktree_direction_audit_v1/m2ad_code_semantics_audit.json)固定官方commit `a606aa0`：源mask先>0、默认bilinear resize后tensor>0.5；image_anomaly来自同视角mask，单独的detectable字段随照明改变，但其来源是模型与人工标注一致性筛选，不是独立物理可见性标注。测试有2,945张image_anomaly=1但detectable=False，Invariant模式排除它们；5,080组有detectable字段的阳性试件-视角中1,396组随照明True/False切换（集合交集另法复算一致）。这些计数是元数据观察，不能解释成物理可见性变化，亦不是校正导致漏检的实验。新假说收窄为“正常变化校正如何保留依赖照明的缺陷证据”；[SPARC §3.1/3.4](https://arxiv.org/html/2608.18585v1)已明确逐位置投影及异常保留非保证，不能包装通用去干扰为新。DOI10.1049/ipr2.70493检索到直接相关题名，但出版页不可读，仅待核查线索。下一关先以身份隔离的正常数据区分同试件照明变化与跨试件变化，所有对照相同RGB预算；M²AD仅机制补充，单图VisA仍主任务。当前HYPOTHESIS_ONLY，无方法GO。

**detectable来源纠正（2026-11-02）：** [原文来源审核](../research/outputs/crossworktree_direction_audit_v1/m2ad_detectability_provenance_audit.json)核读M²AD v1 §3.1第3项：人工mask之外，作者以Mask R-CNN/ResNeXt101的预测IoU<0.3或confidence<0.5筛除样本。因此1,396组字段切换只能表示模型一致性筛选结果变化，不能证明物理不可见或缺陷信号消失。发布字段与原始预测逐条映射尚未取得，不推定交叉拟合细节或指控泄漏。旧计数、正常迁移与加性等价实验原样保留；下一候选必须有独立于此字段的缺陷保护测量，否则放弃此证据路径。当前无新方法GO。

**正常照明响应迁移最小实验（通过机制关，不是方法GO）：** [先冻结协议](../research/outputs/crossworktree_direction_audit_v1/m2ad_normal_transfer_protocol.json)/源码`226fa20`，Motor train正常003/004拟合、009/010身份隔离检验，固定view000×10照明共40RGB，零encoder/GPU。[结果](../research/outputs/crossworktree_direction_audit_v1/m2ad_normal_transfer_result.json)：两保留试件的identity / global-channel-affine / spatial-additive foreground MSE分别0.015914/0.007125/0.002189和0.015946/0.007332/0.001617；空间响应相对仿射下降69.3%/77.9%，18/18对更好，满足预定两试件均降10%且至少12/18对胜出。[审核](../research/outputs/crossworktree_direction_audit_v1/m2ad_normal_transfer_audit.json)用协方差公式复算108标量最大误差3.61e-16，并看固定40格图；首次审核因均值运算顺序导致0.1边界2像素差异失败，保留原因，改回相同冻结mask再复算，未改实验。**额外已知同试件I01基准与照明ID、2拟合试件20RGB、2保留试件20RGB；不能冒称2-shot或单图部署收益。** 该结果仅支持局部照明响应跨试件复用，下一关冻结缺陷保护与正常误报联合控制，仍须回到VisA单图条件；不因正常重建改善宣称CVPR创新。另[2024光度立体融合原摘要](https://opg.optica.org/ao/abstract.cfm?uri=ao-63-24-6345)已覆盖normal/depth/RGB融合，未独立复现。

**单图加性扩展等价性关：停止此扩展。** [先冻结源码](../scripts/research/audit_m2ad_transfer_equivalence.py)`3b2cf07`，[30图核验](../research/outputs/crossworktree_direction_audit_v1/m2ad_transfer_equivalence.json)覆盖009/010正常各10照明及已查看bending_1_036缺陷10照明（不使用GT）。若delta=mean_R_light−mean_R_base，则(q−delta)−mean_R_base=q−mean_R_light；逐RGB残差最大误差1.67e-16。用相同正常RGB的同照明均值参考已包含全部信息，不能把该扩展宣称新增检测方法。query clipping是另一个非线性操作，不能当缺陷保护证据；此前正常paired重建PASS原样保留，未否定任意非线性模型。下一轮先核查PIAD（CVPR2025，反射率/渲染）与JCDE2025 paired well-lit/low-light直接先例，再决定是否有区别于匹配参考的可测试假说；本次CVF/OUP全文访问失败，只核到官方检索摘要/片段，不能称全文审阅。此阶段不运行原计划的加性缺陷保护扩参。

**直接先例代码核查与下一诊断：** [审核回执](../research/outputs/crossworktree_direction_audit_v1/illumination_direct_prior_audit.json)固定PIAD commit `67b816b`：AUROC_TEST.py:374–388逐层RGB/reflectance误差相乘后求和、sigma4；Retinex/RL_separate.py的forward仅调用初始化decomposition，unfolding虽加载但未执行，并覆盖6像素边缘。完整方法需posed/Colmap数据、3DGS与query姿态优化，不直接满足任意K-shot VisA。JCDE2025 DOI10.1093/jcde/qwaf043官方索引discussion已说明成对正常学习与Retinexformer替代，无配对增强本身也非新。下一可证伪诊断是“分解是否抹弱真实缺陷，使两路乘法压低缺陷证据”；必须固定原参考/配准，RGB、reflectance、product与简单融合同预算，正常误报同时对照。尚未取得并验证实际组件权重或运行新前向，不能称PIAD已出现该失败，已查看VisA例子仅development。

**分解组件可运行性资格：** [权重回执](../research/outputs/crossworktree_direction_audit_v1/piad_component_qualification.json)记录仓库附带`Retinex/ckpt/init_low.pth`（250,453字节，SHA `00a8d28e…`），服务器torch2.5.1以CPU/weights_only成功反序列化，四层卷积参数与源码一致，零forward。但utils/utils.py:120默认指向外部`retrieval/model/init_low.pth`，与仓库附带权重的身份尚未建立。下一实验须明确指定仓库checkpoint并标为组件诊断，不能冒称PIAD默认复现。输出6px边缘覆盖及clip/uint8 PNG量化也已核明，无per-image minmax。缺陷保护与正常对照尚未运行。

**反射率组件证据诊断已运行（不等同PIAD）：** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/reflectance_evidence_protocol.json)/源码`5259b84`，[结果](../research/outputs/crossworktree_direction_audit_v1/reflectance_evidence_result.json)完整20缺失+101正常、125次CPU分解55.64秒，原RGB分数复现误差0。使用仓库init_low、448及原warp；四臂均为像素L1残差，不是PIAD特征误差。RGB/reflectance/product/mean平均GT局部正常重叠率0.09355/0.03015/0.03298/0.03763；反射率相对RGB8改善4恶化8相同，乘积8改善3恶化9相同。050从RGB17/43降至反射率和乘积0/43，是正向诊断线索；046/055/059乘积恶化，满足仅进入失败检查的3病例门槛。055两单路重叠均0，乘积和均值都变1/19，提示需查空间响应而不能直接归因于乘法或分解丢信息。[审核](../research/outputs/crossworktree_direction_audit_v1/reflectance_evidence_audit.json)复算80保存峰值排名误差0，非独立网络重跑。正常区域复用、GT局部读出、既有development病例，均非独立FPR或部署收益；结果不支持“反射率普遍有害”，亦无新方法GO。下一步用保存的反射率检查这些病例及匹配正常的响应位置，不扩参、不重新跑网络；先确定融合恶化的原因，再决定是否存在超越已有反射率方法的方向。服务器保留`runs/reflectance_evidence_20261101`源码、权重、base replay与NPZ。

**融合位置诊断：机制成立，延后融合不晋级。** [冻结方案](../research/outputs/crossworktree_direction_audit_v1/reflectance_peak_protocol.json)/源码`4ac8080`，[全20病例结果](../research/outputs/crossworktree_direction_audit_v1/reflectance_peak_result.json)复用R数组零forward；旧峰值/排名误差0。[数值与视觉审核](../research/outputs/crossworktree_direction_audit_v1/reflectance_peak_audit.json)另法复算120排名误差0。055缺失水平引脚：RGB峰(117,186)、R峰(83,187)，距离34.01px；两峰乘积0.06883、逐点乘积峰仅0.04638。正常0026逐点乘积峰0.05507，超过055；其峰值重合比例0.945对055的0.674。延后两种融合把055重叠1/19恢复0/19。全体平均重叠earlyProduct/lateProduct=0.03298/0.03065，earlyMean/lateMean=0.03763/0.02655；但lateProduct对R仅3改善3恶化14同、lateMean对R4改善4恶化12同。可解释两路响应不同位置导致反超，不能把GT区域内普通池化包装成方法。当前停止将延后融合直接晋级CVPR；反射率既有组件的局部正向证据保留。下一筛选需提出非GT区域、非普通融合的独立证据来源，或换失败家族；不扫当前池化范围/融合权重。

**换失败家族：chip候选资格筛选。** [全600异常重分组](../research/outputs/crossworktree_direction_audit_v1/failure_family_rescreen.json)按单一公开type文件名隔离511图，89混合类型不混入分母；single-chip42图中18全配置no-alert，其中12六配置均noGT-hit；single-melt134中24/17，single-spot72中5/0。六配置含AD三seed，非六独立架构；无GT命中不等于连续证据为零。重看原macaroni2三图panel，058/069有端部缺口，而正常0483也有不平整端部，小凹陷不是充分异常证据。下一关先在全部42chip及同类冻结正常对照中核查normal-only轮廓能否保留缺口信息，再对普通轮廓/曲率强对照；未运行此新实验，不将选类写成新方法。[GaugeDefect v1摘要/§3.1–3.3](https://arxiv.org/html/2609.13282v1)已覆盖特征邻域一致性/transport curvature，不能把泛化的邻域关系称新，且其曲率并非物理轮廓；DCP-SFR旧排重保留。当前仅换候选问题，不重启holes拓扑或已停止的融合配方。

**chip轮廓资格与经典对照：固定配方STOP。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/chip_contour_protocol.json)/源码`4e30403`，[242图CPU结果](../research/outputs/crossworktree_direction_audit_v1/chip_contour_result.json)9.02秒，42单chip+200正常全部SHA通过。RGB448、Otsu(R−B)前景、ellipse11闭运算，不调参数。GT≥80%落在边界3px内仅10/42（macaroni1 0/21、macaroni2 10/21），未达80%病例门槛；闭运算最大新增分量仅9/42图正常重叠≤10%，未达多数门槛。两类平均正常重叠0.761/0.370；GT任意命中5/21、15/21。[42排名另法复算与4图叠图审核](../research/outputs/crossworktree_direction_audit_v1/chip_contour_audit.json)误差0。017缺陷位于前景内部，GT到提取边界中位10px、无closing命中；058覆盖0.660、正常重叠0.32，正常0483同样边缘破碎且有closing响应。不能把外轮廓抽取不充分称为所有形状方法失败，也不能将chip语义一概等同轮廓缺口。停止当前颜色cue/固定closing，不扫尺度；若继续须先检验内部可见管壁边缘是否提供不同于正常纹理的证据，否则换方向。零encoder/GPU，非部署FPR、无方法GO。

**内部边缘经典对照：固定配方STOP。** [协议](../research/outputs/crossworktree_direction_audit_v1/chip_internal_edge_protocol.json)在运行前冻结；同42chip+200正常，448灰度Sobel与sigma2结构张量小特征值，固定前景腐蚀7×7支持，图像分数取支持内最大值，GT不参与评分。[CPU结果](../research/outputs/crossworktree_direction_audit_v1/chip_internal_edge_result.json)8.52秒：正常重叠≤10%的缺陷，梯度11/42（9+2）、结构张量15/42（12+3），均未达超过21/42的门槛。[84排名及源码协议哈希核验](../research/outputs/crossworktree_direction_audit_v1/chip_internal_edge_audit.json)误差0；非独立像素重跑。停止固定配方，不扫尺度；不能据此否定所有内部边缘表征。该筛查仅development经验排名，非校准部署FPR或新方法。下一候选未选定，持续筛选保留ACTIVE。

**下一候选资格：melt可见连接，尚未准入。** [证据与先例核查](../research/outputs/crossworktree_direction_audit_v1/melt_connectivity_qualification.json)：17个single-melt全配置no-alert/no-GT-hit病例；原panel中pcb1/025疑似焊点相连，不能把melt一概解释为颜色变化或证明电连接，pcb2/010混合bent/melt不作单类型证据。原始RGB/GT哈希核查及3页诊断图已回传，17缺陷+每类按路径SHA选2张正常（共6张）全部视觉复核完成：[逐例观察/来源哈希](../research/outputs/crossworktree_direction_audit_v1/melt_visual_review.json)。025/034/039等疑似连接，但083为分离引脚增厚，067/073等孤立团块，不能将melt视为统一焊桥；正常图存在亮焊点、白丝印、金属框等混淆物，未测误报率。2026连通域+局部分水岭原论文方法已读，2021 normal-only beta-VAE摘要已读；普通焊桥检测/正常学习不新。下一门槛为冻结无GT的正常参考部位/端点提取和经典连接对照；若开展须包含全部134单melt及同类正常，不能只挑桥接子集作成功分母。当前仅假设收窄，尚无检测协议、性能结果或CVPR创新GO。

**melt参考亮区域连接：固定配方STOP。** [运行前冻结协议](../research/outputs/crossworktree_direction_audit_v1/melt_connectivity_protocol.json)与源码`cbf6190`：复用历史K4选参考/ECC，448灰度Otsu分别提取query/reference亮区，8px边界排除、8连通、面积≥4px；单query区域覆盖多个reference区域各≥50%时计数减1，无GT部位标注。全部134单melt+301正常、447RGB通过来源哈希，CPU16.17秒。[结果](../research/outputs/crossworktree_direction_audit_v1/melt_connectivity_result.json)：正常重叠≤10%的缺陷连接18、最大连通域面积14、模板49；连接vs面积新增11/丢失7（新增7有GT连接响应），vs模板新增15/丢失46（新增9有GT响应）。净增≥10且新增GT响应≥80%的两项门槛均失败。[402排名、变化及源码/协议哈希核验](../research/outputs/crossworktree_direction_audit_v1/melt_connectivity_audit.json)误差0，非独立像素重跑。停止该亮区域配方，不扫Otsu/面积/覆盖/形态学参数；没有语义部位真值，不能将失败推广为所有连接方法失败，也不以净增子类或15新增病例改判整体结果。开发集经验排名非部署FPR，零GPU，无新颖性GO。

**重新排重：普通部件一对一匹配不作为新方向。** [ObjectCore原文/补充材料核查](../research/outputs/crossworktree_direction_audit_v1/objectcore_direct_prior_audit.json)已读§3–4相关方法、§5消融/§6限制和supp A/C/D/F；GroundingDINO伪标签微调+SAM、部件mask pooling、Hungarian匹配及未匹配部件评分均已有。supp已讨论旋转类与丢失伪框，不能把这些泛称研究空白。800输入/每类100epoch与本地DINOv2-S448缓存不等价。官方GitHub链接本轮web/API404，connector不可用；不据此宣称永久无代码。Eq7未匹配参考mask未显式写坐标变换，集合代数平移例中直加IoU0、已知平移后1，仅为公式条件反例，非ObjectCore效果/实现缺陷复现；此前expected-location已做配准证据诊断，不重包装为新贡献。当前排除generic matching立项，未运行检测器，目标保持ACTIVE。

**剩余难例重筛与有向连接问题（2026-11-02）。** [全600异常/602正常、3600排名另法复算](../research/outputs/crossworktree_direction_audit_v1/failure_family_rank_audit.json)误差0，511单类型中60例六配置均正常重叠>10%（chip18/melt16/missing10/bent6/crack4/scratch3/spot3），89混合类型单列。每图择优配置是oracle非可部署融合，经验排名非部署FPR。bent48例任一配置区分42、共同难6；[6难例视觉与有向关系资格](../research/outputs/crossworktree_direction_audit_v1/bent_direction_qualification.json)全部RGB/mask哈希通过，pcb3/002、014仍近直但由header向板内折回，既有正常0991/0871向板外；其余4例主要为斜向/交叉，不能统一作同一故障。新问题限定为正常参考提取根部—自由端的有向关系；板旋转须归一，不能使用图像绝对角度、GT端点或只挑2例。下一门槛是normal-only根部提取资格，若开展检测应覆盖48bent+301正常并比较普通直线/无向角度及模板。PGPDM作者摘要已证实normal-only结构ROI先例，方法全文仍未核，不能称方向新颖。无新encoder/GPU，当前仅诊断/资格。

**normal-only根部提取资格：固定配方STOP。** [运行前协议](../research/outputs/crossworktree_direction_audit_v1/normal_pin_root_protocol.json)、源码`1f89853`固定蓝色cue/Otsu最大轮廓矩形、LSD板边外向线段及4px根部合并；仅读301测试正常+12历史K4参考，零异常/GT。[CPU30.11秒结果](../research/outputs/crossworktree_direction_audit_v1/normal_pin_root_result.json)：3..6根部数量资格pcb1 8/100、pcb2 36/100、pcb3 94/101，参考分别0/4、2/4、4/4，未达各类≥90%且全部参考通过门槛。[313计数/几何与12参考叠图审核](../research/outputs/crossworktree_direction_audit_v1/normal_pin_root_audit.json)确认pcb1/2重复线边形成伪多根部；pcb3/0915只截出板右侧并误选LED引脚，数量过关也非语义正确。两关失败，不运行48bent异常评分；不调整角度/长度/聚类距离救结果。零GPU/encoder，固定提取配方停止，有向连接问题尚未准入而非已证伪。

**bent模板连续空间证据：局部阳性，完整资格未过。** [协议](../research/outputs/crossworktree_direction_audit_v1/bent_spatial_protocol.json)/源码`2d2338e`预先固定48single-bent+301正常、历史参考与ECC、同参考正常ROI传输、≥10正常/面积保留≥95%，同面积224px移位、全局max与原top1%对照。[CPU18.50秒结果](../research/outputs/crossworktree_direction_audit_v1/bent_spatial_result.json)349maps/361RGB，原图像score误差0。46完整病例中正常重叠≤10%：局部38、移位15、全局max24、原总分19，均用相同匹配正常分母；不能与此前全部正常的17/48混用。5完整共同难例局部4通过；pcb3/002与014局部0/43，原总分12/43、11/43，证明原RGB模板已有位置条件下的连续区分证据。pcb1/000、001仅6同参考正常，不足10；完整48关失败，不能删除2例后改称PASS。[184排名/资格/哈希核验](../research/outputs/crossworktree_direction_audit_v1/bent_spatial_audit.json)误差0。保留局部阳性与资格不足；不据no-alert继续推断必须新有向特征。GT-free区域选取仍未解决，旧missing expected-location诊断及空间方法排重保留，无新方法或创新GO。

**bent交换ROI特异性核查：对照资格不足。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/bent_crossed_roi_protocol.json)/源码`c1ec5bf`：48例不同病例且同参考的全部有序对，donorGT经原warp传到target，比较其峰值与donorROI原正常峰值；面积保留≥95%、相对targetGT面积0.8–1.25、IoU≤0.1。预设每target≥5合格donor且≥20完整target。[CPU19.39秒结果](../research/outputs/crossworktree_direction_audit_v1/bent_crossed_roi_result.json)326对中324基础有效、51严格合格，0完整target；不能将0胜出解释为零效应。原349分数和逐行回放一致。[324排名/条件/哈希另法审核](../research/outputs/crossworktree_direction_audit_v1/bent_crossed_roi_audit.json)误差0；保留缺陷局部阳性、不给空间特异性新结论，不放宽donor条件。已读2026-08-15 paired/crossed评价原文§3.5/5.2，该思想不新且非因果检验；PaDiM位置分布建模及本地candle空间z/多尺度扫描也已有，不能将换成PCB模板直接包装成新方法。当前不启动空间校准训练，下一机制尚未确定。










**无GT区域生成资格（2026-11-01，固定规则停止）：** [协议](../research/outputs/crossworktree_direction_audit_v1/region_support_protocol.json)/源码先冻结`6855b98`，只在K4正常参考上做固定SLIC（请求64区域、compactness10、sigma1），与8×8网格经同一历史warp比较；不拟合检测分数。[结果](../research/outputs/crossworktree_direction_audit_v1/region_support_result.json)覆盖全部20缺失与101正常支持控制；SLIC平均oracle最佳IoU0.18663对网格0.15427，但仅5/20病例胜出，未达预设多数门槛，**停止此规则，不扫分割参数**。实际SLIC51–54区域而网格64，不能称严格等数量或纯语义因果对照。050区域IoU0.709，但此前GT精确局部仍17/43正常重叠，不能把困难全归因于区域不准；未在SLIC区域计算检测分数。[审核](../research/outputs/crossworktree_direction_audit_v1/region_support_audit.json)复算40IoU/precision/recall；正常控制仅报告支持可用性（最大未覆盖5.20%），不是FPR。另核查[ComAD §3.1–3.2/5.5](https://arxiv.org/html/2305.08509)已采用分量概率图处理聚类不确定性、按正常面积稳定性选择二值区域，不能把“软区域＋稳定性”称新；作者亦明确缺失部件预期位置定位困难。本轮零encoder/GPU，无方法GO。下一筛查须针对对应局部内正常/缺失重叠的具体原因，或转向不同失败家族，不能继续泛化分割改进包装。


**局部证据的聚合/错位控制（2026-11-01）：** 前一局部max对整图top1%同时改变支持与读出，本轮先冻结[补充协议](../research/outputs/crossworktree_direction_audit_v1/expected_location_controls_protocol.json)，源码`d7c90ff`，保留原结果不回写。[新控制](../research/outputs/crossworktree_direction_audit_v1/expected_location_controls_result.json)使用相同20病例/101正常与配准，把整图改为max，另将GT及其正常对应ROI固定roll224×224。局部/整图max/整图top1%/错位max平均正常重叠为0.09355/0.27554/0.29356/0.35997，局部对整图max为11改善/3恶化/6相同。[审核](../research/outputs/crossworktree_direction_audit_v1/expected_location_controls_audit.json)确认原20行及121分数误差完整一致、40新排序另法复算通过。正确oracle位置的信息并非只来自聚合替换，但固定错位不是可交换随机检验，GT优势仍不能当部署收益。排重新增[CSAD §3.1–3.3/F](https://arxiv.org/html/2408.15628v1)正常伪部件标签/局部直方图及其区域尺寸、分割遗漏局限；[PSAD摘要](https://arxiv.org/html/2312.13783v1)依赖少量人工部件标签，监督须分开。**自动部件分割本身不晋级为创新**；下一候选必须针对具体区域不确定性/正常变化，并证明超越这些直接先例。零encoder/GPU，当前仍无方法GO。


**预期位置局部证据诊断（2026-11-01，机制线索而非方法GO）：** [协议](../research/outputs/crossworktree_direction_audit_v1/expected_location_protocol.json)和`scripts/research/probe_expected_location.py`先冻结于`1bde9d5`；固定pcb3全部20张missing及101正常，复用历史参考身份/warp，不重拟合ECC、不调阈值。每例GT通过同参考坐标变换传至13–43正常图，仅诊断局部残差最大值；对照使用同一正常子集的原整图分数。[结果](../research/outputs/crossworktree_direction_audit_v1/expected_location_result.json)7.08秒CPU、121地图、零encoder，原分数最大误差0，20/20满足区域面积保留与样本数资格。[保存记录审核](../research/outputs/crossworktree_direction_audit_v1/expected_location_audit.json)复核40排序和全部657对应关系（仅101独立正常原图），最小面积比0.99275。局部/整图平均正常重叠成本0.09355/0.29356，10改善/4恶化/6相同；050仍有17/43正常局部峰不低于缺陷峰，不能称已解决该难例。GT定位暴露部分证据，**不代表GT-free方法、校准FPR或新颖性**；局部搜索多重比较代价尚未计入。下一关为正常参考自动形成的部件区域能否保留收益，先排除与既有固定区域scan、UniVAD的重复，不重启旧固定方案。


**PCB配准强简单对照重放（2026-11-01）：** [8份历史detail/802图配对核查](../research/outputs/crossworktree_direction_audit_v1/pcb_registration_replay.json)全部匹配compact SHA，1604报警重放、802参考身份一致。既有RGB模板ECC相对noalign，在92张带missing标签图上报警21→48、any-GT-hit4→31，同时正常FP16→22/402；混合标签的any-hit不能归于缺失部件。pcb3缺失组平均正常排序成本反而0.1772→0.3104（20图中8变差/9改善/3相同），故收益非一致；所有802次ECC无异常退出也不能证明语义对齐。050成本0.4752→0.6832。仅两图原始SHA核验与历史warp可视化显示板体大致对齐，未见明显整体错位，不能宣称配准错误导致漏检。本地重算0363差5.19e-6未过1e-6原容差，保留失败；原服务器cv2 4.10/numpy1.26.4/scipy1.14.1下两图分数误差均0，050 GT峰0.27755仍低于原像素阈值0.47164。零encoder/GPU，没有新方法GO。下一项须区分局部正常外观变化与缺失区域证据；不靠“ECC成功”或均值收益直接扩跑新配准模型。


**外部缺失病例与强对照边界（2026-11-01）：** [源码与原图核查](../research/outputs/crossworktree_direction_audit_v1/structural_prior_update.json)确认[Flownomaly v1附录B.4/Fig.S3](https://arxiv.org/html/2610.32964v1)明确报告pcb3缺失后背景仍符合正常分布的漏检。原图缺上方透明部件，本项目050缺下方黑色部件，属于同类问题但不是同图复现。这支持问题存在，不是我们首次发现。官方commit `0701986`默认DINOv2-g/reg、672、五层、30训练旋转、最多1000epoch，与当前S/14、448缓存不同，不能直接复用冒称原法复现。[DMAD §3.3](https://arxiv.org/html/2303.05047)也已将变形量用于异常评分，泛称“看匹配需要多大变形”不作为新方向。本轮零forward；下一项先审核现有配准/对应基线能否在正常对照下提供GT-free预期位置证据，不重启已停反向覆盖或空间z固定配方。


**受控采集公开数据资格（2026-11-01）：** [VID-AD实际ZIP核查](../research/outputs/crossworktree_direction_audit_v1/vid_ad_qualification.json)读取完整1,383,500字节目录（整包629,825,631字节），10,395 JPG＋451目录，没有mask、实例配对表或视频来源文件；固定GitHub commit `0cb6a4f`也未见对应清单。六张Tools同编号样本范围下载、CRC/大小及1080×1080解码通过，视觉上训练跨条件布局相近，测试螺栓朝向不同；这种相似性不能建立物理身份或序列独立。没有CRC/大小相同候选只排除整包逐字节重复，不排除视频近邻。图像级鲁棒性补充用途仍可能成立，**同实物因果配对资格未成立，故不启动按同名文件配对的实验**；无像素GT不能替代VisA定位要求。本轮零forward，不将数据资格核查称方法收益。持续选题保持ACTIVE，后续回到VisA真实失败寻找可由现有监督支持的机制，不再把获取物理配对作为所有新方向的前提。


**结构关系方向筛查（2026-11-01，未晋级）：** [公开类型连接](../research/outputs/crossworktree_direction_audit_v1/extended_defect_type_join.json)从原固定VisA_Extended ZIP重新取1,700,439字节目录，SHA与旧回执一致；新增六类600异常路径全连接，602正常控制保留在原逐图表。PCB共有52共同FN；missing为17/92、bent为8/50、melt为26/147，类型重叠不可相加。pcb2/051标签missing、pcb1/025 melt、pcb3/002 bent，因此不得把此前视觉疑似连接解释当作已证实电路拓扑错误。仅路径/文件名连接，尚无类型mask像素与扩展集图像字节QA；不改旧图像和阈值。

[排重回执](../research/outputs/crossworktree_direction_audit_v1/relation_direction_screen.json)：[UniVAD §3.4](https://arxiv.org/html/2412.03342v1)已有部件图聚合及几何匹配；[Hypergraph Normal World v1 §5–6](https://arxiv.org/html/2606.25368v1)已有正常DINO关系统计及置换控制，但作者实验仅breakfast-box。两者均未在本项目复现，不能把其局限反推为我们的创新成立。泛称“加关系图解决正常外观的缺失/错位”不晋级。下一资格检查为[VID-AD官方来源](https://github.com/nkthiroto/VID-AD)的实际实例/视频序列身份：公开链接及MIT声明已核对，目录称video frames；物理配对、序列隔离、像素GT及下载内容仍未验证。该数据只可能作补充，不能替换VisA或把固定规则误当同一实物配对。本轮零encoder/GPU，新方法实验NOT_RUN。


**部件缺失过滤干预完成（2026-11-01，局部恢复未成立）：** 在保留前轮输入缺失尝试后，[独立恢复协议](../research/outputs/crossworktree_direction_audit_v1/missing_support_recovery_protocol.json)冻结最多593forward/900秒/4GiB/2GiB输出，源码 `7656635`；按AGENTS既有共享GPU授权运行。恢复使用原PIL BILINEAR448、官方rotate_image/特征提取及原NN/postprocess；每份NPZ必须精确匹配历史SHA，首个差异停止，不改容差。[恢复回执](../research/outputs/crossworktree_direction_audit_v1/missing_support_recovery_receipt.json)确认593特征与51地图全部逐字节一致，43.90秒shared、峰值allocated177,872,896字节、产物974,607,486字节，零训练。原退休路径/元数据未回写；产物单独保存 `/data/disk1/home/kgliang033/runs/missing_support_v1_20261101/recovered`，GPU释放后只余原其他用户服务。恢复不是新方法成绩。

随后在恢复项目根执行原CPU `probe_missing_support.py`，没有扩大其0encoder预算。[51观察结果](../research/outputs/crossworktree_direction_audit_v1/missing_support_result.json)的PCA keep逐位置等于原native正距离支持，float32 CPU NN与历史距离最大误差1.073e-6（预设2e-5内），地图和图像分数亦复现。11异常×3seed：关闭keep沿用原图像/像素阈值，报警0→5/33，但GT any-hit始终0/33；新增报警为macaroni1/000一次、pcb1/057一次、pcb3/050三次，不能称为缺陷定位恢复。两张可见整部件缺失的GT支持确实部分被keep删除：pcb1/057保留7/10 tokens，pcb3/050保留16/24；其余9张GT支持均保留。pcb4/067元件缺失但8/8支持原已保留。故屏蔽不是这批局部漏检的充分解释，也不否定它对分数有影响。

六张预选正常误报图×3seed，关闭keep前后均18/18报警；该样本有选择且无可新增FP的余量，不能宣称正常代价为零或全体FPR不变。[回执复核](../research/outputs/crossworktree_direction_audit_v1/missing_support_audit.json)核对协议/源码SHA、593个旧特征hash及51条阈值决策/GT峰值关系；CPU27.52秒，不是独立模型复现。当前“保留缺失区域即可恢复定位”没有支持，不能包装为新方法，也不重启reverse coverage。剩余问题需区分背景/局部正常匹配与对象结构证据；如进一步研究，仍须额外区分信息、全正常对照及已有ObjectCore/UniVAD等近邻，不由此结果直接宣布新方向GO。原失败日志保留，当前恢复成功不追溯改写它。


**缺失区域前景归因的输入门禁（2026-11-01）：** [零forward协议](../research/outputs/crossworktree_direction_audit_v1/missing_support_protocol.json)固定上一轮全部17图×3seed，不挑缺失图有利配置；源码 `b321fe8`、`scripts/research/probe_missing_support.py` 拟重建PCA keep与归一化NN，并比较原阈值下屏蔽前后GT支持/分数。计划正常图只6个已选FP，不能作为总体FPR；关闭keep未重新正常校准也不能当新方法成绩。原预测native字段在keep之后，未保存独立原始距离。

[实际尝试](../research/outputs/crossworktree_direction_audit_v1/missing_support_attempt.json)和[原失败日志](../research/outputs/crossworktree_direction_audit_v1/missing_support_failure.log)：首张macaroni1/017的特征NPZ不存在，计算前停止，0forward/0GPU/0结果行，**没有新的前景归因结论**。先前“特征目录可用”的判断仅基于目录/源码，未证明数组存在，此处更正。账户projects/runs定名查找未找到该数组；原预测NPZ亦不存在。[2026-10-26清理回执](../research/archive/20261026-server-cleanup/receipt.json)明确获用户授权退役这些旧二进制，保留源/标量/哈希，非本次删除或未知损坏。

[恢复输入核对](../research/outputs/crossworktree_direction_audit_v1/missing_support_recovery_preflight.json)穷举固定17图×3seed×K4及8旋转去重：593个特征视图、51个旧地图全部只有元数据；89张不同RGB仍在并逐份匹配原manifest SHA，共享权重SHA匹配。593不是原图数，0为此次已执行encoder数。后续需要另冻结有界推理恢复（不能把零forward协议悄悄扩大），固定原模型/预处理/参考身份，并先做旧特征或分数的parity；新产物独立目录，旧来源和失败日志保留。当前只是恢复可行性通过，未运行GPU，未恢复任何数组，不构成科学假设反证，也不阻塞总选题目标。远端尝试根 `/data/disk1/home/kgliang033/runs/missing_support_v1_20261101`。


**扩展六类逐图失败与视觉核查（2026-11-01）：** [完整逐图表](../research/outputs/crossworktree_direction_audit_v1/extended_failure_details.json)下载原36份detail并逐份匹配冻结compact `detail_sha256`，重放7212个严格大于阈值的决策，全部FP/FN与原汇总一致；正常rank计数另用排序二分核对。600异常、602正常：macaroni1/macaroni2/pcb1/pcb2/pcb3/pcb4的六配置共同FN分别15/20/17/14/20/1（合87）；AD三seed共同FN为40/41/27/34/27/14。87共同FN中62张即使事后选六配置最小正常成本仍>10%；该最小值仅是oracle诊断，不是部署选择器或阈值调整。pcb3/4各101正常，其余各100；不把重复配置观察当独立图。所有类已development。

[17图视觉核查及源SHA](../research/outputs/crossworktree_direction_audit_v1/extended_failure_visual_review.json)按每类成本最高2个共同FN（pcb4仅1）加每类最多模型报警1正常固定取样；共11异常6正常，六张预览在ignored cache，原RGB/GT逐份核对已审manifest。macaroni四图是管口局部缺口，非整物数量变化；pcb1/057两外露引脚相对正常四根缺失、pcb3/050黑色元件缺失、pcb4/067右侧棕色元件缺失；pcb3/002引脚朝内跨板，pcb2/010有长金属条，另两焊盘/芯片局部变化不强判具体物理类别。这是模型视觉描述，不是新语义GT。pcb1/057、pcb3/050等GT包含本应有物体而现为背景的区域，提供了比旧边角病例更明确的缺失内容问题；**仍未证明PCA前景过滤造成漏检，也未证明反向匹配有效。**

11异常中仅macaroni1两图AE保存地图有any-hit，其余所查配置均无GT命中；多数阈值地图为空，不能称为没有原始局部证据。正常对照只确认标为正常却被4或5个配置报警，未看模型地图，不把背景线/姿态外观当已确认误报原因。下一项检查应先复用保存的features/native距离，核对缺失区域是否被置零、未置零时与正常局部响应是否可分；原native导出已在keep后，不能拿零值直接当独立keep或未屏蔽距离。不会据此重启已停止reverse coverage。代码 `scripts/research/analyze_extended_failures.py CACHE COMPACT_ROOT OUTPUT.json`；仅CPU、零forward/训练/阈值拟合。两个传输tar已在原文件核验后移除，保留全部detail与图像cache。


**首层互换响应检查（2026-11-01，固定判据未通过）：** [协议](../research/outputs/crossworktree_direction_audit_v1/stem_response_protocol.json)在读取数值前固定原8个site、5图、其余4图不可用，复用原RGB448 NPZ并核SHA；零GPU/encoder/training。D处N−D与N处D−N有相同归一化RGB能量，比较W投影输出能量比；所有site须D/N≤0.9仅为预设必要模式筛查，不构成方法门。**线性代数限制：二者是同一差值图案的移位与取反，输出差只能支持位置/相位敏感，不能识别缺陷语义偏好。**

[结果](../research/outputs/crossworktree_direction_audit_v1/stem_response_result.json)：capsules030两site比0.473/0.409、035为0.795、038为0.561/0.779、041为0.506/0.508、044为1.058；7/8较弱但1/8反向，固定必要判据未通过。D零空间能量占1.29–3.66%、N占1.20–3.19%，不支持“这些改动主要落在精确零空间”。这一比例不是缺陷信息量比例；剩余能量也不意味着下游检测成功。标量内积对照与行空间/零空间能量分解通过，CPU2.51秒；源码commit `3bb37ea`，脚本 `scripts/research/probe_stem_edit_response.py PROTOCOL GEOMETRY WEIGHTS OUTPUT`；输入、protocol/script SHA与8个能量比重算一致，远端与上一资格同根。停止用此互换配方继续解释语义主导，不调整site或门槛救结论。

**转回更广的真实失败：** [扩展六类已有计数重放](../research/outputs/crossworktree_direction_audit_v1/extended_failure_screen.json)保留template/AE/AC及AD-common448-K4三seed共36组，不只挑最差模型。macaroni1的AD FN为53/45/48，FP6/11/6；macaroni2 FN59/52/51，FP9/14/13；各类异常100图、正常数以原表为准。这些类别已暴露，非新holdout；总数不代表共同漏检身份，也不证明缺失部件或细节丢失。下一步必须连接原逐图预测及实际失败内容，再决定新机制；本轮未启动新基线，也未改报告/VisA主任务范围。


**首层信息丢失的支持资格（2026-11-01，CPU验证，无方法GO）：** 泛化的“缺件/多件匹配”已有[ObjectCore WACV2026](https://openaccess.thecvf.com/content/WACV2026/html/Fucka_ObjectCore_-_Efficient_Few-shot_Logical_Anomaly_Detection_using_Object_Representations_WACV_2026_paper.html)（本轮仅CVF摘要），也不重启本地reverse-coverage。泛化的patch移位等变已有CVPR2024 *Making Vision Transformers Truly Shift-Equivariant*（仅检索返回摘要及patch-merging片段），不因换名称再测。转而核查首层线性投影的精确盲区；[NS-ViT v2 §3.1/Table1](https://arxiv.org/html/2403.10476v2)已证明patch embedding零空间及输出不变性，本轮读该节与作者页面，未全篇/代码复现，**零空间存在本身不是创新**。

[预先冻结资格](../research/outputs/crossworktree_direction_audit_v1/stem_nullspace_protocol.json)复用原mixed-patch九个D支持和八个同形nonGT N支持，不选新增样本。固定已认证DINOv2 ViT-S/14权重，CPU float64 SVD检查384×588 patch投影及限制到各支持的列子矩阵；秩容差为全矩阵最大奇异值×1e-6，并以Gram特征值交叉核对。[结果](../research/outputs/crossworktree_direction_audit_v1/stem_nullspace_result.json)：全矩阵rank384/nullity204，但9个D（23–74像素）及8个N（23–42像素）全部满列秩。D最小奇异值0.001210–0.002688、条件数121.2–364.2，N最小奇异值0.002079–0.002997、条件数127.1–215.8；Gram谱平方核对最大误差6.94e-16。不能由全patch零空间推断这些局部改动被首层精确消去；也不能由满秩推出实际缺陷响应足够大、后续层保持信息或检测成功。数据只包含同一异常图中的nonGT控制区域，不是独立正常图/真实缺陷前后对。

运行0.65秒、0GPU/forward/training；源码commit `06c5797`，可复现脚本 `scripts/research/audit_stem_nullspace.py PROTOCOL GEOMETRY WEIGHTS OUTPUT`。原始文件/协议/数据SHA与17条谱秩重聚合已复核；远端 `/data/disk1/home/kgliang033/runs/stem_nullspace_v1_20261101`。此轮仅排除精确零空间的直接归因；近零响应仍需真实等能量D/N改动在投影前后的比较及正常代价，不能凭最小奇异值或GT辅助构造宣布方法。没有重新运行旧mixed-patch、改变旧预算或检测阈值。


**独立参考组成筛查（2026-11-01，完成 / NO_GO）：** [协议](../research/outputs/ibadas_reference_probe_v1/protocol.json)与[选样身份](../research/outputs/ibadas_reference_probe_v1/manifest.json)固定六场景、seed17/29/43、K4三臂：clean A、与A互斥的clean B、dirty D。每场景共享15clean+15dirty正常校准图；查询每组固定哈希选4图，缺失组留空，隔离前述冲突重复。476唯一RGB、92查询，单视图448 DINOv2 ViT-S/14 NN；不是官方AnomalyDINO复现或新方法。图像阈值为正常校准最大值，像素阈值为各正常图q0.999最大值，严格大于；GT仅评分封存后用于评价。

主门槛按query→seed→scene等权平均D/control响应比：相对A、B均需污渍均值下降至少10%、残留物均值保留至少95%，且至少4/6场景污渍响应对两控制均下降。次门槛要求独立正常校准后的总FP不增、TP不减；不按结果选择seed/参考或改门槛。最多476forward/1200秒/4GiB显存，零训练。所有样本为development，干净/污渍池有姿态背景混杂；即便通过也只支持已知简单控制，不代表因果或CVPR创新。可复现入口为 `scripts/research/{prepare_ibadas_reference_probe,fetch_ibadas_probe,run_ibadas_reference_probe,evaluate_ibadas_reference_probe}.py`，下载按固定revision逐文件哈希、实际PNG尺寸及decoded重复核验；资格未通过不启动模型。


[完整结果](../research/outputs/ibadas_reference_probe_v1/result.json)在共存图上D/A与D/B的污渍响应比为0.88712/0.88000（六场景均下降），残留物响应比0.93699/0.93088，未达到0.95保护门槛。正常FP为A11、B15、D39/144；残留物TP为36、42、103/132；像素阈值any-hit为37、34、80/132。分母包含同一图三个seed重复观察，实际正常48图、残留物44图，不是独立276图。正常FP上升同时发生在clean（4/3/14）与nuisance-only（7/12/25）。图像AUROC场景/seed宏均值A/B/D=0.69358/0.72222/0.79861，pixel AP=0.40635/0.40679/0.39431。**排序改善存在，但既未保住局部残留物响应，也未满足冻结操作点的误报保护；不能把整体压低响应等同于安全抑制。** 阈值由各臂共同正常校准产生，不能把TP大增解释为原始残留物响应提高。

[运行回执](../research/outputs/ibadas_reference_probe_v1/score_complete.json)：476唯一forward、36.55秒shared、PyTorch峰值allocated约115MiB（非整进程显存），零训练；GPU已释放。[输入资格](../research/outputs/ibadas_reference_probe_v1/input_qualification.json)核验476RGB+92mask，458,528,463字节，无新增decoded重复、实际几何一致。[CPU审核](../research/outputs/ibadas_reference_probe_v1/audit.json)覆盖全部54库×24token，float64重算最大误差9.22e-7，828条决策重聚合一致；不是独立模型或GT重建。源码冻结commit `42e74f11dc83987f2deb386e0393f2f2d0853d3c`，远端原始特征/距离/日志保存于 `/data/disk1/home/kgliang033/runs/ibadas_reference_probe_v1_20261101`。评价/审核命令见脚本docstring；producer使用 `--source source --data data --project PROJECT --out scores`。当前配方停止，不按测试结果调整参考、阈值或抑制强度。下一候选必须提供超出参考组成与普通校准的新区分信息，并继续以VisA课程主任务为最终适用门槛；尚未宣称选出新方法。

**I-BADAS推理前内容资格（2026-11-01）：发现一组冲突重复及训练元数据宽高错误。** [资产审核](../research/outputs/crossworktree_direction_audit_v1/ibadas_asset_audit.json)固定原revision，读取24个RGB目录完整清单：2799文件、2798个encoded-content身份，没有训练/test相同内容哈希；不等于排除重编码/近重复或同实物泄漏。`test/000001/anomaly/rgb/00023.png`与`00237.png`的HF LFS SHA均为`a9bc2236f63132a8b08aff83db2b5a9e605e4a69a3b9869301d568e97a82cf89`，实际下载逐字节与decoded RGB也相同，却分别标为empty_dirty与non_empty，且区域标注不同。六模型unmasked两级分数均逐项相同；六模型masked均不同，其中AnomalyDINO masked由nuisance变residual。**这不能单独证明标签泄漏，但说明masked输入/预处理来源必须核实，不能仅按RGB路径把它当同条件证据。** 本轮不裁定哪个标签正确，不重算/改判已冻结旧统计；未来选样先隔离两个冲突路径，保留原因及原始分母。

12个训练scene/task首路径PNG实际下载解码、核LFS SHA并MODEL_VISUALLY_REVIEWED：三个RealSense task2样本均实际640×480，而各自COCO记为1224×1024。元数据疑似跨相机分辨率差异在这三个样本上被否定，不能据错误元数据解释模型表现；也不外推全部文件都错误。图像抽查仍显示姿态、物体尺度与背景同时变化，因此clean→dirty参考替换只能先作参考组成效用检查，需要clean→另一clean参考控制，不能声称是纯污渍因果干预。两个`meta_task*.json`与全部1439测试COCO标签连接一致，596图按任务改变正常/异常标签；这是真实任务定义，不等于上面的同任务内容矛盾。

[一致性检查](../research/outputs/crossworktree_direction_audit_v1/ibadas_asset_verification.json)固定脚本/结果SHA。复现`python3 scripts/research/audit_ibadas_assets.py --root cache/ibadas_qualification/REV --out NEW_OUTPUT.json`；新增inventory/spotcheck/任务meta单独存ignored cache，不改旧manifest。根目录、README及checkpoint目录未给出AnomalyDINO原始地图或运行实现，未证明全仓库绝对不存在。远端旧DINOv2权重与加载器文件仍在，只核了存在/大小和读取源码，不称模型已资格通过或已运行。下一小基线应独立冻结实际PNG几何、同K参考/正常校准、clean-clean控制和GT仅评价边界；未启动新forward/GPU。该局部数据问题不阻塞总选题目标，也不把元数据修正当研究贡献。


**I-BADAS共存假设首次反证检查（2026-11-01）：没有建立“污渍共存降低检出”的统一关联。** [预先固定分层](../research/outputs/crossworktree_direction_audit_v1/ibadas_cooccurrence_protocol.json)以AnomalyDINO masked为主，保留全部12个RGB配置；按六scene（容器/相机组合）×最大残留物COCO实例面积占图比例四档（≤1%、1–5%、5–20%、>20%）分层。这是最大标注实例面积、不是总异常面积/像素union。原输入SHA核验，全部426 residual图均有相应标注。[完整结果](../research/outputs/crossworktree_direction_audit_v1/ibadas_cooccurrence_result.json)：主配置residual-only为32/61（52.46%），co-occurring为293/365（80.27%）；仅7/24格两组皆有样本，覆盖52/61和204/365，按格总人数加权的共存减单独recall为+5.18pp。格差异−20.45至+68.75pp，不得挑格或把没有对应支持的图消失在结论中。其余配置共存差异方向不统一，全部保留。nuisance-only误报仍125/472、clean误报2/258。此关联不证明污渍帮助检测，也不证明抑制污渍安全：姿态/实例/材质/缺陷类型未控制，重复实物未知，不做独立样本显著性结论。

[输出审核](../research/outputs/crossworktree_direction_audit_v1/ibadas_cooccurrence_audit.json)重聚合5112条case记录、288格及12个TP总数，全部对齐前轮公开预测；不是独立源码/模型复现。主假设未获得预期的关联支持；暂不训练“抗共存干扰”网络，也不把+5.18pp翻转包装成新方法收益。另一个可能解释是模型利用了不该报警的污渍，但目前仍为假设，需要原始同run地图或干预证明。

**现有定位摘要不能补足该机制。** [定位资格回执](../research/outputs/crossworktree_direction_audit_v1/ibadas_localization_qualification.json)固定revision读取`per_class_image_aupro.csv`全部2492行，实际只有M3DM；对应作者脚本372–378行还会按GT将其他异常类别的地图响应置零后计算isolated AUPRO。这是作者有意的分类型评价，不能冒充保留污渍响应的联合任务评价，也不能接到AnomalyDINO的image结果证明其定位。只核了checkpoint目录清单，未证明全仓库无原图maps。下一具体资格为取得同模型同run的原始图，或另冻结少样本基线推理；禁止用跨模型摘要或GT清理后的图认证抑制安全。零新forward/GPU/阈值拟合，原预算不变。

复现：`python3 scripts/research/audit_ibadas_cooccurrence.py --root cache/ibadas_qualification/REV --out NEW_OUTPUT.json`，旧cache manifest不变；新增定位来源另存`localization_manifest.json`，避免回写前轮来源身份。只新增机器可复核结果/协议与长期复用审计器，普通解释继续集中本节。


**下一问题筛选：检验要求变化时的局部干扰抑制（2026-11-01，数据/问题资格有支持，方法未成立）。** [I-BADAS固定revision资格](../research/outputs/crossworktree_direction_audit_v1/ibadas_qualification.json)读取公开非gated仓库`4ad35331f61152df1c5676bf91d8fe583cc3db61`的18份COCO、作者预测/划分及六组mask抽查。实际test1439图：596 empty_dirty、524 non_empty、319 empty_clean；452图同时有residual_content和nuisance标注。六组对应残留物/污渍PNG均可解码、同尺寸且非空，其中一对有1像素重叠，未强行抹去。两种train分别1003 clean和357 dirty，每scene dirty至少57图；总标注2799与README总3156未协调，不冒称完整RGB数或实物独立数。此为可复核的任务条件，不是同实物缺陷前后因果配对。

[作者公开预测最小复算与来源边界](../research/outputs/crossworktree_direction_audit_v1/ibadas_direction_screen.json)：全部12个RGB模型×variant、每组1156图，路径与COCO分类一致；13872条决策按作者inclusive >=精确重放。首次strict >产生9个边界差异，改为保存输出支持的作者约定，未改本项目阈值。AnomalyDINO masked在426 residual中TP325、FN101；472 nuisance中125误报residual；258 clean中2误报residual。取消task1路由、直接读已有task2结果仍TP325，FP127→134。因此“仅移除前级gate”不能解释其主要错误，不作为方法。其他11组完整保留，无挑选获益配置。作者run/threshold经validation选定、K及masked来源未核，不能当本项目normal-only few-shot成绩或独立复现。6个multimodal配置有缺失task2分数且processed身份未与原始COCO接通，不填零比较。

`OUR_HYPOTHESIS / UNVERIFIED`：在同图残留物与污渍共存时，抑制可忽略区域是否会同时损失应检出的局部证据？这与旧patch替换/空间z不同，但**任务条件本身不是创新**。[LAFT v1 §5.2及App.A](https://arxiv.org/html/2503.01184v1)已将语言概念投影作用于WinCLIP窗口特征，且指出忽略某属性未必改善其他属性；[SCAN官方README](https://github.com/tzjtatata/SCAN)也明确criteria-driven范围。本轮未验证新方法增益。下一门需要固定具体空间机制，并对照普通task2 detector、原始文本相似度/WinCLIP+LAFT；保持同K/normal校准预算，分别检查nuisance-only、residual-only、共存图的目标检出/定位与误报。不因新数据可用而直接跑大模型。I-BADAS只作补充，VisA仍是报告必需主任务；不能用补充任务取代报告。

复现入口：`scripts/research/qualify_ibadas.py --root cache/ibadas_qualification/REV --out NEW_OUTPUT.json`（需numpy/Pillow，完整uv命令见来源回执）。固定源metadata/12个mask共约18MB保存在ignored cache，不提交第三方数据；每份SHA在回执内。导出的split仅覆盖755test/186val，与作者RGB1156图中另401图对应关系尚不完整，已核186val与这些预测无交集；尚未核RGB内容重复/物理身份、完整像素QA和训练预算。没有新模型forward或GPU。


**报警依据候选资格补核（2026-11-01）：暂不晋级修复模型。** [逐图资格表](../research/outputs/crossworktree_direction_audit_v1/alarm_gap_qualification.json)进一步分解原生组件无命中的TP：AD17/29/43的47/52/60中，25/27/42张阈值地图完全为空，仅22/25/18张非空且未命中；这些图的448 GT均非空。AE/AC/template同样保留空图分层。因此上一轮数量不能当作“错误位置驱动报警”的证据。

[预先固定的CPU诊断](../research/outputs/crossworktree_direction_audit_v1/alarm_evidence_protocol.json)覆盖现有完整bundle710记录（candle17/43各200、capsules17共160、cashew29共150），逐份校验NPZ SHA，K4图像分数按原top10-token mean重算。[结果](../research/outputs/crossworktree_direction_audit_v1/alarm_evidence_result.json)：43次TP但GT448无命中中，40次top10至少一个token的名义footprint与原生GT相交，只有3次完全不相交。GT-support token距离置零后25次仍报警；这是GT辅助readout删除，不是RGB修复或因果归因，token内容可能混合远处信息。全部710历史score/decision/地图空非空与保存表复核一致，见[审核](../research/outputs/crossworktree_direction_audit_v1/alarm_evidence_audit.json)；未另实现独立数组计算。四组正常图FP6/8/3/1，非空地图7/5/2/0，各分母100/100/60/50。不同seed重复图不扩充样本量。无模型forward、GPU、阈值拟合或参数扫描。

文献资格已从摘要推进至指定方法/评价段：[AR-Pro v1 §2.1–2.2、§3.2、§4](https://arxiv.org/html/2410.24178v1)以检测器相关损失引导扩散及masked infilling，评价局部/整体分数改善、相似性与区域外不退化；不是本项目few-shot复现。[Reimagining Anomalies v2 §3.2、§5.1–5.2及附录B](https://arxiv.org/html/2402.14469v2)生成器以目标检测分数训练，主体评价语义异常，作者对工业缺陷解释价值有保留。这是作者适用范围判断，不是所有工业修复研究不可能；两文代码、全部附录和图表未审。`OUR_INFERENCE`：检测器自身分数下降无法单独认证缺陷被修复；当前缺乏超出既有解释/遮挡敏感度的检测收益证据。停止把“TP但无GT命中”直接升级为反事实修复立项的推论，保留待检验问题；不声称候选已做效果实验并失败。下一筛选必须先提供不同且可检验的机制或操作资格，不能直接训练修复网络。


**下一候选：报警依据与缺陷定位的一致性（2026-11-01，问题有支持，方法未验证）。** 本轮从保存的六配置逐图预测与原生组件表按configuration/image连接，保留原image/pixel阈值。[完整六类及逐类结果](../research/outputs/crossworktree_direction_audit_v1/alarm_localization_gap_screen.json)记录输入SHA：每配置600异常、360正常。AD-K4 seeds17/29/43的TP为518/451/493，其中47/52/60张没有任何GT组件被阈值地图命中；FP为24/23/25。AE为274 TP中130张无命中、17 FP；AC为382 TP中38张无命中、20 FP。这个差距支持研究问题，但不是背景因果证明：像素阈值、地图聚合和不完整定位均可能解释；不把GT命中当部署输入，全部仍是development。

`OUR_HYPOTHESIS / UNVERIFIED`：用预测区域的正常替换响应检验报警依据，能否提供超出原始分数、普通遮挡敏感度的真实/正常热点区分信号。新范围是query RGB干预及image/pixel证据一致性，不重启reference-token删除、成对正常源身份或已停止空间z配方。**修复并非创新**：[AR-Pro v1摘要](https://arxiv.org/abs/2410.24178)已有VisA/MVTec反事实修复与形式性质；[Reimagining Anomalies v2摘要](https://arxiv.org/abs/2402.14469)已有多个正常反事实解释。本轮仅核验两篇摘要，尚未全文/代码排重，不能宣布新颖或直接启动完整实验。

下一资格顺序：先审读上述方法/评价，判断固定正常供体、无检测分数优化的干预及等面积负对照是否仍有明确未覆盖问题；再检查公开数据的正常替换能否保持区域外像素不变，并在正常图上估计接缝/重采样自身影响。预测区域、供体、面积、次数和评分方向必须在异常结果读取前冻结；必要对照为不编辑、等面积移位区域、普通遮挡、同流程正常图。只观察修复后分数下降不足以通过；若正常热点同样下降、简单敏感度等效、或操作伪影无法分离，停止。尚未冻结数值效果门槛、运行预算或实施新forward，不称执行协议完成。此阶段选择的是待反证问题，不是CVPR方法GO；后续仍须无GT规则、image/pixel共同验证及未暴露数据确认。

**前轮停止结论补核。** [保存分数的200项逐一剔除校准样本诊断](../research/outputs/crossworktree_direction_audit_v1/spatial_null_threshold_diagnosis.json)中，spatial-z的TP范围仅10–17/18–18，不能由删除一个极端正常图恢复到raw-top1的87–88/94–94；各方法误报不同。这只是阈值敏感性诊断，未实际删除正常图、未改正式阈值；不支持扫描SD下限或恢复旧配方。


**无GT逐位置简单对照（2026-11-01）：** [固定协议](../research/outputs/crossworktree_direction_audit_v1/spatial_null_protocol.json)按100正常SHA分50fit/25cal/25eval，100异常eval，2seed共享原图；仅CPU复用K4距离。逐位置mean/sampleSD（floor1e-6）后全图max是已知简单控制，不冒称新方法。[结果与复算](../research/outputs/crossworktree_direction_audit_v1/spatial_null_result.json)：s17/s43 spatial-z AUROC0.9096/0.8944、TP10/18、FP0/1；raw-top1 AUROC0.9468/0.93、TP87/94、FP3/5；空间错配z AUROC0.712/0.7692。原正常最大值校准无改动；z校准阈值8982/5974，胜出坐标[439,316]/[328,7]的fitSD约1.23e-6/1e-6，说明近零方差区域主导本配方校准。补充只读诊断重放未调参数，8组AUROC/计数及阈值算术核对。固定配方停止；GT辅助分离尚未转成有效无GT检测，不能仅凭正向oracle结果晋级，也不能泛化为全部空间条件化无效。旧regional-normal-scale实为capsules两区域，与本次固定坐标简单控制范围不同。

**同面积同坐标正常对照（2026-11-01）：** [冻结诊断](../research/outputs/crossworktree_direction_audit_v1/matched_area_protocol.json)用现有逐参考距离重绘同一448地图，对5张candle×2seed×8参考比较GT区域峰值与100正常图相同像素集合峰值。[结果](../research/outputs/crossworktree_direction_audit_v1/matched_area_result.json)：037两个seed前4参考的同区域normal cost均0%，而whole-map为95%–100%；031为4%–14%/8%–22%（前4），039仍16%–50%/17%–34%。既有whole cost逐项对齐通过，matched区域未另实现独立重建。此反事实诊断明确限制前轮解释：整图对局部的高代价不能证明局部距离不可分。GT区域选择有oracle优势，同坐标不等于语义配准，100normal重复seed不扩样，0/100不保证总体零风险。下一最小验证需无GT空间区域与整图多重比较校准，且先核既有regional-normal-scale/PaDiM类近邻；不能把此次GT辅助可分性称方法或新颖性GO。

**高成本失败关联旧逐参考证据（2026-11-01）：** [16记录/6图关联](../research/outputs/crossworktree_direction_audit_v1/common_miss_reference_overlap.json)复用reference_persistent_miss已核诊断。candle031/037/039在所存s17/s43、K4/K8条件的GT-support token全部保留，best-reference GTpeak对正常whole-map maxima的报警成本95%–100%；candle000为48%–50%，062所存K4为22%，capsules029所存K4为13.33%。这是面积不匹配且事后最佳参考的乐观诊断，不是pixelFPR或部署阈值；未入旧persistent列表不等于检出。已有证据削弱这些烛芯病例的纯mask删除/廉价全局降阈值解释，不证明特征不存在。chewinggum三图未覆盖，不外推。下一候选需正常侧局部结构对应证据，而非继续全图校准。

**高成本失败的标签/定位分层（2026-11-01）：** [既有表关联核验](../research/outputs/crossworktree_direction_audit_v1/common_miss_local_evidence.json)复用原生组件审计，不重做364/2078全局结果。9图16原生组件中仅chewinggum032的1组件在448×448 nearest标签中消失，全部图仍有标签；这不是实际encoder RGB几何或信息损失测量。8图在全部6配置原像素阈值下无任何组件any-pixel hit，只有chewinggum037在template及AD s17/s29有hit。54图×配置组件数与源表一致。故此组不能只靠“图像聚合丢报警”或标签消失解释；下一机制需先有局部分数/阈值证据，不把无hit等同表征不可分。

**chewinggum掩码因果缓存资格（2026-11-01）：** [三seed实时文件核查](../research/outputs/crossworktree_direction_audit_v1/chewinggum_mask_asset_qualification.json)确认指定crop rebuild的chewinggum_s17/29/43目录当前均无rawmaps.npy/native_top.npy，仅保留JSON分数/索引/参数/回执；历史SHA不证明数组仍存在。更关键，生产源码pilot_core.py:59先乘keep、:60高斯平滑，:202写入rawmaps，故该命名并非pre-mask距离，即使恢复也不能单独隔离掩码作用。此结论只覆盖该归档，不称全项目资产穷尽。该路径不具当前因果验证资格，未重跑/重编码，前景导致边角FN仍UNVERIFIED；停止追索此归档，不以热图倒推掩码。

**远端掩码旧实验补核（2026-11-01）：** [实时回读](../research/outputs/crossworktree_direction_audit_v1/mask_archive_live_recheck.json)发现postprocess_factorial四类96图已完成mask/raw×smoothing×calibration对照：recalibrated mask_s4→raw_s4的macro recall81.94%→35.42%、FPR13.19%→7.64%、PixelAP33.59%→31.96%。capsules softmask48图也已完成：mask32→soft05_32的PixelAP38.14%→38.62%，small hit64→62，需保留取舍。此轮仅回读旧summary、核哈希和query身份，未独立重建指标；两组均无chewinggum，不能解释其边角FN。旧crop rebuild目录仍存在，但目录存在不证明包含精确keep/pre-mask距离。通用去掩码/软掩码不重跑；若续查边角机制，先定位同条件正常/异常的完整中间量，不能将原则近邻或跨类负结果当作该机制已被否定。

**缺失材料方向资格（2026-11-01）：** [旧结果与原始近邻](../research/outputs/crossworktree_direction_audit_v1/missing_material_qualification.json)核对reverse-reference coverage固定版已失败停止，不重启；crop归档明确shift PCA keep未保存，不能从旧热图反推当前漏检由前景过滤导致。Marchi等2026原始出版页检索正文已描述正常渲染/test掩码并集保留缺失/新增区域；其3D重建与pose前提不同于VisA few-shot，不能直接移植，却足以否定“保留缺失区域”原则本身的新颖性。当前只有边角GT视觉描述，无筛选造成漏检的因果证据；不以名称变化恢复旧方向。

**同图实例最小检测检验（2026-11-01）：** [固定协议](../research/outputs/crossworktree_direction_audit_v1/candle_instance_pilot_protocol.json)在200历史candle图保持32×32RGB与组件提取，100正常按SHA分3参考/25cal/72eval、100异常eval，200图均4组件。[结果](../research/outputs/crossworktree_direction_audit_v1/candle_instance_pilot_result.json)：同图其他3实例minMSE→4实例max的AUROC0.572917、TP14/100、FP6/72；跨图同位置3实例0.587778、TP14、FP4；跨图全部12实例0.612083、TP19、FP8。每臂7200异常正常对AUROC及阈值计数复算一致。正常方差下降没有带来该固定方案的检测增量，STOP_FIXED_RAW_RGB_INSTANCE_RECIPE，不扫crop/尺度/阈值。32×32整实例表征可能丢失微细结构，故非所有实例方法的否定；新方向仍需不同可证实机制，不能靠此前正常侧正向结果晋级。

**同图实例正常侧资格（2026-11-01）：** [固定CPU协议](../research/outputs/crossworktree_direction_audit_v1/candle_normal_pair_protocol.json)与[100正常结果](../research/outputs/crossworktree_direction_audit_v1/candle_normal_pair_result.json)：448灰度>100、面积>=1%规则在100图均找到4候选组件，bbox32×32RGB均方差的同图实例对平均0.00168566，跨图同位置0.00193107，相对低12.71%，70/100图同图较低。只解码正常RGB，无GT/异常/模型前向；100源汇总复算一致。组件数不等于语义/烛芯配准正确，几何/光照/位置混杂未分离，不能称因果去干扰或检测收益。同图比较可作为下一最小验证的正常侧线索，但intra/inter correlation已有ICCV2023近邻，本轮仅检索摘要，创新资格未建立。

**同图比较直接排重补充（2026-11-02）：** [原始来源审核](../research/outputs/crossworktree_direction_audit_v1/self_reference_prior_audit.json)确认CVPR2025 Odd-One-Out已有场景内比较，作者明确多数异常/数量相同的歧义；Efficient Odd-One-Out v1 §3/5以GT正常实例监督prototype，并用5视图及GT对象位置评价，不能直接冒充本任务normal-only方法。2026-09-24作者发布Homologous Peer Matching说明已有同源位置匹配与多同伴共识及VisA外部评价，但本轮未取得代码/全文，只据发布页划定通用想法重叠。原candle比较的同图为不同slot、跨图为相同slot，比较几何不同；不能把12.71%解释为采集干扰因果消除。下一资格关先恢复描述子并核对历史数值，再做匹配slot对的正常控制，之后才决定是否值得缺陷验证。当前没有新方法GO，不以同图共识命名立项。

**同图正常差异的位置组合控制：机制资格PASS，非方法GO。** [协议](../research/outputs/crossworktree_direction_audit_v1/candle_slot_control_protocol.json)/源码`48fe827`冻结同100正常、原448/32描述子和全部12有序slot对，以相同(a,b)跨图比较替代旧同slot比较。[CPU7.22秒结果](../research/outputs/crossworktree_direction_audit_v1/candle_slot_control_result.json)：同图MSE0.00168566、跨图匹配slot0.00232780，下降27.59%，95/100源同图更低，通过预定≥10%且≥70源门槛；200历史统计量最大误差8.67e-19。首次raw路径缺少candle0011，在首图读取前失败；改从原公开tar取得相同100文件，SHA全部一致，脚本与门槛不变，失败目录保留。[保存描述子另法审核](../research/outputs/crossworktree_direction_audit_v1/candle_slot_control_audit.json)用范数/点积公式复算2400值，最大误差8.65e-15，协议/源码/NPZ哈希通过。远端`runs/candle_slot_control_20261102_retry`保留描述子；本地cache镜像。此比较控制slot组合，但未分离姿态、照明与实例个体差异，也未人工验证400组件；正常差异下降不能证明缺陷保留。下一步须冻结真实异常与正常联合对照，同图比较、普通外参考及简单融合相同描述子/预算，GT仅评价；在直接先例已存在的情况下，只有独立增量才值得进一步选题。零GPU/encoder，全部development。

**同图自参考真实缺陷验证：固定配方STOP。** [运行前协议](../research/outputs/crossworktree_direction_audit_v1/candle_peer_detection_protocol.json)/源码`e1c1724`固定4张seed17正常参考、100校准正常、100测试正常+100测试异常，身份互斥、全为development；沿用原448/32RGB描述子。五臂同图均值/同图最近邻/外参均值/外参最近邻/0.5同图均值+0.5外参最近邻；每臂正常最大图分数及正常q0.999最大像素阈值，严格大于，全部分数落盘后才读取GT。[CPU131.55秒结果](../research/outputs/crossworktree_direction_audit_v1/candle_peer_detection_result.json)：304/304四组件数量资格通过、哈希一致；外参最近邻TP15/FP2/GT-any-hit28，同图均值13/6/22，融合16/5/26，同图最近邻11/5/22，外参均值11/1/22，分母各100异常/100正常。预定相对外参最近邻至少增10TP、FP最多增2、GT-hit至少增10，同图均值与融合均失败。[保存地图审核](../research/outputs/crossworktree_direction_audit_v1/candle_peer_detection_audit.json)另行排序重算3000峰值/分位数，最大误差5.55e-17，10阈值与1000图像决策一致、四文件SHA通过；GT-hit仅重聚合，未独立重建mask/描述子。远端`runs/candle_peer_detection_20261102`保留maps及GT前分数。正常距离降低不能代替检测收益；停止该固定配方，不调描述子分辨率/阈值/融合权重救结果，不据此否定所有同图关系方法。直接先例已覆盖通用自参考，下一方向另找真实证据，当前仍无CVPR方法GO。零encoder/GPU。

**缩放/小缺陷方向复筛：不据尺寸关联立项。** [600例尺寸代理审核](../research/outputs/crossworktree_direction_audit_v1/failure_size_proxy_audit.json)将原生GT总面积乘448²/(W×H)，按固定1/196/784边界分层；不是实际448二值mask、组件面积、最小宽度或RGB可见性。沿用602正常比较的六配置normal-cost，全部>10%难例64=60单类型+4混合类型；≤196层26/175、196–784层36/279、>784层2/146，≤1层无样本。62/64难例≤784，但macaroni2难例/其余中位面积124.44/90.05，方向相反；类别/类型混杂未消除，不能因汇总关联宣称缩放消失。600有理数面积计算及3600整数正常排名边界复核通过，未重解码mask。原论文[FBFT v1](https://arxiv.org/html/2407.04092v1)引言/§3概览/§4.1/§5 few-shot已覆盖原生GT、高分辨率、尺寸累积分位数、正常跨层MLP及5/10/50-shot；未复现，也不把相关OpenReview撤稿记录称ICLR录用。宽泛分辨率或尺寸评价不足新颖性，历史裁块/局部路径仍STOP；需独立RGB证据损失与正常控制才可提出新机制，本轮不重启训练或放大实验。

**正常模式假说资格：先定位误报来源，不立项密度校正。** [602正常复核与视觉审核](../research/outputs/crossworktree_direction_audit_v1/normal_mode_failure_audit.json)重放3612严格阈值决策；0/1/2/3/4/5/6配置报警的图数438/104/27/22/9/2/0，AD三seed持续误报22图。按固定“全部5配置报警”规则仅pcb1/0705与pcb3/0363；与各自seed17K4共10RGB哈希核对并看完整板缩略图。pcb1query与四原参考约180°反向，但这不证明增强bank缺少对应姿态；pcb3总体姿态/布局接近，缩略图不支持独立语义模式归因。下一步核查这两图的空间报警位置及实际bank变换来源，不能从误报计数推断少见正常模式。[VisionAD v1](https://arxiv.org/html/2504.11895v1)已有支持旋转/翻转及query多视图；本地LDKNN密度/重权正常控制也已存在，旧排序稳定性不等于检测优劣。泛称补充模式、聚类密度或旋转增强不晋级；零模型/GPU前向，当前无方法GO。

**两例bank与报警层级核查：180°已覆盖，空间原因未识别。** [实际产物回执](../research/outputs/crossworktree_direction_audit_v1/normal_mode_bank_audit.json)核对两类×3seed共6份detail SHA与本地评估索引，以及6份预测metadata SHA与历史输入记录；24个参考使用记录各含0..315步长45共8角度。源码按这些角度拼接bank，不能再用四张未旋转缩略图解释为180°参考缺失。六次图像误报中，pcb1/0705三个seed像素报警均0；pcb3/0363为226/0/0像素（17/29/43），只有图像分数越界不代表有局部阈值热点，亦不等于连续响应缺失。原路径6张地图和所需194份特征数组全部不存在，6份metadata存在且SHA吻合；本轮未重建，无法从226计数定位热点。不声称视觉原因已确定。下一步若继续这两例，需要单独冻结有界重建并校验历史分数，保留原产物缺失状态；当前不立项旋转增强/少见正常模式，零encoder/GPU。

**两例正常误报有界重建完成：分数完全回放，位置线索已取得。** [运行前协议](../research/outputs/crossworktree_direction_audit_v1/normal_alarm_rebuild_protocol.json)/源码`16a59db`固定2query+24参考×8角度、194forward、300秒/4GiB上限，零训练、原权重/源码/RGB哈希核验。[执行结果](../research/outputs/crossworktree_direction_audit_v1/normal_alarm_rebuild_result.json)：RTX A6000共享46.66秒、194forward、Torch峰值allocated127,687,168字节；六个image score与历史逐值差0、PCA保留比例/像素报警数/图像决策全一致。GPU进程已退出，其他用户常驻进程未改动。新产物独立保存在`runs/normal_alarm_rebuild_20261102`，原缺失数组不回写；六个分数一致不证明全部历史地图逐像素相同。[保存native/map审核](../research/outputs/crossworktree_direction_audit_v1/normal_alarm_rebuild_audit.json)排序复算top10均值与六个像素计数一致，源码/协议/map SHA通过；非独立encoder/NN复现。MODEL_VISUALLY_REVIEWED两张全板叠图：pcb1相对高响应沿板边/邻近背景且零像素报警；pcb3seed17的226像素位于右下深色圆头元件亮条纹，bbox[347,238,370,251]。各图连续色阶单独归一，不可跨图比较色深；也不能由平滑地图峰值直接断言图像top-token来源。当前得到正常边界/亮条纹的可定位线索，物理反光/稀有模式成因均未证实。下一候选须区分合法亮纹与真实缺陷并证明检出保护，不能以普通背景mask/高光抑制冒充创新。

**亮纹与划痕资格检查：存在外观重叠，但部件/材质对照不匹配。** [完整20例视觉回执](../research/outputs/crossworktree_direction_audit_v1/scratch_bright_qualification.json)固定pcb3全部单类型scratch080–099，40个RGB/mask哈希通过；GT bbox+40原生像素仅用于诊断裁图，全部两页RGB/二值GT已看。初始GT直接显示低正值过暗，另加>0映射255的显示页，原mask/裁图/数值均不改。划痕常见亮色细线，081/082/086/087/095/096/099尤其明显，不能把亮纹等同正常；但多数在蓝色板面，正常0363热点在深色圆头元件，类别相同不等于部件/材质匹配。这不能证明反光原因、任何单图方法不可能区分，也没有实际评估高光过滤收益。PAPL原出版页索引引言已提到划痕随光照明暗改变，2022光度立体检测原文索引已有normal-map检测；全文分别403/浏览器验证，本轮不称方法全文审核。当前不以简单亮度抑制立项；下一候选须找到匹配的正常/缺陷证据与检出保护，零encoder/GPU。

**同部件缺陷空间资格：唯一正重叠是语义错配，停止该证据路径。** [先冻结协议](../research/outputs/crossworktree_direction_audit_v1/bright_part_overlap_protocol.json)`ce12ccd`/源码`885ffc2`使用正常0363seed17的226报警像素，固定无膨胀；遍历pcb3全部100异常，只有相同历史模板参考0877且ECC成功、面积保留≥95%才合格。[结果](../research/outputs/crossworktree_direction_audit_v1/bright_part_overlap_result.json)：6同参考、6面积合格，唯一与GT相交053（26像素、面积比1.0），矩阵往返误差7.11e-15。[原图与审核](../research/outputs/crossworktree_direction_audit_v1/bright_part_overlap_audit.json)显示053板朝向约180°相反，正常右侧深色圆头元件被传到了异常右侧缺失引脚位置，实际圆头元件在左侧；不是同部件反光/缺陷对照。故当前0个已验证同部件配对，不放宽ROI或参考条件救结果，不等于公开数据普遍没有合适样本。这个具体反例说明同参考/面积/矩阵往返不能替代语义对应核验；既有GT-ROI数值原样保留，物理部件对应的解释仍受此限制。此为模板ECC几何，不能冒称观察到AD特征匹配出错。零encoder/GPU；当前反光区分路线未准入，返回选题筛查，不把普通配准修复直接作为CVPR创新。

**查询条件原型适配排重（2026-11-02）：FastRef已直接处理异常吸收。** [正式来源回执](../research/outputs/crossworktree_direction_audit_v1/fastref_prior_audit.json)记录CVPR2026 PDF SHA `fe8236e8…`；实际读§3.1/3.2、4.3、5.1相关文字/公式，与arXiv v1分开。方法以query重建驱动正常原型的线性组合，并以原型分布OT对齐抑制异常吸收；不能等同于我们此前增加正常参考的实验。正式版W0的Gram矩阵与旧v1显示式不同，并明确可用伪逆；不以旧排版式异常声称作者算法有缺陷。AnomalyDINO+使用cosine及top1%读出，已覆盖DINOv2-S/448，但不能据接口接近称同条件复现。完整实现尚需核对cosine更新、归一化、coreset和补充材料。

官方仓库`liyufei25/FastRef`本轮网页显示empty；GitHub连接器未知工具错误，改用公开网页核查；PDF工具403后用公开下载取得正式PDF并提取文本。只说明当前可访问状态，不断言永久无代码。当前未运行作者算法或任何适配实验，没有正常/异常保留结果。泛化的“待测图适配加异常抑制”已有直接先例，不直接立项；后续必须找到有真实失败证据的具体区别。旧子空间/参考覆盖/多视图/复检负结果不变，持续目标ACTIVE。缓存论文保留在ignored cache，不提交第三方PDF。

**SAM-LAD评分支持核查（2026-11-02）：不将特征mask误当最终评分mask。** [原文与代数回执](../research/outputs/crossworktree_direction_audit_v1/sam_lad_support_audit.json)改读arXiv v4（2025-02-14）§3.4.2–3.4.3、3.6、5，并核对KBS314(2025)113176出版记录；不以旧v1代替更新版。其mask先乘完整网格特征，再按正常对象特征均值/协方差计算距离；不能推出query mask外最终评分必为0。CPU代数反例：query masked feature=(0,0)，四参考均=(1,2)，示例εI=I时距离sqrt5>0；双方均0才为0。此为OUR_ALGEBRA，不是作者参数、实现或检测实验，不证明真实缺失能被恢复。

作者还明确描述按类别设置面积过滤、重复相似对象/分割粒度限制。GitHub连接器精确仓库查询`"SAM-LAD" anomaly`无结果，论文页面未定位到作者仓库；不据此断言永久无代码，也未联系作者。当前无法把假定的最终mask裁剪当作作者实现来跑。故不以“没有query对象mask就必然漏检”为改进动机；它在本地AD之外尚未成立。原两例缺失位置匹配普通外观的观察保持，未重跑SAM或基线，零GPU/encoder，持续目标ACTIVE。

SAM-LAD该项核查到此收尾；若未来研究缺失定位，仍须明确完整图评分支持、reference/query坐标及缺失对象处理，不能以未证实的比较器缺陷制造新颖性。当前活跃核查见本节顶部四角RGB诊断。

**实际匹配视觉复核（2026-11-02）：缺失区域可呈正常外观，不能用GT覆盖率代替缺陷材质证据。** 渲染源码`5cfb825`先冻结选择规则：每类持续FN取GT token覆盖率最高者（clip[0,1]、round5后路径并列）；正常取全类raw距离最高token。183持续FN中85张至少有token覆盖≥.5，六类9/10/11/21/21/13；不是独立样本新确认，也非检测方法。[渲染回执](../research/outputs/crossworktree_direction_audit_v1/signed_match_visual_receipt.json)记录12个实际query/ref/旋转/token索引与RGB SHA。原448bilinear及cv2旋转重放，红框14×14，84px近邻显示并保留全图；crop外黑色是显示padding，不是模型输入。

[六页模型视觉审核](../research/outputs/crossworktree_direction_audit_v1/signed_match_visual_review.json)全部已看，非独立人工标注。macaroni1/013与macaroni2/054的缺口/端口token匹配到正常端口相似局部；pcb1/036焊点亮区、pcb4/012接口金属片仍匹配到类似部位，不能统一判作跨部件错配。pcb2/040缺失中央IC后露出的蓝板区域，实际匹配到正常板另一组件/引脚旁的蓝板；pcb3/043缺失突出元件后露出绿背景，实际匹配到正常板另一侧引脚附近的普通背景。两例提供直接AD保存索引的局部正常外观支持，区别于先前ECC语义错配，但不是干预因果证据或新增算法收益。GT覆盖近1不意味着像素中充满异常材质，不能据此否定语义/位置的重要性，也不能把框当ViT排他感受野。

六个normal高raw响应分别在物体间隙、图像背景边缘、板外暗痕、板外暗痕、元件间隙/边界、板缘。历史seed17图像误报仅pcb1/0694、pcb2/0011、pcb4/0957三例，其余三例图像未报警但阈值地图非空；六异常则均图像漏检且阈值图空。normal极端值大于选中GT值是选择条件相关的描述，不是FPR改善或分离证明；不能把全部normal样本称真实图像误报。原PCA关闭、背景过滤、模板配准等负结果保持，不据这几张图重启普通mask路线。

[原始SAM-LAD v1](https://arxiv.org/html/2406.00625v1)，2024-06-02，本轮实际读摘要/引言及§III-E/F：已有query/ref对象mask、对象匹配以及matched/unmatched query对象计分，通用缺失部件/对象匹配不是新空白。当前待核查的是候选区域是否能覆盖已经消失的部件位置，以及其对普通背景误报的代价；仅凭本文公式与我们的AD图不能断言SAM-LAD有该缺陷。未运行SAM/作者算法，无方法GO。后续v4评分支持核查见上方，未成立mask外必零分推断。六张PNG在远端`runs/signed_matches_visual_20261102`与本地ignored `cache/signed_matching_visuals`保留，哈希在review中，原数据/报告不改。

**有符号最近邻残差四臂完成（2026-11-02）：FIXED_RECIPE_STOP。** 原协议`4a5a696`、初始实现`20430d3`先于运行。首轮GPU GEMM在第12图macaroni1/Normal/0484的等价检查失败，11份数组与原日志保留；未拟合、不是科学负结果。[CPU诊断](../research/outputs/crossworktree_direction_audit_v1/signed_residual_numerical_audit.json)/[单图GPU诊断](../research/outputs/crossworktree_direction_audit_v1/signed_residual_gpu_numerical_audit.json)定位为选中点积GPU与float64差1.0143e-6，使范数等价误差2.0713e-6略超固定2e-6；TF32关闭，非数据缺失。先冻结[数值恢复补充](../research/outputs/crossworktree_direction_audit_v1/signed_residual_recovery_protocol.json)`97d74f2`：最近邻argmax不变，仅对选中q/v以float32逐元素乘加重算cosine；不放宽容差、训练或晋级门槛，单独新输出目录，原源码/产物不改。

[匹配回执](../research/outputs/crossworktree_direction_audit_v1/signed_residual_matching_receipt.json)：1202图28.69秒shared A6000，峰值77,204,480字节，1.901GB，最大等价误差7.08e-7，零encoder；GPU已退出，仅原其他用户常驻服务。[36token CPU全库审核](../research/outputs/crossworktree_direction_audit_v1/signed_residual_matching_audit.json)固定每类路径最小A/N各一、位置0/511/1023，float64遍历完整32768参考token，保存选择/距离/残差通过原精度界；不是全1202图逐token独立NN复现。保留两份producer文件是为冻结失败版本和明确数值恢复差异，不是两个待选科学配方。

[四臂结果](../research/outputs/crossworktree_direction_audit_v1/signed_residual_transfer_result.json)CPU124.48秒、8个模型、4808行，整macaroni/整PCB留出。183持续FN的每图token AP均值：

| 类别 | query | matched reference | signed residual | cosine scalar |
|---|---:|---:|---:|---:|
| macaroni1 | .0688 | .0709 | .1217 | .2413 |
| macaroni2 | .0936 | .0761 | .0451 | .2837 |
| pcb1 | .0676 | .0556 | .0978 | .1964 |
| pcb2 | .0197 | .0594 | .1223 | .1757 |
| pcb3 | .0253 | .0423 | .1206 | .1664 |
| pcb4 | .0707 | .2015 | .1130 | .1895 |

signed在0/6类超过全部控制≥.05，且macaroni2不满足query保护；GTmax相对正常整图max的排名成本≤10%为query2/reference0/signed17/scalar18，signed覆盖5类但数量/相对优势门均失败。scalar两训练组最终斜率4.0683/4.0098均正，排序与原cosine距离相同，不能把其结果归功于监督重新排序。故signed相对query的部分收益不构成超越距离的新增价值。停止固定signed-linear配方，不加深head、改λ、翻符号或挑类救结果；不外推为所有残差或条件模型无效。

[标准库审核](../research/outputs/crossworktree_direction_audit_v1/signed_residual_transfer_audit.json)复核2400异常正常排名、48汇总和失败门槛；query对上一轮同family原特征控制图像分数最大差2.53e-7、token AP差0。该审核不是独立ridge拟合或四臂完整token-map复算。所有结果仍development辅助监督诊断，GT峰值成本不是部署FPR或真实修复数；持续目标ACTIVE，无CVPR方法GO。下一轮应根据保存的匹配与误报证据识别不同机制，不能把本轮失败配方换名继续。

**正常参考残差排重与下一诊断冻结（2026-11-02）：已具缓存，尚未运行。** [原始来源审核](../research/outputs/crossworktree_direction_audit_v1/incontext_residual_prior_audit.json)读取InCTRL v1（2024-03-11）§3.1–3.4与InCTRLv2 v1（2026-04-06）§4.1–4.2、§4.3引入及4.3.1；非全文/代码复现。两者局部残差均为最近正常token的余弦距离再跨层平均，image分支使用适配CLS与参考均值的向量差。v2作者已指出域外观与辅助异常类型的限制，并加入判别/正常分支；整体仍使用异常监督，不能将正常辅助分支称整模型normal-only。因此泛称“相对正常残差迁移”已有直接先例，本轮没有作者算法复现或优劣结论。

有区别但未证明价值的诊断是：固定同一最近邻，保留有符号q−v是否比距离标量更能跨族定位。单位向量满足||q−v||²=2(1−q·v)，故残差范数不增加信息；线性wᵀ(q−v)=wᵀq−wᵀv，必须比较query-only及matched-reference-only，不能把减法本身宣称新信息。既有G²SF方向度量先例仍适用，方向线索不等于创新。

[参考清单](../research/outputs/crossworktree_direction_audit_v1/residual_vector_reference_qualification.json)与[现场审核](../research/outputs/crossworktree_direction_audit_v1/residual_vector_reference_live_audit.json)确认原seed17/K4、24正常图×8旋转共192份NPZ全部存在，逐份SHA、image/angle侧车、1024×384有限特征通过；与新1202query缓存可组合，零新增encoder/GPU。参考清单保留其初始receipt-only状态，由后续live回执补充，不覆盖冻结字节。

[下一固定协议](../research/outputs/crossworktree_direction_audit_v1/signed_residual_transfer_protocol.json)为FROZEN_NOT_RUN：原query、匹配参考、signed residual、cosine scalar四臂；整macaroni/整PCB留出，固定ridge=.01。最近邻计算最多600秒/4GiB，CPU拟合900秒，零新前向；开始GPU前仍须现场资源核查。预设只准入后续诊断的门槛：持续FN上至少4/6类AP超过全部控制≥.05，无类较query-only下降>.02；GTmax正常成本≤10%至少20/183且超过各控制≥10例、覆盖至少3类。失败停止该固定配方，不扫参/翻分数/挑类；通过也不是新方法GO。当前仅完成数据资格、代数检查和协议冻结，未产生残差性能结果。下一步实现并执行该诊断，保留先前跨族读出负结果。

**监督读出的跨类/跨产品族验证（2026-11-02）：通用线性读出不晋级。** [运行前协议](../research/outputs/crossworktree_direction_audit_v1/feature_readout_transfer_protocol.json)及源码`c9ba11f`冻结六个leave-one-class-out和两个整族留出（macaroni1/2、pcb1–4）。所有拟合统计仅源类别，类别/图像等权，固定ridge=.01；两臂是单位局部特征与其减去单图均值，不使用目标GT拟合，不新增encoder/GPU。这里仍是已暴露development迁移诊断，没有目标正常校准或K-shot方法收益。

[结果](../research/outputs/crossworktree_direction_audit_v1/feature_readout_transfer_result_20261102.json)148秒CPU、16个模型、4808行；183持续FN的token AP均值如下。整族留出同时改变来源类别和数据量，不能单独归因为同族泄漏或某个因果因素。

| 目标类 | 单类留出 原特征 / 去均值 | 整族留出 原特征 / 去均值 |
|---|---:|---:|
| macaroni1 | .5165 / .3882 | .0688 / .0615 |
| macaroni2 | .3367 / .3518 | .0936 / .1243 |
| pcb1 | .2347 / .1384 | .0676 / .0889 |
| pcb2 | .2375 / .2476 | .0197 / .0305 |
| pcb3 | .2449 / .2612 | .0253 / .0702 |
| pcb4 | .3639 / .3501 | .0707 / .0962 |

整族留出时，以本类全部正常整图max作为比较，GTmax正常排名成本≤10%的持续FN两臂均仅2/183；全部102个PCB持续FN均0，说明当前线性读出尚无跨族可用定位间隔。去均值不是统一修复，且只去除加性均值，不能声称全部全局/采集混杂已消除。不翻分数、不加深头、不扫λ救当前结果；原同类监督阳性保留，不把迁移失败夸成所有特征/所有迁移学习无效。

[保存模型全预测审核](../research/outputs/crossworktree_direction_audit_v1/feature_readout_transfer_audit_20261102.json)将训练标准化折叠为另一仿射表达，重读1202缓存并核SHA，复算4808图的top10/max/GTmax及token AUROC/AP，最大误差1.78e-15；不是独立ridge重拟合或encoder复现。[汇总审核](../research/outputs/crossworktree_direction_audit_v1/feature_readout_transfer_summary_audit.json)另以标准库重算2400异常正常排名、48汇总。保存全部模型参数，便于进一步审核。

原始来源排重：[AA-CLIP v1](https://arxiv.org/html/2503.06661v1)，2025-03-09，实际读取摘要/引言/§3.1.1，已明确辅助正常/异常训练并迁移未见类别；CVPR2025身份核查。[AnomalyVFM v1](https://arxiv.org/html/2601.20524v1)，2026-01-28，仅摘要/引言，作者已提出辅助数据多样性与浅输出头的局限，并使用合成数据和低秩特征适配。两者均未复现，不用作者诊断解释本地因果，也不称全文/代码审阅。通用“DINO异常适配/跨类读出”不作为新贡献。下一步返回具体失败机制，重点区分外观模式与相对正常的偏差是否能迁移，并先排重；不是自动重启已有残差、子空间或融合路线。持续目标ACTIVE，无方法GO。

**跨图监督读出诊断完成（2026-11-02）：有可读出定位信息，尚非normal-only方向GO。** [冻结协议](../research/outputs/crossworktree_direction_audit_v1/feature_readout_probe_protocol.json)与编码`cf17c6a`先于运行，CPU拟合源码`d784b3a`先于拟合。完整新增六类600异常+602正常，按类/标签hash排序五折整图隔离；全部development，未核查近重复源组，不能称独立确认。三臂为单位局部特征、单位整图均值重复到各位置、xy二次坐标；按图等权、异常图正负token各半的ridge，训练折中心化/标准化，固定λ=.01，不调参。GT原生二值AREA到32²后>0作为token诊断目标；没有空异常/阳性正常mask。

[编码回执](../research/outputs/crossworktree_direction_audit_v1/feature_readout_encoding_receipt.json)：1202forward、77.57秒shared A6000、峰值117189120字节，输出1.896GB；原图/GT/源代码/权重SHA通过，GPU结束后仅其他用户原常驻服务。未恢复旧NN地图/分数，不声称历史地图逐像素一致。[CPU结果](../research/outputs/crossworktree_direction_audit_v1/feature_readout_probe_result.json)60.61秒、90次拟合、3606条图像记录。183持续FN中结果如下（AP为32² token层面每图AP均值，不是448像素AP）：

| 类别 / 持续FN数 | 局部特征 token AP | 坐标 token AP | 局部特征 token AUROC中位数 |
|---|---:|---:|---:|
| macaroni1 / 40 | .7672 | .0136 | .9983 |
| macaroni2 / 41 | .6993 | .0148 | .9967 |
| pcb1 / 27 | .4704 | .1119 | .9857 |
| pcb2 / 34 | .4765 | .1237 | .9766 |
| pcb3 / 27 | .3948 | .0696 | .9612 |
| pcb4 / 14 | .5447 | .1680 | .9577 |

整图均值常数地图AUROC=.5，但图像区分强：按同类同fold正常排名成本≤10%，局部151/183、全局163/183，坐标0；局部GTmax相对正常整图max为143/183。这里正常对照每折约20张，排名成本并非独立校准FPR，也不是修复183漏检的正常无监督算法。高token AUROC受大量背景影响，必须同时看AP及位置对照；结果支持有监督跨图可读出证据，不证明每个漏检均有局部因果缺陷信号。整图特征阳性提示全局/采集/源身份等混杂仍需排除，不能直接把改善归因于学到缺陷机制。

[保存行审核](../research/outputs/crossworktree_direction_audit_v1/feature_readout_probe_audit.json)独立标准库复核3606身份、1800正常排名、36汇总及协议/源码/编码回执SHA；不是独立encoder、ridge拟合或token-map指标重算。下一步固定排除整图均值及源相似性混杂的控制，并检查公开辅助类别能否提供可迁移读出；不得将target异常GT探针包装为normal-only新方法。当前有新的诊断阳性，**仍无CVPR候选GO**；不自动扩大超参数或恢复旧聚合/子空间路线。

**持续漏检的特征诊断资格（2026-11-02）：未训练探针。** [队列回执](../research/outputs/crossworktree_direction_audit_v1/persistent_miss_probe_qualification.json)从完整600异常/602正常逐图表选出AD-K4三seed均不报警的183异常。0/1/2/3个seed地图命中GT的数量为138/21/11/13；三张阈值地图均空126例。故45例至少已有一次阈值GT响应，但其余138例不能据阈值未命中断言表征没有缺陷证据。全部ID和来源SHA保留，不构造新阈值或改写正常代价。

下一诊断考虑固定特征的跨图线性可读出检查，GT仅用于诊断，绝不当normal-only可部署方法。现有reference-expansion缓存102个不同query来自旧六类，与本次183例交集为0；missing-support恢复虽有593份特征，包含大量旋转参考，query仅11异常+6正常，不能把文件数充当独立目标样本数。因此未拟合探针、未启动编码，也没有阳性表征结论。下一步需先冻结目标图恢复预算、按图隔离拟合/评价、正常与位置/图像上下文对照；诊断结果只能决定继续研究读出还是证据获取，不能单独支持CVPR新颖性。当前持续目标ACTIVE，无方法GO。

**参考分歧能否识别漏检：固定简单信号未胜margin（2026-11-02）。** 先回读独立`selective-reinspection`工作区冻结README：旧25%同编码signed读出差复检已TRADEOFF_STOP，不重跑或改判。本轮新检查不同参考seed的二值报警分歧，非旧尺度路由。执行前文字固定AD-K4-s17为base、s29/s43为额外参考、完整1202图、原阈值不动；[CPU回执](../research/outputs/crossworktree_direction_audit_v1/reference_disagreement.json)与`scripts/research/audit_reference_disagreement.py`保留规则和全部选择ID。原3612项严格阈值决策重放通过。base判正常789图=236FN+553TN；其中其他seed任一报警的92图含53FN/39TN，剩余183FN不会被分歧标记。以每类相同标记数为预算，在base-negative内按score/threshold降序、路径打破并列的margin控制选出66FN/26TN；六类分歧捕获FN依次13/18/3/3/11/5，对照15/19/3/9/14/6，没有任何类更多。被标记且原base已有GT-hit的异常分别20/31，不把flag当成修复或新定位。

另一套用原score排序（同类别阈值恒定）及集合运算复核66项选择/计数，源码与输入SHA通过；未重新提取特征。margin依赖相同已知批预算，本轮不是在线选择器；多seed联合访问额外参考，不能称单组K4成本。数据全是development，旧少量参考三seed不是三倍独立测试样本。二值分歧没有超过强简单对照，停止此规则，不扫连续分歧/阈值来挽救，不恢复旧复检流程。

[AnomalyDINO鲁棒性/UQ预印本v1](https://arxiv.org/html/2510.13643v1)本轮读取§3.3及结论限制：Platt使用带二值标签的20%测试划分拟合，另80%评价；作者只评价image-level，未做pixel定位/校准。因此其概率校准成绩不能当作normal-only阈值或真实小缺陷选择性复检依据；只读指定正文，未复现攻击或校准。当前“识别证据不足”仍需新信号，不以给原分数套概率函数替代。零GPU/forward/训练，持续目标ACTIVE，无候选GO。

**参考伪重复假说筛查（2026-11-02）：不能把1NN距离解释成支持票数。** 本轮回读已冻结`scripts/research/rebuild_normal_alarms.py:56–66`：每张参考的旋转token先取最大余弦相似度，跨参考再取最小距离。故对于完全相同的特征重复副本，min(B∪B)=min(B)，这是实际评分规则的代数性质，不需要新前向；没有“重复一次就加一票”的机制。不同旋转会产生不同向量并扩充匹配集合，可能改变分数，但其来源相关不自动证明统计置信度错误。此前多参考跨位置覆盖、逐参考距离及正常代价结果保持，不能换成“有效样本量”名称重启同一聚合配方。这个结论仅针对无权1NN固定bank，不外推到coreset构建、频率估计、核密度或bootstrap置信区间。

[ICCV 2025 RareCLIP官方摘要](https://openaccess.thecvf.com/content/ICCV2025/html/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.html)与CVF主文/补充材料的可检索正文显示历史patch原型库、patch-image相似性库与稀有度估计已经出现；本轮PDF直接open返回403，方法细节只限检索可见段落，不称全文或代码审核。其使用在线历史测试图，不能把作者成绩当固定K正常参考下的证据；“按原图而非所有patch计支持”也不直接构成空白。当前没有来源相关性导致本地漏检的独立证据，**停止把参考伪重复作为候选贡献**，不改阈值、不新增评分或训练。局部平滑检索亦发现本地既有postprocess_factorial，保留旧负结果，不因再次搜索而重跑。

**特征长度遗漏假说：出口核查与缓存代数反证（2026-11-02）。** 新问题是L2归一化是否删除独立的token幅度证据。实际远端wrapper的`extract_features`调用`get_intermediate_layers`默认参数；当前DINO源码301–319行确认`norm=True`且调用最终`self.norm`。不是pre-LayerNorm特征。若输出y=γz+β、mean(z)=0，单位向量u=y/r且所有γ非零，则在分母非零时有r=Σ(β/γ)/Σ(u/γ)。这说明该出口的幅度可由单位方向与固定仿射参数恢复；不意味着所有LayerNorm配置均可如此，也不恢复pre-LN幅度。

[CPU回执](../research/outputs/crossworktree_direction_audit_v1/layernorm_norm_audit.json)及`scripts/research/audit_layernorm_norm.py`读取此前194view缓存共198,656个384维正常token，禁止CUDA、无forward/训练。原feature SHA07421f9c…与旧重建回执一致；权重SHA b938bf1b…、wrapper/DINO源码及脚本SHA记录。min|γ|=.6213、Σβ/γ=−.09550785、所有|Σu/γ|≥.001687，具可逆条件。实际幅度39.56–56.61，并非恒定；由float32单位方向恢复幅度的相对误差median2.42e−5、p99 8.30e−5、max1.40e−4（约.014%）。本地核对脚本/历史feature SHA及token数，非另一套独立数值重算。该结果反驳“此出口单位归一化必然丢失独立幅度通道”的动机；**不证明余弦与欧氏等价、不证明幅度读出无效、不构成缺陷检出评价**。缓存仅正常参考及2正常query，不把19.9万token称为独立样本。

[ADPretrain v1](https://arxiv.org/html/2511.05245v1)本轮读取§4.1与few-shot FeatureNorm讨论相关正文及方法概述：其专门预训练的残差特征直接用L2 norm评分，并有角度/范数对比目标。不是原始DINOv2幅度的直接结果，全文/官方代码与训练来源尚未完整审核，不据此启动适配或引用作者成绩为本地证据。范数评分本身已有先例；当前新颖机制与真实缺陷证据均不足，停止“补回被删幅度”候选，不扩大到pre-LN/多层训练来救该解释。既有cosine/L2旧实验及结果均保持。

**局部正常几何候选排重（2026-11-02）：泛化的方向加权不准入。** 当前问题是近邻距离是否遗漏正常局部方向；本轮核查[G²SF-MIAD arXiv v1](https://arxiv.org/html/2503.10091v1)（2025-03-13）§III-B–E相关正文及附录B-B/C，并确认[ICCV 2025正式论文页](https://openaccess.thecvf.com/content/ICCV2025/papers/Tao_G2SF_Geometry-Guided_Score_Fusion_for_Multimodal_Industrial_Anomaly_Detection_ICCV_2025_paper.pdf)题名。正文方法范围以v1为准，未声称正式版逐项一致或代码复现。AUTHOR_METHOD：最近原型、单位残差方向与欧氏距离分解，LSPN预测有界方向尺度，再组合RGB/点云分数；其输入依赖两种模态，正常训练集构库并注入合成异常，非单RGB纯距离头。§III-E明确正常样本单独最小化该目标会趋向平凡尺度，合成异常承担区分监督。附录每类800合成样本、训练/验证平分；不是当前K4预算。故局部方向/各向异性不是未被提出的问题，但也不能据其跨模态成绩宣称本地缺陷可被该信号恢复。

重新读取[本地子空间来源](../research/outputs/course_p3_subspace_v1/source_review.json)与[冻结结果入口](../research/outputs/course_p3_subspace_v1/README.md)：全局正常PCA_NN与PCA99旧联合门槛失败，来源为SubspaceAD，不是局部方向方法的反证；其既有正向指标和AUPRO代价均保留。LDKNN旧正常排序研究亦不能替代异常检测评价。当前只有泛化动机，没有一个真实失败已证明缺失局部方向信息，且没有区别于局部度量/PaDiM/子空间的明确新机制；**不准入局部PCA、方向缩放或密度换公式作为CVPR候选**，未新增前向、训练或阈值。继续选题，不能把多模态改成单模态本身当作创新，也不把本次排重写成该类方法全部无效。

**类型条件随机对照与留一检查（2026-11-02）：图像关联保留，定位晋级依据不足。** [回执](../research/outputs/crossworktree_direction_audit_v1/type_selection_null.json)及`scripts/research/audit_type_selection_null.py`固定seed17、10,000次产品类别内打乱类型，保留每个类别内各类型人数；主诊断仍为正常重叠≤10%覆盖。真实类型oracle384，随机均值362.8256、2.5/50/97.5%分位358/363/369，0次≥384，plus-one随机化p=1/10001。故上一轮30例增量不全是任意细分后择优的机械收益；这是条件随机化参照，非物理因果、人口显著性或独立确认。此前观察与多轮开发影响仍在，不把本次检查写成前瞻性确认实验。

逐图留一时只以其他同类别×类型异常选配置；并列均匀期望，singleton回退到同类别且排除当前图。主口径类别351.5、类型367.3333，增量15.8333；原image-alert316.5→349.0833；原GT-hit309→304.5（−4.5）。GT-hit类型留一随机对照均值297.9861、522/10000≥观察值，plus-one p=.05229，且不优于类别对照。该附加口径只作描述，不选最有利p来晋级。图像与定位分别选配置，不构成联合有效检测器。小数是并列选择期望，不是分数样本。[独立复核](../research/outputs/crossworktree_direction_audit_v1/type_selection_null_audit.json)逐图重新构造peer集合、精确分数计算3066项，六个留一期望与源码/输入SHA一致；未独立重跑随机分布。

当前保留类型关联线索，但没有不依赖真实类型的选择信号，也没有正常路由或定位保护；不启动MoE/融合训练，不将这项诊断标为候选GO。公开数据、现有阈值/预测及旧停止结论均保持，零encoder/GPU。后续若有新候选须直接检验GT-free证据与定位，而非再细分类型提高oracle数字。

**类型条件证据选择上限（2026-11-02）：存在剩余互补，尚无可部署选择器。** [CPU诊断回执](../research/outputs/crossworktree_direction_audit_v1/type_selection_ceiling.json)及`scripts/research/audit_type_selection_ceiling.py`读取原600异常/602正常，保留511单类型、89混合不进入此分母；3066项正常排名原分数重算一致。以原10%正常重叠诊断口径，global/category/type/category×type/逐图事后择优分别覆盖329/354/357/384/451。类型在类别条件之上仍有30例上限增量，不能把它全部解释成产品类别差异；但逐图上限另多67，类型也不足以代表全部差异。原image-alert对应314/322/343/361/432，原GT-any-hit对应270/309/308/326/362；三个口径分别择优，不能合成同一模型的联合性能。另一套按组排序与正例集合计数复核1680组及输入/源码SHA通过。

全部选择使用development异常及类型，是OUR_EXPERIMENT事后诊断，不能作为训练、校准或部署收益。602正常的原配置FP为template42/AE32/AC40/AD三seed49/58/49；没有正常图路由规则，不能声称选择后仍保持10%FPR，更不能把逐图正常成本上限当融合FPR。六配置是四架构含三个AD seed，辅助监督/计算预算不等价，文件名类型也非新人工真值核验。本轮没有改变阈值、训练或前向，没有重启D039/D040融合。

直接先例[AnomalyMoE v1](https://arxiv.org/html/2508.06203v1)首次公开2025-08-08，本轮阅读摘要及§3.1–3.3相关正文；官方[AAAI 2026出版页](https://ojs.aaai.org/index.php/AAAI/article/view/42432)核对发表身份。冻结视觉encoder、CLS稀疏路由、结构/部件/全局专家、正常训练特征聚类部件及重建损失已经出现；未复现作者代码/成绩，不能称通用专家路由新颖。当前只保留“无缺陷类型标签时如何识别证据适用性”的待证问题，尚无具体新信号，**不晋级训练或CVPR候选GO**。下一候选需要可观测信号与强简单对照，不能把上述oracle余量直接包装成方法依据。

**匹配可信度候选排重（2026-11-02）：通用配准/可信匹配不准入新方法。** 本轮直接读取 [CAReg arXiv v1](https://arxiv.org/html/2406.08810v1)（2024-06-13）摘要、§III、§IV-A/B及§VI-A相关正文：训练为其他类别正常图，目标类别不重合；三层STN学习仿射特征配准，以SimSiam式余弦损失训练，目标类只有少量正常支持。AUTHOR_RESULT/VERIFIED限于论文描述，未复现代码或结果。故“正常图学习跨类别配准、不需要缺陷监督”已有直接先例；不能因RAID等另需辅助合成监督而推断normal-only配准是空白。结合本节既有InReaCh/CostFilter-AD/ObjectCore核查，当前笼统的可信度、互惠匹配、部件匹配提法不足以立项；不是证明全部对应关系研究无空间。

[CFR官方PMLR页面](https://proceedings.mlr.press/v306/guo26ai.html)（ICML 2026）本轮只读摘要：针对3D→RGB一对多重建歧义，使用双向循环映射及推理时可信正常特征替换，在MVTec 3D-AD/Eyecandies评估。AUTHOR_RESULT/VERIFIED仅为摘要范围，全文/代码未审核；不是我们的单RGB匹配歧义对照，不能借其成绩支持VisA方法有效。两篇来源都没有证明本地ECC错配导致AnomalyDINO漏检。当前停止“通用匹配可信度”作为候选贡献，不新增模型实验、不重启已停配方；持续选题ACTIVE，下一具体机制尚未选定。下一轮先回到真实失败家族中尚缺直接证据的成因，只有明确输入、可证伪预测和强简单对照后才冻结实验。


**9张高成本共同漏检视觉核查（2026-11-01）：** [逐图记录与源哈希](../research/outputs/crossworktree_direction_audit_v1/common_miss_visual_review.json)覆盖全部9图及3类各1正常。5张candle的GT在烛芯附近，4支蜡烛仍在；3张chewinggum为边角/窄边区域；capsules029为单个微小气泡标注。故missing/extra语义不能推成整物数量异常。原mask低整数值先经>0→255显示，修正初次近黑缩图后才解释，源mask未改。MODEL_VISUALLY_REVIEWED/GT辅助诊断，正常变化仅3样本不足，尚未证明统一机制。下一步需正常侧结构变异及无GT对应资格，不恢复已撤回语义标注或已停止reverse coverage；简单计数不是此组的有据方向。

**共同漏检问题重排序（2026-11-01）：** [28图×6配置的正常排名诊断](../research/outputs/crossworktree_direction_audit_v1/common_miss_rank_priority.json)计算：strict score>threshold要检出某异常，所有normal score>=该异常者必同时报警；事后取六配置最小成本仅为oracle诊断，绝非选择器或阈值拟合。9/28图在最有利配置下仍需>10%本类正常报警，14/28需>=10%；candle000/031分别22%/20%，capsules029为16.7%，chewinggum032/033为16%、037为14%。cashew071最小为2%，不宜继续将其当成所有基线共同缺乏信号的代表。168个计数逐一与二分排序公式核对。数据历史暴露、图像分数非表征证明，不能据此声称人口FPR或独立确认；后续优先核查高成本失败的具体内容，不恢复已撤回语义标注或停止版本。

**频率/相位方向近邻筛查（2026-11-01）：** [阅读范围及判断](../research/outputs/crossworktree_direction_audit_v1/frequency_novelty_screen.json)发现FreqPrompt-AD（2026-08-19）已用冻结VLM语义门控高频残差及局部正常原型，并明确讨论正常边缘/纹理误响应；本轮读摘要/引言及检索返回的§4.6片段，未复现。PFR机构库摘要已有相位重建抑制规则结构但依赖不同照明的暗图选择，PDF直连失败；WACV2025 Fourier蒸馏为摘要级近邻。故通用“高频+语义抑制正常纹理”不作为新方向投入实验；不等于证明全部频率研究无空间。下一候选必须具明确不同机制及简单空间滤波/直接近邻对照，不能只换模块名称。

**正常热点来源视觉检查（2026-11-01）：** [固定阈值top4失败图审看](../research/outputs/crossworktree_direction_audit_v1/holes_hotspot_visual_review.json)按预测像素数选435/367/050/130，数量224/145/137/58与前轮一致。435/367主要含产品内部表面纹理响应，距启发式轮廓中位37.65/53.25px；050/130主要热点更靠边，中位9.85/8.03px。MODEL_VISUALLY_REVIEWED缩放叠图，非人工产品分割或物理表面判断；边界本身是gray>80启发式。故“全为背景泄漏”解释不成立，单纯边缘屏蔽不能解决该组误报；不据四张结果拟合过滤器。下一机制必须兼顾正常内部纹理与真实微小暗斑，且接受经典blob/形态学强对照。

**组件命中的正常代价（2026-11-01）：** [不改参数的像素复核](../research/outputs/crossworktree_direction_audit_v1/holes_precision_result.json)补充20异常+25正常的448空间结果：黑帽exact256bin PixelAP0.755827；阈值26处TP1298/GT1614，预测2907像素，合并precision0.446508、recall0.804213。25/25正常图均有像素报警，共871像素（单图最大224），故将“any hotspot”改为image alarm会使本诊断正常FPR100%，不能把39/39组件hit解释为解决报警。纯暗度PixelAP0.279654、precision0.576、recall0.267658，17/25正常有像素报警。前轮90case字段逐项一致，直方图AP独立公式复算通过，像素图未独立重建；不与原分辨率基准混用。下一候选需提供区分正常微纹理和缺陷暗斑的额外证据，经典热点/聚合本身不晋级。

**暗斑定位与报警分离检查（2026-11-01）：** [冻结后续诊断](../research/outputs/crossworktree_direction_audit_v1/holes_localization_protocol.json)保持15×15及原读出，50历史正常按路径SHA分25cal/25诊断test，仅本诊断重校准，原基线阈值不变。[结果](../research/outputs/crossworktree_direction_audit_v1/holes_localization_result.json)：黑帽峰值在GT内20/20；448-nearest GT的39组件均达到>=10%像素命中；image阈值max(cal)下TP11/20、FP2/25，joint hit21/39。纯暗度TP0、FP0、组件hit20/39。90图像决策从上一轮已保存分数复算一致；GT几何未独立重建，非原分辨率指标。支持此posthoc类型组存在可定位经典暗斑信号，而图像聚合/校准仍漏报；不支持拓扑创新、强基线优势或新方法GO。形态学表面缺陷检测有直接公开先例。下一步仅考虑能超出已测top-k/scan及既有AE/AC的机制，不能以替换聚合继续扫参。

**holes完整类型组的经典信号检查（2026-11-01）：** [固定协议](../research/outputs/crossworktree_direction_audit_v1/holes_signal_protocol.json)及[逐图结果](../research/outputs/crossworktree_direction_audit_v1/holes_signal_result.json)覆盖20张单一holes异常和50正常，从公开VisA本地原包读取并记录70图SHA。全20异常与首20正常缩图已MODEL_VISUALLY_REVIEWED，共同外观更接近细小暗斑，非穿孔真值。固定前景内15×15黑帽/top1%读出imageAUROC0.895，同区域纯暗度0.273；1000异常正常配对复算一致。同图旧29配置分数另表保留：AE0.986、AC0.994，均高于黑帽；AD common K4三seed为0.792/0.847/0.745。此为类型选择后的development经典信号诊断，未评价定位或正常校准操作点，不能称新增方法收益、表征缺失或拓扑机制成立。下一步应先检查暗斑证据是否落在真实GT及其正常误报代价，再决定有无值得研究的剩余问题；不扫形态学参数。

**输入拓扑资格筛查（2026-11-01）：** [近邻与视觉范围](../research/outputs/crossworktree_direction_audit_v1/topology_qualification.json)区分原图物体拓扑与异常热图拓扑。TopoTTA v1已有热图cubical persistence及测试时分类器；工业点云孔洞定位亦有2024先例。VisA `holes`是语义类型，不能直接解释为轮廓孔洞。缓存仅命中所请求异常中的cashew066，连同6正常制成小图审看：不能确认穿孔或拓扑改变。此为7图MODEL_VISUALLY_REVIEWED，非全组或3D真值。未运行新前向或检出评价，输入拓扑仍为未证实假设，不以名称差异晋级；若继续须先证明超出普通灰度/形态学的互补证据。

**正常代理选型资格（2026-11-01）：** [缓存资格及尺度反例](../research/outputs/crossworktree_direction_audit_v1/selection_qualification.json)核验8064条分数、4类×3seed×12臂：逐组共享16 fit、16 cal、24 query且路径不交叉。fit已用于拟合；cal已用于定阈值；query历史暴露，不能直接宣称独立选型验证。144个臂均可经正比例改单位成为正常分数方差最小者，而排序和相应阈值判断不变，故原始正常紧致度不具选型资格。SWSA v3已直接覆盖正常支持生成合成异常来选择检测器/CLIP提示；此轮只读摘要、引言与相关工作。未计算代理相关性、未提出选择器或运行新前向；通用正常紧致度/合成选型不作为新方向晋级。继续寻找有独立机制和正常选择/校准分离方案的候选。

**空间读出排重（2026-11-01）：** [旧协议/结果回核](../research/outputs/crossworktree_direction_audit_v1/spatial_readout_recheck.json)确认`multiscale_region_v1`已完整比较方窗scan、多个top-k、单尺度与固定空间置乱。clean的REGION相对HF为FP54→51、FN237→237、small hit2835→2835；不是本轮新实验。`anchor_edge_screen_v1`也已比较定锚四向邻居减中心特征与置乱、局部均值及TTA：候选AUROC0.87558对原0.90856，gridAP0.54591对0.58177，固定版已停止。故“空间连贯聚合”“方向特征差分”不重跑；不把宽泛机制描述当作未测方案。A-contrario工业区域检验和graph scan亦为已知原则，本轮只做摘要级近邻确认。

下一资格问题是正常代理指标与真实缺陷收益之间的关系；它尚未成为新选择器或CVPR候选。须先确认同数据/预算候选菜单、正常选择与校准身份，以及SWSA等已有方法边界；不能利用已看的异常表现挑代理指标，也不能将正常误报低直接解释成异常检出好。


**正向对照与直接近邻回查（2026-11-01）：** [阅读范围及输入哈希](../research/outputs/crossworktree_direction_audit_v1/boundary_support_review.json)回核A多尺度和DPM。A有真实development收益但强对照/光照取舍已记载，不能重新包装通用融合；DPM正常/合成S0失败含坐标资格和数值约束问题，不能据此断言真实缺陷检出已失败，也不恢复旧训练。§7研究价值与baseline替换仍分别判断，历史保护合同不改。

发现直接近邻[BoundarySupport v1](https://arxiv.org/html/2608.23299v1)，本轮读正文§1–6相关方法/实验，未审核附录全部实现或独立复现。其合成编辑排除实际RGB变化token，用像素保持邻域的改变上下文特征扩充正常证据；固定最终bank容量，候选按clean分数及编辑增量筛选，再做KCenter。作者同时报告pixel排序收益和部分image/category退化，并明确提出保持缺陷排序的后续问题。因此“补足缺陷邻域正常参考”及“边补足边保护缺陷”都不是可直接宣称的新空白。固定bank不等于固定正常源图或编码成本，若后续作公平对照须单列。**目前没有识别出超越该工作且被本地证据支持的新机制；不启动合成memory/adapter实验。**


**多视角数据资格收尾（2026-11-01）：** [访问与元数据实检](../research/outputs/defect_type_diagnosis_v1/multiview_qualification.json)：Real-IAD服务器请求连接失败；本机现有凭据随后得到HTTP403/GatedRepo，明确账号不在授权列表。未代为申请、接受条款或修改权限；官方GitHub元数据目录仅`.gitkeep`。原论文§3.1–4.2支持同一实物五视角及逐图mask，却不能单凭此建立逐缺陷跨视角对应、可见性真值或缺陷前后配对。

替代公开来源[MANTA作者页面](https://grainnet.github.io/MANTA)关联Figshare article27934938/version3，其API和`distribution.md`读取成功，MD5与平台元数据一致：38类各800条对象拼图，正常训练数500–731，测试异常23–100。只读取元数据，未下载约10GB图像档案。作者页数据许可CC-BY-NC-SA4.0与Figshare条目CC-BY4.0不一致，保留差异，不据较宽者宣称再分发权限。MANTA原论文§3.1–3.2描述五个裁切视角按固定顺序拼图及二值像素标注；目前未确认逐缺陷对应、标定或before/after身份。

**不晋级方法、不运行模型。** 数据数量可行不等于所需因果结构可用；[GLAD v1摘要](https://arxiv.org/abs/2608.25168)还已覆盖跨视角重建信息泄漏及全局/局部门控。当前缺的是超出现有融合、且能在VisA单图任务上验证的明确机制与方法，未建立。仅因缺少Real-IAD访问不阻塞整条选题目标；暂不为尚未成立的方法索取权限或下载大型替代数据。


**多组件与缺失证据排重（2026-11-01）：** [全量组件完整性重聚合](../research/outputs/defect_type_diagnosis_v1/component_completeness.json)固定原阈值，六配置均覆盖600异常图；245图有多个原生二值GT组件。AD-K4三seed分别有108/111/114图只命中部分组件，AC为110图；这里“全部命中”也仅要求每组件至少一个像素命中，不是完整分割。22图的所有组件等效448面积均≥196像素，AD仍分别4/5/4图只命中部分。该面积筛选只是描述性分层，不证明完整patch支持、不证明竞争因果；正常报警沿用既有360图记录，预测没有改变。

[来源及旧结果核对](../research/outputs/defect_type_diagnosis_v1/followup_sources.json)确认：原缺陷共存干预已NO_GO；反向参考覆盖已SCREEN_CRITERIA_NOT_MET（旧README顶部NOT_RUN被后续完成结果取代）。[DAPO v2 §6.1–6.2](https://arxiv.org/html/2512.09446v2)明确讨论缺失部件与普通背景的歧义，并提出对象级先验/few-shot未来方向。因此局部不完整、类型提示、反向匹配均不直接晋级新候选，也不重启旧公式。

下一资格项转向**公开同一实物多视角能否用于区分可见性与识别失败**，尚非方法立项。Real-IAD官方提供五视角与样本级分组，但本轮只读数据说明，未核验对应mask可见性或同一物理缺陷的跨视角身份，不能当作缺陷前后因果配对。官方HF需同意信息共享及数据条款，当前账号访问尚未核验，未代为接受。通用多视角融合已有[CVAD官方摘要](https://ieeexplore.ieee.org/abstract/document/11685361/)与[VSAD出版摘要](https://ojs.aaai.org/index.php/AAAI/article/view/37299)，不据发现公共数据宣称创新；若推进方法，仍须解释如何保留报告要求的VisA单图输入及image/pixel评价。


**缺陷类型事后诊断（2026-11-01，OUR_EXPERIMENT / PATH_JOIN_VERIFIED）：** [回执与全部分组](../research/outputs/defect_type_diagnosis_v1/receipt.json)把原六类600异常、360正常的六个既有配置（template、AE、AC、AD-K4三seed）按路径对齐到MultiADS作者[VisA_Extended](https://huggingface.co/datasets/zhKingg/VisA_Extended)的逐类型mask文件名。HF revision为`28b429e670d569c1e13690681fe7b3de6a88d9c7`；只读取ZIP末尾与1,700,439字节中央目录，未下载1.91GB全包。此前GitHub `meta.json`实际全部`specie_name`为空，不能作为类型来源；此修正记入回执。目录有1,200异常图身份及1,389类型mask，六类600图均能连接，其中90图含多类型。

原28张共同FN和66张AD三seed持续FN复现；28张共同FN分散于18个类别×类型组合，尚不支持统一类型盲点。全部类型及组合、零漏检组和分母保留在`type_groups.csv`，多类型组重叠，不做独立样本推断。具体对照：cashew单一holes共20图，AD三seed持续FN14；AE/AC各FN2/4。但原生39组件的any-hit，AE仅9组件/7图，AC28组件/17图，AD三seed分别5/3/5组件及5/3/5图。故AE的18张图像报警不能称为18张缺陷被定位。该类50正常图FP分别AE3、AC1、AD1/1/2；六类360正常合计template10、AE17、AC20、AD24/23/25。原阈值不变，不据类型调参。

[审核](../research/outputs/defect_type_diagnosis_v1/audit.json)808项分组复算通过；36张可用cashew源图CRC32+字节数与ZIP目录一致。边界：未完成600图内容身份、逐类型mask语义/像素QA；组件表是原始二值GT组件，混合类型图不能逐类型归因；所有图均为development。本文只做图像级类型关联诊断，不把文件名当作新的独立人工标注验收。**没有CVPR候选GO；不据本轮重启通用融合或训练type-aware adapter。** 下一步应优先检查差异是否能由现有像素证据与简单正常控制解释，并与MultiADS/DAPO等已有类型监督工作排重，再决定是否有新机制可检验。

复现：按回执固定revision与HTTP Range取得ZIP中央目录，再运行`python3 scripts/research/audit_defect_types.py --root REPO --directory DIRECTORY_BYTES --out NEW_OUTPUT`（NEW_OUTPUT预置本轮`protocol.json`）。产出全部类型组合图像与组件统计，零新增forward、GPU或阈值拟合。原始预测、地图及冻结负结果不改写。


**2026-10-30：空间重建完成；存在局部证据损失，但尚不足以立项新方法。** 用户授权后按[冻结协议](../research/outputs/reference_expansion_attribution_v1/protocol.json)重建全部125条翻转（102原图）：21 TP→FN、78 FN→TP、12 FP→TN、14 TN→FP。102query＋142reference×8旋转＋3个保留normal对照，共1241forward、共享RTX A6000耗时115.45秒；峰值torch allocated约0.404GiB，数组约1.968GiB。无训练、无新阈值拟合；保留原100-normal阈值。327份输入及原实现/权重哈希通过，3份保留旧feature的最大误差为0，250个历史image score误差为0，判断、keep比例与像素阳性数全部一致。[运行bundle](../research/outputs/reference_expansion_attribution_v1/case_bundle.json)保存身份、比较及每份数组SHA；[分析汇总](../research/outputs/reference_expansion_attribution_v1/analysis/summary.json)与[逐例表](../research/outputs/reference_expansion_attribution_v1/analysis/case_metrics.csv)可复核。

原250份地图及逐元素keep已经在此前清理中删除，因此这些核对**不证明旧map的逐像素身份**。本轮GT区域结果来自忠实重建；native GT按面积投到32×32用于连续响应记账，448 nearest GT用于原像素评价。面积加权不是token纯度或缺陷的因果贡献；`any-hit`只要求至少一个GT像素过阈值。根端看过固定规则选取的12例图册；这属于模型视觉检查，不是独立人工验收。

[原环境独立数组审核](../research/outputs/reference_expansion_attribution_v1/independent_audit_server.json)为PASS：另一agent以独立实现、未导入生产器，复算125份NPZ、14,084个逐例数值、393条组件记录及250个历史预测；逐例数值最大误差2.22e-16。另从保存的masked32距离重新插值、Gaussian sigma4平滑及float32导出，250份重建地图最大差为0。相同审核代码在[本机的结果](../research/outputs/reference_expansion_attribution_v1/independent_audit_local_same_source.json)保留限定状态：native尺寸线性插值的3个组件peak超过工程检查尺度1e-7，最大差1.64e-7；所有组件hit/coverage、主计数与服务器完全一致，服务器native peak差为0。未提高该门槛消除差异，首两次审核失败、一次源码读取根修复和原[本机回执](../research/outputs/reference_expansion_attribution_v1/independent_audit.json)均保留。这里的独立指同一AI系统的另一实现，不是人工科学验收。

| 图像翻转组 | K4/K8各自原像素阈值下的GT命中变化 | 含义 |
|---|---|---|
| 21次TP→FN | 5次有→无；7次有→有；8次无→无；1次无→有 | 不能把21次都归为定位消失；9次在K4已无GT命中，8次在K8仍有GT命中却image FN |
| 78次FN→TP | 0次有→无；33次有→有；27次无→无；18次无→有 | 恢复image检出不等于每次恢复定位；阈值下降可以抵消连续响应下降 |
| 26次正常翻转 | 12 FP→TN、14 TN→FP；不定义GT命中 | 必须保留正常代价，不能把正常样本混入缺陷机制占比 |

21次新增FN的固定GT面积加权均值和GT外均值均下降超过2e-5；但78次恢复检出中也有65次两者均下降，13次仅GT外下降超过该数值尺度。因而“缺陷响应下降”既不是失败的充分条件，也不能直接成为保持旧分数的学习目标。所有原生距离符合嵌套bank的非增性质。固定旧像素阈值时，新增FN有6次GT hit-loss，恢复检出组也有7次；各自阈值下分别变成5次和0次，必须与normal tail/阈值一起解释。

5次局部hit-loss涉及5原图、3类；下表给的是GT峰值减各自像素阈值，不是image margin。其最强K4 GT相交token在K8均改由新增正常参考匹配；参考身份、旋转及旋转后坐标均保存在逐例表，不能据坐标自动宣称语义对应正确或错误。

| 样本 / seed | K4 GT峰值margin | K8 GT峰值margin | 新增正常参考（最强K4 GT相交token） |
|---|---:|---:|---|
| candle/A/021 / 43 | +0.019629 | −0.050580 | candle/N/0430，0° |
| candle/A/055 / 17 | +0.055453 | −0.013983 | candle/N/0365，315° |
| capsules/A/041 / 17 | +0.074212 | −0.008655 | capsules/N/282，0° |
| cashew/A/052 / 29 | +0.005217 | −0.058824 | cashew/N/109，225° |
| cashew/A/090 / 29 | +0.037757 | −0.001871 | cashew/N/109，315° |

[数值边界补充](../research/outputs/reference_expansion_attribution_v1/numerical_boundaries/summary.json)检查99条异常的4种map/阈值组合：448及native两个空间均没有GT峰值落入阈值±2e-5内，5次hit-loss在两种空间一致。全部125例没有top-10边界精确并列，但5例第10/11名间隔≤4e-5，其中新增FN为capsules/A/092,s43及pipe_fryum/A/035,s29；因此不能把top集合归属变化直接当作缺陷强度变化。这些数值尺度只作敏感性筛查，不是已证明的逐像素误差上界或科学显著性门槛。补充检查初次因2例INTER_AREA结果略大于1（最大超出3.73e-8）而拒绝；[回执](../research/outputs/reference_expansion_attribution_v1/numerical_boundaries/receipt.json)保留该工程失败，修正冗余断言后与native重算完全一致，未裁剪或更改原数组。

**决定：保留这5例作为具体局部损失的机制诊断，不把21例整体包装成CVPR贡献。** 最近工作已经讨论合法正常邻居与真实缺陷接近；本轮支持问题存在，没有证明可用合法信息识别有害支持，更没有方法收益。后续优先做单个、低成本且可证伪的身份控制，再决定是否继续正常参考主线：

1. **预先枚举新增参考的作用。** 使用已保存的8张逐参考距离，对全部125例枚举4个单独加入的K5与4个逐张删除的K7，原K4/K8作端点；GT只读评价，不选择参考、阈值或方法。该[身份控制协议](../research/outputs/reference_identity_intervention_v1/protocol.json)于2026-10-30获得用户授权并冻结，已完成1250臂、1000条成对作用和144个含阈值的正常成本cell，结果见下文。固定端点阈值仅作机制比较，K5/K7没有新normal校准，不能报告为可部署检测器或新性能。
2. **决定是否仍有必要做支持方法。** 若没有合法信息可利用的区分信号，或强简单对照已解决问题，则停止新方法主线；收益仅来自增加正常误报时不推进。正常覆盖与缺陷检出有取舍本身不是停止理由，普通最近邻能解释现象也不等于简单方法已解决它。没有额外可迁移信号前不训练selector/adapter；即便诊断有希望，也须回完整cohort和正常预算，不能从这些选出的翻转样本证明有效。
3. **用28共同FN作另一组真实失败诊断。** 检查native GT可见性、对比度、缺陷尺度及各模型的连续响应；配对成功异常和正常样本。它们是定位原因的开发组，方法评价必须回到全部cohort，不能只报这28张救回率。
4. **有机制后才决定方法与监督。** 优先比较同预算随机参考、正常覆盖/密度、简单匹配约束；数据访问、编码量和memory大小都计入。GT oracle只报告预声明候选集合中的最佳表现，不参与方法选参考；未穷尽并求得最优时不称恢复上界。若需辅助异常/合成监督学习支持目标，明确哪些信息能迁移、哪些假设无法满足；不因目标CVPR就省略强简单对照。
5. **探索与确认分开。** 本轮及下一轮归因允许在已暴露development修正假设并留痕，不机械套事后5%收益门槛。方法候选形成后，按§7冻结主张、δ/ε理由、预算与独立确认用途；探索中的同图多seed不冒充扩样。新编码前核验旧缓存可用性；缺失就先固定等价复算和资源预算，不能用先前24个已命中样本的toy缓存顶替这些真实FN。

**单参考身份控制：存在可重复的参考身份效应，正常代价仍不能忽略。** [源码](../scripts/research/intervene_reference_identity.py)与协议在`8c4be7d`封存后执行，耗时14.91秒，零模型forward、训练及GPU；[汇总](../research/outputs/reference_identity_intervention_v1/results/summary.json)保存全部端点核对与输出哈希，[逐臂表](../research/outputs/reference_identity_intervention_v1/results/arm_metrics.csv)、[成对作用](../research/outputs/reference_identity_intervention_v1/results/identity_effects.csv)、[正常成本](../research/outputs/reference_identity_intervention_v1/results/normal_costs.csv)及[1960条组件结果](../research/outputs/reference_identity_intervention_v1/results/component_metrics.csv)完整保留。125例仍仅对应102张不同原图，1250个配置并非新增样本。[独立审核](../research/outputs/reference_identity_intervention_v1/independent_audit.json)首轮PASS：另一agent未导入生产器/几何helper，复算全部5张CSV、125份NPZ哈希及源码/协议/结果哈希，最大连续误差1.14e-13（几何）；作用、组件及端点字段误差为0，无事后容差修订。共享OpenCV/SciPy底层插值原语，不是人工验收。

5个既有局部损失中，在4张新增参考里各有且只有1张满足：**单独加入足以取消GT any-hit；从K8删除则恢复GT any-hit**。这在固定η4、η8内分别成立；其余3张单独干预均未改变这5例的局部命中状态，不等于它们没有连续影响。5例共涉及4张不同正常参考，cashew两例共享N/109，两组历史阈值也不是独立复现。恢复图像报警在τ8下为5/5，在τ4下为3/5；局部与图像输出不可混用。[固定阈值图](../research/outputs/reference_identity_intervention_v1/results/focus_margins.png)同时画出所有臂，文字标注保留三位小数；判定使用CSV中的未舍入数值。

| 既有损失 / seed | 在4张新增参考中定位到的身份 | 删除后的GT覆盖（η8） | 删除后image恢复（τ4 / τ8） | 相同参考组正常对照代价（τ8） |
|---|---|---:|---|---|
| candle/A/021 / 43 | candle/N/0430 | 14.59% | 是 / 是 | 1张对照中新增1次报警：candle/N/0046 |
| candle/A/055 / 17 | candle/N/0365 | 100% | 否 / 是 | 2张选中对照中0新增；不证明整体安全 |
| capsules/A/041 / 17 | capsules/N/282 | 100% | 是 / 是 | 无同组正常缓存，未知 |
| cashew/A/052 / 29 | cashew/N/109 | 64.84% | 是 / 是 | 无同组正常缓存，未知 |
| cashew/A/090 / 29 | cashew/N/109 | 21.48% | 否 / 是 | 无同组正常缓存，未知；与上一行共用组 |

这是一组按GT诊断出的身份作用，**不是一个无GT选择器，也不是方法“救回5/5”的性能结果**。candle/N/0430同时参与正常覆盖与缺陷混同：固定τ8删掉它，candle/A/021恢复报警，candle/N/0046也重新误报。全部18个class×seed中5组无正常缓存，144个含阈值的成本cell里40个明确为UNKNOWN；即使分母非零也只来自26条选中正常翻转（22原图），稳定TN未进入缓存，不能计算完整cohort FPR。

数值与几何限制：本机250端点地图相对原服务器缓存最大差1.19e-7，所有历史score、两组阈值的像素阳性数及GT命中一致；这遵循执行前的2e-5 map准入，未改旧地图。990个有GT的异常配置中，GT峰值在两组η比较下均不落入η±2e-5内；260个正常配置不定义GT峰值。图像margin有1个边界例（cashew/A/001,s29,K5_add_6，τ8 margin +1.2445e-5），并有14臂top-10近平局，均有显式字段。重点5例的成对作用不涉及这些GT/image边界。5例K8所有保留GT相交token及top-10 token的获胜reference输入footprint均未涉及反射采样，但DINO全图上下文的影响尚未排除。[几何模块](../scripts/research/reference_rotation_geometry.py)用同一warp对全1有效域的补值记录外部采样权重；13项合成测试覆盖直角旋转的边界和“中心在图内但部分像素越界”的反例。这只描述14×14输入footprint，不是RGB强度因果分摊或DINO感受野证明。

**下一科学关口：同一合法正常参考的正常覆盖与缺陷混同，能否由GT之外的信息区分？** 完整相关cohort扩展已完成，正常分母和作用范围见下文；旧选例成本UNKNOWN作为历史结果保留。现有结果不授权用GT挑参考作方法、不重启ContextNormal等已停止版本、不进入selector/adapter训练。只有合法可迁移信号和强简单对照支持后，才继续新方法及CVPR新颖性审核。

**完整相关cohort验证（已完成；执行前冻结）：** [协议](../research/outputs/reference_full_cohort_v1/protocol.json)预先纳入candle/s17与s43各100异常+100正常、capsules/s17为100+60、cashew/s29为100+50，共710个image×seed记录/510张不同原图；candle跨seed复用，不能视为独立样本。4个目标参考身份来自上述GT诊断，固定为0365、0430、282、109；同时报告其余3个新增参考的全部同容量K5/K7对照，不择优。逐组主结果保持原τ4/η4与τ8/η8，交叉阈值仅辅助；分开原5例、prior125原图暴露、exact pair和其余development，后者也不是holdout。主要填补完整normal报警/阳性面积成本以及异常GT命中、覆盖和组件作用；native fraction均值与448组件口径分开。

[缓存/数据清单](../research/outputs/reference_full_cohort_v1/preflight.json)核对316份可复用feature与450份缺失query；[执行前核查](../research/outputs/reference_full_cohort_v1/execution_preflight.json)确认300/300原异常GT缩放后非空、1420份原预测sidecar齐全且身份/参考一致、28个旧pair的56份sidecar哈希与旧bundle一致。旧运行未封存逐feature哈希，本轮当前哈希只建立复用快照，不追认历史字节连续性。新重建预算450query+3原normal parity=453forward、20分钟、6GiB显存/输出上限，旧缓存与原报告不写；分析7100臂/5680配对，零forward。生产源码/协议已在`985288d`封存并推送后执行，bundle哈希在重建PASS后按[绑定回执](../research/outputs/reference_full_cohort_v1/binding_receipt.json)加入analysis protocol，其他字段完全相同。所有阈值、参考、样本和预算均先固定，无训练或方法晋级。

**完整结果：存在范围扩展，也存在正常成本与同容量反例；尚不是有效新方法。** [重建bundle](../research/outputs/reference_full_cohort_v1/case_bundle.json)通过：453次forward/288.84秒、GPU峰值320,119,808 bytes、数组1,760,929,648 bytes；这是共享服务器时间。3份原normal特征、1420个历史score及28个旧pair的逐参考距离均零误差；历史报警/像素阳性数、旧pair索引/keep/GT一致，GPU退出后恢复到原常驻进程。此为原流水线重建，仍没有旧map与逐像素旧keep可核对。CPU干预135.15秒完成7100臂/12660组件/5680作用/32正常成本cell，后者全部有分母。

[独立数组审核](../research/outputs/reference_full_cohort_v1/independent_array_audit.json)首轮PASS：710份NPZ哈希、全部逐臂/组件/作用/成本与saved-array/GT几何核验；最大连续差1.14e-13仅几何，其余组件/作用/端点差0。[独立汇总审核](../research/outputs/reference_full_cohort_v1/independent_summary_audit.json)另从score/peak与固定阈值重算四表2784行/120324单元，最大差1.11e-16；两层均未导入生产器、未改容差，属于AI agent独立实现复算而非人工验收。全部[逐臂原表](../research/outputs/reference_full_cohort_v1/identity/arm_metrics.csv)、[逐组件表](../research/outputs/reference_full_cohort_v1/identity/component_metrics.csv)、[完整配对汇总](../research/outputs/reference_full_cohort_v1/cohort/paired_summary.csv)与[分母/暴露汇总](../research/outputs/reference_full_cohort_v1/cohort/summary.json)保留。

下表每格为**恢复图像FN / 新增正常FP / 新增raw GT any-hit**，比较固定目标参考从K8删除得到K7；每组100异常，正常分母单列。τ4/η4与τ8/η8都保持原值，无重新校准；局部命中不要求图像先报警。

| 组 / 删除正常参考 | 正常图 | 固定τ4/η4 | 固定τ8/η8 |
|---|---:|---:|---:|
| candle/s17 / N0365 | 100 | 1 / 0 / 1 | 1 / 2 / 1 |
| candle/s43 / N0430 | 100 | 2 / 0 / 1 | 6 / 1 / 1 |
| capsules/s17 / N282 | 60 | 6 / 0 / 9 | 5 / 1 / 9 |
| cashew/s29 / N109 | 50 | 3 / 1 / 3 | 6 / 0 / 4 |

原125例之外按**原图身份跨seed排除**后的其余development，在固定τ8/η8下：candle两组均0新增raw GT命中，capsules为6/85异常，cashew为1/85异常；capsules对应图像FN仅恢复1个（A035），另有A030恢复局部但image仍FN，其余4个image原本已TP；同时在58正常里新增1个FP，不能把6个局部恢复写成6个图像漏检恢复。cashew该分层中恢复image报警的A045仍未命中GT，新增局部命中来自另一张图，两种收益不可合并为同一成功案例。capsules固定τ4/η4仍有6个局部恢复、4个图像恢复和0新增FP；cashew在τ4新增1个FP，τ8为0。所有这些focal raw/gated命中变化均不在预声明±2e-5边界内；全7100臂有1个image边界（τ8）、0个异常GT峰值边界、89臂top10近平局，字段全部保留。未使用数值边界筛除结果。

全部3个同容量控制限制了身份结论。在τ8/η8，capsules删N282的9个局部恢复，对照删除的3张参考依次为0/1/0；但其图像恢复5与新增FP1也要和对照的2/1、1/0、3/0一起看。candle/s17的目标只有1个图像恢复/2个新增FP，另一参考删除有3个恢复/2个FP和4个局部恢复，目标身份并不普遍占优。candle/s43的目标偏向恢复image报警（6个）而局部恢复仅1个，另一删除有3个局部恢复但只1个image恢复。cashew的全组作用较强，但排除旧原图后只剩1个局部恢复；不能称为普遍参考质量规律。K5添加和每个K7删除的四种τ/η组合全部报告，其中两组matched为主结果、两组交叉为辅助；完整配对表不择优汇总。

正常地图面积也与image FP不同：在η8，candle/s17与capsules/s17各3张正常图阳性面积增加，组均增加比例分别8.42e-6、1.74e-6；另两组面积不变，即使candle/s43新增image FP1。因此图像报警成本、局部假阳性面积和缺陷覆盖必须分开。完整cohort的own-threshold K4(η4)→K8(η8) GT命中丢失共17/400异常记录，其中原5例为TP→FN；另12例为10个TP→TP和2个FN→FN。它们是局部退化被图像级变化遮蔽的直接问题证据，**不是新增12个image FN，也不能代替同一固定η的干预归因**。确切ID见数组审核回执。

进一步只读逐臂表得到一个**事后描述性观察**（[确切9例与正常反例](../research/outputs/reference_full_cohort_v1/descriptive_token_observation.json)）：capsules/s17在η8恢复局部命中的9例，其预先定义的K4最强GT相交token在K8均以N282、0°、reference patch(row14,col10，0-based)为最近邻，输入footprint均无反射。该query token的GT面积比例仅0.065–0.228，不能称为纯缺陷token；当时尚未做单token删除，整张参考干预自身不能证明该token的独立因果作用；后续单token结果见本节下文。正常N427在K4、K5_add_5与K7_remove_5均报警，这四臂中K8为TN，删N282后τ8 margin为+0.001571且map阳性面积仍0；这是该参考的正常覆盖反例，但尚未证明正常图依赖同一个reference token。此观察帮助收窄后续匹配检查，不提供无GT选择规则。

本轮判断：**完整分母与作用范围已验证；不晋级“删除坏参考”的检测方法。** 全图删参考只能增加min-distance及固定阈值报警，单调性本身没有新意；目标参考又由原GT诊断选出。值得保留的是capsules等例中“同一正常参考提供正常覆盖，也消除一些缺陷证据”的局部冲突，并进一步问能否用合法normal-only、query局部的证据识别这种冲突。尚无可迁移的无GT判别量，不能命名为CVPR新贡献；必须继续与既有检索/匹配过滤近邻区分。下一步可在已保存数组与原图上做匹配语义/几何反例核查，先明确何种GT外信息能够区分必要覆盖和混同，再决定是否值得另冻方法协议；当前不训练、不新增基准结果。

复现完整cohort需服务器缓存：[launch](../research/outputs/reference_full_cohort_v1/launch.json)所指run根保存source、453新feature、710case及日志，316旧feature继续在旧run内。Git中的bundle是索引，单独不能替代NPZ。使用[新重建器](../scripts/research/reconstruct_reference_cohort.py)、原冻结身份生产器、[汇总器](../scripts/research/summarize_reference_cohort.py)、[全量数组审核器](../scripts/research/audit_reference_cohort.py)及[汇总审核器](../scripts/research/audit_reference_cohort_summary.py)；旧125例冻结源与结果保持。重建参数见launch，分析参数见[analysis completion](../research/outputs/reference_full_cohort_v1/analysis_completion.json)，审核命令各在回执中。所有新输出必须为不存在的路径；零forward复算不包含重建阶段。 [收尾回执](../research/outputs/reference_full_cohort_v1/closeout.json)记录已删除6份本轮临时副本/派生文件约4.61MB及服务器绘图font缓存30.5KB；新旧科学数组、冻结source和日志全部保留。

**单token因果核查（用户授权，执行前冻结）：** [新协议](../research/outputs/reference_token_causality_v1/protocol.json)限定capsules/s17全部100异常+60正常。目标为N282的0° token458(row14,col10)，四个预先固定正交邻居为426、457、459、490；每个分别从K8单删、向K7单加，K4/K8/整参考删除K7作基线，共13臂/2080记录。只操作保存的embedding，其他旋转同物理位置不删除，因此结论是memory-token的检索反事实，不是RGB区域或ViT感受野因果。[资产核对](../research/outputs/reference_token_causality_v1/asset_preflight.json)检查224份特征，实际计算加载168（160query+N282八旋转），其余参考距离复用封存数组，零encoder/训练；5分钟、2GiB显存、1GiB新输出上限。原图缩放后的[位置核查](../research/outputs/reference_token_causality_v1/N282_token458_preview.png)确认14×14名义footprint，不能据它断定embedding只含该区域信息。

同一固定η下，必要性定义为K8 miss、K7 hit且单删目标恢复；充分性定义为K7 hit而只加回目标变miss。分别报告必要/充分/两者/均无，以及原9例和完整100异常的计数、60正常的报警与地图面积代价；四邻居完全同容量，不按query或GT挑控制。单token加回充分但移除不必要可以由其他token冗余解释，不能改称必要。两组原τ/η都保留，GT仅在评价端读取；特征计算端只读取keep和原距离/索引，不读取GT数组。原9例中若至少1例在η8具有超过预声明±2e-5边界的目标必要或充分端点作用、且独立审核PASS，才进入另行冻结的GT-free信号诊断；否则该后续阶段NOT_RUN，不扩大patch/旋转区域扫参。此门槛只用于决定是否存在可研究的目标作用，不能当作方法GO。

**单token结果（OUR_EXPERIMENT / VERIFIED）：** [独立审核](../research/outputs/reference_token_causality_v1/independent_stage_a_audit.json)逐项重算160×13臂及四张表，所有干预数组误差0，唯一连续汇总舍入差为1.11e-16。固定η8，原9例也是完整100异常中全部eligible：目标458单加充分9/9、单删必要4/9、同时成立4/9；必要四例为A032、A036、A037、A041，只有A041同时恢复图像报警。四个正交邻居均为必要0、充分0。η4的完整100异常中eligible9，目标必要3/9、充分8/9；原FOCUS9在该阈值仅eligible7，必要2/7、充分7/7，两个分母不能混用。两阈值下完整60正常的单删新增FP均0，阳性面积变化均0；正常连续分数不一定不变，也不能把整张N282的正常覆盖贡献归给这个token。其余5例在η8仅充分非必要，可能有替代匹配，但本轮不扩区域/旋转搜索。[汇总表](../research/outputs/reference_token_causality_v1/evaluation/summary_by_token.csv)保留全部组、阈值和控制。实际提取8.40秒、评价29.55秒、审核33.78秒，均零encoder；共享GPU峰值约55MiB。审核启动包装器的一次语法错误已保存，实际审核首轮通过，未改科学源码/容差。

**信号诊断（执行前独立冻结，现已完成）：** 因上述门槛通过，[信号协议](../research/outputs/reference_token_causality_v1/signal_protocol.json)声明三项不读取label/GT的公式：S1为query的K7留参考使用次数相对八张正常参考整图leave-one-out次数的平滑log比；S2为同一query图内对获胜参考token的反向midrank；S3为两网格完整8邻域的平均距离减中心d1，另保留ring_mean组件控制。所有公式都在完整160图/1024位置计算，不扫阈值、不翻方向、不拟合、不组合择优。normal池只含原八参考图，自身原图及全部旋转排除；S1两侧每个候选均有7×1024次机会，但query侧干预相关，不能解释为校准概率。评价端才读GT：主范围为原K8赢得N282/token458且keep的tokens，辅助为全部keep；异常GT相交token对正常原图token，原图等权且每图有效token等权，逐信号与d1严格同支持，零匹配与无完整邻域均披露coverage。S1同图同winner内常数，S2同图同winner内只是d1的单调排名，S3与d1代数耦合、邻域特征仍带ViT上下文；各自AUROC不能证明新增条件信息。GT-free计算不改变target与入口来自GT诊断的事实，所有数据仍是development。

**信号结果（OUR_EXPERIMENT / VERIFIED，独立复算PASS）：** [八项指标](../research/outputs/reference_token_causality_v1/signal_evaluation_repaired/metrics.csv)采用固定方向、原图等权和同支持d1。下表保留三项声明信号与组件控制；数值是GT相交token对正常原图token的诊断AUROC，不是标准pixel AUROC或图像检出率。

| 信号 | TARGET458 | 同支持d1 | 全库获胜匹配 | 同支持d1 |
|---|---:|---:|---:|---:|
| S1 相对正常的LOO使用频率 | 0.5769 | 1.0000 | 0.6567 | 0.8899 |
| S2 反向midrank | 0.5962 | 1.0000 | 0.7668 | 0.8899 |
| S3 邻域距离减中心距离 | 0.5385 | 1.0000 | 0.4554 | 0.8896 |
| ring_mean组件对照 | 1.0000 | 1.0000 | 0.7510 | 0.8896 |

主范围实际仅13张异常图的14个GT相交token、2张正常图的2个token；58/60正常图完全没有此匹配，100异常中86张无匹配、另1张仅匹配GT外位置。[完整coverage](../research/outputs/reference_token_causality_v1/signal_evaluation_repaired/coverage.csv)没有把这些图伪造为零分负例。d1=1只描述该极窄条件子集，不能导出可部署阈值或总体FPR。主范围GT面积比例min/median/max为0.0183/0.1277/0.4659，均为混合token。全库S1/S2含100异常/60正常、1161正token/35097负token；环形信号排除32正/321负无完整邻域位置，仍由全部160原图贡献，d1已同步排除相同位置。

**结论：NO_ADDED_VALUE_ESTABLISHED。** 三个预声明信号均未优于同支持d1；ring_mean在主范围仅追平、全库仍更差。本轮停止这三个统计的候选开发，不翻转S3方向、不组合择优、不扫窗口，也不据稀疏正常支持降低token专属阈值。这不证明所有可能的组合都无信息，更不证明缺陷信息被表征抹除。值得保留的未决问题是：N282/token458匹配了缺陷相关内容，还是GT相交token中大量正常外观及上下文？bank单token干预证明它影响最终局部命中，却不能区分这两个来源；需要另立成对、内容可分离的证据，不能用继续筛这九例的统计量替代。本轮未运行该后续实验。

**数值与复现记录：** StageB封存源码来自`9021461`，加载224特征、18.08秒、峰值191377408 bytes、零encoder；全部160原K8距离和winner精确一致。首次启动被输入/输出路径隔离拒绝，未计算；把相同SHA的StageA审核回执置于独立输入目录后成功，旧日志保留。原评价被历史OpenCV `INTER_AREA`面积比例上溢拦住；全160图中28图/180token最大为1.0000000377185645，float64全1输入可独立复现相同上溢。[明确amendment](../research/outputs/reference_token_causality_v1/signal_evaluation_amendment.json)只允许一个float32 ε内的上界clip到1，负数/非finite/更大值拒绝；所有GT>0支持精确不变、原数组未写回。修复源码来自`c1c3022`，生产协议与信号数组不变，评价1.91秒；[首次失败](../research/outputs/reference_token_causality_v1/signal_evaluation_failure.json)仍保留。 最终[独立审核](../research/outputs/reference_token_causality_v1/independent_stage_b_audit.json)从224特征重算全部160图信号，并独立重算8指标/1280coverage：normal LOO、winner、endpoint和coverage误差0，信号最大1.33e-15、指标/汇总最大1.53e-13；15.46秒、191377408 bytes、零encoder。首轮审核因代数等价的两种log计算在末位舍入上不同，改变S1的exact-tie排名而失败；[诊断](../research/outputs/reference_token_causality_v1/signal_audit_auc_diagnosis.json)和[审计amendment](../research/outputs/reference_token_causality_v1/signal_audit_amendment.json)保留原因。修正只是在独立逐数组验证通过后，使用SHA绑定的保存标量做独立image-pair AUROC，比较容差仍为1e-12，没有改生产数组、方向、支持或权重。所有“独立审核”均指另一实现的自动复算，不是人工科学验收。

[本轮封存回执](../research/outputs/reference_token_causality_v1/closeout.json)汇总各冻结commit、原/修复命令回执、数据保留位置和结论。精确复现使用`launch.json`、`signal_retry1_launch.json`、`signal_repaired_launch.json`及`signal_audit_repaired_launch.json`中的命令；原StageB evaluator按`9021461`恢复，两个amendment分别绑定修复评价与审核源。服务器原始数组、所有失败/成功日志和源码快照完整保留；本地10个已核对保留副本SHA的临时重复文件及空临时目录已删除，报告保护路径相对本轮基准无改动。


**CVPR定位核查：** [本轮来源回执](../research/outputs/reference_token_causality_v1/novelty_sources.json)固定论文版本、实际阅读范围和五个官方代码commit；这是来源核验，不是独立复现。[RAID](https://arxiv.org/html/2602.19611v1)已处理不可靠模板/匹配噪声遮蔽细小缺陷，few-shot实现使用辅助数据上的合成异常监督；[CostFilter-AD](https://proceedings.mlr.press/v267/zhang25e.html)已有匹配cost过滤；[InReaCh官方实现](https://github.com/DeclanMcIntosh/InReaCh/blob/07b408a5c1b186fa16baada6f32e5dabc742f70b/InReaCh.py)、[FUN-AD](https://arxiv.org/html/2411.16110v1)和[SoftPatch+](https://arxiv.org/html/2412.20870v2)分别覆盖双向匹配/互惠可信度、正常典型性与memory重权。因此“正常参考吸收缺陷”“hub删除”“互惠NN”“加context模块”均不能直接作创新主张。RAID本轮固定HEAD已删除旧few-shot目录，直接复现应先恢复匹配版本，不能宣称当前官方树开箱可用。

可保留的窄问题是 **OUR_HYPOTHESIS / UNVERIFIED：合法正常参考的一次匹配，何时可以作为当前query正常性的证据？** 本轮最多检验其可区分性。token458在60正常上尚无阈值级删除代价，故还没有证明query条件策略优于静态删token；η8其余5例的替代作用也排除了“唯一必要元凶”的说法。后续只有在去掉N282/固定token身份后的迁移、完整正常成本，以及d1、密度/CSLS、互惠排名和简单静态/随机删除对照中仍显示新增信息，才有依据推进方法。仍须保持few-normal参考预算、图像与像素两级输出及normal-only校准；当前诊断符合报告的受控消融范围，但不是1/2/4/8shot×3seed正式新方法结果，也未达到CVPR GO。



**混合patch内容干预（2026-10-30完成，局部来源主导未识别）：** [协议](../research/outputs/mixed_patch_content_v1/protocol.json)固定上述9例及原query位置，用与RGB同族的PIL float BILINEAR投影native GT，取正support与14×14 footprint交集为D。N为同图、同patch内、与全部投影GT不交的同形平移区域；只按位移平方/dy/dx排序，取首个N1和首个不与N1交叠的N2，不用模型分数选位置。四状态为原DN、D←N的NN、N←D的DD、同时交换ND；全部读取不可变原RGB448、编辑后不再resize。NN/DD的修改像素数与RGB能量相等，patch外逐byte不变。两位置都存在且各位置四个条件效应均同号、绝对值均超过固定方向deadband，并且跨位置同向时，才报告稳定局部偏好；不能用平均贡献掩盖interaction反转。

[CPU预检](../research/outputs/mixed_patch_content_v1/preflight/preflight.json)保留全部9例：030/038/041各2sites、035/044各1site、032/036/037/043无可用site，共8sites，已完成33次producer前向和33次独立复算。9例原图全特征、距离及winner/drop身份全部通过parity。主量固定为cos(query,target458)减cos(query,原DROP458竞争者)；目标cosine与动态最强非target margin独立列出，不按结果换主量。deadband2e-5是预声明方向区间，不是统计显著性；site和干预状态为图内重复，原图分母始终9。

已在模型执行前看完[页1](../research/outputs/mixed_patch_content_v1/preflight/contact_sheet_01.png)、[页2](../research/outputs/mixed_patch_content_v1/preflight/contact_sheet_02.png)、[页3](../research/outputs/mixed_patch_content_v1/preflight/contact_sheet_03.png)：038/N2涉及前景与灰色背景交换，接缝明显；030/038/041的D被patch边界截断，因此NN不是完整缺陷修复。保留所有位置和数值，同时冻结这些解释限制，不据视觉更换有利控制。等面积/等RGB能量不保证同等感知真实性；D只是GT支持来源，N只是投影GT外来源，不能称纯缺陷/纯正常。外部RGB固定仍保留ViT上下文；本轮仅检验原上下文与指定交换下的局部匹配偏好，不能证明全图内容主导或自然clean counterfactual。GT干预不作推理方法、阈值选择或CVPR GO，既有三个GT-free信号与历史负结果保持停止。

[完整结果](../research/outputs/mixed_patch_content_v1/independent_evaluation/summary.json)与[独立审计](../research/outputs/mixed_patch_content_v1/independent_evaluation/audit.json)均通过：几何、编辑、重新编码特征、匹配数值及原图parity的最大误差均为0，33张视图全部复算。实际生产/审计脚本耗时11.75/9.91秒，峰值allocated显存约0.204/0.248GiB；这是共享GPU执行成本，未训练、未拟合阈值。9张原图只来自已暴露capsules/s17，工程正确不能代替独立科学确认。

| 预声明读数 | 8个site的结果 | 全9图结果（其中3图具两个site） |
|---|---|---|
| 主量：target相对原竞争者r0的margin | D来源偏好3，N来源偏好0，MIXED5 | MIXED3，INCONCLUSIVE6；无稳定单向偏好 |
| 次量：target绝对cosine | MIXED8 | MIXED3，INCONCLUSIVE6 |
| 次量：target相对动态最强非target的margin | D来源偏好2，N来源偏好0，MIXED6 | MIXED3，INCONCLUSIVE6 |

[逐site四个条件效应](../research/outputs/mixed_patch_content_v1/independent_evaluation/site_contrasts.csv)保留全部正负符号；三项主量D偏好分别是038/N1、041/N2、044/N1，前两例的另一site均为MIXED，044只有一个site。因此**OUR_EXPERIMENT / VERIFIED：本设计未识别出跨位置稳定的来源偏好**；“主要是混合patch正常内容吸收了缺陷”未获支持，但也不能改称“缺陷内容主导”。缺失控制与混合效应分开记录，不能将6个INCONCLUSIVE视为6个否定样本，更不能把8sites当8张独立图。

margin与绝对相似度不是同一个现象。例如044/N1从DN改为DD时，target cosine从0.799240降至0.756995；固定竞争者下降更多（0.777248→0.729745），所以target margin反而从0.021991升至0.027250。这说明相对优势增大并不意味着目标匹配更相似。8个NN编辑中target失去最近邻5次，涉及4/5张可编辑图；五次的新最近邻距离均比原图更低。它们仍是合成干预下的身份变化，不是恢复5次检测：本轮未计算新图像/像素阈值结果，030/038/041仍有patch外未修复缺陷。MIXED也不能定位为attention非线性：位置效应、源内容/伪影、特征归一化及cosine均未被分离。

执行冻结commit为`432cfb963027c3a115a037950bc5a04089116e58`，协议SHA为`a9b34aadfee9437016120b1afadfa8d07a474efa5318a136902666a7b0f4f656`。[启动命令](../research/outputs/mixed_patch_content_v1/launch.json)和[完成回执](../research/outputs/mixed_patch_content_v1/completion.json)记录逐阶段预算与GPU快照；完整33份特征/RGB/matching数组在服务器`/data/disk1/home/kgliang033/runs/mixed_patch_content_v1_20261030/production/`，原有缓存及失败日志不变。审计为同AI独立实现与重新编码，非人工验收。[原图与目标参考图册](../research/outputs/mixed_patch_content_v1/preflight/original_contact_sheet.png)补充上述编辑图册的原始上下文。

**成对响应候选的提出与排重（历史准备；当前已由下方检验停止）：** 上一轮保留“**正常匹配的成对响应一致性**”作为一次便宜必要性检查的候选，尚未选为CVPR主方向。固定静态匹配query/reference两端，不用GT选位置；分别施加相同的事前局部编辑，比较`u=f(Tq)-f(q)`与`v=f(Tr)-f(r)`。窄问题是：静态外观同样相近时，正确正常对应的变化关系能否区别于错配，并对真实错误提供新增信息？本轮MIXED结果没有验证这个假设，只使“单一来源支配→统一修复”的路线失去当前支持。

[进一步来源与筛选回执](../research/outputs/mixed_patch_content_v1/candidate_screening.json)记录实际版本与阅读范围。[NFAD v1 §4.2](https://arxiv.org/html/2608.29112v1)已用正常干预的特征差估计nuisance子空间；[CSI v2 §2.3](https://arxiv.org/html/2007.08176v2)已对query/参考施加同类变换再聚合匹配；[iDECODe v1](https://arxiv.org/html/2201.02331v1)已有等变性OOD检验。因此“扰动响应”“变换一致性”不是新意，图内正常原型、同部位多参考共识以及泛化activation patching也不能简单重命名。更直接地，`u-v=[f(Tq)-f(Tr)]-[f(q)-f(r)]`只是两视图残差的线性组合；单独提出它的范数没有建立独立方法差异。

若推进，先在按原图分开的normal-only fit/screen内冻结参考、位置、编辑和方向，以保持两端响应边际且匹配静态距离/RGB的shuffle pairing检验**配对身份是否有作用**，同时比较静态距离、同计算量两视图匹配/拼接和两侧单边响应。原正常近邻也不自动等于人工或几何验证的正确同部位对应；shuffle门只能检验定义范围内的配对身份作用。正常错配不能直接当真实异常。若配对被打乱不改变结果，或普通多视图/单边量已解释差异，立即停止该主张；缺少重叠支持则记不可判，不补选有利样本。通过也仅够进入固定、排除本轮9图且明确暴露历史的真实development筛查；GT只进consumer、完整正常分母与normal-only校准保持，不能以合成区分代替检出/定位收益。正式报告比较仍须1/2/4/8shot×3seed和图像/像素输出；上一轮没有运行新资格门或扩大矩阵。

与旧probe的区别是验证固定两端对应关系，不再用单边响应预测synthetic阈值命中。旧probe Stage A在128challenge中仅1个命中，风险AUC无法估计，连续响应额外价值亦未建立；其INCONCLUSIVE_STOP不改判、不调强度重启。当时判断为 **诊断完成；CVPR级新方法差异仍未建立**，并保留该候选待检；其最新执行状态见下方正常数据结果。[收尾回执](../research/outputs/mixed_patch_content_v1/closeout.json)绑定结果、文献、源码与临时副本清理。

**成对响应正常数据资格检查（2026-10-30完成，NO_ADDED_VALUE_ON_NORMAL_PROXY）：** [独立协议](../research/outputs/paired_response_normal_v1/protocol.json)固定六类各8张正常train源图（类内按路径SHA排序），每类4fit/4screen，共24+24原图，作为额外正常诊断数据单独计数，不冒充正式K=8检测器。每图固定4个token位置；原图与90°旋转并固定光度变换的对应视图，在两端分别做局部对比度收缩和局部90°旋转。共48×18=864个视图，已全部独立重编码复核（另864forward）。只读取正常RGB，GT/异常图像不进入本轮。

任务标签仅为**同一源图的已知几何对应**与**同类不同源图的同坐标配对**；后者不是异常，也不保证是不合法的语义正常匹配。实际拟合只使用fit组的正常衍生对应标签，三项固定L2 logistic读数分别用常规同视图距离+两端响应强度+RGB差（Bthin）、再加响应差S（P）、或完整四种跨视图距离（Bfull）。拟合/scaler/单一scalar对照选择都不看screen，禁止选编辑强度或方向。固定读数的区别不能改称新增表征信息：`S=nq+nr+d11+d00-d10-d01`将作为必须精确复核的等价对照。

按原图再按类别汇总正确源配对的相对排序，检验P是否同时超过Bthin、Bfull和fit选定的固定scalar对照；需完整screen提升>2pp、类别block重采样下界>0、两种probe均正向，并通过同静态距离/RGB/单边范数的可比支持检查。保留全部24张screen原图；少于12张具匹配支持或任一类无支持则INCONCLUSIVE_STOP，基线完全饱和则无纠错空间。失败停止当前候选，不调强度补难度；通过也只够进入另一个真实development筛查，不是检测收益或CVPR GO。正常源身份识别可能使用全局上下文，也可能把内容等价的不同正常源当错配，因此它最多是一项必要性代理检查。

[正常数据结果](../research/outputs/paired_response_normal_v1/independent_evaluation/summary.json)、[重新编码审计](../research/outputs/paired_response_normal_v1/independent_evaluation/audit.json)和[独立表级复算](../research/outputs/paired_response_normal_v1/claim_review.json)均通过。48图/864views生产与独立864views最大特征误差0；1536个pair（fit/screen各768）产生1152个正负排序比较（screen576）。三项正常衍生对应head的保存参数分数复算最大误差3.55e-15；没有异常图/掩码读取、backbone更新或异常阈值拟合。

| 正常源身份对应读数 | 24张screen原图的macro排序正确率 |
|---|---:|
| 静态距离 | 95.14% |
| 普通两视图距离 | 95.31% |
| 两端响应范数差 | 75.00% |
| 原始成对响应差S | 87.67% |
| 常规多视图+单边敏感度+RGB差的Bthin | 96.70% |
| 完整跨视图控制Bfull | 96.35% |
| 加入成对响应的P | 96.88% |

**OUR_EXPERIMENT / VERIFIED：当前固定成对候选停止。** P对Bthin只增加0.1736pp，即576个screen比较仅多排对1次（cashew/Normal/186），类别重采样95%区间[0,0.5208]pp；对Bfull增加0.5208pp，区间[0,1.2153]pp，均未通过冻结>2pp且区间下界>0的门。对普通两视图虽增加1.5625pp、区间[0.6944,2.4306]pp，仍不能替代强对照。contrast对Bthin、rotate对Bfull的增益各为0。匹配支持覆盖20/24图、6/6类、82个比较，达到预声明支持门；该子集P对Bthin增益也是0。因此本次有纠错空间且支持足够，失败原因是没有达到额外价值门，**不是样本完全饱和或无覆盖而无法评价**。

S与完整多视图/单边项的重构误差最大1.33e-15，逐项排序完全一致；不同logistic参数化产生的小差异不说明新增表征信息。上述百分比是正常源身份代理任务的排序率，绝不是异常检测准确率、AUROC或漏检修复率；不同正常源可能在语义上同样合法。本结论仅停止这套固定方案，不宣称所有成对方法无用，不翻转分数/扩强度/换站点重试。冻结执行commit`96950e0ccd0d5845e61a9355dc56c016d0af3898`，协议SHA`becf895a6a854ae9707a0b92f200af51356c8571f4dde1b61696651dcb8c1bc6`；原始48份特征NPZ与全部命令/日志在服务器`/data/disk1/home/kgliang033/runs/paired_response_normal_v1_20261030/`。生产/审计核心耗时40.90/30.24秒，共1728forward，峰值allocated显存各约0.109GiB，均为shared执行。首个CPU预检路径保护失败保留，修正只涉及输入/输出目录，未改科学配置。

**换方向后的实际工作：同一实物真实缺陷效应与正常拍摄变化的可辨识性。** 当前从相似度读数改动转向验证证据是否足以区分真实缺陷与采集干扰；这是需要数据资格的新问题，仍为OUR_HYPOTHESIS / UNVERIFIED。若要解释缺陷效应，必须有同一实体的缺陷前后身份、采集条件与未施加缺陷的重复拍摄对照，不能拿另一张正常参考冒充真实前态。[零GPU公开数据资格审计](../research/outputs/paired_response_normal_v1/fallback_screening.json)已检查四个候选来源：VisA全部10821条样本的sample_id只是路径哈希；RobustAD公开22份JSONL共4372行及补充JSON未提供可核验的实体前后映射；ReinAD官方HDF5说明/loader尚未确认该关联；Eyecandies有六光照和部分参数/pose，但缺陷开关映射及sham repeat未知，且为合成数据。当前结果为 **AUDIT_COMPLETE_NO_ELIGIBLE_DATA_VERIFIED**，不等于证明原始采集或未公开元数据不存在。

[RobustAD](https://huggingface.co/datasets/AmazonScience/RobustAD)、[ReinAD](https://huggingface.co/datasets/Tocmac/ReinAD)及[Eyecandies固定版本说明](https://github.com/eyecan-ai/eyecandies/blob/adacefe264cb538c08ccb714dacf33f293e0ad93/docs/download.md)已覆盖邻近配对/鲁棒性问题，不能据此宣称新数据或机制必然新颖。替代方向当前停在所需数据尚未核实；没有启动新的因果实验，也没有CVPR GO。未来若取得资格充分的数据，其用途只能补充报告Part3机制验证，VisA、few-normal参考和图像/像素正式比较仍保留。[收尾回执](../research/outputs/paired_response_normal_v1/closeout.json)统一记录本轮运行、停止、数据审计及临时副本清理；报告与Overleaf未改。

**公开数据跨位置覆盖检查（2026-10-30完成）：** 用户限定现有公开数据，实物采集配对路线继续搁置。[冻结协议](../research/outputs/reference_spatial_cover_v1/protocol.json)使用原710个image×seed记录（510张不同原图；每个K有400异常、310正常），全部逐参考距离SHA核验。实际原聚合为top10 mean，而非先前代数示例的max：比较逐位置取最小参考后聚合，与各参考分别聚合再取最小。后者的参考选择完全不看GT；两者沿用原τK/ηK，零新forward、训练、阈值拟合。单参考不可能更低是代数性质，不能自身充当异常证据。

| 固定阈值诊断（image×seed记录） | K4 | K8 |
|---|---:|---:|
| 单参考约束恢复的异常报警 / 400 | 57 | 69 |
| 同时新增正常报警 / 310 | 57 | 141 |
| 恢复报警且选定参考地图命中GT | 17 | 22 |
| 每个单参考均命中GT、联合地图却不命中 | 9 | 15 |
| 正常图各单参考均有地图报警、联合地图却无 | 6 | 12 |

[逐图表](../research/outputs/reference_spatial_cover_v1/image_metrics.csv)与[分组结果](../research/outputs/reference_spatial_cover_v1/summary.json)保留全部条件。GT-free差值`min_r top10mean(d_r) - top10mean(min_r d_r)`在八组的异常AUROC仅0.1856–0.3165，正常图差值均值全部更高；单参考分数的AUROC在八组全部低于原分数。保留预设正方向，不事后翻转符号、调组合或挑类别。固定原阈值的恢复数不能冒充重新正常校准后的性能；GT any-hit不等于完整定位或缺陷内容因果。candle跨seed复用，汇总记录不是独立样本。

**OUR_EXPERIMENT / VERIFIED：覆盖确实可掩盖部分缺陷地图，但当前限制覆盖/差值读数没有建立新增检测价值，停止该候选。** [另实现复算](../research/outputs/reference_spatial_cover_v1/independent_audit.json)重读710份数组，核验1420行和24项AUROC；它是同一agent的独立代码路径，共享数值库，不是独立人工验收。[决策回执](../research/outputs/reference_spatial_cover_v1/decision.json)含正常分母、表级复算和限制。源码冻结于`8b23e8f`，服务器保留`/data/disk1/home/kgliang033/runs/reference_spatial_cover_v1_20261030`；原缓存不变。复现入口为`probe_spatial_reference_cover.py --protocol ... --bundle ... --out NEW_DIR`及`audit_spatial_reference_cover.py --bundle ... --results ... --output NEW_FILE`，均位于`scripts/research/`，使用原完整cohort bundle与其相对NPZ目录。

**换方向边界：** 不再将“限制参考混用/空间一致性”作为候选方法扩参。[CPR v1摘要](https://arxiv.org/abs/2308.06748)已明确先选全局相似参考、再在相似几何位置检索patch；本轮仅核读该摘要，不冒称全文审读或完全等价。后续回到真实错误表，优先筛选在所有单参考下也缺乏缺陷证据的漏检，区分输入/表征证据不足与阈值问题；这是更换问题入口，尚不是新方法、已验证的新颖方向或CVPR GO。不能借此重启已停止的crop/locality实验。课程仍保持少量正常参考、image+pixel输出及正常校准；本轮仅提供受控失败分析，未改报告、未完成新方法指标矩阵。

**所有单参考仍漏检的检查（2026-10-30）：** [协议](../research/outputs/reference_persistent_miss_v1/protocol.json)在`1e493b5`冻结，复用710条记录/510原图，所有正常图一起检查。图像持续漏检定义为**max**单参考top10 mean≤原τK；局部持续漏检定义为max单参考GT峰值≤原ηK。这与上一轮min单参考（最佳正常解释）的不报警不同。[结果](../research/outputs/reference_persistent_miss_v1/summary.json)及[9940条逐参考表](../research/outputs/reference_persistent_miss_v1/per_reference.csv)公开全部条件，无新forward、训练或阈值拟合。

| 诊断 | K4 | K8 |
|---|---:|---:|
| 所有单参考都不报警的异常 / 400记录 | 1 | 0 |
| 至少一个单参考报警的正常 / 310记录 | 254 | 303 |
| 所有单参考均不命中GT的异常记录 / 不同原图 | 51 / 41 | 28 / 20 |
| 上述局部漏检中，最有利参考的GT峰值可超过95%正常全图峰值 | 0 | 0 |
| 降至GT峰值刚下方时，最有利参考的正常地图报警比例：最小 / 中位 | 10% / 54% | 22% / 94.17% |

唯一图像持续漏检为cashew/Anomaly/063、s29、K4：即便事后选最有利参考，图像降阈值仍需30%正常报警（原union需50%）；GT峰值降阈值需44%正常地图报警。其GT峰值超过同图99.9985%的非GT像素，1个GT支持token仍被foreground保留。因此不应把它写成“表征完全没有响应”。图内峰值也可能来自平滑或正常变化，不能反向证明缺陷语义已被编码。[全部局部漏检明细](../research/outputs/reference_persistent_miss_v1/local_miss_diagnosis.json)无GT支持被全部foreground去除的案例；两K均各1条部分去除，未排除局部过滤和平滑效应。

正常成本以同class/seed/reference的正常图为对照，正常query排除自身；对等值使用≥，对应阈值刚低于目标值。5%只是事前描述性旗标，未据此拟合或部署阈值。GT区域峰值对正常全图峰值是保守、面积不匹配的检查；事后选最有利参考有选择乐观性；这些限制禁止将本轮解释为“所有合法局部阈值均不可能有效”。连续分数与位置证据可查，但仅凭距离不能识别backbone是否丢失了缺陷信息。

**结论：当前距离读出存在正常/异常重叠；未建立纯阈值修复，也未证明表征失效。** 广泛的“所有参考都看不见”的图像级前提不成立；max参考报警会同时放大正常误报，不作为方法。停止沿这个前提扩展筛参或降低阈值，转入新问题筛选；尚未选定下一条有依据的新方法，不把换名称视为换方向。[阈值认证近邻v1摘要](https://arxiv.org/abs/2610.00236)已有few-shot正常证据量与可靠性边界研究，泛泛重新校准不足以构成新颖性。

[另实现审核](../research/outputs/reference_persistent_miss_v1/independent_audit.json)核对原数组分数、地图、GT统计与全部正常成本；同agent独立代码路径，共享数值库，非人工验收。native GT支持计数未另实现复核，不能作为主因定论。[决策回执](../research/outputs/reference_persistent_miss_v1/decision.json)绑定解释边界。复现：`scripts/research/probe_persistent_reference_misses.py --bundle FULL_BUNDLE --protocol PROTOCOL --out NEW_DIR`；审核：`scripts/research/audit_persistent_reference_misses.py --bundle FULL_BUNDLE --results RESULTS --output NEW_FILE`。完整bundle需原NPZ相对目录；服务器运行证据保留于`/data/disk1/home/kgliang033/runs/reference_persistent_miss_v1_20261030`。课程报告保持不变，本轮是受控失败诊断，不能替代正式方法与指标矩阵。

**跨模型互补重新核查（2026-10-31，非新融合实验）：** 经重新查阅D039与D040，上一轮建议的“先看AC–AD互补、再试均值/最大值控制”已有直接历史实验，不能作为新方向重启。[本轮回执](../research/outputs/crossmodel_error_recheck_v1/results/receipt.json)从原P1/P2冻结预测重放common448、六类960原图（600异常/360正常），匹配类别、标签、路径，核验score>threshold决策；保留全部逐图pair与逐类交叉表。两模型输入同448 RGB、归一化各自不同；AC是外部MVTec prompt监督的target-zero-shot，AD为K4、三个reference seed；阈值分别来自既有目标正常校准。不是同监督预算或同计算成本，三个seed也不增加独立测试图像数。

| AD seed | 仅AC检出异常 | 仅AD检出异常 | 两者均漏 | 仅AC误报正常 | 仅AD误报正常 | 两者均误报 |
|---|---:|---:|---:|---:|---:|---:|
| 17 | 25 | 161 | 57 | 16 | 20 | 4 |
| 29 | 53 | 122 | 96 | 17 | 20 | 3 |
| 43 | 34 | 145 | 73 | 18 | 23 | 2 |

[交叉表](../research/outputs/crossmodel_error_recheck_v1/results/cross_table.csv)中的OR仅为原二元决策并集的算术：相对AD救回25/53/34个异常，同时新增16/17/18个正常误报；对应FP从24/23/25变为40/40/43。它不是重新正常校准后的融合方法或可部署性能主张。脚本`recheck_crossmodel_errors.py --root ROOT --out NEW_DIR`核对2880条pair，并以独立集合运算复核Counter交叉统计；同agent核验，不是新模型推理或原pixel地图重算。

旧[D040结论](../research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md)与[完成回执](../research/outputs/course_p3_crossmodel_v1/completion_receipt.json)本轮重新读取：17个正常划分、13臂、三seed均已评价；E-mean相对AD-P净减少56次FN/12次FP，但类别FPR保护失败、稳健性仅6/16；E-soft净减少5次FN，稳健性1/16，额外价值未建立。其P读出不同于本轮原始P1/P2头，不能混用数值。旧原始地图本轮未重读，不能把历史地图审计改称本轮复现。

**决策：互补存在，但它不是新发现，通用融合路线不重启。** 目前缺的是具有正常数据依据、可推理且超越强简单对照的可靠选择信号；尚未识别这样的信号，不建立新候选或CVPR GO。应纠正先前将这条路线作为下一新入口的建议。报告对比与失败分析可引用该结果；不修改报告、不启动训练、GPU或参数搜索。

**路线总审计（2026-10-31；范围为本分支已索引结果，不声称穷尽领域）：** 以下综合既有结果入口及本轮公开来源检索，不新增模型实验。历史失败仅约束已测试实现和协议，不能推及整个方法家族。

| 已尝试路线 | 停止依据 | 被排除的主张 / 仍未排除 |
|---|---|---|
| 参考身份、token过滤 | 局部作用成立，GT-free信号不胜d1 | 排除当前过滤信号；不排除所有局部检索方法 |
| 混合patch内容、成对响应 | 来源主导不稳定；正常代理仅+0.1736pp | 排除固定成对读数；不证明真实物理因果不存在 |
| 跨位置参考一致性 | 八组AUROC下降，K8新增141正常报警 | 排除当前单参考约束/gap；不排除所有结构建模 |
| 所有参考不可见、单纯降阈值 | 图像持续漏检仅1/0，局部峰值与正常重叠 | 不支持普遍不可见前提；backbone信息是否缺失仍不可判 |
| AC–AD融合、图像/像素门控 | D040稳定性/类别保护失败；AND损失真实检出 | 排除已测融合和门控；可靠选择信号未找到 |
| crop、局部注意力、ContextNormal | 检出/定位保护失败或决策零变化 | 排除具体版本；不推及所有高分辨率方法 |
| 正常子空间、校准、热点修正 | 保护门失败或条件间收益相反 | 排除原候选；不是校准理论不存在价值 |

| 剩余问题 | 已有证据 | 目前缺口与最小检查 |
|---|---|---|
| 原始标签与地图离散化是否影响“小缺陷失败”判断 | E8：2078组件中364在448 nearest后消失 | 这是标签消失不是RGB丢失；需核查现有native组件敏感性结果是否已完整解释，禁止先称新benchmark |
| 图像检出与具体缺陷证据脱节 | E3含small的TP有644次无small-hit；E5中244组件raw命中不变 | 已有评价契约但无新判别量；需正常热点对照，不能直接用GT选择区域作方法 |
| 多模型共同低响应的异质原因 | E1共同FN28/600 | 不能把不同尺度/对比度/阈值失败合并；缺少可归因的干预证据，暂不训练adapter |

| 候选筛选项（均未晋级方法） | 最近来源与重叠 | 若继续所需区别 / 停止条件 |
|---|---|---|
| A 原生缺陷组件的评价稳定性 | 本项目已有原始组件敏感性；[chance-corrected spatial evaluation](https://arxiv.org/abs/2608.15090)已有空间评价研究（本轮检索摘要） | 只有发现现有指标无法解释且跨公开数据稳定的模型排序改变，才值得研究；若仅复述标签栅格化则停止。当前仅允许先审旧结果 |
| B 图像报警的区域证据约束 | 本项目门控/融合已失败；可靠决策是既有评价要求 | 缺少GT-free新信号；暂不立项，不重启AND/OR |
| C 弱缺陷表示的局部保持 | DCP-SFR已覆盖缺陷线索保持；[RadioCore](https://openaccess.thecvf.com/content/CVPR2026W/VISION26/html/Ali_RadioCore_Few-Shot_Industrial_Anomaly_Segmentation_with_Multi-Scale_Radio_ViT_Features_CVPRW_2026_paper.html)已有多尺度基础特征bank（CVPR workshop，非主会；本轮摘要） | 缺少独立于旧crop/locality的新机制证据；换backbone或加多尺度不算差异，暂不立项 |

本轮决策：**0个候选满足新颖性与方法依据双重准入；不运行新方法实验。** A只保留为下一项低成本文献/旧证据资格核对，不是选定CVPR方向；B/C暂不立项。来源阅读深度为摘要级筛查，加上本仓库已存来源审计，不是系统综述或全文排重完成。报告约束保持正常参考、image+pixel评价与正常校准；这些审计不替代Part3实现要求。下一步先核清已有native组件敏感性是否已回答A，再决定保留或排除，不因为需要凑三个方向而启动实验。

**原生组件资格复核（2026-10-31）：** [保存表复核](../research/outputs/native_component_recheck_v1/receipt.json)确认旧`original_component_sensitivity.csv.gz`已有60262条记录，即29配置×2078原生组件；所有配置组件身份集合完全一致，coverage>0与any-hit一致。600原图的mask审计合计364组件在nearest448消失，与旧报告一致。故“保留原始组件评价”已被项目覆盖，不能作为新贡献。旧表并不单独证明仅由标签栅格化导致的模型排名变化；本轮未解码原图/GT/map，也未运行反事实排名实验。**候选A作为当前新方向停止，未建立CVPR GO。** 若未来研究评价偏差，须先提出超出现有组件敏感性、具有实际结论影响的具体假设；不自动扩大实验。

**评价排序继续核查（2026-10-31）：** [CPU保存表重算](../research/outputs/native_component_recheck_v1/ranking/receipt.json)固定全部16个common448配置、既有阈值，将所有面积组按组件数汇总到类，再对六类等权平均；不择优选模型对。120对比较中，raw组件any-hit召回3对严格翻转，平均覆盖率4对翻转。召回翻转均为AD不同K/seed；召回前三保持AD-K8/s17、AD-K4/s17、AC。覆盖率唯一跨模型翻转为AC−AD-K4/s17：nearest448为−1.3020pp，原生口径为+0.0684pp。未做显著性检验，不能把很小差距写成可靠优劣。

评价源码`evaluate.py`显示原生口径同时将448地图用INTER_LINEAR放大到原GT尺寸；原生组件和448二值组件也有分裂/合并、分母差异。因此本轮发现是**整套评价口径敏感性**，不是仅标签栅格化的因果效应，也不是PixelAP/AUPRO排名。原生侧从60262条组件记录独立重聚合通过；448侧仅复用聚合表，未重解码地图/GT。每配置360正常图的原448报警数和阳性面积一起保存；改GT本身不改变它们，但本轮没有计算放大后的正常面积或重新校准。

这填补了“旧表是否出现排序变化”的缺口：答案是有少量、主要同模型配置之间的变化。尚未建立跨数据稳定结论或新颖性；不晋级候选A。严格标签单因素实验需要固定同一地图采样网格、原生组件身份及面积权重，将组件丢失与地图插值分别干预，并对正常图记录对应采样效应；当前保存聚合表不能完成该识别，未假称已完成。复现入口：`scripts/research/audit_component_ranking.py --root REPO --out NEW_FILE`，零模型forward。

**合成异常效用选择资格筛查（2026-10-31）：** [回执](../research/outputs/synthetic_utility_screen_v1/qualification.json)记录公开数据及直接近邻。找到[visualanom/mirage_mvtec_visa](https://huggingface.co/datasets/visualanom/mirage_mvtec_visa)，API返回公开、非gated及revision `36ae5cd6f868c81c960b29ffc2e753b30d03901a`；页面没有dataset card，README请求404。作者关联、许可、源正常图ID与生成器身份仍未核实；不将网页27k行当27k配对样本。完整数据未下载，第二次元数据读取SSL失败，未声称保存原始API快照。

[EAP v1 §5.2/局限](https://arxiv.org/html/2405.13699)已有辅助异常质量排序、训练选样和prompt选择；[QARAD](https://ojs.aaai.org/index.php/AAAI/article/view/38592)已有图文质量加权；[SWSA v3](https://arxiv.org/abs/2310.10461)已有合成验证选模型。因此上一轮泛称“选有用合成缺陷”并非新空白。EAP报告Tile真实异常落入低密度区而被低估，支持进一步考察“质量筛选会否误删稀有但有用缺陷”，但作者已指出该局限；问题存在不等于解决方案新颖。跨生成器迁移仍只是待证假设，不能以未读到实验断言其无人研究。

**当前不进入训练。** 若继续，先绑定许可、source-normal、mask和generator，源图按组分离并核查与正常校准/测试的重叠；无法追溯时不得简称纯K-shot或声称无泄漏。最小对照需random、全部样本、QARAD式质量、EAP及简单多样性；同训练步数、正常源图数和合成数分别控制。真实目标异常只在封存后评价，不能选比例/阈值；跨生成器与缺陷类型分层尚未有合格数据，预算和执行协议未冻结。课程允许有依据的合成监督改进，但须披露辅助监督并保留正式image/pixel矩阵。状态为QUALIFICATION_INCOMPLETE，不是方法失败或CVPR GO。

**合成数据溯源与近邻协议补查（2026-10-31）：** [源图交叉核对](../research/outputs/synthetic_utility_screen_v1/source_overlap.json)成功读取固定revision的6000条VisA生成日志（12类各500，3416不同源路径），保存CSV SHA。六类3000记录中1877来自课程train、340来自validation、521来自calibration、262来自test；后两项分别285/157不同正常源图。此为路径身份核对，未验证图像payload或mask；references为嵌套字典，未在本轮简单list角色统计中审计。**不得将全量合成池直接加入既有训练并继续称测试/校准独立。** 后续须源图整组排除，K-shot预算按源图而非合成图计；1877也不是自动合格K-shot训练池。

[MIRAGE v1](https://arxiv.org/html/2603.13507)脚注2已确认作者链接至该HF仓库，作者关联由UNVERIFIED推进为VERIFIED。论文指定Gemini2.5FlashImage，但CSV无逐条generator列；无法据此构造跨生成器测试。dataset-specific许可仍未确认，论文CC-BY不自动等于数据许可。CLIP选择CSV读取SSL失败保留在[探测记录](../research/outputs/synthetic_utility_screen_v1/tracking_probe.json)。未下载完整图像数据、未付费生成。

[协议对照](../research/outputs/synthetic_utility_screen_v1/protocol_comparison.json)：EAP v1 §5.1主质量评价将真实异常按10%训练、40%辅助、50%测试分配，不能当无目标异常标签方法的同条件基线；正式TMLR PDF遇访问验证，本轮明确仅读v1。QARAD v1 §3.3/4.1/4.4用每张正常图6个MaPhC2F mask、Qwen2.5VL32B提示、Infinity8B编辑、RealNet训练；软权重保留多样性已是其设计，不是我们的新差异。MIRAGE §5.3已有全量与CLIP过滤训练比较。因此当前合理收窄为**源图预算受控、目标异常零标签的合成选样验证**；稀有有用缺陷保护仍需实证，既未被否定，也未获CVPR准入。先补合法数据清单与排除清单，再冻结预算；不跑受污染矩阵。

复算身份控制时使用下列命令，输出必须为新目录；[旋转几何回归测试](../tests/test_reference_rotation_geometry.py)不读取真实图像或运行模型：

```sh
python scripts/research/intervene_reference_identity.py --bundle runs/reference_expansion_attribution_v1/case_bundle.json --protocol research/outputs/reference_identity_intervention_v1/protocol.json --out /tmp/reference-identity-replay
python scripts/research/audit_reference_identity.py --root . --bundle runs/reference_expansion_attribution_v1/case_bundle.json --protocol research/outputs/reference_identity_intervention_v1/protocol.json --results research/outputs/reference_identity_intervention_v1/results --output /tmp/reference-identity-audit.json
python -m pytest -q -p no:cacheprovider tests/test_reference_rotation_geometry.py
```

复算本轮问题表（输出须为不存在的新文件）：

```sh
python3 scripts/research/audit_real_errors.py --root . --output /tmp/real_error_replay.json
```

该脚本重放全部27,840条P1/P2决策、2,880对K4→8判断及HF11,520条记录，保存来源哈希和精确ID。它不拟合新阈值、不训练、不访问新测试集。历史NO_GO、不完整probe、已撤回部件代理及最近的photometric/composition停止结论均不因新问题表重启或改判；见本线程[PR33](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/33)、[PR34](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/34)的独立封存结果。

空间归因的可复用入口为[重建器](../scripts/research/reconstruct_reference_expansion.py)、[分析器](../scripts/research/analyze_reference_expansion.py)、[独立数组审核器](../scripts/research/audit_reference_expansion.py)及[数值边界检查器](../scripts/research/audit_reference_expansion_boundaries.py)。重建源码/协议冻结在`9c865476`；补充检查独立保存，不回写原分析。服务器run根、运行环境及预算见[launch](../research/outputs/reference_expansion_attribution_v1/launch.json)，原source、features、cases及日志继续保留；Git仅保存紧凑结果、图册与哈希，不含161MB的case缓存及特征数组。本地复算须有`runs/reference_expansion_attribution_v1/cases/`与同目录bundle，不能只拿Git中的bundle独立运行；分析和审核均拒绝覆盖已有输出。

```sh
python scripts/research/analyze_reference_expansion.py --bundle runs/reference_expansion_attribution_v1/case_bundle.json --out /tmp/reference-expansion-replay
python scripts/research/audit_reference_expansion.py --root . --bundle runs/reference_expansion_attribution_v1/case_bundle.json --analysis-dir research/outputs/reference_expansion_attribution_v1/analysis --protocol research/outputs/reference_expansion_attribution_v1/protocol.json --output /tmp/reference-expansion-audit.json
python scripts/research/audit_reference_expansion_boundaries.py --bundle runs/reference_expansion_attribution_v1/case_bundle.json --analysis-csv research/outputs/reference_expansion_attribution_v1/analysis/case_metrics.csv --out /tmp/reference-expansion-boundaries
```

**源图预算准入核查（2026-10-31，CPU，未训练）：** [逐源图排除与72组预算清单](../research/outputs/synthetic_utility_screen_v1/source_budget_audit.json)依据同SHA生成日志，整组排除validation/calibration/test来源的1123条记录，1877条仅属于额外normal训练池，不能自动计入K-shot。六类×3seed分别在K1/2/4/8有9/5/1/0组无合成样本；每组可用记录范围为0–4、0–7、0–7、1–12。逐行反向join独立复算72/72一致；按现有reference严格交集，该池不能直接支撑完整筛选比较，不以改seed、补训练源图或借校准图消除空组。此为数据可行性失败，不是选择方法效果NO_GO。暂停该固定池上的完整K-shot训练比较；如另设extra-normal辅助监督实验，须显式另立范围并披露全部源图，不能冒称原预算。

[掩码文件元数据审计](../research/outputs/synthetic_utility_screen_v1/mask_metadata_audit.json)保存固定revision的目录路径、响应哈希与网络失败/恢复记录；只检查文件名对应，不代表内容、尺寸或掩码正确。作者旧仓库已迁至[AMCO-UniPD/MIRAGE](https://github.com/AMCO-UniPD/MIRAGE)。当前`binarize_heatmaps.py`的`collect_samples`从生成数据目录`masks_modify_total`读取GT；`calibrate_thresholds`按object/prompt计算GT最佳F1阈值均值，无GT时回退Otsu。**代码路径不是已发布掩码的生产回执，也不是使用真实测试异常标签的证据。** 具体发布流程、辅助标注预算、dataset许可仍UNVERIFIED。未下载图像payload或启动模型，不将文件名配对写成数据资格全部通过。

**持续选题筛查（2026-11-01）：** 用户授权持续查找并先验证，直到有证据支撑的候选；目标尚未达成，不将检索无同名论文视为创新成立。下一候选暂收窄为“正常扰动与真实缺陷的跨深度匹配变化是否具有可迁移的区别”，仅为OUR_HYPOTHESIS。E1/E4提供真实漏检及正常热点入口，但不证明跨深度机制。先做原始来源排重与资产资格，再冻结无GT选择信号；比较各单层、等权/最大融合、拼接特征近邻和正常拟合联合统计，避免将普通多层融合改名。若只得到浅层更好、调阈值效果或toy区分，不晋级。

本轮已排除宽泛“全局运输分配补足patch近邻”作为新方向：[UniVAD v2](https://arxiv.org/abs/2606.29714v1)，2026-06-29，摘要已直接描述OTRM及自适应检索/关系融合，尚未全文复现。跨层方向同样不得宣称首次保留早期缺陷线索：DCP-SFR（CVPR2026正式摘要，当前正文访问403）已直接覆盖cue fading及早期增强；[UniADet官方README](https://github.com/gaobb/UniADet)已描述分层cls/seg权重，当前README注明源码/权重待接收后公开；[HKT](https://pmc.ncbi.nlm.nih.gov/articles/PMC12027715/)已覆盖跨层知识迁移。以上证据支持排除宽泛命题，不自动否定尚未定义的所有跨层机制。

资产检查：`run_locality_intervention.py`的encode保存3/6/9/12层中心向量，但全图四层张量仅用于临时parity，未写入npz；该批128输入是8个正常源图及人工stripe/checker/context编辑，不能当真实缺陷验证。旧late2/isolated实验保持停止，不重启。下一步需核查真实FP/FN的现有多层资产及DCP-SFR/UniADet完整协议；若资产不足，先冻结有上限的提取矩阵与正常对照，不能将重新推理说成缓存复算。当前未新增forward/训练，候选未获得实验支持。

**跨工作区补查纠正（2026-11-01）：** 上段跨深度候选的资格判断现由[跨工作区核查回执](../research/outputs/crossworktree_direction_audit_v1/receipt.json)更新：`probe-transfer`提交`4db8917317f012dfd59d65e791c76e034bf80c20`中的`research/outputs/residual_failure_audit_v1/crosslayer/`已完整运行非对称deep→mid、独立mean、concat及反向/shuffle对照，原冻结`cf73f3d`、852forward。当前重新核验assessment绑定12文件、远端3份结果哈希一致，并从54组指标重算：候选对mean/concat的macro PixelAP差−0.0047178/−0.1304676pp，旧结论NO_ADDITIONAL_VALUE_ESTABLISHED保持。simple mean较deep的AUPRO@.05 +3.1168pp是已知互补线索，不是新方法；不能以加入层或权重搜索重启已停止配方。当前未重跑模型或原生评价。已存在真实双层资产，先前仅凭locality toy缓存推断真实资产未知的状态至此更新。

定向原文排重补充：[ProCon v1](https://arxiv.org/html/2607.04894v1)方法明确软投影、bank中位数和depth均值，并报告浅层负结果；[UniADet v1 §3.2–3.4](https://arxiv.org/html/2601.05552v1)含分任务/层权重及逐层1NN均值；[CostFilter-AD官方摘要](https://proceedings.mlr.press/v267/zhang25e.html)明确跨层cost volume filtering。宽泛跨层互补不能立项。下一项选题前需覆盖其他活动worktree的已结束残差/区域检验/光照校正路线，避免只查当前分支重复实验；原事实以固定提交与回执为准，不合并或修改他人工作树。持续目标ACTIVE，尚未找到通过实验及近邻排重的候选。

**旋转响应联合分布CPU筛查（2026-11-01）：** 补查一级输出目录得到108份不同历史协议（含版本/数据准备，不等于108方法；加入本轮后109），[跨工作区索引](../research/outputs/crossworktree_direction_audit_v1/protocol_index.json)按SHA去重且保留位置。`probe-transfer/local_view_fusion_v1`已有四视图均值/max/median、全局/局部协方差加权及置换对照，局部权重无稳定新增价值；不重跑。另发现`defect-composition`已完成原生缺陷共存CPU实验并停止，亦不再作为新机会。

本轮单独检验“响应向量的正常联合离群性”，不同于协方差加权平均；[协议](../research/outputs/rotation_response_screen_v1/protocol.json)于`6e8ab38`、评分前冻结。复用cashew/pcb1各16fit/16cal/24正常query/24异常query，K4×3seed，160份缓存逐一校验；零forward/训练/RGB或mask解码。每视图固定全grid top1%均值，四维normal-fit Mahalanobis采用固定50%对角收缩；均值、最大值、std、对角及去均值contrast作为控制。所有图为已曝光development；额外fit/cal预算独立披露。并非原baseline完整复现或像素定位实验。

[结果及复核](../research/outputs/rotation_response_screen_v1/assessment.json)：joint的macro image AUROC86.343%、FP7/FN61；score_mean92.535%、FP6/FN54；map_mean92.650%、FP5/FN53；joint_diag87.124%、FP9/FN55。去均值contrast仅65.278%，std59.433%。同源三seed绑定，共96独立路径、288重复判断，不能把288当独立样本。joint在两类均低于score_mean，且FP/FN同时较差，未过事前强对照门；固定配方STOP，不调收缩/分数/层/阈值。48组结果共144项AUROC/FP/FN用独立秩和公式复算，源/协议SHA通过；未独立重算原始缓存提取或协方差fit。此为新的负结果，不证明所有旋转响应研究无效。持续目标仍ACTIVE，未获得CVPR候选支持。

### 3.6 历史首轮问题：裁块机制

**RQ1：few-shot 工业异常检测中，局部裁块的检出收益来自更多空间细节、改变的匹配上下文/坐标，还是分数读出与校准？为什么这些收益在位移后可能伴随误报和边缘定位损失？**

这是 `OUR_HYPOTHESIS / UNVERIFIED` 的研究问题，不是预设算法。第一步区分机制与工程操作点；只有在强简单对照后仍存在明确问题，才设计最小干预。

已有 `OUR_EXPERIMENT` 的线索集中在[裁块结果 §1](../research/outputs/p3_crop_boundary_v1/README.md#1-先理解结果与局限)：

- 六类×三seed×四条件的既有报告中，AD-P→HiFusion 的 macro Recall 为79.319→87.389%，FPR为5.972→9.611%。检出收益伴随误报代价。
- 测试标签参与的5% FPR上限诊断中，LoFusion Recall为87.861%，HiFusion为87.764%；不能据此主张高频细节解释了全部收益。**上限相同不等于实际FPR相同**，也不证明两者统计等价或低细节普遍更好。
- B1边界接管的完整评价未通过既定门槛；B2正常development几何结果不能替代真实正常coverage、移动crop检测或独立确认。

上述数字来自同一已暴露development cohort。测试标签下的ROC诊断只用于分析可分性；不能把其阈值用于部署，也不能与normal-only固定阈值结果混成同一成绩。

## 4. 最接近工作：初步重叠检查

文献表按2026-10-24核查的原始来源填写；条目属于 `AUTHOR_RESULT / VERIFIED（来源支持）`，不代表独立实验复现。原文节选与全文精读分开；arXiv方法版本未逐项对照会议最终版。此次定向核查不修改早期冻结文献台账，也不是完整novelty search。

| 工作 / 发表状态 | 原始来源与实际阅读范围 | 对本问题的约束 | 复现与信息预算边界 |
|---|---|---|---|
| DCP-SFR：Defect Cue-Preserved Structural Feature Refinement for Few-Shot Anomaly Detection / CVPR 2026 main | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Defect_Cue-Preserved_Structural_Feature_Refinement_for_Few-Shot_Anomaly_Detection_CVPR_2026_paper.html)，正式条目与摘要；方法未读 | defect cue fading、cue amplification、结构/边界细化已被提出；“保留细微缺陷”不是空白 | 本轮未确认官方代码、权重或训练权限；不等于代码不存在，不据摘要排除其他重叠 |
| RAID：Retrieval-Augmented Anomaly Detection / CVPR 2026 main | [CVF](https://openaccess.thecvf.com/content/CVPR2026/html/Cai_RAID_Retrieval-Augmented_Anomaly_Detection_CVPR_2026_paper.html)；[arXiv v1](https://arxiv.org/html/2602.19611v1) §3.2–3.5及§4.4检索消融 | 层级检索缩小匹配集合，query和prototype引导cost过滤；局部匹配范围变化必须与它区分 | §3.5使用合成异常及mask训练，不能归为training-free；[官方代码](https://github.com/Mingxiu-Cai/RAID)可访问但未固定commit/安装/运行 |
| CostFilter-AD：Enhancing Anomaly Detection through Matching Cost Filtering / ICML 2025 | [PMLR](https://proceedings.mlr.press/v267/zhang25e.html)；[arXiv v4](https://arxiv.org/html/2505.01476v4) §3.1–3.5、§4.5 | query–normal全空间cost volume、引导过滤和baseline融合已有先例；§4.5的细节不足限制不能证明我们crop收益的原因 | filter使用合成异常监督；加权融合不是FPR校准保证；[官方代码](https://github.com/ZHE-SAPI/CostFilter-AD)未跑通或核对权重 |
| ReMP-AD：Retrieval-enhanced Multi-modal Prompt Fusion / ICCV 2025 main | [CVF](https://openaccess.thecvf.com/content/ICCV2025/html/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.html)；[原PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf) §3.1/3.3、Fig.2/Algorithm1的搜索文本节选，未完整阅览或核看原图 | query/reference权重、prototype retrieval与region特征融合覆盖参考去噪和局部对比；不能把权重解释为概率校准 | [作者代码](https://github.com/cshcma/ReMP-AD)可访问；投影权重、训练数据和同条件复现未核验 |
| UniVAD：A Training-free Unified Model / CVPR 2025 main | [CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Gu_UniVAD_A_Training-free_Unified_Model_for_Few-shot_Visual_Anomaly_Detection_CVPR_2025_paper.html)；[arXiv v1](https://arxiv.org/html/2412.03342v1)摘要及§3.3 CAPM | component约束改变可参与匹配的reference patches，适合作为局部匹配范围的近邻对照；component不等于固定crop | [官方代码](https://github.com/FantasticGNU/UniVAD)未运行；分割依赖、模型成本、分辨率与支持预算待对齐 |
| UniVAD v2：Support-Conditioned Boundary Construction / arXiv预印本，未确认录用 | [版本记录](https://arxiv.org/abs/2606.29714)，首次提交2026-06-29；[v1全文](https://arxiv.org/html/2606.29714v1) §III-A/B、III-C开头、III-F、V，未读完OTRM推导 | retrieval与OT关系建模、episode-conditioned融合、可选abnormal support改变boundary；这些宽泛概念已有重叠 | §III-F包含正常/异常patch训练；1N-shot推理不等于normal-only训练，1N+1A不与normal-only target混比；v2代码/权重未确认，不能借v1代码证明可复现 |

### 4.1 校准与分布变化的补充核查

以下6项补充核查的版本、实际阅读范围、假设与访问限制保存在[来源记录](../research/outputs/cvpr_feasibility_v1/calibration_literature_sources.json)。未运行作者实现；IEEE一项来自原始网站的搜索索引节选，全文直接请求返回418，不将其列为全文精读。

| 工作 / 状态 | 原始来源与阅读范围 | 与当前问题的重叠及权限区别 |
|---|---|---|
| Distribution-free false-alarm calibration and chance-corrected spatial evaluation for industrial anomaly detection / arXiv预印本 | [v1，2026-08-15](https://arxiv.org/html/2608.15090v1)，§3.1–3.5、§4.5/Table6 | 已研究normal-only order-statistic阈值、有限样本规划及paired-minus-crossed空间评价。评分流程先固定，校准normal需iid且与未来normal同分布；§3.4明确不覆盖domain shift或batch dependence |
| Testing for outliers with conformal p-values / Annals of Statistics 2023 | [正式发表](https://doi.org/10.1214/22-AOS2244)，阅读[arXiv v3](https://arxiv.org/html/2104.08279v3) §1.1–1.2、§2开头、§3定义/调整节选 | 区分marginal与calibration-conditional validity，讨论共享校准导致的依赖；FDR控制不能改写成逐图FPR保证 |
| Conformal Prediction Under Covariate Shift / NeurIPS2019 | [正式页面](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html)，阅读[arXiv v3](https://arxiv.org/html/1904.06019v3) §2–2.1、Corollary1、§2.2开头 | 加权校准已有理论；精确保证依赖真实density ratio、支持条件及不变的P(Y\|X)。估计权重需要额外target数据，不能自动继承oracle保证；原文主要是预测集合 |
| Conformal prediction beyond exchangeability / Annals of Statistics2023 | [正式PDF](https://projecteuclid.org/journals/annals-of-statistics/volume-51/issue-2/Conformal-prediction-beyond-exchangeability/10.1214/23-AOS2276.pdf)，阅读[arXiv v5](https://arxiv.org/html/2202.13415v5) §1.1–1.2、§4.5节选 | coverage损失依赖交换前后分布差异；不能解释为任意未知shift下仍保持原FPR |
| RoDA / arXiv预印本，未确认录用 | [v1，2025-03-19](https://arxiv.org/html/2503.14910v1)，§3.1–3.4、Algorithm1、§4.4/Table5 | memory-based AD的分布对齐已有工作；默认20% target用于无标签适配，80%用于评价。不同于当前无target adaptation预算，也没有冻结报警阈值的FPR保证 |
| Beyond Benchmark Scores: An Analysis of Resolution, Spatial Structure, Illumination, and Seed Sensitivity in Training-Free Industrial Anomaly Localization on MVTec AD 2 / IEEE Access2026 | [IEEE原始记录](https://ieeexplore.ieee.org/abstract/document/11701006/)，DOI 10.1109/ACCESS.2026.3735579；摘要、§III-I/J/K及结果A/B的索引节选 | 已分开考察固定表征、分辨率/空间结构、聚合、normal-only校准与光照；不声称illumination shift下coverage保证。与宽泛机制诊断设计高度重叠，具体Hi/Lo控制差异仍需完整原文核查 |

**当前不主张的新颖性：** normal-only阈值、降低alpha、分开报告排序与报警、加权适配或分辨率消融。暂将问题收窄为：**在冻结normal-only校准、禁止target adaptation的条件下，crop的上下文/坐标/匹配改变，能否改善排序并减少正常扰动导致的报警变化，同时保持缺陷召回？** 这是 `OUR_HYPOTHESIS / UNVERIFIED`，不是已认证的gap。既有Hi/Lo现象是起点，仍须通过近邻工作、同信息/同预算控制和独立确认。

术语分开使用：nuisance invariance检查配对扰动前后的分数/地图；ranking检查AUROC/AP；alarm-threshold calibration确定正常误报预算下的阈值；probability calibration才涉及缺陷概率。仅正常样本不能直接识别未知异常发生率及分布，conformal p-value不是缺陷概率。

进一步核对[IEEE原始索引正文](https://xplorestaging.ieee.org/document/11701006/)后，重叠还包括§IV-B的448-pixel crop/224-stride twofold tiling、§III-D/VI-C的位置匹配与固定96-reference的radius-one诊断，以及聚合/阈值、光照和seed控制。因此，切块或位置候选约束本身不能作为差异。Crossref提供的正式PDF也返回418，网页正文未成功载入；实际阅读仍是分散索引正文，未看PDF图表，Hi/Lo等控制的缺席尚未确认。获取尝试、已读范围和未知项见[近邻复核记录](../research/outputs/cvpr_feasibility_v1/nearest_work_review.json)。

## 5. 竞争解释与最小对照

三类解释可以同时存在。“机制未得到支持”和“简单方法已经足够、无需复杂新方法”是不同结论。

| 假设 | 可判定的预测 | 关键对照 | 反证与研究边界 |
|---|---|---|---|
| H-detail：新增输入细节主导收益 | 在相同位置/几何/读出/预算下，高细节crop应持续优于低细节crop，尤其是预先定义的小区域 | 同位置Hi/Lo；保留whole、AD-P、既有多尺度A；另检查同预算全图高分辨率对照的可行性 | Hi/Lo在关键条件无可靠差异时，细节主导解释缺乏支持，但单一均值相近不证明等效。全图高分辨率复现收益可能支持细节解释，只削弱crop机制的必要性 |
| H-context：局部上下文/坐标改变影响检索 | 控制细节后，预声明的坐标/上下文干预仍产生可重复的对应质量与错误位置变化 | 同细节下fixed/moving配对，之后按需扩Hi/Lo；固定reference、视图/算力与读出，记录采样、可见范围、padding及回退 | 预测的上下文/坐标效应无法稳定复现时，收窄该机制；若收益仅由额外视图/算力解释，撤销独立坐标机制主张。低细节也有效并不反驳context |
| H-calibration：排序收益难以转为固定阈值收益 | 在冻结预测上，排序/ROC与normal-only固定阈值的结论分离，正常分数随扰动发生漂移 | 固定score，比较既有排序诊断和原clean-normal校准；记录逐条件FPR、Recall和阈值，独立保留读出对照 | 排序退化说明不能用单一阈值解释全部错误，但不排除同时存在校准问题。强简单校准若解决差距，则支持校准解释并削弱复杂新方法的必要性 |

### 5.1 本轮 CPU 分析范围

仅复算已记录的whole/Hi/Lo/AD-P逐图分数及既有5% cap、clean50 2%校准诊断；不搜索最佳alpha、融合权重或类别例外。先检查键集合、分母、重复seed/condition、输入哈希和冻结公式，再汇总。任何新发现仍属于development分析。

本轮独立标准库脚本为 [audit_cvpr_feasibility.py](../scripts/research/audit_cvpr_feasibility.py)，数值与输入哈希见 [CPU回执](../research/outputs/cvpr_feasibility_v1/cached_score_audit.json)。它不调用原评估实现，从冻结compact逐图score重算混淆矩阵和AUROC，对全部unique阈值整体处理ties来枚举oracle；仅像素表做重聚合，不从热图重算像素指标。本轮没有重跑任何bootstrap，不新增图像或像素置信区间。

审计核对61份输入publication哈希及1,296个配置行（432原阈值、288 oracle、576 normal-only）；原阈值数值最大绝对误差2.22e-16。960张唯一测试图跨3seed×4条件产生每方法11,520次判断。下表是72个class×seed×condition cell等权macro；shift为18个cell，单位为%。不是汇总FP除以汇总normal，也不是11,520个独立样本。

| 既有比较（Recall / FPR） | AD-P | whole同读出 | HiFusion | LoFusion |
|---|---|---|---|---|
| clean50原固定阈值，全条件 | 79.319 / 5.972 | 80.736 / 5.731 | 87.389 / 9.611 | 87.667 / 9.676 |
| 测试标签oracle，5%上限，全条件 | 82.542 / 4.019 | 84.028 / 3.926 | 87.764 / 3.648 | 87.861 / 3.875 |
| clean50原固定阈值，shift | 79.833 / 6.278 | 81.556 / 6.000 | 88.889 / 18.056 | 88.278 / 16.333 |
| 测试标签oracle，5%上限，shift | 80.833 / 4.167 | 81.778 / 3.833 | 82.778 / 3.037 | 85.111 / 3.889 |

可支持的限定结论：

- 5% cap下HF对AD-P为53胜/10平/9负；`capsules/shift`三seed差为−20/−18/−23pp，包含排序退化，不能将所有问题归为阈值漂移。
- HF−LF全条件cap召回为−0.097pp；像素CSV重聚合则为HF−LF Pixel AP +0.377pp、AUPRO@.05 +1.031pp。定位与图像检出分别解释；没有新像素区间，不作等效/显著性结论。
- 重放原先已经声明的clean50 alpha=2%规则后，HF全条件Recall/FPR为80.639/4.347%，shift为81.667/9.056%。收紧阈值吃掉多数召回收益，且shift误报仍高于AD-P原阈值的6.278%；这不是搜索或推荐新的最优alpha。

复现只写新路径；已有输出会拒绝覆盖，不修改冻结证据。示例在仓库根目录运行（标准库CPU）：

```sh
mkdir -p cache/cvpr_feasibility_replay
python3 scripts/research/audit_cvpr_feasibility.py --root . --output cache/cvpr_feasibility_replay/audit.json
```

### 5.2 机制辨别的顺序

先复用现有数据做 **AD-P vs whole同读出 → H vs L及HF vs LF → 排序与正常固定阈值** 三个控制；已完成的复算只支持上述限定结论。whole/crop同时改变上下文、目标放大和token分配，不能直接当作纯context因果证据。必要时再设计同预算whole高分辨率或保持中心采样尺度、仅改变周围可见上下文的控制。

高/低细节×固定/移动crop的2×2只作为前述检查后的条件性实验；不一次混入全部因素，也不预设统一修复方法。

**源码核查后的干预拆分（CODE_OBSERVATION）：** [crop6 producer](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/run.py)的`make_banks/maps_from_query`规定W bank为32,768条，Hi/Lo各131,072条；crop/rotation tokens被flatten到各自全局池。[matching](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/pilot_core.py)是精确max-cosine，不按crop编号或相同坐标限制候选。因此我们的crop与近邻的same-position matching并不等价，也不能从此差别直接主张创新。

| 比较/干预 | 实际控制与仍有的混杂 | 可判定范围 |
|---|---|---|
| 既有Hi/Lo | 同窗口、视图数与bank条目数；query和reference同时改变重采样流程，包含插值、aliasing和边界效应 | 可分析该重采样联合干预；不是纯频率或纯context因果实验，相近均值不证明等价 |
| 既有W→Lo | Lo没有重新取得更多原始细节，但目标放大、4倍query token/4倍bank、上下文和位置编码都变化 | 是系统比较；不能只把收益归因于context |
| 冻结features后的bank重复/重排 | 相同embeddings、精确max、无随机截断或索引后处理 | 分数应不变，计算/显存可能变化；是实现零效应对照 |
| 同一parent pool的nested distinct subsets | query/features固定，仅reference候选覆盖变化；记录每图/rotation/crop/坐标身份 | superset使固定query距离不增，但独立校准后FPR/Recall/AUROC不保证单调；不同来源bank即使同条目数也不隔离context |
| 固定features下的空间候选规则 | 记录每个query的候选数与组成，区分原图/crop内/rotation后坐标 | 只解释具体检索规则，不能解释backbone位置编码；不得借此重启已停止RHPM/RDR |
| 新的backbone context干预 | 必须明确保持目标像素、采样网格、位置与检索池，具体改变哪部分周围信息；还需说明替换/遮挡引入的分布变化 | 冻结features不能回答，须另定编码实验；当前仅设计，不启动模型 |

同条目数不代表同预算：分别记录编码、query数Q、bank数N、维度D、约QND距离计算、拼图和融合。下一项真实机制比较应从固定features的检索控制开始；旧map/score不能逆推出embedding或重建候选匹配证据。上述是解释和准备顺序，尚非参数齐全的GPU协议。

[初次本地缓存检查](../research/outputs/cvpr_feasibility_v1/feature_cache_availability.json)只覆盖三个工作目录，当时尚未查询远端。追加追踪见下节；旧回执保持原样，不把其历史搜索边界写成当前资产结论。

#### 5.2.1 缓存追踪与检索/重采样实验准备

[本地发现记录](../research/outputs/cvpr_feasibility_v1/feature_cache_local_discovery.json)检查9个项目目录、313个NPY/NPZ文件头及4个相关归档，没有找到384维完整crop6特征。4个symlink均指向项目内原RGB。[远端发现记录](../research/outputs/cvpr_feasibility_v1/feature_cache_remote_discovery.json)只读检查有来源依据的TAI crop6/pilot目录、kliang-server项目缓存和共享交接副本，发现以下资产：

| 资产 | 实际可得性与资格 |
|---|---|
| crop6 H/L query/reference | 搜索范围内未找到完整持久化特征；原producer在内存中匹配后只保存maps、scores及hash。parity只有12张whole特征，pilot为4张，不足以替代H/L |
| 旧AF whole448 / whole672 | 各5,008/5,008条预期身份有NPZ与sidecar：4,440 query-condition及568 reference-angle；特征shape分别为1024×384、2304×384，FP32 |
| 旧AF bank | 18组，448为32,768×384、672为73,728×384；不是H/L的131,072条pool |
| P1/P2 common448 / native_ad448 | 各2,128/2,128条clean身份有对应缓存；可追溯whole来源，不能代替crop features |

13份远端源码/manifest hash与本地冻结来源一致。**内容核验只做了一份正常样本**：`candle/Normal/0211`的AF448 NPZ为1,574,398 bytes，完整SHA256与冻结source inventory一致；其余匹配特征文件仅核验header/sidecar，不能称为全量内容验证。缓存中的`features`是显式L2 normalization前输出，旧bank源码另做归一化。旧AF在448 canvas上施加stress，crop6在原图上施加后再生成views；672是whole重采样，也不是LoCrop。现有AF资产可用于另立whole对照，但本轮不据此替换研究问题或读取其异常结果。未发现只限定于记录的搜索范围，不断言其他机器/未知归档绝无原特征。

机器规格为[feature_control_protocol.json](../research/outputs/cvpr_feasibility_v1/feature_control_protocol.json)，由[CPU准备脚本](../scripts/research/prepare_crop_feature_controls.py)生成。独立保存是为了绑定逐图身份、源文件hash及每组subset索引hash；状态是`PREPARATION_ONLY_REAL_EXPERIMENT_NOT_RUN`，不是正式执行授权或效果结果。

| 因素 | 固定设计 |
|---|---|
| 数据 | 原六类，clean normal-fit50+threshold50；共600张query、71张去重reference；K4、reference seeds17/29/43。只准备正常数据，未解码真实特征或图像/GT |
| 重采样 | query H/L × reference H/L，HH、HL、LH、LL；比较两侧简单效应及`HH−HL−LH+LL`交互，不只比较两个对角臂 |
| 检索库容量 | 每对H/L组合取32,768 / 65,536 / 131,072条，共12主臂。每reference×rotation×crop层分别取256/512/1024个token，共128层；不同预算取同一层内有序prefix，H/L共享完全相同的token ID |
| 抽样 | SHA256固定优先级，subset seed20261024，只设一个选择流；不依据feature值或结果挑token。distinct指token身份，不把相同浮点向量去重；三个reference seed不是三个subset抽样重复 |
| 零效应控制 | 同bank重排；32,768条bank重复4份。精确max-cosine的分数应在数值容差内不变，计算与内存不会不变 |
| 读出与校准 | 先看未融合crop分支，沿用shared clean keep→stitch→sigma4；top2007与max，各臂fit50 median/IQR再取两者zscore之max。按class×reference seed×arm独立fit和rank49 strict阈值，共用相同normal IDs；不以校准样本报警率声称泛化FPR |

扩大nested bank只保证同一query的原始距离不增；重新拟合/校准后的排序和报警没有单调保证。H/L交叉比较识别重采样流程两侧及其交互，不能称为纯频率、纯context，或解释全部W→crop收益。当前不作equivalence判断，不输出正常数据无法支持的Recall/AUROC/缺陷定位结论。源文件hash与ID去重通过也不认证近重复/拍摄来源组独立。

脚本提供双向分块的NumPy FP32 exhaustive matcher原语及bundle preflight，CLI只生成计划/检查缓存，**没有encoder、真实矩阵runner、地图读出或评价执行入口**。preflight默认只查header；显式`--verify-values`才在256 MiB默认上限内核对文件hash、finite/unit norm与binary keep。预算不足、缺H/L/keep、来源变化均保持NOT_READY；NOT_READY的CLI返回2。即使全部数组检查通过，也仅为`ARRAY_CONTRACT_PASS_LINEAGE_PENDING`，原始来源、view/坐标/keep与历史parity仍需独立认证。不能用自己填写的manifest/hash证明是原始缓存。

[20项CPU检查回执](../research/outputs/cvpr_feasibility_v1/feature_control_test_receipt.json)涵盖独立FP64 oracle、重复/重排零效应、nested单调性、分层索引、身份/内容hash绑定、缺项与文件安全检查；只用小型合成向量和临时文件。科学设计与实现分别复核，最终来源和检查摘要见[准备回执](../research/outputs/cvpr_feasibility_v1/feature_control_preparation_receipt.json)。

成本约束明确保留：最大bank单臂192 MiB；未优化的12臂正常矩阵约`2.598×10^15` MAC，不能因为不用GPU就默认启动。若未来另行授权重新编码，仅H/L正常资产需9,344个encoder view，FP32 payload约14.70 GB（13.69 GiB），尚不含maps、provenance和临时空间；这是静态工作量，未估算运行小时。必须先认证clean keep、冻结exporter/runtime和资源预算；新编码不能冒充找回旧特征。真实异常评价仍另定输入及结果协议，本轮没有扩大至stress/新类别/confirmation。

复现只写新路径；NumPy版本记录为2.4.6，无需模型依赖：

```sh
python3 scripts/research/prepare_crop_feature_controls.py plan --output /absolute/fresh-plan.json
python3 scripts/research/test_crop_feature_controls.py --receipt /absolute/fresh-tests.json
python3 scripts/research/prepare_crop_feature_controls.py preflight --bundle /absolute/recovered/bundle.json --output /absolute/fresh-check.json
```


#### 5.2.2 正常特征导出与12臂执行

本轮用户另行授权在CPU检查后共享GPU执行，旧准备协议与旧NOT_RUN回执保留其历史身份。[export execution](../research/outputs/feature_controls_normal_v1/export_execution.json)独立绑定新producer/runtime、源文件、GPU UUID、共享授权和阶段限时；新编码统一标为`separately_authorized_new_encoding`，不能称为找回旧H/L缓存。实际状态只维护在TASKPLAN，阶段事实以新回执为准。

[exporter](../scripts/research/export_crop_features.py)分为`preflight`、`parity`、`export`三个独立进程。CPU检查671张正常RGB及600张clean keep身份/内容、权重与198份vendor源码；12张whole归一化特征须在绝对误差2e-5内复现，之后才导出H/L。输出未压缩FP32数组、逐view hash、native/canvas crop坐标、rotation逆变换、keep来源与file/payload hash。编码使用冻结DINOv2 ViT-S/14，FP32无AMP/TF32；batch4、allocator最多6GiB、2 CPU threads。preflight/parity/export限时分别1800/900/7200秒，失败保存回执及partial输出，不自动继续/重跑。

[历史来源seal](../research/outputs/feature_controls_normal_v1/history_source_seal.json)在新编码前固定每类首个fit/threshold正常ID、3seeds、H/L共72maps。[CPU提取器](../scripts/research/prepare_crop_feature_history.py)先认证TAI全部18组rawmap容器hash，再只解码这些正常行；[提取回执](../research/outputs/feature_controls_normal_v1/history_preparation_receipt.json)记录完整性与转移。kliang共享rawmap仅3/18完整，不能代替原始来源，原副本保持不动。

12臂runner沿用§5.2.1的token身份、分层nested subsets、exact max-cosine、未融合stitch读出与分臂校准；完整容量HH/LL须对72张旧正常map通过绝对误差2e-5 gate。真实后端另以各class×seed×bank H/L首张fit正常图的固定64个query tokens，比较N32768原bank、reverse与4份重复bank，共36组；误差不得超过2e-6。这些小型零效应控制不增加主矩阵臂数。后续完整矩阵应有21600个query×seed×arm标量行及216个校准组；只解释正常响应、重采样和候选覆盖，不输出Recall/AUROC或泛化FPR。执行模板见[runner execution template](../research/outputs/feature_controls_normal_v1/runner_execution_template.json)：query/bank chunks为1024/16384，similarity块64MiB，host工作集估算上限2GiB，parity/完整矩阵分别限时1800/14400秒。成功export及parity的实际hash必须逐阶段填入新execution文件后才能执行，不能用模板冒充运行回执。

[29项CPU检查](../research/outputs/feature_controls_normal_v1/cpu_test_receipt.json)与[独立代码复核](../research/outputs/feature_controls_normal_v1/independent_code_review.json)通过；[export receipt](../research/outputs/feature_controls_normal_v1/export_receipt.json)认证671张图/9344views/14,696,841,216 bytes特征payload，耗时409.91秒，torch峰值allocated200,688,128 bytes。[whole parity](../research/outputs/feature_controls_normal_v1/whole_parity_receipt.json)的12张最大特征误差4.2915e-6；[runner parity](../research/outputs/feature_controls_normal_v1/runner_parity_receipt.json)的72张最大map/top/max误差分别2.4438e-6/3.7793e-7/6.8545e-7；[36组真实null](../research/outputs/feature_controls_normal_v1/real_null_checks.json)的reverse/duplicate4误差均0。全部未放宽预设容差。可用的118个旧reference branch hash与新编码均不逐字节相同，另24项历史hash不可得，详见[逐项对照](../research/outputs/feature_controls_normal_v1/historical_reference_hash_comparison.json)；数值parity通过不把新编码改称旧缓存恢复。这些是执行资格检查，不是方法收益结果。 [独立CPU结果审核器](../scripts/research/audit_crop_feature_controls.py)已通过18项手算/合成自检与另一个代理复核，完整[调用规格](../research/outputs/feature_controls_normal_v1/result_audit_execution.json)已准备；准备阶段曾为NOT_RUN；完成后的真实结果审计见§5.2.3。审核器不导入生产算法，独立核正常标量身份、容量单调、校准分位数与strict阈值、配对差值及来源绑定；不把hash核对声称为独立重算features或逐token距离。

[资源检查](../research/outputs/feature_controls_normal_v1/resource_preflight.json)选用kliang-server A6000，已有其他计算进程，运行时间须披露并发，不能作独占效率benchmark。只读使用shared source；所有新feature/maps/logs留在独立`runs/cvpr_feature_controls_normal_v1_20261024`目录，大数组不进入Git。阶段失败不放宽容差、扩类、加入异常或改动旧报告。另由外层`timeout`只约束本任务新进程组（阶段上限加60秒，TERM后30秒KILL），不对其他PID执行操作。

#### 5.2.3 同特征强简单对照与两个研究关口

原12臂正常矩阵的[完成回执](../research/outputs/feature_controls_normal_v1/normal_matrix_receipt.json)包含21,600条评分、216校准组，耗时1,245.88秒；[独立CPU审核](../research/outputs/feature_controls_normal_v1/independent_normal_results_audit.json)通过身份/hash、28,800项容量单调比较、校准与配对差值重算。原矩阵及正在运行的其他任务保持原样。

[正常排序诊断](../research/outputs/feature_controls_normal_v1/normal_rank_audit.json)用原threshold50描述配对排序，不能将每组固定1/50的校准报警数当作泛化FPR。完整N下HH/LL的mean Spearman分别为top .879258、max .731503、原融合 .787158；融合在18个class×reference-seed组中有4,212/22,050对次序交换，6/18组的最极端正常图身份改变。原融合的N131072/N32768平均相关在四种H/L组合为.921707–.934347。相同图跨seed复用，以上分母不是独立统计样本。432个raw readout的正仿射校准零效应检查通过：21,600次报警比较、全部排序均不变。这仅否定“所有差异都由严格递增的单标量重标定解释”，不说明哪个排序更好，不排除其他简单readout或已有算法。

新的[机器协议](../research/outputs/feature_method_controls_normal_v1/protocol.json)独立冻结以下六种scoring/readout。使用同一正常特征bundle、K4、参考seeds17/29/43、600张fit/threshold query、128个reference×angle×crop分层单元内的nested token IDs和12臂；没有新编码、异常/GT、stress或新类别访问。方法参数在读取新方法分数前固定，未在threshold数据上选择。

| 方法 | 控制目的与适配边界 |
|---|---|
| `nn_cos_stitch` | 原cosine NN + keep/stitch/sigma4/top2007/max；全21,600条top/max须在2e-5内复现旧矩阵 |
| `nn_l2_stitch` | 相同最近邻ID，距离改为单位球面L2 `sqrt(2*d_cos)`；保留共同地图读出，隔离度量变换 |
| `ldknn_l2_selected` | k=9、alpha=1；matched token的密度仅在当前检索子集计算，按ID排除自身，保留其他重复向量 |
| `ldknn_l2_parent` | 相同公式，density在完整131,072 parent中计算；明确小N臂多用了离线parent信息/成本。完整N两LD版本必须完全相同 |
| `nn_l2_tokenmax` | 原4096个query crop tokens的最大L2距离，不经过keep/stitch；作为Eq7匹配读出对照 |
| `patchcore_eq7_l2_tokenmax` | 论文Eq7，只对最异常query token的image score重加权；邻域为matched token自身+8个其他token，b=9为本研究预设，不称作者默认 |

这是同DINO特征的受控scoring适配，不是完整PatchCore/REB复现：保留原nested分层抽样而未加入PatchCore coreset；作者FAISS代码的squared-L2、LDKNN avgpool读出等与这里不同。单位球面L2不是存储FP32向量的精确范数距离。LD负分数不截断，但共同keep的背景0及平滑仍会影响map读出；另存raw LD max作诊断。来源commit、公式及差异均在机器协议。PatchCore论文[Eq7](https://arxiv.org/html/2106.08265v2#S3.S3)与REB论文[§3.3–3.4](https://arxiv.org/html/2308.12577v2#S3.S3)分别核对，不能将作者预测路径和论文公式混写。

每个method×arm×class×seed独立用原fit50估计median/IQR，再用原threshold50 rank49 strict阈值；scalar读出只重复相同scalar以复用接口，不额外融合。保存129,600方法行及1,296校准组。简单对照包括top-only、max-only、原max-z融合、正仿射零效应及配对rank检查；未实际运行empirical-CDF，非严格单调压平产生ties不视为检测改善。校准IQR退化应失败并保留记录，不自动换阈值或删样本。

[runner](../scripts/research/run_feature_method_controls.py)先验证源码/协议/旧回执链，再以合成特征核CPU/CUDA k9、self、duplicates、signed score及Eq7；通过后才读真实features。exact分块计算，query/bank chunks1024/16384，dot块64MiB、GPU allocated上限6GiB、共享卡、最多4小时，失败无自动重试。density按真实命中的reference ID精确惰性缓存，结果不近似；同时记录density支持集和计算数量。所有新大产物进入独立run，不覆写原矩阵。

[独立结果审核器](../scripts/research/audit_feature_method_controls.py)不导入生产算法，复算原/新校准与方法配对，并核对校准ID哈希、保存PC权重的范围及其与raw score的乘法关系、full-N两LD保存结果一致性、baseline scalar parity和完整产物绑定；21项手算/损坏fixture、常数/ties与旧矩阵校准兼容检查均通过，见[自检](../research/outputs/feature_method_controls_normal_v1/method_auditor_selftest.json)和[独立复核](../research/outputs/feature_method_controls_normal_v1/method_auditor_code_review.json)。审核只重算保存的标量，不独立重算feature/邻域/像素地图；执行命令见[CPU审核规格](../research/outputs/feature_method_controls_normal_v1/audit_execution.json)。

两个关口分别判断：(1) 是否存在严格递增标量校准无法消除的配对排序变化；(2) 固定的已有评分方法是否消除/减少这些变化。第二关只比较正常残差，不将“更稳定”或“更少校准报警”写成更好的缺陷检测；召回、独立FPR、跨域与新颖性仍需另一阶段的明确证据。原六类均为development，不能因为加了对照就变成独立确认。协议未预设研究GO所需的残差效应量或类别一致性门槛，因此这些是解释检查，不能在看到结果后把任意非零残差或均值变化定为CVPR方向过关。逆序减少须同时检查ties及可比较图对；normal-only结果不能用于选择“检测最优”的方法。

本轮结果（`OUR_EXPERIMENT / VERIFIED`）：[方法矩阵完成回执](../research/outputs/feature_method_controls_normal_v1/method_matrix_receipt.json)记录129,600条方法评分、1,296校准组和6,907.39秒共享GPU耗时。Torch峰值allocated为548,689,920 bytes、reserved为620,756,992 bytes；不是独占效率比较。21,600条cosine baseline的top/max均逐值复现旧矩阵，误差0；完整N下7,200条两种LD标量相等。[独立CPU审核](../research/outputs/feature_method_controls_normal_v1/method_results_audit.json)通过来源/产物hash、全部校准、strict边界和配对重算；没有边界分歧或退化IQR。审核没有独立重算真实feature邻域或像素地图，资格门与结果审核的范围分别保留。

下表是HH/LL配对正常排序的mean Spearman；三个容量列对应检索token数，越接近1只表示正常排序越相似。每格18个class×reference-seed组，每组50张threshold正常图；共300个不同图像ID，跨seed重复使用。完整N的两种LD按设计相同。右列的分母22,050是重复组内图对总数，不是独立样本量。

| 评分/读出 | 32,768 | 65,536 | 131,072 | 完整N严格逆序图对 |
|---|---:|---:|---:|---:|
| Cosine NN + 共同地图融合 | 0.803415 | 0.793672 | 0.787158 | 4,212/22,050 |
| 单位球面L2 NN + 共同地图融合 | 0.817180 | 0.811407 | 0.811178 | 3,985/22,050 |
| LDKNN：当前库density | 0.707382 | 0.723089 | 0.725031 | 4,928/22,050 |
| LDKNN：完整parent density | 0.715331 | 0.745552 | 0.725031 | 4,928/22,050 |
| 未重权L2 token-max | 0.667211 | 0.657831 | 0.647208 | 5,739/22,050 |
| PatchCore Eq7适配 + token-max | 0.665290 | 0.656620 | 0.645181 | 5,752/22,050 |

[结果图](../research/outputs/feature_method_controls_normal_v1/normal_rank_stability.png)分别画共同地图读出与匹配的raw-token读出；左右两组不能用来归因Eq7效果。完整N下，L2变换相对cosine将逆序从4,212降到3,985，18组中16组减少、2组增加。LD相对匹配的L2 stitch基线增加943对逆序，3组减少、15组增加；Eq7相对未重权token-max增加13对，8组减少、1组相同、9组增加。LD的六个类别合计逆序delta均为正，但capsules、pipe_fryum有seed例外；PC方向混合。它们都没有消除现象；这不是检测优劣或完整作者算法失败的结论。

简单读出是不可忽略的解释：相同完整库下，原cosine的top-only / max-only / max-z融合相关分别为.879258 / .731503 / .787158，L2对应.885560 / .760400 / .811178。因而只展示融合分数的变化、再把top-only的稳定性提升命名为新机制，会混入读出选择。单标量正仿射零效应在所有129,600条新方法评分上再次成立；它不能排除多读出融合内的校准作用。

容量控制（同H/L组合，N131072对N32768）也保留差异：

| 评分/读出 | HH相关 | HL相关 | LH相关 | LL相关 |
|---|---:|---:|---:|---:|
| Cosine NN + 共同地图融合 | 0.929161 | 0.934347 | 0.928067 | 0.921707 |
| 单位球面L2 NN + 共同地图融合 | 0.939587 | 0.936369 | 0.936977 | 0.929599 |
| LDKNN：当前库density | 0.792722 | 0.809433 | 0.827456 | 0.794312 |
| LDKNN：完整parent density | 0.821438 | 0.859405 | 0.851823 | 0.830620 |
| 未重权L2 token-max | 0.825685 | 0.815516 | 0.802049 | 0.829233 |
| PatchCore Eq7适配 + token-max | 0.829073 | 0.821048 | 0.806541 | 0.829153 |

容量对照中LDselected在72/72组增加逆序，LDparent在70/72组增加；PC逆序总数在四种组合分别减少46/53/51/15对，但各组方向混合，LL的平均Spearman还略降。不同指标和类别的结果都保留，不据均值挑选方法。

固定完整库时，query重采样的cosine相关为.793213/.802577，bank重采样为.904484/.898071；L2对应.808286/.821128与.913934/.904506；LD对应.744148/.757375与.820942/.811359。因此不能把重采样结果只归为候选数量。详细的[各类/seed配对](../research/outputs/feature_method_controls_normal_v1/method_results_audit_arm_pair_details.csv)、[同臂方法配对](../research/outputs/feature_method_controls_normal_v1/method_results_audit_same_arm_method_details.csv)和[匹配基线差值](../research/outputs/feature_method_controls_normal_v1/method_results_audit_residual_delta_details.csv)保留全部19种对照与3种读出。6,156组对照均有严格逆序、Spearman均有定义；仅LDselected的fryum/seed43/QL_BH_N65536/max存在一对相等分数，在两条arm对照中重复出现，不影响上述score表。

本轮判断：第一关支持“严格递增单标量校准不足以解释全部排序变化”；第二关只支持“所测试的固定评分适配未消除这些正常排序残差”。尚不能判定研究GO，更不能认定CVPR创新性。更多正常参考带来的排序变化可能是合理的信息更新，H/L也改变可见信息；排序不变性本身不是检测目标。后续应先冻结一个具体机制预测，检验这些变化是否对应真实误报/漏检，以及修正时是否保留缺陷信号，再决定是否提出方法。完整作者实现/coreset、异常检测相关性、独立正常FPR与冻结后的确认仍是缺项；不能凭当前正常结果选“最好检测方法”或自动扩参。[结果交付复核](../research/outputs/feature_method_controls_normal_v1/result_review_receipt.json)保存CSV重汇总、图点复算、hash及图像QA范围；代理复核不代表B人工验收。

#### 5.2.4 排序与真实错误及小缺陷保护

2026-10-25已完成用户要求的真实错误桥接及唯一固定读出对照。**Hi/Lo排序变化确实对应双向误报/漏检；正常排序更稳定的HiFusion top-only并未转化为更好的检测，五项保护条件全部失败，保留NO_GO。** 这不否定所有未来方法，但停止本版本，不扫top-k、alpha、类别专属规则或另选Lo候选。

[冻结协议](../research/outputs/rank_error_bridge_v1/protocol.json)在读取新top-only测试表现前固定：原六类、K4、三seed、四条件，原50 fit+50 clean threshold、rank49 strict；原top2007均值代替max-z图像融合，HF地图及像素阈值保持。已有异常全为development；这不是独立确认或新的检索方法。完整库HiCrop/LoCrop与12臂的对应有同协议及72条正常map/12张原图的数值parity支持，不冒充全部600正常图或异常集合的feature parity。其他容量及cross-HL、LDKNN/PatchCore异常比较仍NOT_RUN。

**排序如何对应真实错误。** 对每张测试图计算50个相同校准ID中严格低于它的数量r，原报警严格等价于r≥49（含ties）。[57,600条逐图配对](../research/outputs/rank_error_bridge_v1/results/paired_images.csv.gz)保存r、score/threshold、报警和label，以及发生报警翻转时进入/退出的校准图ID；这些是代数上的顺序变化证据，不是物理原因证明。[36,000条异常—正常排序记录](../research/outputs/rank_error_bridge_v1/results/anomaly_normal_orderings.csv.gz)保留lose/tie/win九种转移，补足只看正常—正常Spearman的限制。

| 配对方向，全四条件 | 消除FP / 新增FP | 找回异常 / 新增FN | 小组件报告命中丢失 / 恢复 |
|---|---:|---:|---:|
| LoCrop → HiCrop（机制主比较） | 167 / 133 | 220 / 242 | 1,179 / 768 |
| LoFusion → HiFusion（端到端） | 95 / 107 | 119 / 139 | 301 / 526 |
| HiFusion → HF top-only（唯一新对照） | 45 / 242 | 212 / 274 | 244 / 2 |

计数包含同图三seed、四condition重复；不是独立图像数，也不是macro FPR。各类正常图分母不同，原始FP计数变化与等权class macro可能方向不同。组件报告命中为image alarm AND 原pixel-threshold下GT组件交集；any-hit不表示完整分割。Hi/Lo的地图也改变，只有HF top-only能以固定地图隔离图像读出/门控的影响。

| 指标，全四条件 | 原HiFusion | HF top-only |
|---|---:|---:|
| Image AUROC / AP（macro，%） | 97.04 / 98.20 | 96.44 / 97.89 |
| Recall / FPR（macro，%） | 87.39 / 9.61 | 86.53 / 15.00 |
| FP / FN（重复判断次数） | 407 / 908 | 604 / 970 |
| 含小缺陷图像Recall（pooled，%） | 83.48 | 81.41 |
| 仅含小缺陷图像Recall（pooled，%） | 76.63 | 72.52 |
| 图像门控后小组件any-hit（pooled，%） | 58.67 | 57.41 |

小缺陷继承变换后448 GT、8连通、面积≤196 pixels定义。top-only新增242次含小缺陷图像漏检，涉及64张不同原图；其中137次来自pipe_fryum。244次原已报告小组件命中丢失，只有2次恢复；**这244次的地图命中像素数完全未变，损失来自图像报警门控**。新增误报242次中，fryum/chewinggum分别94/73次；不能按这些开发结果手调类别参数。[逐类全量表](../research/outputs/rank_error_bridge_v1/results/class_error_changes.csv)、[全部组件损失/恢复](../research/outputs/rank_error_bridge_v1/results/small_component_changes.csv.gz)及[确定性案例索引](../research/outputs/rank_error_bridge_v1/results/case_examples.csv)保存精确image/seed/condition/组件身份。比如pipe_fryum/Anomaly/001.JPG、seed29、clean，由r50降到r44，原报警变为漏检；案例按冻结条件顺序、图像ID和seed选第一条，不据其效果另选方法。

每一条件的macro FPR均上升、Recall点估计均下降。[配对区间](../research/outputs/rank_error_bridge_v1/results/paired_intervals.csv)使用2000次class/label分层原图bootstrap，跨seed/condition共享抽样：全条件FPR差+5.39pp，95%区间[+4.19,+6.74]pp；Recall差−0.86pp，区间[−2.01,+0.25]pp；含小缺陷图像Recall差−2.07pp，区间[−3.93,−0.28]pp。所有区间条件于既有开发集、冻结校准和已选规则，不覆盖采集组/开发选择，也不构成泛化或非劣保证。没有可见mask全消失的异常图；native component disappearance记录亦为0。

![固定读出对照的真实错误和小缺陷代价](../research/outputs/rank_error_bridge_v1/results/rank_error_tradeoffs.png)

**核验与复现。** [CPU提取回执](../research/outputs/rank_error_bridge_v1/map_extract/receipt.json)验证18组32.08GB原map容器、140项源哈希，352.49秒单线程，13,320读出/24,384组件，79,920旧strict决策完全一致、scalar误差0；零GPU/encoder。可移植[读出](../research/outputs/rank_error_bridge_v1/map_extract/readouts.json.gz)与[组件](../research/outputs/rank_error_bridge_v1/map_extract/components.json.gz)共约2MB，无原图/map权重。[结果回执](../research/outputs/rank_error_bridge_v1/results/receipt.json)和[独立审核](../research/outputs/rank_error_bridge_v1/independent_audit.json)通过504 cells、35汇总、全部配对/排序/组件变化，并复现旧432 image cells和360 small-component cells。独立审核不导入生产分析器；不重新构建原maps/GT，bootstrap仅核配置/范围，不冒充独立重抽样。

```sh
python3 scripts/research/analyze_rank_errors.py --root . --extracted research/outputs/rank_error_bridge_v1/map_extract --out cache/rank_error_replay
python3 scripts/research/audit_rank_errors.py --root . --extracted research/outputs/rank_error_bridge_v1/map_extract --results cache/rank_error_replay --output cache/rank_error_replay_audit.json
uv run --with matplotlib==3.11.2 --with numpy==2.4.6 python scripts/research/plot_rank_errors.py cache/rank_error_replay
```

本轮研究判断：不能把正常排序稳定性作为检测改进的代理目标；简单删除max读出没有解决问题。后续若继续立项，需要直接区分正常局部高响应与真实小缺陷，并保留image gate后的区域证据；该问题仍待新协议验证，本轮不由负结果自动生成更多候选。

#### 5.2.5 局部高响应与已命中小缺陷保护

`OUR_EXPERIMENT / development`：[本轮协议](../research/outputs/local_response_diagnosis_v1/protocol.json)在新空间描述和新gate结果前冻结（SHA256 `d5391a5d…`）。复用六类、K4、3 seeds、4 conditions、每类50 fit +50 threshold；960张测试原图对应11,520次判断，没有新encoder forward/GPU。64张原图/242次top-only新增small-FN是上一轮选择的失败子集，不是独立holdout。

**64张图中究竟丢掉了什么。** [逐次记录](../research/outputs/local_response_diagnosis_v1/gate_results/prior_failure_observations.csv)区分图像检出与像素定位：224次原HF确实命中小GT组件，top-only共丢244次已报告的小组件hit；4次只命中同图大缺陷，14次有HF热点但完全没有命中GT。后18次不能说成“丢掉了已定位的小缺陷”。242次中237次来自只有小缺陷的图，5次来自大小缺陷混合图。原图层面55张在所选失败观测中始终有small-hit、8张始终无small-hit、1张两种都有。全部242次由max主导是选样逻辑强制产生的，不是独立的机制证据。

**本轮唯一冻结对照仍然NO_GO。** 冻结规则为 `G_new = G_HF AND [max(HF) > theta_pixel]`，不拟合新参数。[完整结果](../research/outputs/local_response_diagnosis_v1/gate_results/summary.csv)与[独立审核](../research/outputs/local_response_diagnosis_v1/gate_independent_audit.json)覆盖全部测试图：

| 全四条件 | 原HiFusion | Pixel-supported | 变化 |
|---|---:|---:|---:|
| 宏平均图像FPR | 9.61% | 5.57% | −4.04pp；减少163次FP |
| 宏平均图像Recall | 87.39% | 84.78% | −2.61pp；新增188次FN |
| 含小缺陷图像Recall（合并计数） | 83.48% | 81.02% | −2.47pp；新增100次small-image FN |
| 报警后small-component hits | 11,306 | 11,306 | 0损失；coverage也不变 |

这条规则保留了上述242次失败观测对应的原HF报警，却在其他观测中增加188次漏检，不能只用该子集宣称成功。100次新增small-FN涉及52张原图，其中19次/13张原图仍来自旧64图，只是发生在别的seed/condition；因此连“64张图全部保住”也不成立。[全部撤销身份](../research/outputs/local_response_diagnosis_v1/gate_results/revoked_alarm_ids.csv)保留了这种交叉。四种条件均降低FPR，也均降低Recall；原图ID分层bootstrap 2,000次的全四条件差值区间分别为FPR [−4.78, −3.34]pp、Recall [−3.24, −2.03]pp、small-image Recall [−3.23, −1.76]pp。区间条件于旧校准与已暴露development，未解决来源组未知；独立审核复算全部逐图/汇总计数，未重新抽样bootstrap。

`G_new B_HF = G_HF B_HF`逐点恒等，因此原最终二值像素图、已报告组件hit/coverage不变，**二值像素误报同样不变**。图像级收益仅来自取消像素图为空的报警；被取消的188次异常报警同样是pixel-empty。此性质不等于保住所有已检出的异常图像，也不能作为定位性能提升。固定五项门槛中Recall保护和零新增small-FN失败，结论为 **NO_GO，不替换HiFusion**；不定义新AUROC/AP。

正常FP与真实小缺陷的空间比较采用相同定义的HF超阈值8连通预测blob；12项描述和方向预先固定，GT仅用于提取后的匹配。W/H/L共享backbone与参考，HF又由W/H构成，跨分支支持不等于独立投票；GT重叠选组也更容易选中大blob。完整描述、空组及all64/selected242分别保留，不据本轮测试标签选特征、翻转方向或调阈值。

**空间差异存在，但困难小缺陷与正常热点仍有重叠。** [完整比较](../research/outputs/local_response_diagnosis_v1/blob_comparison/feature_contrasts.csv)包含全部12特征、96个class/condition/seed范围和三个预定异常子集，共3,456项固定方向描述性AUC（越大越倾向命中小GT，未翻转方向）。图中先对每图/seed/condition的合格blob取中位数，再对各condition的pooled-seed AUC等权平均；不是新检测器的AUROC。

- 全部命中小GT的区域往往面积更大、峰值更强：六类面积AUC的条件均值为0.778–0.934。但在选中的242次失败中，candle的面积AUC从0.893降到0.549，fryum从0.862降到0.425；fryum的峰值AUC从0.825降到0.530。不能据总体较高的分离度直接删除弱小热点；单条件也会退化，例如capsules/shift的面积AUC在全匹配组仅0.559、失败子集仅0.389。
- 局部环带对比度没有跨类别统一方向：失败子集中pipe_fryum为0.900，capsules为0.212，fryum为0.314。H支持在pipe_fryum为0.810、fryum为0.357；W支持在capsules为0.146、cashew为0.604。更强的“多分支支持”并不统一意味着真实缺陷。
- 到**图像边界**的距离在capsules上分离较强（失败子集0.998），但pipe_fryum为0.425、cashew为0.458；这不是产品轮廓距离。图像边界14px占比除capsules外均为0.5，不能据此泛化“去边缘误报”。
- 低样本范围保持可见：失败子集candle仅3/4条件有合格记录，chewinggum仅1/4，且仅1次失败观测；其AUC=0或1不代表稳健的完美区分。逐seed及每个有效样本数均保留。

![全部预定描述在选中困难案例上的差异](../research/outputs/local_response_diagnosis_v1/figures/selected_failures_descriptor_contrasts.png)

[全命中小GT组](../research/outputs/local_response_diagnosis_v1/figures/all_descriptor_contrasts.png)与[64图全部HF阳性small观测](../research/outputs/local_response_diagnosis_v1/figures/failure64_descriptor_contrasts.png)同时提供，不能只展示前者的较高AUC。[覆盖统计](../research/outputs/local_response_diagnosis_v1/blob_comparison/group_coverage.csv)显示：407次正常FP中163次pixel-empty，剩244次提供311个blob；3,386次含small的原HF图像TP中644次没有blob与small GT相交，其中100次pixel-empty。3,122个与小GT相交的blob中，只有1,406个峰值位于小GT内，823个还同时碰到大GT；“区域相交”不等于响应由小缺陷引起。所选242次中有224个匹配small的blob，191个峰值位于small内，1个同时碰到大GT。

**逐图观察。** [全部88例的模型视觉记录](../research/outputs/local_response_diagnosis_v1/visual_review.json)覆盖64张失败原图的固定代表，以及来自14张正常原图的24次固定误报观测，共22页；不是人工gold，也不以这些固定正常病例估计总体频率。原图、GT、HF、阈值图与zoom按同一变换对齐，未见明显整幅错位。

| 已核对案例 | 可观察到的区别与限制 |
|---|---|
| pipe_fryum异常021/030/033/034，[第11页](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_11.png) | 小缺口或深色点附近存在紧凑热点；有的仅部分盖住GT。峰值只约像素阈值的1.047–1.205倍，不能把接近阈值的局部响应一概当噪声 |
| pipe_fryum正常006/228/013，[第22页](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_22.png) | 产品表面纹理和近产品边缘区域同样可产生小热点；013 clean为pixel-empty，shift后出现小区域。图像边界、产品轮廓和表面纹理必须区分 |
| capsules正常303/062，[第18页](../research/outputs/local_response_diagnosis_v1/figures/atlas_sheet_18.png) | 303热点靠近胶囊旁背景中的深色斑，062 shift热点延伸到图像边缘附近；官方正常标签仍按原协议使用，不能凭外观重标或断言物理成因 |
| capsules030、cashew055/066、fryum094 | 热点与small GT旁移或分离，支持“图像报警但未定位小缺陷”的分类；仅压低这些图的峰值也不能证明恢复了真正定位 |
| capsules086/087/088/093、fryum090/092、pipe073/074 | 细长/碎片GT仅部分覆盖，或只命中大组件；单个像素any-hit不能称完整分割 |

这次结果支持继续区分“正常结构上的高响应”与“小缺陷证据”，但尚未得到同时降低误报且保护图像召回的可采用规则。保留原HiFusion；空间特征仅作诊断，未拟合分类器、选择新阈值或启动第二候选。上述类别差异和尾部重叠必须在未来候选冻结及独立数据上检验，不能作为CVPR研究GO。

**验证与产物。** [提取回执](../research/outputs/local_response_diagnosis_v1/map_extract/receipt.json)记录13,320图像行、11,737 blob、11,520 GT匹配行，原79,920项严格决策一致，原读出/标量最大误差0；[独立审核](../research/outputs/local_response_diagnosis_v1/independent_audit.json)重算全部描述汇总和逐图门控，核对GT交集与旧组件命中像素。审核从已认证导出复算，未独立重建原地图上的全部12特征或重抽样bootstrap。

首轮发现OpenCV创建152线程后停止，保留[失败记录](../research/outputs/local_response_diagnosis_v1/execution_attempts/failed01/resource_failure.json)。只修资源设置并通过12项提取器测试后在新目录重跑；成功轮startup/首次geometry/atlas后三次Linux实际线程数均1。两次执行合计1,928.514秒，低于7,200秒预算；新GPU/encoder均0。数值核验通过与方法NO_GO分别记录。

全部数值导出和图册manifest保存在本轮`map_extract/`，仅三个示例页进入Git；完整22页（30.8MB）保留在`cache/local_response_diagnosis_v1/extraction/atlas/`，浏览入口为`cache/local_response_diagnosis_v1/atlas.html`，TAI原运行目录保留完整副本。见[可移植子集说明](../research/outputs/local_response_diagnosis_v1/map_extract/portable_subset.json)；其余图片未被删除，完整审核需提供全量extraction目录。


<details>
<summary>本轮复现与工具用途</summary>

`extract_local_responses.py` 是冻结空间特征与图册的复现入口，和原 `extract_rank_error_maps.py` 同目录使用，依赖 numpy/scipy/Pillow/OpenCV/matplotlib；输入为协议绑定的TAI原maps/GT/RGB及八项前轮结果。不能以本地compact文件冒充原地图重算。提取只允许新输出目录，保留source与旧失败产物。

```sh
python scripts/research/extract_local_responses.py --root /mnt/data/kaigeliang/p3_native_crop6_v1_20261023 --inputs-root /absolute/staged/project --protocol /absolute/staged/project/research/outputs/local_response_diagnosis_v1/protocol.json --out /absolute/fresh-extraction
python scripts/research/compare_local_responses.py --root . --extracted /absolute/fresh-extraction --out /absolute/fresh-comparison
python scripts/research/analyze_pixel_supported_gate.py --run --out /absolute/fresh-gate
python scripts/research/audit_local_responses.py --root . --extracted /absolute/fresh-extraction --comparison /absolute/fresh-comparison --gate /absolute/fresh-gate --output /absolute/fresh-audit.json
# 下载已经封存的完整产物（新目标目录），不重新推理
rsync -a TAI:/mnt/data/kaigeliang/local_response_diagnosis_v1_20261025_retry02/extraction/ /absolute/fresh-complete-extraction/
```

提取器测试验证连通性、严格阈值、环带与无效值、GT隔离、峰值和擦边命中、展示坐标及线程约束；gate测试验证像素恒等与图像Recall仍可下降。比较器与独立标准库审核器分离保留，用于重新计算全部描述与错误身份。`plot_local_responses.py <study-root>` 只读完整汇总作图，不选特征或方向；study-root须有protocol、gate_results及blob_comparison。

</details>

#### 5.2.6 新候选：用正常对应区域验证报警

**归档与复现边界（2026-10-27）：** 本节执行进度与资源数字为历史记录，最终状态是下文四臂零变化、NO_GO。2026-10-26用户授权清理已退役kliang-server上的相关H数组和旧缓存；Git中的协议、封存预测、指标与审核回执保持原字节。原服务器路径不再表示完整二进制仍可取得，重跑需重新准备已删除资产；删除清单与记录备份见[清理PR #24](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/24)。本次集成只做CPU回归及保存记录核验，不重提取特征或重跑模型。

`OUR_HYPOTHESIS / UNVERIFIED`，候选记为 **ContextNormal-v1**。本节是设计，不是已运行方法或完整执行冻结。主问题是：**在少量reference没有覆盖正常外观时，能否用另一正常图中相似的周围结构解释热点，同时识别“周围相似、中心却不相容”的真实缺陷？** 不把面积、峰值、图像边缘距离或分支投票作为删除条件；这些量在§5.2.5的困难小缺陷上没有稳定方向。

核心区别是保存可追溯的正常对应：query周围结构 → normal图中的对应位置 → **该同一位置的中心**。中心不能再去另一处找更有利的最近邻。正常纹理/产品边缘有可能在正常图中找到相容中心；裂纹、孔洞或缺口即使周围正常，中心也可能不相容。后一句是待检验预测；DINO特征可能忽略微小缺陷，正常支持并不证明无缺陷。

```mermaid
flowchart LR
  A[原HiFusion报警] --> B{有超阈值像素区域?}
  B -- 否 --> K[保留原报警]
  B -- 是 --> C[提取全部报警见证位置的周围特征]
  C --> D[仅按周围结构检索两张正常图]
  D --> E[核对同一对应位置的中心外观]
  E --> F{所有位置都得到两张图的支持?}
  F -- 否或缺失 --> K
  F -- 是 --> G[候选撤销报警并记录全部对应]
```

**固定一个最小实现，不扫参。** 以下参数是为机制pilot事先选择的工作规格，不是从新预测成绩选出的最优值。原六类/K4/seeds17、29、43/四条件/50 fit+50 threshold身份与HF完全继承；只使用既有H分支特征做验证，不增加encoder、合成缺陷、学习网络或类别例外。将原50 fit图同时用作test-time支持库，必须如实标为 **K4基线 +50正常支持图 +50阈值图**；总图像预算未增，但正常图的用途和检索容量改变了，不能简称纯4-shot改进。

| 部件 | 设计定义 |
|---|---|
| 中心与周围 | H的每个32×32 tile上，中心向量为原384维L2-normalized token。周围为5×5外框减去3×3中心区域，16个token；四组各4个：top=`dy=-2, dx=-2..1`；right=`dx=2, dy=-2..1`；bottom=`dy=2, dx=-1..2`；left=`dx=-2, dy=-1..2`。每组均值L2归一化，四组拼接并除2，得1536维单位向量。角点恰出现一次，不跨tile拼环、不裁半环；任一组零范数、非有限或越界即无支持 |
| 支持库 | 每类50张clean normal-fit原图，每张4个H tile，只收完整环的28×28中心；共156,800项，保留原图ID/hash、tile、row/col、原图坐标、中心与周围的一一对应。不给fit图补旋转/扰动，不读异常或threshold图构库；已知相同源/内容副本不能算两个donor，来源组未知仍披露 |
| 检索 | 对每个query中心q，先在每张支持原图内按周围cosine distance找argmin，再在已知同源/副本排除组内只留最小者，最后取距离最小的2组。未知来源暂以原图ID作排除键，不称独立采集组。ties按image ID、tile、row、col固定打破。全部选择仅看周围；中心检查失败后不能重选位置或搜第三组。少于2个可用排除组时推理保留HF、拟合资格失败。距离均为`max(0,1-dot)` |
| 中心核对 | 对两个已选donor j分别计算周围距离`d_ctx(q,j)`和同位置中心距离`d_ctr(q,j)`。定义`C(q)=max_j d_ctx`、`R(q)=max_j d_ctr`；仅当`C≤t_ctx AND R≤t_ctr`时该位置有支持。两张图必须都通过，不取更有利的一票；不再追加含糊的“置信度”分数 |
| 正常拟合 | 逐一把fit原图所在已知排除组全部移出支持库，对其全部合格中心计算C/R。同一query中心须两个donor有效且C/R均有限，才同时进入两个拟合序列；不分别删值，记录每图无效数/原因，非有限输入/计算属资格失败。每图分别对这同一批中心的C/R取固定q95，再对50张图的结果取q95，分别得`t_ctx/t_ctr`；统一使用升序第`ceil(.95*n)`项，不插值。任一图没有合格记录即资格失败，不能删掉该图继续。这样每图等权；每次记录剩余原图/组数，49图仅在query排除组为单图时成立；部署名义50图，组去重与拟合差异必须披露。界限每类拟合一次，跨reference seed和condition共享 |
| 阈值语义 | q95只定义normal compatibility，不是缺陷概率、95%安全或conformal保证。LOIO样本相关且图库大小有差异；50 threshold图只保留旧HF报警阈值，不拿来挑支持界限、参数或目标FPR。所有测试条件共享clean拟合结果 |

这里排除的是**特征网格的中心位置**。ViT周围token已通过self-attention看过中心RGB，不能写成“真正遮住中心”“中心盲检索”或上下文因果实验。若以后需要隔离中心可见性，应另设同采样几何的编码干预；不借本设计启动新GPU。

**报警见证与保留规则。** 不能只验证一个blob峰值。对原HF阳性图，先要求原pixel-positive集合非空，否则直接保持HF；这避免重演上一轮pixel-empty图像的100次small-FN。见证像素集合为：全部HF像素阈值以上的位置，联合HF最大的2,007个像素及第2,007位的所有ties。max已经包含在内；集合和threshold都不使用GT。

见证像素按pixel-center经已冻结crop几何映射到H的名义token cell，收集覆盖该像素的**全部重叠tile**的cell并去重；cell用半开边界和floor定义。它只是对应坐标，不声称是Gaussian平滑或ViT的精确因果足迹。映射须先做整数/边界/重叠CPU核对；无法映射、任一所需cell无完整环或任何一个cell无支持，整图都保留原报警。不要因为遇到难例而跳过tile、保留半环或仅取最好donor。只有全部见证cell都有两张normal原图支持，才置撤销标记`V=1`。

最终只增加一个可撤回的决策层：`G_new=G_HF AND NOT V`；HF连续分数/热图/像素阈值保存原值，另存V与匹配证据，不把二值gate冒充新连续AUROC/AP。实际呈现的最终像素结果仍为`G_new * B_HF`：撤销pixel-positive报警会删除其整幅最终mask，必须计入小组件hit/coverage损失和二值背景FPR，不能拿未门控热图不变来声称定位受保护。未知、缺失和无支持仅表示**保留原决策**，不是人工拒判或新TP。

对于此veto-only候选，`FP_new≤FP_HF`、`TP_new≤TP_HF`是代数性质；它不能救回任何旧FN。真正困难的目标是减少FP时不撤销TP，normal-only拟合无法给出未知异常召回保证。若要绝对保证所有原TP保留而又不知道标签，最一般的做法只能不撤销任何报警；本设计提供的是可检验风险约束，不是保证。

**四臂足以先反证，不启动大矩阵。** 所有新增臂共享同一50图支持库、两donor规则、normal拟合流程、坐标/回退和HF gate；各臂仅用fit数据按同一q95公式拟合自己的距离界限，不用测试FPR对齐。

| 臂 | 唯一差异 | 能回答什么 |
|---|---|---|
| HF | 原系统，原分数与阈值 | 固定主对照，不重判旧NO_GO |
| CenterNormal | 每图按中心距离找对应、按同一排除组规则取最小2个；只验证两者中心距离，忽略周围条件；仍要求同一完整环候选域及相同见证位置资格 | 同50图额外memory的简单中心匹配是否已足够；不能把扩大正常覆盖的收益归给上下文 |
| ContextNormal-v1 | 先周围检索，再核对同位置中心 | 唯一拟议候选，不从三个新臂中挑赢家 |
| ShuffledPair | 周围描述/检索位置不变，在每张支持原图内对完整中心列表做固定随机排列，破坏中心与周围对应；保留同原图donor身份与边际中心分布 | 是否真的依赖“同一个位置”的配对；相同表现则撤销对应机制主张 |

ShuffledPair按class/image ID排序，使用独立固定seed20261025的显式PCG64置换；保存所有置换数组/hash和库版本，不在query之间重抽。fit与query对同一支持图使用同一置换。不得追加面积、边缘、W/H投票或按类别切换规则来挽救不通过的主候选。已有PatchCore/LDKNN等仍是后续论文必要强对照；这四臂仅是第一轮机制反证，不能代替原作者设定的完整基准比较。

**评价与停止条件。** 第一步只做正常数据的坐标/配对/LOIO隔离和资源检查；通过并补齐源码、cache、映射与预算冻结后，才在旧六类全部960图×3seed×4condition上一次性评价四臂，HF可认证复用。不能只跑64图或仅提交修好的例子；新特征缺失时不以旧heatmap反推向量。先封存预测与撤销清单，再由独立评价器读取GT。

- 主screen要求总体FP严格减少、每条件macro FPR不升；同时每条件macro Recall不降、**全部含小缺陷图像零新增FN**、原已报告small-component hit零丢失且coverage不降。像素指标报告raw map与gated结果的区别。任一保护项失败即此版本NO_GO，不调q95、donor数或环宽续跑。
- 特别列三层交叉身份：旧242次失败观测、旧64张原图的全部seed/condition、全体小缺陷；另列small-only/mixed、原pixel-empty/pixel-positive、small-hit/off-GT/large-only、每类/seed/条件。总Recall不降可排除大缺陷代价，不能只报告small子集。
- 报告每类支持率、回退原因、实际撤销数、撤销正常/异常原图数，以及两normal对应的原图和局部RGB。匹配可视化是模型核查，不是human gold。任一近重复/采集组UNKNOWN保留；两不同ID并不保证独立证据。
- 以同一原图跨seed/condition配对bootstrap 2,000次，沿用seed20261023与class/label分层，披露来源组未知和development选择。零观察到损失不等于总体风险为零；不把不显著差异解释为非劣保证。
- 若CenterNormal已达到同样保护与误报收益，优先简单解释；若ShuffledPair与候选不能区分，保留机制未支持。强机制证据的预定主效应为全四条件等权class/seed/condition macro FPR差，候选分别减CenterNormal、ShuffledPair。两项比较分别取同一配对bootstrap的97.5%双侧百分位区间（两个比较的Bonferroni名义5%族水平；条件于已暴露development，不能认证选择后泛化），要求上界均<0、每条件差的方向一致、候选不付出更大TP损失且先过保护门槛。这是严格的充分/Pareto门槛；控制若减少更多FP却损失更多TP，候选未过此门槛也只能记INCONCLUSIVE，不能说上下文已被反证。低样本情形不靠挑类宣称成功。

**与已有工作的边界。** [PNI，ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Bae_PNI__Industrial_Anomaly_Detection_using_Position_and_Neighborhood_Information_ICCV_2023_paper.html)的[arXiv v3 §3.2式(7)](https://arxiv.org/html/2211.12634v3)已明确排除中心feature，利用邻域MLP预测正常中心的coreset类别，再以邻域/位置先验筛选匹配。因此“排除中心、用周围判断正常中心”也不是空白。此次定向核查另读[RegAD §4.1–4.3](https://arxiv.org/html/2207.07361)的正常参考配准与位置Gaussian、[WinCLIP+ §4.3式(4)](https://arxiv.org/html/2303.14814)的多尺度正常reference检索、[UniAD §3.2–3.3](https://arxiv.org/html/2206.03687)的neighbor-masked正常特征重建；实际阅读/代码核验边界见[准备回执](../research/outputs/cvpr_feasibility_v1/context_normal_preparation.json)，未运行作者实现或完成穷尽novelty search。§4列出的RAID、CostFilter-AD等也覆盖对应/匹配约束。本设计暂可测试的区别是显式normal对应、无新网络训练、报警撤销记录和全部小缺陷保护，**这些组合尚未构成已核验的创新性**。同一图库中仅缩小NN候选集合时最小距离只会不减，不能单凭“更严格匹配”解释降误报；本候选的实际变化还包括额外fit-normal支持和正常兼容性阈值，必须由上述控制拆开。

**执行缺口。** [资产检查](../research/outputs/cvpr_feasibility_v1/context_normal_preparation.json)在kliang-server确认正常H/L bundle的元数据哈希、1,342个声明数组存在及总计14.697GB，覆盖300 fit、300 threshold和71 reference；本轮没有重新hash全部向量payload。它支持准备对应检索，但没有clean test或stress H/L条目。本轮已冻结四臂runner、完整测试导出manifest及评价接口，并通过真实正常坐标与合成见证投影检查；完整测试/扰动H特征、真实HF见证投影、完整拟合与部署耗时仍未取得。现有heatmap/最近邻距离不足以恢复原token或对应索引；compact blob只有peak/bbox，没有完整阳性像素集合，须从冻结原maps重建见证位置，不能用bbox填充近似。

按完整50图、每图3,136个有效中心估算，每类context+center float32 payload约1.204GB（不含额外数组）；单类全LOIO的context点积约37.0万亿MAC，六类约222.1万亿MAC，尚不含其他控制、I/O与评价。实际已知组排除可能降低计算数。这是解析计算量，**不是实测耗时或GPU小时**；查询只为报警见证cell分块检索并可跨HF seeds复用，不分配全query×bank矩阵。

**正常CPU接口检查已完成。** [执行前协议](../research/outputs/context_normal_v1/cpu_interface/protocol.json)（SHA256 `6d84f4d9…`）固定六类每类按fit ID排序前2张作query、接着2张作donor；每query四tile各取`row,col∈{2,11,20,29}`共64中心，总768。24张normal H的file/payload SHA均复核，执行源码及输入在运行前提交封存。采用1200秒producer +600秒独立审核的合计1800秒上限，实际Linux单线程、2GiB address-space/RSS限制；没有自动重试。

[运行回执](../research/outputs/context_normal_v1/cpu_interface/output/receipt.json)和[独立审核](../research/outputs/context_normal_v1/cpu_interface/independent_audit.json)均PASS：768查询×3新臂=2,304条、4,608个donor身份/同位置中心配对、全部300fit置换及native/canvas坐标一致，最大距离误差0。producer 25.573秒、审核9.015秒，合计34.589秒；producer峰RSS187,162,624B（约178.5MiB），审核133,787,648B，所有实际线程观测为1。数值实现明确float32 sector mean → float64 norm/division → float32 descriptor，再用float32 GEMM；两实现独立描述与选择逻辑，但共享NumPy GEMM原语。

这是真实正常H与坐标/检索接口资格，**不是方法GO或完整50图库资格**。真实HF maps、异常特征、q95拟合、完整测试预测、encoder/GPU均0；HF witness映射、空集合回退和最终gate只做合成回归，不能冒充已验证真实误报收益。完整原始运行/审计日志与launcher保存在`cache/context_normal_cpu_interface_20261025_v1/`及远端`/data/disk1/home/kgliang033/runs/context_normal_cpu_interface_20261025_v1/`；本节只链接一份可移植数值证据，不新增并列阶段文档。完整LOIO与测试检索仍须独立明确资源预算，真实方法收益与跨数据集确认保持NOT_RUN。

**四臂执行准备已封存，完整实验仍NOT_RUN。** [实验协议](../research/outputs/context_normal_v1/experiment_protocol.json)的SHA256为`0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f`，在计划检查前提交；绑定76份baseline元数据、1,260个fit/test RGB身份、正常bundle、源码与旧像素阈值。当前GPU授权为false；[fit](../research/outputs/context_normal_v1/fit_execution_template.json)与[predict](../research/outputs/context_normal_v1/predict_execution_template.json)执行模板均disabled、完整运行的wall/RSS预算留空，不能用接口检查的35秒推算全库耗时。

| 入口与阶段 | 已做的CPU检查 / 下一阶段条件 |
|---|---|
| [run_context_normal.py](../scripts/research/run_context_normal.py) `plan → fit → predict` | [plan回执](../research/outputs/context_normal_v1/runner_plan/receipt.json)为PREPARED_NOT_RUN：960原图×4condition×3seed×4arm=46,080决策。fit仅300正常fit图，逐组排除；predict必须完整测试H、完整fit回执及单独封存的CPU执行预算。没有缺失feature兜底重编码；缺完整输入即停止。正常内容不支持或几何不完整则按方法保留HF |
| [export_context_normal_features.py](../scripts/research/export_context_normal_features.py) `plan → preflight → parity → export` | [plan回执](../research/outputs/context_normal_v1/export_plan/receipt.json)为PLAN_COMPLETE_NOT_PREFLIGHT。全部960测试ID×4condition，共3,840个`[4,32,32,384]` float32 H数组；payload 24,159,191,040B，含NPY头24,159,682,560B，另加元数据。未来测试15,360视图，加12正常图的48视图数值parity，共15,408次编码；三seed复用，不训练backbone。该plan阶段未做RGB变换；后续全量CPU preflight已完成（见下），当时encoder未启动；后续正常parity与完整测试H导出状态见本节末 |
| [evaluate_context_normal.py](../scripts/research/evaluate_context_normal.py) `--check-seal / --run [--bootstrap]` | 先验全部决策、HF不变、witness/V代数、匹配及feature来源，再读取GT。输出图像FP/FN、small/only-small、组件hit/coverage、raw/gated背景pixel FPR及旧242/64/全small交叉。`--bootstrap`显式开启预定2,000次配对重采样；未算CI时机制状态为NOT_ASSESSED_CI_STAGE_REQUIRED，不以point screen代替机制通过 |

runner在读取真实测试前验证`PREFLIGHT_PASS → PASS_PARITY → EXPORT_COMPLETE → bundle`来源链，正常数值parity固定每类前2张fit、atol2e-5/rtol0，export runtime必须与通过parity的runtime相同。fit/predict目录保存执行文件原字节及哈希，包括资源限制和三条导出回执路径/hash；评价器验证封存文件，但不再次重放外部导出回执链、不重新遍历32GB原heatmap，仅核对producer/map身份、旧HF分数及既有GT组件侧车。这是独立评价的具体边界，不能写成原maps已独立重建。

[准备检查回执](../research/outputs/context_normal_v1/preparation_receipt.json)记录64项CPU合成回归与独立源码/配置复核。包括空像素报警、重叠tile与边界、同组排除、固定shuffle、来源链不一致拒绝、阈值ties、撤销TP仍判NO_GO、背景像素计数与小组件损失。正常H接口PASS与这些合成回归合起来仍不能证明降低真实误报或保护未知小缺陷。

安全复查仅执行元数据计划；在仓库根、具备NumPy的Python环境运行，输出目录须不存在：

```sh
python -B scripts/research/run_context_normal.py --stage plan \
  --protocol research/outputs/context_normal_v1/experiment_protocol.json \
  --protocol-sha256 0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f \
  --baseline-root research/outputs/p3_crop_boundary_v1/evidence/crop6_v1 \
  --output /tmp/context-normal-runner-plan-recheck
python -B scripts/research/export_context_normal_features.py --stage plan \
  --protocol research/outputs/context_normal_v1/experiment_protocol.json \
  --protocol-sha256 0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f \
  --repo-root . --source-root /mnt/data/kaigeliang/p3_native_crop6_v1_20261023 \
  --output /tmp/context-normal-export-plan-recheck
```

**全量CPU preflight与跨主机对齐已完成。** [结果与预算回执](../research/outputs/context_normal_v1/full_cpu_preflight/receipt.json)为FULL_CPU_PREFLIGHT_PASS / FIT_BUDGET_PREPARED；[执行协议](../research/outputs/context_normal_v1/full_cpu_preflight/protocol.json)（SHA `1287966a…`）继承上轮科学设定，仅固定本轮输入位置、CPU检查范围和预算。正常H在kgliang-server原缓存上校验；TAI保留原RGB/权重/源码，只在新目录复制12份parity H与4份元数据，共78,216,278B，全部字节匹配。没有搬迁或覆写原库，TAI这份副本不冒充完整fit cache。

| CPU检查 | 实测结果 |
|---|---|
| kgliang-server完整正常H资格 | 300份、1,887,475,200B；file/payload SHA、shape/dtype、finite与unit norm全部通过，最大记录norm误差`1.226e-7`；约18.6秒，单线程 |
| TAI正常原图与缓存输入对齐 | 300 RGB身份、1,200个clean crop view hash及全部native/canvas几何与原缓存记录一致；约12.5秒。跨主机join无缺失/重复 |
| TAI全量导出CPU preflight | 960测试原图×4condition=3,840条、15,360个crop view hash，加12正常parity输入与198份encoder源码/权重绑定；PREFLIGHT_PASS，约337.5秒，峰RSS约185MiB，实际1线程 |
| 基线位置与传输 | TAI实际76份baseline元数据SHA一致，18份rawmaps均存在，共32,080,529,664B；本轮仅stat原maps，未重新遍历payload。两机36份结果文件取回后逐一核SHA；GPU/encoder/GT读取均0 |

独立审核指出旧监控在父进程中断时可能留下子进程，本轮真实任务启动前以[wrapper amendment](../research/outputs/context_normal_v1/full_cpu_preflight/wrapper_amendment.json)修正；原协议与未执行的旧wrapper保持。success、timeout、SIGTERM三项小进程检查均确认子进程已回收；最终合规同时检查0.25秒RSS采样和child `ru_maxrss`。四个真实CPU阶段均exit0、实际单线程、nice10、无超限且子进程已退出。两端NumPy1.26.4、Pillow11.0.0、OpenCV4.10.0已外部严格断言；TAI使用新建独立CPU环境，没有修改既有环境。

**完整正常库拟合预算与运行。** [fit_budget.json](../research/outputs/context_normal_v1/full_cpu_preflight/fit_budget.json)按kgliang-server（AMD EPYC 7763、可见12逻辑CPU）的实测制定：六类各首张fit图、32个固定中心、完整50图支持库排除query后49图，三臂各重复2次，共36条计时；18组repeat匹配digest完全一致。采样479.3秒，描述构造合计444.1秒，峰RSS1.227GiB。正常拟合跨seed/condition共享，完整规模是300图×3,136中心×3新臂=2,822,400个距离查询，不再乘3seed或4condition。

按各class/arm的32-query计时乘`50×3136/32=4900`，加每类一次描述构造，min/mean/max-repeat外推为23.36/23.78/24.20小时。小调用重复支付bank校验、索引/复制等setup开销，完整3136-query调用能摊薄这些开销；该估算偏保守、只有每类一张图和两次重复，**不是准确ETA或保证上界**。共享主机负载变化也会影响耗时。

预算固定为kgliang-server、1线程、nice10、仅1个拟合作业、4GiB RSS、6GiB address-space、36小时停止上限；启动前要求可用RAM≥8GiB、可用磁盘≥4GiB，输出预留1GiB。36h取`1.4×max-repeat外推+0.5h`向上取整到6h倍数。完整query的临时匹配字典会更大，内存余量同样不保证成功；超限/中断保留部分输出，不自动重试。准备阶段预算文件保持`authorized=false`；后续用户显式启动授权由独立执行文件记录，见下段。

独立复核已重算300正常图的跨主机身份、3840测试条件、12parity、36条计时与预算公式。此审核只重算已取回metadata/认证回执，不声称再次读取远端全部RGB/H。原始结果在两机的`context_normal_full_preflight_20261025_v1/`新目录与本地`cache/context_normal_full_preflight_20261025_v1/`；Git保留可移植压缩记录，解压原字节SHA见[映射](../research/outputs/context_normal_v1/full_cpu_preflight/portable_artifacts.json)。源包、CPU环境与12-H副本供复现保留，本轮临时传输副本清理后不另建状态文档。

**CPU完整拟合启动记录（后续GPU迁移见下）。** 用户于2026-10-25明确要求按上述预算启动，并允许GPU。[新执行文件](../research/outputs/context_normal_v1/full_fit/execution.json)单独置authorized=true（SHA `bfa4a8fe…`），保留原停用预算和科学协议；独立审核确认只有权限/说明改变，数据、方法与资源均未变。当时冻结runner仅支持NumPy CPU，启动沿用了CPU预算；后续用户明确要求GPU加速，新增执行后端而不修改该冻结版本。

[启动回执](../research/outputs/context_normal_v1/full_fit/launch.json)：北京时间2026-10-25 15:44在kgliang-server启动，wrapper PID 1019403、worker PID 1019404；单线程/nice10、4GiB RSS/6GiB地址空间，36h停止预算对应北京时间2026-10-27 03:44（不是承诺完成时间），不自动重试。启动前重新核验76份元数据与300份H文件共1.887GB，内存/磁盘通过门槛、无重复fit任务。[进程核验](../research/outputs/context_normal_v1/full_fit/startup_verification.json)确认UID/命令、实际1线程、nice10、CUDA_VISIBLE_DEVICES为空、执行文件原字节封存；首个观测CPU已累计约54秒、RSS约1.18GiB，无failure回执或日志报错。完整类别/q95结果尚未完成，不能将进程启动写为FIT_COMPLETE。

第一次调度被新鲜度断言拦截：服务器时间显示旧预检已过期，未创建锁或拟合进程；[拦截记录](../research/outputs/context_normal_v1/full_fit/dispatch_guard_stop.json)保留。随后在同次操作中重新做全部校验并启动，此为调度前刷新，不是失败拟合的自动重试。原始旧预检留在远端与本地cache。

**CUDA拟合迁移。** 用户明确要求GPU加速后，新增 `context_normal_gpu.py` 与 `run_context_normal_gpu.py`：完整bank驻留GPU、FP32穷举、TF32关闭，ContextNormal/ShuffledPair复用相同context检索；32-query边界内的近并列cell/group以原CPU GEMM回放。保持原科学协议、300正常图、LOIO、两不同group donor、固定shuffle和nested q95。[真实资格回执](../research/outputs/context_normal_v1/gpu_fit/qualification/receipt.json)及[逐项对照](../research/outputs/context_normal_v1/gpu_fit/qualification/parity.json)覆盖六类各32个空间采样query，另含candle全部3136query；三臂匹配身份/valid/reasons全相同，最大C/R误差1.85e-6（门槛2e-5）。完整图CPU164.34秒、GPU16.05秒，约10.24倍；全量外推与6h/8GiB RSS/8GiB CUDA allocator上限见[预算](../research/outputs/context_normal_v1/gpu_fit/budget.json)。资格阶段580.74秒、峰RSS2.01GiB、GPU reserved2.47GiB；存在无关同卡进程，不能作为isolated效率结论。5项真实CUDA合成测试、16项CPU评价器测试及[独立源码复核](../research/outputs/context_normal_v1/gpu_fit/source_review.json)通过。GPU实现是实测数值兼容后端，不声称全输入逐bit相等，也未独立逐条核验每个donor距离。

评价器仅新增已认证CUDA fit来源支持；原协议绑定的evaluator源码仍受保护。后续评价须显式传入 `--source-amendment` 与对应SHA，使用[源码修正绑定](../research/outputs/context_normal_v1/gpu_fit/evaluator_amendment.json)关联原protocol/原evaluator与新evaluator；默认仍拒绝变更源码。[GPU启动](../research/outputs/context_normal_v1/gpu_fit/fit_launch.json)固定源码commit `7799147`，北京时间16:16启动、worker PID 1020837；[迁移回执](../research/outputs/context_normal_v1/gpu_fit/migration_receipt.json)已确认首4/300张完成、旧CPU worker 1019404退出且被wrapper回收。旧CPU累计约33.7分钟后按用户请求主动切换，资源回执中的中断状态保留，归类为INTENTIONAL_MIGRATION_NOT_METHOD_FAILURE；未杀他人进程、未改冻结源码/原输出。正式GPU fit上限北京时间22:16，粗估全量1.44–2.36小时（非保证）；全量阈值结果尚未验收。

**三类并行升级。** 用户要求提高实际算力利用后，新增长期入口 `run_context_normal_parallel.py`，原CUDA检索后端不变；以独立subprocess并行执行chewinggum/fryum/pipe_fryum，每worker保留完整六类manifest生成的shuffle流，再选择本类50图做LOIO。父进程不初始化CUDA，核验worker身份与50份H、全六类/300份H覆盖；每worker1个CPU计算线程/nice0、8GiB RSS/8GiB CUDA allocator，parent+workers整体16GiB RSS、6h上限，异常只回收自身children并保留partial输出。[三路probe](../research/outputs/context_normal_v1/parallel_fit/probe/receipt.json)用每类前2张完整query、全支持库执行，18项32-query CPU三臂parity通过、最大误差1.31e-6；153.15秒包含描述构造、完整检索和CPU对照，峰整体RSS5.65GiB，单图检索18.9–23.8秒。它是共享主机吞吐检查，不能当isolated或线性加速结论。Linux3项验证覆盖类成员/LOIO/q95及真实子进程TERM/KILL回收；[源码独立复核](../research/outputs/context_normal_v1/parallel_fit/source_review.json)通过。

[正式启动](../research/outputs/context_normal_v1/parallel_fit/fit_launch.json)固定commit `432c8fa`，北京时间17:07启动三worker；先将旧run已完整写出的candle/capsules/cashew三类150张结果、execution与progress做[哈希快照](../research/outputs/context_normal_v1/parallel_fit/reuse_snapshot/origin.json)。producer重新验证源execution/runtime/qualification、完整50条progress/ID、全部正常H和nested q95，明确复用的是partial-run中完整类别，不冒充旧run完成。三worker首图通过后，[迁移回执](../research/outputs/context_normal_v1/parallel_fit/migration_receipt.json)确认旧串行GPU worker 1020837退出；其原159张进度中的后三类未完成部分不作为完整fit复用，原输出/中断回执保持。迁移启动时核验161/300、单图约18–21秒、每worker约1个CPU核、合计GPU显存7.7GiB；该阶段无报错，当时完整阈值尚未完成；最终完成状态以下文回执为准。并发额外的probe/重复partial成本单独保留，不宣称方法有效。

后续评价使用[并行版evaluator amendment](../research/outputs/context_normal_v1/parallel_fit/evaluator_amendment.json)；旧GPU amendment保持原字节。17项评价器测试由独立review重复通过；[评价器审核](../research/outputs/context_normal_v1/parallel_fit/evaluator_review.json)明确边界：producer验证parallel probe及复用pins/H/q95，evaluator验证封存scheduler、六类partition、worker来源和normal-only字段，未独立重放整个parallel-probe与旧run复用来源链。GPU后端的数值兼容结论和科学协议不变；无空转负载、未操作其他用户进程或用户另一训练任务。

**完整正常库拟合验收。** 三类并行阶段约北京时间17:26完成，wall 1150.30秒、峰parent+workers RSS5.67GiB；最终六类300图、900条逐图臂记录完整，无failure、所有worker退出。[完成摘要](../research/outputs/context_normal_v1/parallel_fit/completion_summary.json)与[独立审核](../research/outputs/context_normal_v1/parallel_fit/final_audit.json)核验300份PCG64 permutation、30个外层q95标量、56次artifact哈希、复用/新child与聚合一致、300个H保存SHA及资格链。未重新读取正常H payload或重算原始检索/inner q95，不是检测效果验收。原字节结果保存在[压缩归档及逐文件manifest](../research/outputs/context_normal_v1/parallel_fit/completed_fit_manifest.json)，远端canonical根保持。

**测试H导出执行桥。** 保留原科学protocol、exporter/helper、logical source URI与plan SHA，新增 `run_context_normal_export.py` 读取[独立执行授权](../research/outputs/context_normal_v1/test_export/execution.json)，只覆盖effective GPU权限/资源/runtime。TAI上的972张固定test/parity RGB、冻结权重/源码共1170文件258,838,545B按原内容SHA复制到KG新inputs目录；[传输核验](../research/outputs/context_normal_v1/test_export/input_transfer_verified.json)通过。Controller先以canonical URI重建原plan，再显式映射physical I/O root与KG原normal bundle；逻辑/物理路径和controller/execution身份同时记录于receipt与bundle lineage，不伪装为从原TAI路径读取。原PREFLIGHT_PASS回执保持字节；reauthenticate重核原文件/源码/12H，实际parity/export再逐图重算view hash。GPU0共享已获用户授权，batch4、CPU1、6GiB allocated上限，parity600秒/export7200秒；固定48+15360 encoder views。5项CPU测试与[独立source审核](../research/outputs/context_normal_v1/test_export/source_review.json)通过，[真实正常parity](../research/outputs/context_normal_v1/test_export/parity_summary.json)已完成：12图/48views，最大绝对误差0、payload SHA全部与baseline相同，9.42秒、峰GPU allocated200,688,128B；[独立审计](../research/outputs/context_normal_v1/test_export/parity_audit.json)核验原RGB/12H及来源链，未重复GPU编码。预测前还须单独认证新增controller执行链，不能把旧runner忽略附加字段称为完整新链审核。

**完整测试H导出与验收完成。** KG GPU0导出3840数组/15360views，817.48秒，24,159,682,560B NPY，峰allocated200,688,128B，无failure/Traceback。[完成摘要](../research/outputs/context_normal_v1/test_export/completion_summary.json)绑定原receipt、bundle及可移植metadata archive；[独立审核](../research/outputs/context_normal_v1/test_export/completion_audit.json)重新读取全部数组，核对文件/载荷SHA、shape/dtype/order、finite/unit norm、原3840 cohort及controller/execution/plan/preflight/parity链。最大norm误差1.3043e-7。原protocol GPU=false保持字节，实际授权来自独立execution/controller；原数据与运行输入保留。

**四臂预测执行准备。** 用户要求继续预测评价后新增 [GPU预测适配器](../scripts/research/run_context_normal_predict.py)，原runner/core、科学协议和已拟合阈值保持。为避免32GB热图的慢速跨机传输，CPU prepare在TAI调用原baseline_group/hf_map_and_score/witness_cells，重新核对原rawmaps字节、score/decision及正常pixel rank49，封存全部11520条原HF观察（含阴性）与每条map SHA/witness；不读GT。KG只使用封存的HF观察与完整H执行三臂检索，HF作为原始对照，输出3840query/46080决策。CUDA使用已有FP32检索后端；距冻结支持阈值4e-5内的query按原32-query块重放CPU，三臂共享检索。独立GPU资格须先在每类前2正常图各32token、无组排除（匹配预测语义）验证36组donor/valid/reasons、距离及支持布尔值。

[独立源码审核](../research/outputs/context_normal_v1/prediction/source_review.json)及4项adapter/17项evaluator CPU测试通过；合成全矩阵与原CPU loop的46080决策/6912匹配记录完全相同，7项缺失/重复/篡改缓存拒绝通过。此为实现检查，不是检测效果。评价器以[显式source amendment](../research/outputs/context_normal_v1/prediction/evaluator_amendment.json)认证新GPU资格与CPU准备链，逐条要求预测witness/mapSHA等于准备记录，完整封存后才读GT；原metric、门槛、旧HF重放与bootstrap不变。[CPU准备独立验收](../research/outputs/context_normal_v1/prediction/prepared_summary.json)通过：11520条原HF观察，239.38秒；另独立重读6份rawmaps/10.69GB、复算300正常map与6个rank49、抽取12个测试观察完整HF map/witness相等，不读GT。[真实正常GPU资格](../research/outputs/context_normal_v1/prediction/qualification_summary.json)通过：36组donor/valid/reasons/support一致，最大误差1.5497e-6，532.37秒、峰RSS1.87GiB/reserved2.47GiB；未更改容差。完整预测评价结果见下；跨数据集确认未运行，旧NO_GO不变。首次独立调度脚本因shell引号损坏在启动预测前报SyntaxError；修复脚本并检查语法后启动，错误日志保留，模型/输入/预算不变。


**四臂真实结果：全部输出不变，NO_GO。** [完整结果摘要](../research/outputs/context_normal_v1/prediction/completion_summary.json)与[汇总表](../research/outputs/context_normal_v1/prediction/results/summary.csv)覆盖960原图×4条件×3seed、46080四臂决策和59826匹配记录。GPU预测893.67秒、峰RSS2.08GiB/reserved2.47GiB，完整GT-free封存检查通过后才评价，CPU评价及固定2000次bootstrap约52秒；正式三个阶段均exit0，没有model failure。本次四臂预测无新encoder forward。

| 全四条件/三seed | HF | CenterNormal | ContextNormal | ShuffledPair |
|---|---:|---:|---:|---:|
| FP / FN（观察次数） | 407 / 908 | 407 / 908 | 407 / 908 | 407 / 908 |
| 宏平均FPR | 9.6111% | 9.6111% | 9.6111% | 9.6111% |
| 宏平均召回 | 87.3889% | 87.3889% | 87.3889% | 87.3889% |
| 含小缺陷图像召回 | 83.4813% | 83.4813% | 83.4813% | 83.4813% |
| 减少FP / 新增小缺陷FN | — | 0 / 0 | 0 / 0 | 0 / 0 |

所有图像决策和小组件命中/覆盖均未改变；三新臂都只在“总FP必须严格减少”这一保护筛选条件失败。相对HF及两个主对照的宏FPR差值区间均[0,0]，机制状态为INCONCLUSIVE_MECHANISM_NOT_ESTABLISHED，不宣称上下文假设被普遍证伪，也不支持有效性或跨数据集泛化。

[独立预测审核](../research/outputs/context_normal_v1/prediction/prediction_audit.json)重读4140份特征共26.05GB，依据保存的donor距离/冻结q95重算59826个支持判断与46080决策；未重跑穷举NN距离。[独立评价审核](../research/outputs/context_normal_v1/prediction/evaluation_audit.json)从经SHA核验的组件侧车重算288 cells、20汇总和34560配对变化，未重新提取GT mask。零变化确实来自门槛未触发：6699个原HF报警中，815可进入正常支持判断，5533因incomplete_ring、351因空像素报警保留；407个FP只有48个可进入判断，且均为candle。实际完成336个query条件、每臂19942个cell检索且全部valid；CenterNormal/ContextNormal/ShuffledPair分别有3541/2322/2826个支持cell，但没有任何观察的全部witness都获支持，因此三臂均0撤销。召回保持来自原输出未变；不能把它解释为已实现有效的误报—召回取舍。所有类别都是已暴露development；冻结v1到此保留负结果，不按这些测试表现回写阈值或自动扩跑。

### 5.3 后续机制实验的设计约束

- 首轮只在已暴露development上做机制辨别，先支持一个主解释；不直接启动十二类×多模型×多候选的搜索。
- 已有whole/AD-P、A及Hi/Lo是必要强对照。需要新编码的同预算全图与fixed/moving factorial保持 `PLANNED / NOT_RUN`，不能由旧score拼接冒充新预测。
- 固定K4、seeds17/29/43、backbone/权重、参考与normal-fit/threshold IDs、地图读出、平滑与评价；使用[共同协议](P3_VISA12_COMPARISON_PROTOCOL.md)的预算与主指标。成本对照先明确token/视图数和实测时延，未匹配前不宣称同预算。
- moving规则必须先通过真实正常coverage与坐标定义检查；全grid clamp可能取消移动，逐窗clamp/padding会改变方法。固定完整规则、退化/拒绝与回退条件后再生成新预测。
- Hi/Lo与fixed/moving之间的插值、可见内容、边界及参考构造可能仍有混杂。保存变换映射；共同可见区域诊断与完整端到端结果分开报告，不能删掉难例来制造“因果隔离”。
- ground-truth只用于冻结预测后的评价与既有development机制分析；不能用于推理时选crop、设阈值或挑reference。synthetic shift不是自然域迁移的替代证据。

### 5.4 已有正常几何的独立检查

复用另一工作树中已经提交的moving v1/v2，不建立第三套坐标方案。审计来源checkout为[fa553a7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/commit/fa553a74405b9e4d38bf204ff22a0af4aca1bab7)，几何与标注来自其历史提交89b42f6；逐文件SHA见[几何CPU回执](../research/outputs/cvpr_feasibility_v1/normal_geometry_audit.json)。未将该分支后续实验结果并入本研究。

| 检查 | 独立复算结果与边界 |
|---|---|
| 输入与标注 | chewinggum的62张正常RGB全部匹配B2协议和annotation双哈希：25 fit、25已暴露internal validation、12 distinct reference。外框是Codex `MODEL_VISUALLY_REVIEWED` 保守产品envelope，排除投影阴影；不是human/official GT或像素轮廓，不代表其他类别的几何资格 |
| 坐标与覆盖 | v1/v2各496行、24cells重算一致，最大coverage误差0。复用记录center，只读JPEG尺寸头，不重跑locator或重审视觉标注；半开框、native rounding、448画布14px erosion、位移后的可见外框分母分别保留 |
| v1 | 16个cell失败，维持原NO_GO |
| v2 | fit-only半范围188.482171127/156.062972735，`ceil(h−128)=(61,29)`。1个cell失败：reference/shift/moving拒绝1/12=8.333%超过原5%门槛，维持NO_GO；其余拒绝也保留在原回执，不删难例 |
| reference中心 | 两版记录中的12张clean/moving中心按seed重算median，与旧B2的3组中心完全一致；补齐旧compact记录的交叉核验，不是新定位结果 |
| 代码条件性差异 | preflight把locator质量拒绝原因传给static和moving，runner的static清空该原因。当前62张记录的质量拒绝为空，数字不受影响；未来两者策略不等价，需在新版本解决，不能改写冻结源码 |

规则是4个256/448 tile、无clamp/新增输入padding；query拒绝或OOB走whole-only，clean reference拒绝阻止建库。safe-support内融合`0.5W+0.5crop`可能低于W，support外保留归一化whole；**whole fallback覆盖为1只表示图像区域可用，不保证检出或边缘召回**。连续仿射坐标round-trip不意味着bilinear resize或Gaussian可逆。

复现脚本为[audit_normal_geometry.py](../scripts/research/audit_normal_geometry.py)，使用独立矩形面积扫描而非原mask实现。需要单独提供包含上述固定commit的source checkout和原正常RGB；本分支不复制图像或合并他人实验。输出必须是源目录以外的新路径：

```sh
python3 scripts/research/audit_normal_geometry.py --source-root /absolute/pinned-source --normal-root /absolute/normal-rgb --output /absolute/fresh-audit.json
```

#### 5.4.1 出界归因与外框复核

[解析脚本](../scripts/research/diagnose_normal_oob.py)和[出界回执](../research/outputs/cvpr_feasibility_v1/normal_oob_diagnosis.json)进一步检查全部496条v2正常记录。62张原图均为1342×1118，原窗口规则给出448画布上的可接受中心范围：`x∈[188.856930,259.143070)`、`y∈[156.828265,291.171735)`。边界由有理数与ties-to-even推导；全部实际记录另与源代码浮点公式逐行核对，不能据此保证任意边界附近浮点输入绝无ULP翻转。

| 图像 / 角色 | 原v2出界观察 | 超出量（native pixels） |
|---|---|---|
| 032 / fit | clean、dim；bright；shift | bottom 27；26；7 |
| 271 / reference | shift | right 12 |
| 406 / internal validation | clean、dim；bright | bottom 15；14；shift向上移动后恢复接受 |

共8条观察、3张图。将每图clean记录center加上精确native-rounded位移、亮度条件保持clean center，假设**没有额外locator漂移**，这8条OOB成员仍完全相同。271的clean横向余量仅8.205741 canvas px，而stress为+12.017884 px；实际额外横向漂移仅0.001290 px，理想和实际都越界12 native px。当前拒绝无须用扰动诱发的附加漂移解释；clean中心的绝对定位误差未验证。v1→v2扩大间距提高safe-support宽高，也收窄可接受中心域；这是该固定对称grid的取舍，不证明所有裁块都不可行。

![正常中心和允许区域的解析诊断](../research/outputs/cvpr_feasibility_v1/normal_oob_diagnosis.png)

图中圆点是记录clean中心，三角是shift中心；右图对比271的理想与记录位移。区域表示允许的**中心位置**，不是产品mask。绘图只用回执数字，源码为[plot_normal_oob.py](../scripts/research/plot_normal_oob.py)。

独立Codex代理实际查看8张既有sheet和5张原图，得到[逐图视觉记录](../research/outputs/cvpr_feasibility_v1/envelope_visual_review.json)：**338上部产品本体明确漏在框外；401疑似小幅漏包；271右下边界过紧、不能认证；其余59张仅“未见明显粗漏”**。主代理另查看338/401原图及对应sheet作交叉核对。不能把这次model review称为人工gold、像素轮廓或99%覆盖验收；没有修改旧框或推导新的真实产品coverage。视觉代理读取源TASKPLAN时接触过后续状态摘要文字，已登记暴露；未读取后续结果文件、异常图或threshold图，本轮不称盲审或独立确认。

因此，原外框仅可保留为历史几何代理。**旧数值复算PASS仍成立，保守外框语义资格未通过，moving v1/v2的NO_GO仍成立。** 修正框也不会自动消除已由记录center决定的OOB。

```sh
python3 scripts/research/diagnose_normal_oob.py --prior-audit research/outputs/cvpr_feasibility_v1/normal_geometry_audit.json --source-root /absolute/pinned-source --normal-root /absolute/normal-rgb --output /absolute/fresh-oob.json
uv run --with matplotlib==3.11.2 python scripts/research/plot_normal_oob.py --diagnosis /absolute/fresh-oob.json --output /absolute/fresh-oob.png
```

### 5.5 校准预算与必要零效应对照

设独立正常校准数为n，阈值为第`k=ceil((n+1)(1−alpha))`个升序分数，报警严格使用`>`。连续iid分数下，marginal tail为`(n+1−k)/(n+1)`；对校准集重复抽样，真实条件FPR不超过alpha的概率为`P(Binomial(n,alpha)≥n−k+1)`。两者不是同一保证；ties使strict规则保守。公式依据[order-statistic原文§3.4](https://arxiv.org/html/2608.15090v1#S3.SS4)及上述conformal工作。

| n=50的固定规则 | marginal tail（连续同分布） | 对重复校准集，真实FPR≤5%的概率 |
|---|---|---|
| nominal alpha=5%，k=49 | 3.9216% | 72.0568% |
| sample maximum，k=50 | 1.9608% | 92.3055% |

若要求95% calibration confidence，50张采用sample maximum时的FPR上界为5.8155%；要用这种有限观测阈值保证5%/1%目标，最少需59/299张iid normal。永不报警的无限阈值是平凡例外。n=50、alpha=1%给k=51，应显式无限阈值，不能偷偷截成样本最大值。这些是数学预算检查，**不扩大当前50-threshold预算，也不认证已反复用于研究选择的development系统**；任意shift、依赖、多个类别同时成立均不由此保证。

标准库[audit_calibration_budget.py](../scripts/research/audit_calibration_budget.py)与[回执](../research/outputs/cvpr_feasibility_v1/calibration_budget_audit.json)不读取任何真实分数。它复核binomial/closed-form及7,245项有ties/全等/正仿射的精确有理数检查。逐类统一的正仿射scalar normalization，再在同一正常集校准，报警与逐类ranking必须不变；可作为实现零效应对照，不能算改进。分支融合前归一化、逐位置或逐图规则会改变排序，不属于此不变性。

必要简单对照按顺序保留：raw score + split conformal；scalar affine零效应检查；固定地图上的预声明aggregation；有具体空间假设时才考虑fit-normal pooled与per-location normalization。后两项尚未冻结参数或运行，不能用测试表现挑top-k或scale floor。

```sh
python3 scripts/research/audit_calibration_budget.py --output /absolute/fresh-calibration-audit.json
```

### 5.6 CPU资格规格与下一步依赖

[cpu_qualification_protocol.json](../research/outputs/cvpr_feasibility_v1/cpu_qualification_protocol.json)固定本轮审计的输入哈希、角色、检查和失败边界，因需要机器复现而独立保存。它是**回顾性审计规格**，不是事前注册或可执行GPU方法协议。正常几何复算通过与方法NO_GO同时成立。

后续出界归因和视觉复核已见§5.4.1；以原资格规格为基准的追加证据与取舍记录见[followup回执](../research/outputs/cvpr_feasibility_v1/followup_review_receipt.json)，不回写旧回执。**本研究不再把当前moving-v2作为待晋级的CVPR主候选**：固定记录clean中心和原grid，仅消除扰动诱发的附加定位漂移仍不能消除这8条OOB；已有外框也不足以认证产品覆盖。不放宽旧门槛或接着扫描offset。课程可如实使用这项几何取舍和失败分析。静态Hi/Lo保留为待解释现象，按§5.2先分离检索池和重采样因素；未来另立坐标方法须有独立理由与新冻结协议，不能由此自动恢复。IEEE全文/实现未取得，新颖性仍未关闭；其他任务运行由原任务管理，本轮不干预。

其他分支的50-fit+203-threshold EA校准计划使用额外153张历史AE normal，属于另一预算。本审计不借用其数据、不读取后续异常结果，不把它当作K4+100条件的证据；实时运行由原任务管理。

### 5.7 方法实验冻结前必须填齐的字段

候选ID、唯一主假设、每个arm的完整输入/坐标/公式、数据与历史暴露版本、参考/正常预算、源码与权重哈希、主比较、效应量与精度判据、失败及排除规则、完整矩阵、预计成本和资源安排。字段未齐时保持设计状态，不称为“已冻结可执行协议”。最终执行规格追加到[既有共同协议](P3_VISA12_COMPARISON_PROTOCOL.md)，普通解释和取舍仍集中在本页。


### 5.8 新候选：固定局部像素的远处信息干预

前述Hi/Lo、检索及读出结果尚不能分离encoder的信息混合问题。新方向先检查同一块像素在位置/网格固定时是否受远处画面影响，再考察固定末两层attention路径干预能否保留局部差异。文献、与RHPM/DPM等既有路线的区别、CPU缓存资格、固定392次前向及停止规则统一见[实验入口](../research/outputs/locality_intervention_v1/README.md)。DVT与PL-SCEA等已有近邻，故不主张修改attention或小adapter本身新颖。这里是正常数据上的机制诊断，不是缺陷检测收益、课程最终方法或CVPR研究GO。 本轮已完成，固定末两层候选NO_GO；后续不自动扩层数或训练。


## 6. 独立确认与数据预算

1. **旧六类960张图属于development。** 条件变换和三次reference选择是重复观测；重新分组、改文件名或换seed不能恢复独立性。
2. **新增类别不自动等于未见数据。** `pcb1/macaroni1`有历史pilot；按[history_review](../research/course/visa12_v1/history_review.json)核对样本ID/hash、被谁在何时用于何种决策。其余样本也只可写“已审查来源未见记录”，不能声称绝对未使用。
3. **先确定确认用途，再读取确认表现。** 记录dataset版本、image/hash、官方split、source/near-duplicate group及未知项、暴露等级和证据。读取基线测试表现来选研究方案，同样是选择信息；课程需要报告该表现时，将受影响数据记为development并另找确认来源。
4. **角色预算分别披露。** P1/P2 AD为K reference+100 normal calibration；AE另计fit/64 validation；P3是K4+50 fit+50 threshold，独立列适配与选择成本。AnomalyCLIP及其他方法的辅助监督、额外数据和test-time信息另列。
5. **来源分组资格仍需解决。** 精确文件/RGB重复通过不认证近重复或拍摄组独立；UNKNOWN不填成每图独立。候选正式泛化验证依赖来源/近重复检查，不能用本路线图解除原协议门槛。
6. **跨数据集选择需审查训练污染。** 比如AnomalyCLIP已使用MVTec辅助监督，不能直接把同来源异常评价称为对它的未见域确认。MVTec AD 2仍只做已约定的接入准备；正式验证/官方提交须另定协议。

确认结果按预声明的主比较解释：多reference seed、逐类结果、配对区间、FP/FN、定位与成本并列；同图的seed/条件不当独立样本。按[共同协议 §6](P3_VISA12_COMPARISON_PROTOCOL.md#6-指标统计和可支持的结论)选择重采样单位并说明来源组未知的局限。

## 7. 继续、收窄与停止条件

| 检查点 | 继续的依据 | 不通过时 |
|---|---|---|
| G0 数据与实现 | 分区/暴露、数值、几何和预算可追溯；关键输入/规则固定 | 留在CPU准备，补缺项；不用确认标签修流程 |
| G1 现象 | 现象在配对样本、多个reference seed和相关类别上重复，并量化不确定性 | 收窄适用范围或放弃该问题；不由单个热图外推 |
| G2 解释与重叠 | 关键反证支持某一解释；最接近工作与简单对照不能充分解释剩余问题 | 若简单法足够，保留为课程结果；若已有工作解决，换问题或收窄贡献 |
| G3 研究收益 | 相对公平强对照达到事前声明的主效应与精度要求，完整量化代价；判定见§7.1 | 分开记录有代价收益、证据不足或未达目标；不由替换失败推断没有研究价值 |
| G3-R baseline替换 | 通过独立的召回、小缺陷、误报和成本保护合同 | 保留原baseline；研究收益或机制成立均不能自动授权替换 |
| G4 独立确认 | 方法/超参冻结后，未参与选择的数据仍支持主张 | 撤销泛化主张，保留已完成课程交付 |

G1/G2属于现象与机制证据，G3属于研究收益，G3-R属于系统替换，G4属于泛化；分别判定，不能相互代替。未来实验采用下列框架；已有冻结协议的判定优先，不能追溯改写。

### 7.1 研究价值、机制证据与baseline替换分开判定

2026-10-25用户确认采用三轴评价。这里的“研究价值”指值得进一步确认的可检验收益或见解，不等于论文录用，也不要求所有指标/类别/seed同时严格上升。数据泄漏、错误实现、不公平预算或事后选参属于资格失败，不能用平均收益抵消。

| 评价轴 | 事前冻结与完整报告 | 判定与可支持的结论 |
|---|---|---|
| 研究收益（G3） | 唯一主要指标、主baseline、最小有意义效应δ、允许代价ε及理由；同数据/特征/几何/正常预算控制；配对差与区间、逐类/seed/条件、FP/FN、小缺陷及成本 | `SUPPORTED`：主效应和精度均达标，代价在预设范围内，仅支持预声明范围；`TRADEOFF_ONLY`：主要收益有证据但超出代价范围，不通过联合目标且不能替换；`INCONCLUSIVE`：区间不能区分有意义收益与无收益/不可接受损失；`NOT_SUPPORTED`：充分精度下仍未达预设最小收益或被更简单对照支配 |
| 机制证据（G2） | 同信息/同预算强简单对照，破坏所主张关系的负控制，预声明关键对比与多重比较处理 | `SUPPORTED / INCONCLUSIVE / NOT_SUPPORTED`单独报告。简单法同样好时，复杂机制的必要性未建立；区间宽不能宣称等效；某个破坏控制不下降也须结合检验能力解释 |
| baseline替换（G3-R） | 使用场景、当前baseline、normal-only阈值规则、Recall/小缺陷/FPR/资源保护合同及独立确认要求 | 只有全部替换条款通过才记`ELIGIBLE_FOR_REPLACEMENT`，仍非自动部署；任何保护失败记`NOT_ELIGIBLE`，证据缺失记`UNDETERMINED`。不要求所有指标提升，但不得隐去已约定的保护项 |

`INVALID`单列用于输入、实现或评价资格失败，不冒充方法负结果。诊断揭示可重复机制或否定某一解释，可以形成研究见解；不能因此把方法的`NOT_SUPPORTED`变为性能成功。原版本的`NO_GO`标签和停止动作始终保留。

### 7.2 未来实验的效应量与统计合同

1. **先定主张再定数值。** 降误报候选可选择normal-only固定工作点的macro FPR下降作为主指标，并设Recall/小缺陷非劣界；排序候选可选择I-AUROC或Pixel AP等一个主要指标。多个共同主指标须预声明联合规则或多重比较控制，不能从结果中选赢家。纯二值gate不改变原连续分数时，不以原AUROC/AP宣称其增益。
2. **δ和ε不是顶会通用门槛。** 在读取候选评价结果前，由错误代价、实际可减少的错误数、既有baseline波动及可用样本精度确定，写明绝对百分点与计数分母；相对改善另列。每项δ/ε必须有数值、单位、方向和理由，不填写就不能开始新的确认性评价。正常校准预算和阈值顺位同时冻结；测试标签最佳F1或固定测试Recall得到的阈值只能作明确标注的oracle诊断，不能替代部署工作点。
3. **默认新确认实验用配对95%区间。** 将主效应统一为正值表示收益，事前规定其置信区间下界达到δ才支持有意义改善；受保护指标统一为正值表示退化，区间上界不超过ε才支持非劣。点估计通过而区间未通过记`INCONCLUSIVE`，不把“不显著”当作无退化。多重比较时使用预声明的调整后区间；已有实验的置信水平与算法不受本默认规则影响。
4. **按独立来源重采样。** 同一原图的seed/扰动必须成组保留；已知拍摄或近重复组按组处理，未知来源披露局限。报告reference抽样mean±std，不能把多个seed/条件当作独立扩样。精度不足先给预算与可识别效应分析，不靠无限加seed或事后扫参“做显著”。
5. **完整呈现取舍。** 主表同时列总体/宏平均与每条件指标、FP/FN计数、逐类/seed差、含小缺陷图像新增漏检及原小区域hit/coverage损失。报告绝对/相对误报变化、受益与受损原图身份、运行/拟合成本和支持库规模；同图多次判断不冒充独立图像。raw map与最终gated mask分开。性能收益若伴随明显成本增长须按预设成本上限判断。
6. **通用主张另过G4。** development收益只支持继续研究。方法、超参、δ/ε和确认样本身份冻结后，才在未参与方案/门槛选择的数据上检验；两个数据集都已被用来选方法时，不能仅因“跨数据集”就称独立确认。允许代价不等于允许事后挑类别或把失败子集排除。

未来实验的最小冻结字段为：`primary_metric / comparator / delta_min / harm_metrics_and_epsilon / aggregation / operating_point / pairing_unit / interval_and_multiplicity / confirmation_ids / cost_cap / decision_rules / freeze_commit_and_time`。这些字段补充§5.7，不创建另一份实时状态入口。默认框架只有在这些字段齐备后才能形成可执行的新门槛；本次不凭文献的分数差臆定一个数值。

### 7.3 当前ContextNormal按原协议完成，不追溯改判

用户明确要求当前ContextNormal继续按原协议完成。本次仅修改研究计划，不更改runner、评价器、执行预算、输入、臂、参数、预测或结果；不启动、重启或追加实验。当前执行与资源状态仍由原任务维护，本文不复制其PID或阶段进度。

锁定本次文档核对的[原方法协议](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/90cb3b9d30019f57f821459e971080c33f01ab58/research/outputs/context_normal_v1/experiment_protocol.json)：SHA256 `0ecdd1e6d6cb1dc250e6951c2624ca08e8c3a1fc9c17650ec897c5c1e3fb1d2f`。已记录的CUDA来源/数值一致性修正不因本次文档而撤销，也不用于改变科学门槛。原协议、源码修正与运行回执仍为执行依据。

- 原四臂HF、CenterNormal、ContextNormal-v1、ShuffledPair，六类/3seed/四条件与完整矩阵保持。
- 原screen仍要求总体FP严格下降、每条件macro FPR不升、每条件macro Recall不降、含小缺陷图像零新增FN、原small-component hit不丢失且coverage不降；任一保护失败仍按原协议`NO_GO`并停止，不调q95、donor数、环宽或按类别挽救。
- 原机制比较、配对bootstrap与两项97.5%区间判据保持；本节的新95%默认值不覆盖本轮。四臂不能事后挑赢家，简单中心匹配或打乱配对的结果按原解释边界报告。
- 结果交付首先给出**原协议判定**，再描述收益、代价、机制证据和不确定性。可以注明“替换失败但观察到值得研究的现象”，不得用新轴标签追认本轮确认性成功、覆盖原receipt或继续被停止的阶段。
- 若后续需要容许非零召回代价，须在新版本中事前冻结ε及理由，并用适当独立确认验证；当前旧六类不能通过改标签重新成为holdout。旧EA及其他历史`NO_GO`同样不改判。

### 7.4 文献用于校准研究预期，不用于事后降低门槛

`AUTHOR_RESULT`（2026-10-25核对，非独立复现）：[PNI，ICCV2023，作者v3表1及§4.2](https://arxiv.org/html/2211.12634v3)报告PatchCore→PNI的MVTec I-AUROC为99.10→99.56；[INP-Former，CVPR2025，表2/3](https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf)报告多类别VisA相对Dinomaly的I-AUROC上升但Pixel AP下降。核对范围是相关表格文字与实验说明，不代表全文图表审读或作者实现复现。PNI的FP/FN分析使用最佳F1阈值，不能与本项目normal-only校准直接比较。

[CVPR2025审稿指南](https://cvpr.thecvf.com/Conferences/2025/ReviewerGuidelines)要求结合技术正确性、贡献、新颖性与影响判断，不把未超越SOTA本身视为拒稿理由。这支持区分研究贡献与替换合同，不构成“提升多少即可录用”的阈值。已发表样本不能用于估计录用概率，也不能证明ContextNormal已具备新颖性。


### 7.5 既有结果的回顾审核

2026-10-28完成[跨分支台账](../research/outputs/results_audit_v1/README.md)，覆盖127个结果/准备目录与94条阶段记录，并对关键历史表执行有界CPU复算。逐项区分研究收益、机制证据、替换资格、测量支持、工程失效与未运行；原冻结判决均不改写。它补齐§7.1在历史结果解释中的应用，不构成新实验、事前注册或泛化确认，也不授权恢复停止路线。当前任务与PR仍只维护TASKPLAN。

## 8. 交付顺序与复核职责

| 顺序 | 交付物 | 依赖 / 责任 |
|---|---|---|
| 首轮准备 | 本路线、初步文献重叠表、既有score的CPU审计与复现命令 | A统筹；独立复核来源、数值及结论边界 |
| 课程闭环 | 完整十二类基线交付及复核、课程报告整合、代码/Demo准备 | B交付数据/基线，A复核与写作；不等待新研究方法 |
| 研究立项检查 | 一个主假设、最小反证矩阵、确认数据用途和预算、停止规则 | A设计，B复核；只推进一条主线 |
| 正式机制/方法实验 | 冻结协议后的完整矩阵与失败日志 | 数据/实现资格、明确资源和新的运行安排齐备后执行 |
| 论文级扩展 | 按主张补强方法、跨数据集/模型或自然变化验证，形成可复现论文证据 | G1–G3支持后安排；不预先承诺通用插件或特定投稿期限 |

首轮可行性阶段建议按约两周的工作量规划，属于排期建议，不是 GPU 授权或成功承诺；实际排期与剩余任务只更新TASKPLAN。所有阶段复用现有证据入口，新的CPU审计只保存脚本和机器回执，不另建同义计划/总结文档。
