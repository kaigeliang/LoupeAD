# 从裁块误报出发：RegAD / DRAEM深读与架构修订

2026-11-06；**LITERATURE_REVIEW / DESIGN_REQUIREMENTS / NOT_IMPLEMENTED / NOT_RUN**。本轮用户要求细读RegAD和DRAEM、查找真实局限并让新方法针对局限设计；延续“不跑实验”。A负责DRAEM与综合，B crop_review独立审RegAD和反对式复核；0模型加载、0forward、0训练、0新评分、0测试、0GPU、0新测试GT解码。当前状态以[TASKPLAN](../../../TASKPLAN.md)为准。

**判断：旧版“冻结DINO粗Top1＋成对RGB残差decoder”尚不足以补上两文的核心缺口，不能直接实施或称原创。** 本轮将候选收窄为“保留query原坐标细节的、由区域外上下文约束的正常参考比较”。这是新的设计要求，不是已冻结计算图，更不是方法有效或全球新颖性结论。

上一版完整定义可从Git `98430b75e82d3e2aec497954bf64a78f8c898a22:research/outputs/reference_difference_design_v1/README.md`恢复，SHA256 `9948fdaa2a7ab2c533ef2603fb93f347c3ac3338d2c780b2aa595344cdd7def3`。原[source_audit.json](source_audit.json)、[b_history_review.json](b_history_review.json)、[b_design_review.json](b_design_review.json)原字节保留，**只绑定旧版**；旧PASS_DESIGN_CLARITY_ONLY不自动覆盖本次修订。新版来源和阅读范围见[literature_audit.json](literature_audit.json)。

## 1. 与我们真实失败的关系

[裁块小试](../crop_fusion_pilot_v1/README.md)：379test含全部251normal，官方51FP/18FN、Hi融合71/7、Lo融合53/10。细节提高检出，同时正常烛芯、蜡边、PCB边缘、织纹也响应。相同读出W对照23新增FP中9例分数未升而阈值下降更多；20cal上尾问题不能归因于全部结构错误。新增FP20/24与稳定TN10/12均有更近cal邻居，不能据此宣布参考覆盖是FP特有原因。

所以论文缺口只能提供机制假设，**不能反向认定本地24个新增FP已由配准/缺件解释**。新架构也不能保证20cal的q95对应未来5%FPR。

## 2. RegAD：配准有价值，但像素保真与少样本统计仍有边界

作者论文：[ECCV2022，Registration based Few-Shot Anomaly Detection](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840300.pdf)。官方代码固定[5e2c1f8c18d302b0354471567846fee3ed2ff063](https://github.com/MediaBrain-SJTU/RegAD/tree/5e2c1f8c18d302b0354471567846fee3ed2ff063)。

### 实际做了什么

§4.1–4.3：其他类别正常图对训练Siamese/SimSiam式特征配准，ResNet前三阶段使用STN；目标少量正常support经增强后拟合逐位置Gaussian，用Mahalanobis评分。**推理不是query和某一reference共同输入网络后获得一张成对warp**；单图STN与目标正常统计必须分开理解。

论文§4.3 pp7–8写先算异常map、再逆三个空间变换。当前官方`models/stn.py:245–271`则先将各层features逆变换后存为`stn*_output`，`test.py:138–158,182–215`再建位置Gaussian/评分；不能把“canonical位置Gaussian”和“原位置feature Gaussian”混成同一路径。`test.py:173–180`另算predictor/encoder余弦量，但最终返回的是Gaussian map，不能把前者当实际detector。

### 有证据的局限和不能越界的推断

| 证据类型 | 内容及定位 | 对我们设计的约束 |
|---|---|---|
| AUTHOR_LIMITATION / VERIFIED | §5.3 pp12–13作者明确解释：逆空间变换有信息损失/不精确，因此像素定位增益有限。Table5 K4 MVTec：+STN Image AUROC86.4→88.2，Pixel95.9→95.8；MPDD57.7→68.8、94.1→93.9。图像级增益未同步转化为像素定位增益 | query细节不应反复warp/inverse；normal对应与query证据应分开走。但“不warp query”不保证encoder和decoder保真 |
| CODE_OBSERVATION / VERIFIED | `models/stn.py`的STN为每层单一全局affine族变换（MVTec默认rotation+scale），不能表达任意局部形变 | 不把更自由的形变当自动修复：自由warp也可能将缺陷解释掉；局部错配是待验证风险 |
| CODE_OBSERVATION / VERIFIED；原因属OUR_HYPOTHESIS | `test.py`拼接448维特征，增强实际22K（不是所有变换组合）。K4=88个相关增广样本，去均值协方差rank至多87，代码加0.01I后可逆 | 不说“协方差不可逆”。单位置Gaussian、增广相关和正则主导可能影响模式/尾部，但未实验证明它们导致原文哪类失败 |
| AUTHOR_RESULT / VERIFIED | supplement §2.3：64→128 support，MVTec Image95.5→95.9，MPDD82.3→83.2，收益趋于饱和 | 加来源不是无限解法；也不能从饱和反推Gaussian一定是原因 |
| CODE_OBSERVATION / VERIFIED | `train.py:81–82,94–138`每epoch读取目标test，按image+pixel AUROC之和保存best（129–133） | 这是当前公开训练脚本的target-test选模边界，不能照搬到严格测试隔离协议；**不能据此指控论文全部分数来源** |

统计表局部差值只支持上述原文设置；MPDD主结果68.3与Table4/5的68.8有文内差别，不能混为同一数值。来源训练使用其他类别正常图；RegAD-L目标support本地训练另列。均不能与我们仅K4正常拟合的预算直接比论文分数。

## 3. DRAEM：学会比较不等于知道此处应有什么

作者论文：[ICCV2021 / arXiv2108.07610v1](https://arxiv.org/html/2108.07610v1)。主PDF10页，读§1–5方法/实验/消融，目视p4 Fig3–5、p6 Fig6–7/Table2、p7 Fig8/Table3。官方代码固定[2dbf67397ab5c10a1494e5ae70ab59a25d7c35ef](https://github.com/VitjanZ/DRAEM/tree/2dbf67397ab5c10a1494e5ae70ab59a25d7c35ef)。补充材料仅取得作者PDF的搜索提取文字（§1–3与Table1）；直接PDF403，未目视补充图1–7，不冒称完整补充审图。

### 实际做了什么

§3：重构encoder-decoder将合成异常输入映射至正常外观；判别U-Net读取`concat(input,reconstruction)`，联合L2+SSIM+focal训练，输出异常map。不是固定RGB差分，也不是普通query-only分类；`train_DRAEM.py:66–80`重构未detach，判别梯度能反传重构网络。§3.4与`test_DRAEM.py:103–107`用21×21平均后max作图像分数，像素map直接用softmax异常通道。

| 证据类型 | 内容及定位 | 对我们设计的约束 |
|---|---|---|
| AUTHOR_LIMITATION / VERIFIED | §4.1 p5、Fig6 p6：晶体管引脚缺失后，缺失位置变为正常背景；模型主要检出断口小区域，未覆盖应有引脚的整段 | 判断需依赖“此位置按上下文/参考应有什么”，不能仅学异常纹理。此例不是本地全部FP的根因，也不是所有背景型异常必漏 |
| AUTHOR_RESULT / VERIFIED | Table3 p7：只判别Disc为93.9 image/62.5 pixelAP，完整DRAEM98.0/68.4；固定SSIM重构检测83.9/47.5。学习比较已有实证价值 | 不能把“联合比较”当我们的新贡献；新结构须胜同容量、同监督的DRAEM式联合输入控制，而非只胜弱paste头 |
| AUTHOR_RESULT / VERIFIED | Table3：换ImageNet纹理97.9/67.9；矩形mask96.9/65.1；同色块96.2/56.5。去opacity/aug使pixelAP降至64.3；只opacity可达68.4 | 作者消融支持一定合成泛化，不能说DRAEM只会识别Perlin或必须使用DTD；也不能据此保证K4训练仍泛化 |
| CODE_OBSERVATION / VERIFIED | `train_DRAEM.py:30–56`每类独立随机初始化两网络，用该类train/good与外部纹理训练，非few-shot方法；`data_loader.py:76–89,107–153`有合成来源和正常augmentation | 我们只用K4、不用DTD的条件更苛刻。若缩到K4，必须称预算受控变体，不叫论文原版复现 |
| CODE_OBSERVATION / VERIFIED | 官方256×256；`data_loader.py:26–28`RGB和mask默认cv2 resize，`test_DRAEM.py:122`mask转uint8；不同于我们原尺寸评价 | 微缺陷信息/边界评价可能受影响，但本轮没有重算影响，不能宣布这是其漏检根因；不把修改几何后的成绩称原版 |

另有论文/当前代码偏差：论文§3.3 anomaly-texture opacity∈[.1,1]，代码`data_loader.py:126–129`原图权重beta∈[0,.8)，纹理权重1−beta∈(.2,1]；paper原图rotation ±45°，code可±90°；学习率日程也不同。它们是复现契约差异，不是本轮发现的科学失败或已证bug。Fig6药片整片GT与黄点响应的分歧是作者指出的标注歧义，不能和引脚缺失混为同一模型缺陷，更不能自行改GT救分。

## 4. 因此怎样修改我们的候选

**研究目标（OUR_HYPOTHESIS / UNVERIFIED）：在正常对应存在歧义时，让区域外上下文提供正常比较位置，同时在query原坐标保留局部细节，比独立1NN、query-only合成头和普通双输入网络，更能区分正常局部变化与真实缺陷。**

设计要求而非执行冻结：

1. **正常解释分支与细节证据分支分开。** 正常分支读取合法reference及待检区域外上下文，提出“此处可比较的正常模式/位置”；细节分支只在query原网格提取高分辨率RGB特征，不warp后再逆回。仅reference侧采样至query坐标，减少对query证据的重采样渠道。它不能解决reference本身采样损失。
2. **被检查的局部差异不能自己挑一个最像的正常解释。** 旧版同一query token全局Top1仍可能随缺陷改变锚点，因此撤回作为当前完整方案。新候选要求对应/解释对该局部输入有明确排除范围，位置与模式在见到细节残差前确定。**只遮DINO输出中心token不够**：全局attention已传播中心内容；严格排除需RGB先遮后重编码，或有已知有限感受野的独立context分支，并保留guard band。此实现、覆盖窗口、额外成本尚未冻结；mask本身可能造伪迹，多处/大缺陷仍可污染区域外上下文。密集遮挡重编码可能需要多次forward，不能沿用旧“一次DINO”成本设想宣称更快。
3. **保留不同reference模式，比较实际残差。** 不先平均不同正常RGB或强压成单个位置Gaussian；用每source合法正常对应形成显式成对残差，由局部decoder产出统一field，无raw-query细节分类旁路。禁止从待检中心差异反向选最有利source/offset。多source聚合尚未定：min残差可能解释掉缺陷，mean可能惩罚合法稀有模式；若用待检中心选mode，又破坏输入隔离。旧等权平均不能视为已解决模式歧义；不能用低confidence乘分数把真缺陷与FP一起压掉。
4. **缺失位置只在上下文可识别时有希望。** 若正常reference和区域外信息足以确定“这里应有引脚”，缺失后的普通背景才有结构差异可比。若K4本来就含合法有/无两模式、pose歧义或从未覆盖该正常模式，网络不能凭空判合法性；不声称能解决全部缺件、全部纹理或任意正常外观。

这改变正常对应与证据的输入依赖，超出末端阈值/分数融合；但**构件并非全新、完整架构尚未闭合**。ContextNormal已有外环选对应、中心验证；masked reconstruction也已有[UniAD（此轮仅作者摘要）](https://arxiv.org/abs/2206.03687v3)，正常prior双流已有[PNPT（此轮仅作者摘要）](https://arxiv.org/abs/2406.11507v1)。因此“中心遮挡＋参考＋残差”仍不能作为已成立原创主张，须继续核最近先例，而不是直接开跑。

不采纳的伪修复：

- 更自由的warp：可能降低错配，也可能将缺陷对齐掉；没有保护保证。
- 更大的bank/单位置Gaussian换名称：不解决少样本未知正常模式。
- 反向覆盖、普通Hungarian/OT或未匹配部件：项目历史已有STOP或ObjectCore/UniVAD等近邻，不在本轮恢复。
- 置信度缩分、重新选q95/把cal加入bank：可能重演少FP多FN，不是目标。

## 5. 项目内重复和真实反证

范围：[19家族/168目录历史图谱](../research_evidence_map_v1/README.md)作索引，重读下列原报告和关键源码，源哈希见[source_audit.json](source_audit.json)。不是全部远端资产/所有版本的重新复现，也不是全球检索穷尽。

| 已有路线 | 已做过/结果 | 本候选的区别及必须面对的反证 |
|---|---|---|
| Hi/Lo裁块、decoupled.py | 独立编码/距离后融合；解耦回放53FP/10FN | 换成RGB成对差异编码和统一field；若仍只是选择Lo/Hi输出，属于重复 |
| deep_to_mid / joint shared index | [跨层实际852forward，未建立新增收益](../residual_failure_audit_v1/README.md#深层对应与中层细节核验)，深层选jD、在中层同jD评分 | “粗语义定位细节”“同一个正常对应”已经做过；唯一待检差别是RGB细节encoder与学习的跨输入残差decoder，不能只换层/距离 |
| ContextNormal | 外环选择reference，再检查中心；结构对应更合理但无额外检测收益 | 不以中心距离/上下文门控作证据；若仅把该检索结果送入固定距离，仍重复 |
| normal_context | [固定正常K/V替换query交互](../normal_context_v1/README.md)，AUROC72.12%对官方96.18%，有真实负结果 | 本项目早已做过编码中引入参考；本候选不替换DINO attention，新增RGB残差证据路径。不能声称首次reference-conditioned encoding |
| coupled_normal_simplex / BNM | 同正常顶点跨层共享组合/索引，未建立机制额外收益 | 不用正常凸重构误差或瓶颈距离；但共同约束本身不构成可靠缺陷语义 |
| pixel-paste MLP | [仅query冻结DINO特征上的合成分类](../pixel_paste_head_v1/README.md)，少FP伴大幅增FN | 输入为跨图RGB差异并训练细节encoder；同容量query-only是不可缺强对照，不能只与弱旧头比较 |
| ordinary/局部增量保护 | 逐token低秩适配、正常不变性/上尾/编辑增量保护，真实评估无额外保护优势 | 不再做另一种增量保持loss；本候选改变输入依赖与证据生成结构，跨source强一致性不默认加入 |
| SPACE/RTC | 重实现及残差一致性未建立相对DINO优势，用户已停止 | 不恢复teacher–student重建残差传输，也不拿换骨干/训练时长当新机制 |

**查重判断：部分构件与动机高度重叠；在已核历史中，未找到同时满足上述全部要求的已完成实现。** 当前计算图尚未闭合，不能严格证明不同构，只足以保留设计要求，尚不足以获得科学或新颖性GO。B已指出跨层与ContextNormal是更直接近邻，已纳入，而非只与较远的旧paste头比较。


新增历史边界：[RESEARCH_SCOPE](../../../docs/RESEARCH_SCOPE.md)已记录正常配置/缺件、reverse coverage、ObjectCore/SAM-LAD、UniVAD transport与ContextNormal等探索。此轮重读了对应段落，没有把“缺失部件”“上下文”“互惠/容量约束”重新登记为空白。也未恢复已停SPACE、局部收缩或光度校正。

## 6. 以后怎样证伪，而不是继续堆模块

本节仅列证据需求，**未运行、未形成完整可执行协议**。

| 要检验的主张 | 最少需要的强对照及失败解释 |
|---|---|
| query原坐标保留细节确有价值 | 相同正常解释/decoder、相同容量/训练，query warp+inverse vs只采样reference；加固定RGB差分与旧deep_to_mid对照。只有避免一次插值不等于提高检测 |
| 局部排除能防止异常改变正常解释 | 全query参与对应 vs严格区域外对应；合成局部编辑前后锚点变化只是机制代理，最终须看真实缺陷/正常图；分清正常模式选择变差的代价 |
| reference与学习比较真正有用 | 同容量query-only；同容量DRAEM式concat；固定配准残差；已有ContextNormal；正确/错位reference只作机制诊断，不能替代强控制 |
| 不是把所有响应一起降低 | 全部normal的固定cal-q95 FP、全部anomaly的FN；pixelAP/PixelAUROC、背景救回单列。保留不受新架构影响的官方AD/W_map_top1/Hi/Lo对照 |
| few-shot下可学而非背K4 | 真实拟合来源只有K4，跨source留一、不能把ri任一变换放support；20cal仅阈值、不选checkpoint。train3/infer4数量差异与K1资格仍未解决 |

RegAD原预算（其他类别normal预训练）/DRAEM原预算（全目标normal＋外部纹理）与目标K4严格控制分两层，不能将论文98.0等数当本项目baseline。全部旧test已暴露为开发，日后独立验证须先核身份/暴露，不用当前错误选mask、loss、支持图或阈值。

本轮可保留的结论是**文献确定了两个真实局限，并据此否决旧设计的过强解释、形成更具体架构约束**；尚无新颖性、有效性、速度、鲁棒性或执行GO。参数量、损失/监督、正常模式聚合、计算预算与最近公开方法查重仍需完成；不因阅读完论文而自动启动实验。
