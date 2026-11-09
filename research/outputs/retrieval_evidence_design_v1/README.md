# 检索条件证据解码器：架构与验证设计

**AB-016｜DESIGN_ONLY / NOT_RUN。** 用户要求保留官方深层特征与跨位置检索，从正常热点和真实缺陷混淆出发排重、定方案，先不跑实验。本轮只读历史、论文和元数据，写设计；没有训练、模型推理、新评分、GPU任务或新图像/GT解码。方法尚未实现，收益和全球原创性均未成立。

当前状态只看 [TASKPLAN](../../../TASKPLAN.md)。机器规格见 [architecture_protocol.json](architecture_protocol.json)，来源及旧文件哈希见 [evidence_manifest.json](evidence_manifest.json)，B的历史排重与最终设计审查分别见 [b_history_review.json](b_history_review.json)、[b_design_review.json](b_design_review.json)。任务分支 `research/retrieval-evidence-design` 基于 `78ff3e6308c7a708eee2ff0538bb10c6fe3c5dae`，依赖未合并研究链，不假定dev已有这些内容；不合并、不修改报告。

## 1. 解决什么，为什么保留官方主干

目标是**降低正常局部结构造成的误报，同时保护真实缺陷检出**。这轮先研究clean检测证据；拍摄条件鲁棒性、速度收益和未见语义推广都不是当前已验证结论。

已有证据是：

- [深层位置对照](../deep_position_control_v1/README.md)中，相同深层特征与读出，跨位置检索51FP/18FN，严格同格43FP/63FN；Pixel AP40.49%降至31.65%。搜索范围和候选数量同时改变，不能把全部差异归于配准。
- [ContextMixture](../context_mixture_pilot_v1/README.md)把检测证据替换成同位置RGB/stem残差后26FP/124FN，未发现确定评分数值BUG；不能据此认定所有正常参考比较都无效，也不能继续把低层同格差异当可靠主干。
- [局部收缩](../local_contraction_v1/README.md)减少误报却丢58个原TP；[粘贴头](../pixel_paste_head_v1/README.md)和高斯特征噪声头也未证明合成监督可以迁移为真实检出。正常距离高、来源不同、峰来自产品内部，都不是缺陷的充分条件。

**OUR_HYPOTHESIS：** 官方最终DINO特征已经存在但被单个距离标量压缩的查询—参考关系，可能帮助区分部分正常热点与缺陷。学习一个保留多来源局部关系的比较网络，比重新定义距离、硬限制位置或单独分类查询特征更值得证伪。它不产生原特征没有的信息，不能恢复完全无深层响应的缺陷，也不能从K4推导未知的产品验收规则。

## 2. 排重结论与公开先例

范围为现有系统证据图、相关冻结实现/设计及B列出的12类历史；不是穷尽所有远端分支或全部文献。旧STOP/NO_GO不重启，旧设计未运行也算已经提出。

| 已有路线 | 本方案必须区别之处 |
|---|---|
| 同格RGB/stem Gibbs混合、硬/软正常模式选择 | 使用原final-DINO全位置检索；不先选一个模式再算低层差异 |
| anchor-edge、位移、局部Gram谱、来源投票/反向竞争 | 不新增固定几何/投票分数；比较网络须胜过信息受限的简单读出 |
| coupled simplex跨层共享重构 | 不线性混合参考为原型、不解凸重构系数；学习查询与多个检索邻域的交互 |
| matched intervention、已设计的双向内容转移AB-007 | 推理不替换RGB、不重编码干预图；不把“证据随内容移动”再包装为新方向 |
| query-only高斯噪声头/像素粘贴头 | 同预算query-only、残差头必须同时比较；新头或有符号残差本身不是贡献 |
| 既有signed-residual草案、learned paired decoder草案 | 这些概念已经提出；本次新定的是final-DINO全位置多来源解码器的具体算子、训练角色和否证协议 |
| 增量保护适配 | 不训练DINO/adapter、不约束教师编辑增量；跨bank约束仅是概率正则，不是缺陷守恒 |

公开方法核查按来源主张区分：

- **AUTHOR_METHOD / VERIFIED：** [RegAD](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840300.pdf) §3–4介绍few-shot设置、正常图成对注册训练及目标参考统计建模。[DRAEM](https://openaccess.thecvf.com/content/ICCV2021/papers/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_ICCV_2021_paper.pdf) §3联合输入与重建结果进行合成监督的判别分割。配对比较、学习差异和合成分割不是新概念。
- **AUTHOR_METHOD / VERIFIED：** [InCTRL v1](https://arxiv.org/html/2403.06495v1) §3.3–3.6已有跨位置最近邻距离图、残差学习和辅助数据监督；[ResAD v1](https://arxiv.org/html/2410.20047v1) §3及§4.1已有最近参考向量残差、分布估计和随机参考训练。不能宣称向量残差、参考随机化或冻结骨干新颖。
- **AUTHOR_METHOD / VERIFIED：** [ResAD++ v1](https://arxiv.org/html/2509.23741v1) §3扩展正常残差约束和分布匹配；[IDEAL v3](https://arxiv.org/html/2605.23231v3) §3–4使用正常和异常参考、局部正常变化子空间及偏差注意力。不能把“抹去正常变化/学习偏差方向”当空白；本方案不读取目标异常参考。

以上主要阅读方法与设置章节，未完整核验全部附录/表格、未逐行审所有作者代码、未复现作者结果。由这些先例推导的窄差异只是**官方final-DINO不动、多来源检索邻域联合解码、明确正常难例与配对bank训练及严格控制**；这是项目内待检验的具体新架构假设，不是已成立的原创范式。

## 3. 完整架构

```mermaid
flowchart LR
  X[查询图] --> F[冻结官方final-DINO]
  R[K4正常参考与原8旋转] --> F
  F --> N[原全位置1NN 距离d0与keep]
  F --> P[每来源top4检索邻域]
  P --> H[共享查询参考比较器]
  F --> H
  H --> S[来源集合解码器 输出z]
  N --> M[逐格有界残差修正]
  S --> M
  M --> O[原后处理 top1% 与normal-cal q95]
```

### 3.1 完全固定的原检测分支

沿用上一轮官方源码、权重、native几何、`dinov2_vits14`最终384维特征、FP32 L2归一化、agnostic query keep、全部K4×8旋转参考token、全空间最近邻及半平方L2距离`d0`。**参考bank不做keep过滤**，keep只控制查询评分格。原分支不改mask、距离、精度或搜索候选。检索与encoder均停止梯度；所有学习发生在新头中。

每个查询格另取**每个原始参考来源top4**匹配，合并其8旋转的全部空间token排名，共16个中心，无参考keep过滤。原全bank最佳匹配必在其中；这是辅助网络的证据摘要，不替换原1NN或缩小其bank。并列沿旧manifest的旋转/token顺序。不对物理同一区域的不同旋转去重，top4可以是高度相关的同一外观；16个中心不能算16个独立正常模式。

### 3.2 查询—参考比较器

每个中心读取查询3×3与该参考中心3×3的**最终深层**token；不读取RGB/stem/mid、文件名、绝对图像坐标、异常类型或GT。邻域相对偏移可编码，参考窗口在其原旋转画布上；不承诺物理配准。邻域越界采用零值加valid mask，中心不因邻域越界被移出bank，画面内keep外邻居仍可读取。

规格固定、参数可训练的共享384→96投影P属于新头，9个共享可学习相对位置向量E零初始化。令`Q=P(q_window)+E, R=P(r_window)+E`，计算`A=MHA(LN(Q),LN(R),LN(R))`、`T=Q−A`、`H=T+FFN(LN(T))`；无效参考邻居作为attention key mask，无效查询邻居在输出置零。3头cross-attention的head维32，FFN为96→192→96、GELU、pre-LN、LN eps1e-5、无dropout。关系输入拼接对有效查询9格`H`的均值（以有效格数为分母，使全部查询邻居有实际计算路径）、`P(q_center)−P(r_center)`、`P(q_center)⊙P(r_center)`及该匹配的`log(d+1e-8)`；289→96→96共享MLP（中间GELU）生成匹配embedding。

同来源4个匹配embedding均值后得到4个来源embedding；一层标准pre-LN残差self-attention（3头、96宽）及残差FFN96→192→96建模来源集合，再拼接集合mean/max，192→96→1（中间GELU）输出`z_p`。这里聚合的是可学习关系embedding，不是两个独立检测分数的平均。来源无位置/ID编码，重排来源应不变。

网络在所有原keep查询格上运行，不只看历史最高峰；keep外输出仍为0。无独立query-only分数旁路，但**这不保证依赖参考**：网络仍可能忽略注意力，或从残差与参考恢复查询。必须由信息消融与真实评估检验。

### 3.3 输出与保护边界

最终格图唯一主公式：

`M_p = keep_p × d0_p × exp(tanh(z_p))`。

最后一层权重/bias零初始化，`z=0`必须精确回到官方格图；训练后的公式允许升降，**没有官方报警OR**，因此才可能撤销原FP，也可能撤销原TP。原后处理保持线性上采样＋Gaussian sigma4；image score仍为官方格图top1%，同每类20cal的linear q95、严格`score>tau`。不临时换max或像素top1%。

逐格修正范围为`[e^-1,e]`，原零响应永远为零。由于原后处理、top1%和q95保序且正齐次，候选image score与tau分别都在原量的该倍数范围内；若原score≤`e^-2×tau0`，此首版必然无法救回。它只检验已有深层证据的重新判别，不声称解决全部弱响应漏检；失败后不按test扩大修正范围。

## 4. 正常模式如何提供，训练监督从哪里来

**不先强选一个正常模式。** 保留四个来源、每来源四个检索邻域，由比较器联合解码；“一致/不一致”本身不直接贴缺陷标签。没有从normal-cal选局部模式，也不把测试正常热点作为训练难负例。

K4不足以同时提供互不重叠的query与两个K4 bank。首版不使用LOO3训练再当作K4推理等价，改为明确的**辅助正常训练设置**：

| 角色 | 冻结规模与用途 |
|---|---|
| 四目标类 | VisA candle/pcb1，MVTec AD capsule/carpet；全部不参与头训练或proxy选择 |
| 目标reference | 原K4/seed0，每类4原图×8旋转；总16原图，唯一目标正常memory |
| 目标calibration | 原20/类，总80原图，仅各臂q95；不拟合、不入bank、不选择checkpoint |
| 辅助正常 | 其余VisA10＋MVTec13类，各12正常训练原图，合计276：每类9fit、3source-heldout proxy-val，共207fit/69val |
| 目标评价 | 原379历史test：全部251normal＋每类前32anomaly，共128anomaly；不选错误子集 |

辅助图只从已有官方normal train元数据选：先剔除该类冻结20cal、受保护/未暴露确认角色、字节/解码近重复组冲突，再按规范路径排序取前12，前9fit/后3val。图像身份/采集组资格仍须未来预检并形成manifest；不足12或无法证明角色合法就停止，不从cal/test借图、不换类别补齐。只读旧metadata不等于完成276图资格。

**这是额外276辅助正常原图、目标K4＋20cal的设置，总预评价正常来源上限372；不是总预算K4-only。** 后续若要执行，需要用户明确接受辅助训练范围与上限。官方K4提供实际部署参照；架构/正则的因果归因依赖同辅助数据的学习对照。四类按dataset/class隔离，但aux capsules/pcb2/3/4与target capsule/pcb1有家族接近，不能称完全未见语义。以后评价全部27类必须重新设计class-heldout folds，不能拿本轮已训练23类作未见类别测试。

### 4.1 episode与局部编辑代理

每次从一个辅助类9fit中抽1个query原始来源，其余8个随机等分成两个不相交的K4 bank A/B，二者均为该类合法正常图、各含原8旋转。query的所有旋转/编辑不进入任一bank；bank之间也按原始来源排除。69个val只作query，bank始终来自对应9fit，不把val旋转作为参考。两bank的原始图数和旋转数相同；全部空间token数可能因native长宽不同而不同，必须记录，不能称候选数量完全受控。

每个fit原图预声明两种局部代理，各仅生成一份：

1. `self_paste`：在prepared RGB上，从同一图不相交窗口复制2×2 token像素块至另一个2×2窗口，硬覆盖，不用外部纹理。
2. `local_erase`：2×2 token窗口替换为窗口外围1-token环的逐RGB通道中位数，不混合、不生成模型修复。

中心在原keep且窗口可容纳的位置用固定源ID哈希种子选；没有合法窗口记录unsupported，不重选更有利图。两种操作都只是带位置标签的**合成变化**，可能仍是合法正常结构，绝不把mask等同真实缺陷标注。

另每图一份normal sham：根据源哈希奇偶选全图gamma0.95/1.05，保持normal标签。val额外一族训练未见的`scratch`：长28像素、宽1或3像素、水平或竖直线段，颜色为本图RGB中位数的逐通道`1−median`。位置/宽度/方向只由源哈希决定，不看任何真实test。所有编辑在prepared [0,1] RGB上，先编辑再原encoder；scratch只是transfer诊断，不自动成为后续训练族。

训练mask下采样为patch面积占比，≥0.5为正、0为负、其余忽略；实际BCE负格只从clean/sham抽取，不对编辑图的未编辑格施加正常BCE。scratch val用面积占比>0为代理受影响格并明确与训练规则不同。仅用当前视图official keep内格，额外记录编辑是否被keep排除、深层响应是否外溢；不按GT改keep。全局DINO attention使未编辑格也可能变化，不能声称局部监督已隔绝上下文污染。

### 4.2 损失与训练固定项

`z`直接接受normal/合成的balanced BCE；BCE不是对有界`M`做二分类，避免小`d0`导致正样本logit不可达。每step一个fit query，正常视图按step奇偶选clean/sham，编辑族按`floor(step/2)`奇偶选paste/erase。抽64个该正常视图格均匀采样＋64个两bank原`d0`均值前10%正常格＋128个选定编辑族正格（有放回）；top数为max(1,ceil(.1N))，并列row-major。正格为空记录unsupported，该episode只更新正常项，不伪造正格。两bank共用格集合。

`L = L_BCE + 0.1 mean[(sigmoid z_A−sigmoid z_B)^2] + 0.001 mean[tanh(z)^2]`。

bankpair只是普通辅助正则，存在`z(x,A)=z(x,B)=g(x)`的query-only捷径；它不能识别正常覆盖缺口，不能保证真实缺陷被保留，也不要求最终`M`跨bank不变。所有对照共享normal难例采样、原图、编辑、bank分配、更新次数及训练顺序；只有被消融的信息或损失改变。

固定seed0、AdamW lr1e-3/weight_decay1e-4、2000updates/头，FP32、无学习率/阈值/宽度搜索、无早停选优；最终step2000为唯一checkpoint。proxy-val不拟合，只报告normal尾部、sham、未见编辑族与bank稳定性；不以合成得分宣称真实有效。非有限值、无正格导致训练监督全空、预算或角色门失败就封存停止，不自动重试。

## 5. 最小验证矩阵：计划，不执行

### 5.1 对照必须齐备

| 组 | 固定臂与作用 |
|---|---|
| 旧强基线 | official native、Hi crop-fusion、Lo fusion；严格按原图/距离/readout/阈值身份复用，不搬论文分数 |
| 简单双层 | 原mid/deep独立检索的固定均值公式；先核对已有精确4类/相同cohort缓存，缺失要列明成本，不能用两类旧数字冒充四类对照 |
| 主候选 | 完整set decoder＋bankpair正则＋有界主输出 |
| 普通条件学习 | 同decoder去bankpair项，其他完全相同；主候选赢不了它就没有pair正则机制证据 |
| query-only | 同投影、attention层数/宽度与关系网络，但参考张量和参考距离置零；不能读取真实检索ID/位置。保留原`d0`仅在最终输出相乘，不输入头 |
| retrieved-reference-only | 查询张量及有符号差异/乘积/距离置零，只读所检索参考邻域；参考选择仍受query影响，所以不称完全无query信息 |
| distance-only | 只读原`d0`与16个匹配距离，其他张量置零；判断是否仅是多距离非线性读出 |
| residual-only nonlinear | 只读16个已检索中心的384维`q−r`向量，通过同宽MLP和集合解码，不读参考绝对特征或空间邻域；接近ResAD残差思想的受控判别对照，不称原ResAD复现 |
| signed-linear | 一个共享线性`w·(q−r)+b`对16匹配均值；无复杂交互，验证不是旧signed-vector草案即可解释 |
| shuffled-reference | 保留每query原检索距离标量，所有参考中心及其邻域在同类/同原始来源内按格和rank的固定循环半移错配，再训练完整decoder；两bank同样规则。破坏对应也破坏距离—特征自洽，不称完美单因素干预 |

共4个基础检测臂＋8个学习臂。信息消融沿用相同模块规格，但有效输入/活跃参数不同，**不冒称严格有效容量完全匹配**；另报告各头总/活跃参数及训练成本。单纯胜线性或错配不构成机制成功，必须胜query-only、distance-only、residual-only和普通条件学习。没有完整原ResAD/InCTRL复现或SOTA胜出主张。

### 5.2 先技术资格，再一次真实开发评估

1. 后续若获准实现：CPU toy检查矩形几何、来源重排、tie/边界、泄漏防护、梯度只在头、`z=0`全459query/cal与官方分数/图/阈值一致。复核旧587whole final缓存及score seal；官方每类first2正常cal全库NN误差≤2e-5。目标特征缓存不得以训练代码回写。
2. 辅助276来源manifest、历史用途、哈希/解码近重复组、query/bank/val原始来源隔离全部通过后才允许训练。旧代码/缓存缺资格即停，不换目标cohort、不静默丢强对照。
3. 八个学习臂按固定训练队列完成并封存最终权重及proxy-val结果；然后同80目标cal各自q95并seal。只在之后对全部379历史test评分，保存所有格图、原1NN、16参考身份、z与输出贡献。之后才能读取GT做评价；这不抹去该cohort已有历史暴露。
4. 一次报告全部臂；每类和macro的Image AUROC/AP、Pixel AUROC/AP（所有251normal为全零mask）、FPR/Recall及FP/FN；附AUPRO@0.30。用2000次按class/label分层、原图成对bootstrap说明条件于本K4/cal的不确定性，不把像素当独立样本。
5. 对所有移除/新增FP、救回/丢失异常逐图列margin、tau变化、原/新top1格GT支持；数值完整覆盖正常图。封存后视觉区分纯背景、正常产品结构、GT缺陷及不确定，不把GT外自动叫背景。无GT支持报警仍保留原TP数字，但不能计为缺陷机制救回。列出`head修正大而d0弱`、cal尾部共变以及修正饱和；本架构无KL，KL主导项标NOT_APPLICABLE。

### 5.3 预声明判断，不把每格指标都涨作为唯一标准

- **实用目标门：** 全379图上相对官方，FN≤18且FP≤46（至少净少5个正常误报）；每类FN不多于其官方值；Pixel AP macro至少保留官方40.4913%−1个百分点。报告所有新增FP/新FN，允许总体获益中存在个别替换，不声称逐图零风险。没有达到则本首版NO_GO，不选择最佳消融救主结论。
- **真实缺陷保护门：** 相对官方，按每类固定计数`R_GT=官方漏检/候选报警且其top1%评分格至少一格与真实GT有正面积交集`、`L=官方报警/候选漏检的全部异常原图数`，要求每类`R_GT≥L`。topk采用原k=max(1,floor(.01GhGw))、按M降序并以row-major打破并列；只认当前keep且M>0的实际topk格。格(r,c)映射到原图[ cW/Gw,(c+1)W/Gw )×[ rH/Gh,(r+1)H/Gh )，任一正GT像素单位方块与该矩形有正面积交集即为支持。不扩张GT，不按Gaussian尾部或图册主观认定；这是粗格重合支持，不是因果定位。这样非GT/背景救回不能补偿新增异常漏检；所有R_GT之外的救回仍保留原TP/FN，但不计为机制救回。若只降低FP且没有净GT支持救回，表述为FP抑制，不宣传减少真实漏检。
- **参考关系门：** 相对query-only、distance-only、residual-only和shuffled-reference，每个比较都需FN不更多、FP至少少1、GT支持检出数不更少；否则不能归因于联合参考证据。相对no-pair也需上述关系，才能把pair正则写成机制增益；decoder有效但pair无益须分别报告，首版主方法仍不后选替换。
- **阈值假象检查：** 同时报告raw score排序与cal分布，若FP改善只来自tau共变且Pixel AP下降超门，停止，不调q95、不排除上尾cal、不增加normal-cal。
- **范围门：** seed0开发筛查即使通过，也没有统计显著、跨seed、拍摄鲁棒性或完整27类结论。第二阶段、其他seed、扰动/full和课程采用均须另定范围；当前全部NOT_RUN。

门槛是预声明开发决策规则，不是统计定理；不保证未来成功。已有官方结果已暴露，选择本题和这些门槛都属于development，不能升级为独立确认。

## 6. 复用、补跑与成本边界

可以资格核对后复用587 whole特征、原80cal/379test图身份、官方/Hi/Lo sealed预测与像素结果；新头不改变base提取。原缓存不含276辅助图的全部normal/编辑视图，也不含新16匹配证据与训练权重，不能称“只读缓存即可验证架构”。简单双层所需mid缓存和公式必须先查等价；本轮只定检验要求，未访问服务器确认新资产可用。

拟议上限：3600新增encoder图像视图（不同分辨率/旋转每视图计一次）、八头总16000updates、完整workflow共享GPU墙钟7200秒、GPU24GiB/RAM64GiB/新盘60GiB、CPU最多6线程。辅助normal编码预估207×8＋69=1725；fit两编辑＋sham621；val两编辑＋scratch＋sham276，共2622视图。预留至多587用于简单双层缺失mid资格/编码，另留官方fresh probe余量，预算carry包括失败/资格工作；这是尚未经速度预检的上界，不承诺时长或吞吐。

固定公式下若超时/预算不足，封存失败，不能删掉正常图、关键对照或更换checkpoint。每入口显式限制OMP/BLAS/torch/OpenCV线程，避免AB-015评价入口漏限线程再次发生。未来需记录共享GPU负载、分离encoder/检索/头耗时与峰值显存；新增head/retrieval有额外成本，不能先称提速。第2阶段/全量即使首轮通过也不自动执行。

## 7. 交付边界

本轮交付的是可审架构及设计协议，**技术实现、辅助数据资格、CPU行为验证和真实收益均未完成**。A负责方案与协议；B负责独立排重/科学设计审查，不冒称独立实验审核。用户本轮授权仅设计；新增辅助正常训练/实际实验尚未获准，旧GPU调度或其他方向运行授权不能代替。下一次若用户要求执行，先核对其指令是否覆盖这里明确的额外276正常来源和预算，再做实现资格；不需要用户转发微任务。
