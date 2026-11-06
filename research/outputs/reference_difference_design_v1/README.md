# 正常模式选择：上下文约束的区域混合比较

2026-11-06；**SPECIFICATION_FROZEN / NOT_IMPLEMENTED / NOT_RUN**。用户本轮授权把正常模式选择、完整架构和验证方案定下来，明确先不跑实验。本文与[机器协议](architecture_protocol.json)、[样本名单](selection_manifest.json)共同定义固定首版；不是只列需求。A设计，B独立反对式审查。0模型加载/forward/训练/新评分/实验/测试/GPU/新RGB与GT解码。当前状态以[TASKPLAN](../../../TASKPLAN.md)为准。

**决策：不硬选一张“正确正常图”，也不简单平均正常图或各参考异常分数。保留K4×8旋转的参考假设，以严格排除待检区域的上下文确定先验；区域内所有细节共享一个模式后验，以“局部残差＋偏离上下文先验的代价”形成统一异常图。** 首版冻结DINO和细节表示，只从原K4正常来源估计每类两个尺度，不训练CNN、合成分类头或生成器。

这里“解决”指规则、输入依赖、量纲、聚合和判定已经定义；**不指已从K4恢复全部合法正常模式或证明减少FP/FN**。明确接受“区域细节参与后验”的有限选择，而撤回上一版“细节完全不能影响正常解释”的过强要求。该式是带先验惩罚的soft-min/Gibbs能量，不包装成新概率定理或已成立原创架构。

## 1. 为什么这样选模式

三种简单做法的缺陷不是靠新名称解决：

| 做法 | 风险 | 固定首版怎样处理；仍不能保证什么 |
|---|---|---|
| 对细节距离无条件取min | 缺陷可能匹配另一正常外观，空间上也能乱找解释 | 参考坐标事前固定；上下文先验有代价；仍可能选择低先验但细节高度匹配的错误假设 |
| 平均RGB/特征原型 | 两个合法模式的均值可能根本不是合法外观 | 不平均原型，逐假设计算差异；保留原型平均强对照 |
| 均匀平均各参考的异常分数 | 一个合法少见模式被其他不相似参考一起惩罚 | 区域共享后验而非均匀分数平均；少见模式仍有先验与有限覆盖风险 |
| 逐像素混合或选最小 | 每个像素可借不同参考，拼出不存在的正常配置 | 一个4×4大区域格内共享同一组后验w；这限制路由，不保证真实物体配置或唯一模式 |
| 正常尺度除法/置信度缩分 | 正常热点和真实缺陷可能一起被压低，cal尾部还会变 | 只拟合每类两个全局尺度，无逐patch校正/不确定性缩分/官方兜底；仍须同时评价完整normal和FN |

先例边界：条件混合建模多值输出的动机早已有[Bishop1994 MDN](https://www.microsoft.com/en-us/research/publication/mixture-density-networks/)；本轮读作者摘要/报告引言抽取，非整篇审图。严格输入遮挡已有[InTra v2 §3.1](https://arxiv.org/html/2104.13897v2)，本轮读§2–3.1/公式1–2。正常prior双流已有[PNPT v1 §III-B–F](https://arxiv.org/html/2406.11507v1)，实际先按类别平均正常feature、双流重构/融合后计残差；本轮补读这些方法文字公式，未审全图/源码。邻域masked attention防shortcut已有[UniAD v3 §3.1–3.3](https://arxiv.org/html/2206.03687v3)，本轮读方法文本/公式，未完整复现。**本版不是MDN/遮挡/参考条件化的首次提出，全球最近先例仍未穷尽。**

## 2. 完整计算图与固定输入

```mermaid
flowchart LR
  X[query原RGB] --> C[16个区域分别在原RGB预遮挡并重编码]
  R[K4正常图×8旋转] --> CR[同规则context：可缓存]
  C --> PI[context cosine → 固定先验pi]
  CR --> PI
  X --> E[原RGB直接2倍几何：固定raw48＋DINO stem384]
  R --> ER[同一固定细节提取：保留source和angle]
  ER --> S[仅reference按相对坐标采样]
  E --> D[逐假设局部残差e]
  S --> D
  D --> B[区域平均E＋先验pi → 区域共享后验w]
  PI --> B
  B --> M[局部期望残差R＋区域KL代价C]
  D --> M
  M --> O[同一map：像素定位与top1%图像分数]
```

### 2.1 几何、区域与参考假设

- 只做K4/seed0，来源沿新版VisA/MVTec预算名单。whole严格采用已固定官方short-edge448、bicubic、右/下trim到14倍数；不改square448。令有效尺寸为14Gh×14Gw。
- fine从原RGB直接resize到whole预trim尺寸的2倍，再trim为28Gh×28Gw；**不把whole448放大来制造细节**。fine grid为Fh×Fw=7Gh×7Gw，stride4。
- fine轴边界为`floor(i*F/4), i=0…4`，形成16个不重叠区域B。每个fine cell只属于一个区域；非整除末边确定覆盖，不按缺陷/内容挑位置或扫块大小。
- 每个参考来源在原RGB上作官方0/45/…/315旋转，再独立预处理。共32个(source,angle)假设，不是32张独立正常产品，也不保证32个不同正常模式。
- 本轮metadata显示每类全部reference/cal/query的原尺寸一致。固定资格断言同类实际原尺寸、官方rotation canvas及预处理whole/fine grid均相同；不满足就STOP，不扩大cache。μ_jp直接读取reference同一fine cell p，不做额外grid_sample。reference自己的同索引区域b与query的区域b边界因此一致；其context hole必须覆盖该区域全部raw48/stem14感受野。保留每个source/angle，**不在细节上另找NN、平移offset或自由warp**。这是同位置比较，不保证姿态/局部物理对应；物体偏移仍可能造成FP。异尺寸/变canvas扩展不属于本版。

### 2.2 严格区域外context

对每个区域B，将其fine像素并集以1/2映到whole有效坐标，外扩14个whole像素并clip，得到context hole。用已知resize几何将hole保守逆映回原始RGB，额外向外扩2个原像素。**先在原RGB遮掉这个框，再resize/trim，之后在whole hole重新写入精确DINO mean RGB**；原RGB填充值取mean×255最近整数。reference在旋转后做同样处理。所有边界/变换矩阵/实际mask均保存。

用固定标准DINO单独编码每张遮挡RGB，取L2归一化final CLS作为c_B。不复用已看见中心的whole token，不将query的unmasked CLS、PCA keep、细节残差或图像分数输入prior。raw前遮挡加guard的实现必须通过将原始待检区域任意替换后context输入不变的资格检查；不能靠写“stop-gradient”代替。

每query需16个masked DINO pass，加1个原样whole pass提供官方keep/基线与leaky对照；不是一次DINO的方法。reference context共4×8×16 pass可缓存。mean填充本身是分布外输入，其他区域的缺陷仍会污染context；不声称缺陷盲、真实配准或已更快。

### 2.3 固定细节表示，保留query坐标

同一fine RGB输入提取两个固定group：

1. **raw48**：不重叠4×4 RGB按行/像素/通道展开，float[0,1]，完整48维，不做通道L2归一化。
2. **stem384**：复用同一DINO的`patch_embed.proj`权重和bias；fine先按官方固定mean/std归一化，reflect padding5，kernel14、stride4的卷积，输出恰为7Gh×7Gw×384。不加LayerNorm、attention、adapter，不改或优化权重。stride4不是完整高分辨率DINO；raw48保留这个卷积可能丢掉的局部输入信息。

reference的两组feature分别按2.1采样。query feature不warp/inverse；这减少query重采样渠道，**不保证原物理细节完全无损**：初始resize、reference旋转与stem仍有影响。没有生成正常图、query-only学习旁路、可学习feature坍缩或外部新预训练权重。

## 3. 模式选择与统一异常图：精确定义

对区域b、假设j，masked context cosine距离为`d_bj=1-cq_b·cr_bj`。固定温度τ=0.05：

`log π_bj = -d_bj/τ - logsumexp_l(-d_bl/τ)`。

所有source和angle有相同初始mass，32假设一同归一，不按token/像素数重复计权。候选坐标、π先于细节确定；未知context也必须给出完整分数，不因entropy高或距离远而弃样/压分。

### 3.1 仅K4估计两个全类尺度

每个正常ri的未旋转图作为query，支持严格排除ri的全部8旋转，剩3source×8angle。每区域按context距离选Top1正常假设；并列按(source path,angle)排序。对每group g∈{raw,stem}：

`v_g = max(floor_std_g², median_{i,nonempty b}[mean_{p∈b∩keep(ri)} MSE_dim(v_ip, μ_j*p)])`。

raw floor_std=1/255；stem floor_std=1e-6。v_g就是方差σ_g²，**不再平方**。keep按官方ri whole mask投影至fine cell中心；不mask类别为全1。只在尺度拟合时跳过零keep区域；所有区域都没有可用格、context零范数或非有限值即技术STOP。每类只有2个标量，不是逐位置密度/收缩修正；所有臂除LoDetail外共用这两个量。LoDetail按同公式仅从其正常Lo表示重新估计2个量。

不优化τ，不训练权重，不用20cal选参数/模型/正常来源。跨来源未必对齐，故v可能过宽；它不是假热点概率。train3/infer4的hypothesis数变化仍会改变分布，最终20cal在实际K4下定阈值，**不能据此保证尾部漂移/漏检已消失**。

### 3.2 局部残差、区域共享后验与代价

定义每fine cell的非负能量：

`e_jp = .5 * [MSE48(rawq_p−rawr_jp)/v_raw + MSE384(stemq_p−stemr_jp)/v_stem]`。

区域平均使用该区域**全部fine cell**，包括以后可能被keep屏蔽的位置：

`E_bj = mean_{p∈b} e_jp`；`log w_bj = log π_bj − E_bj − logsumexp_l(log π_bl−E_bl)`。

`F_b = −logsumexp_j(log π_bj−E_bj)`；`K_b = Σ_j w_bj(log w_bj−log π_bj)`。

最终原生fine field固定为：

`R_p = Σ_j w_bj e_jp`，`C_p = K_b`，`M_p = R_p+C_p`（p∈b）。

由恒等式`F_b=Σ_j w_bj E_bj+KL(w_b||π_b)`可得`mean_{p∈b} M_p=F_b`。一个区域内共用w，不能每pixel独立换source。数值实现先令`Emin=min_j E_bj`，用`logπ−(E−Emin)`求logsumexp/w，`F=Emin−logsumexp(logπ−(E−Emin))`，避免大能量相减破坏softmax归一。所有能量/π/w/KL运算FP64，KL仅在绝对值≤1e-10的负舍入范围clip到0，超出即STOP。采用区域均值而不是上万个像素似然连乘，避免分辨率/像素数量直接洗掉context prior；**这是区域Gibbs/composite energy，不是规范化的原RGB像素联合似然，更不是缺陷概率**。

这仍是带先验惩罚的soft-min。细节后验可能解释掉缺陷；较大区域可能让多数正常纹理主导w。C均匀铺到区域是人为定位归因，会有块边界/背景响应，不能将C热点当真实缺陷细节证据。这些不是通过恒等式解决的问题。

### 3.3 唯一读出

M从fine grid bilinear投影原query尺寸（align_corners=False），乘nearest投影的原官方whole keep，再按原图Gaussian sigma4；无mask类别keep全1。R、C也经过**同一线性算子**，用于诊断且M=R+C。图像分数取全部原图像素（包含零背景）最高`max(1,floor(.01HW))`个值的均值。像素评价使用同一最终M，不另设报警头。

20cal仅在所有正常尺度冻结后取各臂自身`np.quantile(.95,method='linear')`，NG iff score>threshold。没有cal-bank、test调参、低confidence缩分、官方OR或Lo报警/Hi定位兜底。最终top1%不等同区域F，不能拿区域恒等式声称报警/定位天然一致。

## 4. 与旧失败和已有方法的边界

| 原证据/先例 | 对本版的直接约束 |
|---|---|
| [裁块小试](../crop_fusion_pilot_v1/README.md)：官方51FP/18FN，Hi71/7、Lo53/10；23新增FP中9个分数未升而阈值降更多 | 不把所有FP归因对应不准；统一读出控制与每臂20cal必须保留；旧失败门不改判 |
| [context_predictability STOP](../crossworktree_direction_audit_v1/context_predictability_result.json)，[研究记录§正常上下文选参考](../../../docs/RESEARCH_SCOPE.md)：602normal/24ref、8×8 RGB外环路由比四ref均值MSE差6.18% | context选择曾经失败；本版改为masked DINO语义＋区域混合而非RGB硬路由，不声称上下文必有效。HardContext/PrototypeMean必须全报 |
| [ContextNormal](../context_normal_mechanism_v1/README.md)、[deep_to_mid](../residual_failure_audit_v1/README.md)：外环选中心验、深层对应核中层已做，未成立额外收益 | 对应/粗细双输入本身不新；Uniform/Hard/Min等同表示强对照必须胜；不是只换匹配描述子 |
| [局部收缩](../local_contraction_v1/README.md)：7FP/112FN对ordinary22/54；[paste](../pixel_paste_head_v1/README.md)/增量保护未保住真实缺陷 | 不用自由逐patch尺度/可学习正常不变性或合成分类头；冻结表示仍可能缺陷不敏感，不能先承诺保护 |
| RegAD原文§5.3逆变换定位受损；最终位置Gaussian | query保留本地fine坐标、只采样reference、不压成单一正常原型；仍可能参考错位/正常尺度过宽 |
| DRAEM§4.1缺失位置变普通背景，§4.2学习联合比较有价值 | 同位置正常假设有机会提供应有结构；不声称raw背景必可检；本版无学习decoder，不能宣称复现或超越原DRAEM |
| MDN/InTra/UniAD/PNPT与既有reverse coverage/ObjectCore/UniVAD | 条件混合、mask/normal prior不是创新；不重启普通反向覆盖/OT/部件匹配。现阶段只冻结一个项目内待验证配方 |

两个不可识别反例必须保留：①相同上下文在正常产品中允许有/无某部件，K4无法代表合法模式集合时，普通背景与缺件不一定可分；②K4漏掉某种合法纹理，即使context选得对，raw/stem残差仍可能误报。无通用算法保证可以从这些输入恢复未给出的合法性。

## 5. 数据、12臂与缓存资格

仅在后续明确获准后实施以下两阶段；现在只从已冻结JSON读取路径/标签元数据确定名单，未打开任何新RGB/GT。**两个test数据集均有历史暴露，第二阶段不能叫从未见过的独立确认。**

| 阶段 | 类别 | 全部正常test | 异常test | 用途 |
|---|---|---:|---:|---|
| A：development replay | VisA candle/pcb1，MVTec capsule/carpet | 251 | 128 | 原AB012完全相同379张，不换容易例；原异常前32排序偏差披露 |
| B：冻结后迁移 | VisA macaroni2/pcb2，MVTec transistor/grid | 281 | 128 | 与本轮四类不重叠；各类按固定path hash取32异常，不按结果/GTmask选类型；披露历史全量基线暴露 |

两阶段各16reference＋80cal；每类实际4reference＋20cal，0额外fit/validation/辅助类别/外部纹理/异常。细节与context、σ只用reference；cal仅q95。完整名单和继承的原图/mask预期SHA在[selection_manifest.json](selection_manifest.json)，不是本轮live rehash。正常test全部保留，稀有/不确定/边界/空keep例也不删。模型只接flat query ID/RGB，不能利用路径normal/anomaly或评价标签。

| 臂 | 唯一变化；其余固定 |
|---|---|
| AD_official | 原官方native runner/patch top1%，不改成全图top1% |
| W_map_top1 | 官方whole热图，统一全图top1%读出 |
| CropFusion_K / LoFusion_K | 原AB012固定Hi/Lo配方，不随新方法改权重/阈值 |
| **ContextMixture（唯一主候选）** | 本文π、区域w、R+C |
| UniformMixture | π=1/(K×8)，其他与主候选相同；检验context是否有增量 |
| HardContext | 每区域argmaxπ假设的e图，无混合/KL；并列按(source path,angle)；ContextNormal式同表示控制，不冒称精确重跑旧实现 |
| DetailMin | 每区域argmin E假设的e图，完全不付context代价；并列按(source path,angle)，不能逐pixel另挑 |
| PrototypeMean | 先按π平均每个正常细节prototype，再用同e公式比较，无KL；检验混合比平均是否真的有用 |
| LeakyPrior | 用未遮挡whole CLS替代context，region共享同一全图prior；其余不变 |
| LoDetail | fine从whole预trim图上采样获得，query/reference均如此；context不变，2个σ按同正常公式重拟合 |
| ResidualOnly | 使用主候选w，仅输出R；独立20cal阈值，不以它胜出替主候选翻案 |

每臂均独立20cal q95。除LoDetail外共享主候选σ，不为每个控制额外扫参。correct/shuffled reference不作为必跑弱控制：正确参考优于乱参考不能替代上述强对照。

官方固定commit/权重、normal预算、class keep表全部继承[完整协议](../../course/crop_fusion_v2/protocol.json)。VisA全mask；本轮MVTec capsule mask，carpet/transistor/grid不mask。原whole/Hi/Lo缓存只有输入geometry、原RGB、权重、源码、PCA RNG、距离/读出/后处理全匹配才复用。旧crop距离不能替代masked CLS、stride4 stem/raw48、正常σ或新能量；fine高维feature仅流式暂存，不永久落全量432维缓存。

## 6. 后续实施顺序与技术资格（本轮均NOT_RUN）

1. **实现但不先碰test**：冻结实际source/deps/weight SHA。CPU合成检查原RGB排除不变性、raw/stem尺寸及reference坐标、16区域覆盖、source排除、π/w归一/排列与重复source质量、Gibbs恒等式、M=R+C、批/串与chunk一致性、可复算top1%与q95。参考计权重复测试只验证定义：整个hypothesis集合完整复制不改变归一结果，单独复制某source会改变prior mass，不能假称去重完毕。
2. **资格读取**：live input hashes；官方runner共享cache/直接路径距离和map max误差≤2e-5；候选FP64恒等式误差≤1e-8×(1+|F|)，同时保存绝对误差，π与原RGB干预不变性≤1e-7（输入mask tensor应逐字节相同）。只用reference/cal或合成输入，不先看test。STEM PyTorch FP32并行chunk误差≤2e-5；若改变有效π排名/决策需STOP，不能在test后临时改精度。
3. **正常拟合封存**：原K4 LOO估计σ、记录floor/候选来源/上下文距离分布；拟合字节hash封存后cal仅q95、封存阈值。保存π/context诊断而不把低支持样本过滤掉。
4. **阶段A一次评分**：12臂score/maps seal后再开评价标签/GT；不从中挑checkpoint、mask、τ、区域或σ公式。B独立核对全部normal、变化配对、cal上尾、输入hash和地图重放。
5. **阶段B有条件评估**：阶段A科学门通过、源码/公式/拟合规则完全冻结且有相应未来执行授权，才读取B query。B每类仍只用其自己的K4正常拟合两个σ，不从A/B test迁移选择参数；不等于“一个跨类训练网络零适配”。失败即停止固定配方，不用次要臂接班。

若CPU/资格发现定义无法实现或预算不符，应在任何test评分前修订并重新固定，而不是边跑test边解释。技术PASS不是科学有效/原创GO。本轮没有实现上述代码或执行这些测试。

## 7. 指标、预设门与诚实的成功名称

主指标为每类**全部正常＋预选异常**的Pixel AP，先按类算再macro。Pixel AUROC、Image AUROC、固定normal-cal q95的FP/FN/Recall/FPR全部报告；两个数据集分别macro，再报8类/4类等权汇总。Normal像素计入所有定位指标，不只评异常图。

**阶段A/B同一科学筛选门（点估计，小试非显著性结论）**：

- 主候选macro Pixel AP相对预报的最强简单同表示控制`max(UniformMixture,HardContext,DetailMin,PrototypeMean)`至少+2pp，且相对CropFusion_K至少+2pp。比较max是保守对照，不是从12臂挑新方法。
- 图像macro Recall不低于AD_official，macro FPR不超过AD_official+2pp。2pp是本次新方案事前设的可接受研究代价，不修改AB012原“少FN且不增FP”的失败结论，也不是未来FPR保证。
- **用户原实用目标另外判断**：两个数据集各自FP数均不增加、合计FN严格减少，才能说此次观察“减少漏检且未增加正常误报”。若只满足2pp边界，名称只能是“有定位增益的有限误报取舍”，不能写原目标成功。所有新/移除FP与FN配对列出，净数量相同不等于没有新增错误。

每类结果完整保留，不能用macro掩盖某一类恶化。保存每臂20cal完整分数与控制q95的最大/次大样本；该q95只作固定运行点，不保证5%未来FPR。2000次按class×label分层的来源图像paired bootstrap（seed20261106）报告FP/FN/Recall/FPR差异区间；区间条件于本次固定K4与20cal，不覆盖参考选择/阈值估计不确定性；不把像素独立采样。小试PixelAP只报点值/分组一致性，不冒称小样本显著性或部署非劣性。test上描述性匹配FPR曲线不能反过来替换部署q95阈值。

每张救回/新FP额外记录：最终M top1%与GT是否交叠、R峰是否在GT、top1%内R/C贡献比例、被选reference/angle和prior/posterior、是否位于region边界。**无GT支持救回、背景热点与KL主导救回单独列出，标签可能并存**。R的全局峰有任一位置落GT、最终M的top1%与GT相交且top1%内R贡献≥50%，才记为“有局部R支持救回”；峰并列的any/all命中同时披露。top1%无GT交叠记为“无GT支持热点”；C在top1%贡献≥50%记为“KL主导”（总贡献为0时标不可定义，不算支持）。区域边界带为距分界线≤2个fine cell。C整区域响应不自动证明缺陷定位。比较R、C经过相同线性后处理的贡献，不改GT或用GT选mode。所有normal均数值评估，变化样本全部生成图册；AI审图不冒充人工标注。

主候选科学门失败或预算/技术门失败，停止这份固定方案。KL/背景归因是上述固定定义的描述性诊断，不作为可在test后主观解释的自动晋级门；若“有局部R支持救回数−全部新增FN数”≤0，不能声称建立了真实缺陷局部证据上的净减漏检收益，哪怕图像计数目标或PixelAP门通过。即使ResidualOnly等次要臂较好也只报告，不将事后胜者换为主结论。不继续扫τ、区域、旋转、loss或补bank。K4未覆盖模式、normal/context不辨识不是后续调阈值可以消除的保证。

## 8. 成本、范围与交付边界

保守不复用上界：阶段A459个test/cal×17＋2176个reference whole/context＋4696个Hi/Lo crop=14,675 full-DINO views；阶段B489×17＋2176＋4936=15,425。技术资格另最多512；总cap32,000 full-DINO views、额外stride4 stem输入≤3000，单阶段7200秒/累计14400秒，24GiB GPU、64GiB RAM、30GiB新增磁盘、6CPU线程。reference/crop计算逐类释放；保存fine能量field/π/w/阈值与hash，不落全量432D fine缓存。

这是后续拟议上限，不是本轮授权、已测成本或速度提升。候选17次DINO/query，必须按实际共享负载报端到端时间和训练/拟合/缓存成本；头部共用缓存控制臂需另报独立部署最少forward，不能都算17次掩盖差异。预算/数值失败即STOP，不扩卡、换更小模型或删难例偷偷续跑。

首版仅clean/K4/seed0；完整27类、K1/2/8、三seed及拍摄扰动不是当前小试。clean增益不叫鲁棒性增益；若后续要做旋转/光照/模糊，必须另固定paired扰动与同一clean阈值，不能本轮顺手扩矩阵。

旧里程碑`98430b75`（原成对学习候选）与`18e20b6`（RegAD/DRAEM深读＋需求）可由Git恢复。原[source_audit.json](source_audit.json)、[literature_audit.json](literature_audit.json)及各B历史/文献回执保持原字节，分别只绑定当时README；不拿旧PASS覆盖新方法。当前spec/source/名单/审查SHA见[architecture_audit.json](architecture_audit.json)，本轮独立复核另见[b_architecture_review.json](b_architecture_review.json)。**实现、CPU资格、效果、全球新颖性与执行授权仍各自是未通过的后续事项。**
