# 通用插件主备方向与最小诊断

日期：2026-10-21。设计版本D026；最新执行授权D027：“你去hpc跑一下gpu看看吧”。允许在HPC补齐接线并运行已定AD开发集M0–M4；不训练、不跑全量E0、不解码confirmation。
设计沿革：D021选主备；D023/D024扩展三层并拆分开发/全量；D025转向特征层上采样。**D026以§〇和§四取代冲突执行设计**；§一–§三仅为历史/暂缓草案，不自动触发双宿主、LOO、L2/L3或备选。
**当前主方向：AnomalyDINO 单宿主、固定bank的图像引导query特征上采样最小验证（§〇，M0–M4）。后处理回退与参考增强备选均暂缓，不自动接续。**
这是研究优先级，不是已经验证的新算法。三个核心假设（LR-H04/H05/H06）均为 `OUR_HYPOTHESIS / UNVERIFIED`；D027现已有开发实验，当前M2接法NO_GO；未有独立confirmation、跨seed或跨模型实验。旧旋转主线不自动恢复，旧 GPU 配额/配置也不构成本轮执行授权。

## 当前总体任务：跨模型共同诊断（D029）

用户澄清“先AD”是首个pilot顺序，整体仍是跨模型共同诊断。当前以[共同诊断计划](../../../docs/COMMON_DIAGNOSIS.md)为总体范围：各模型原生阶段输出→同样本/组件比较→共享与特有失败→受控干预。AC原生诊断不以AD插件有效为前提；后文AC冻结迁移的条件只约束插件迁移，不约束原生诊断。D028只约束当前AD/AnyUp接法，不是整体NO_GO。下文保留D026的pilot设计和历史草案，不代表已完成跨模型诊断。

## 〇、首个pilot：AnomalyDINO 特征层上采样最小验证（D026，已完成）

**设计状态：D026；执行状态：D027_COMPLETED，D028_NO_GO_CURRENT_M2。** 五臂已完成：原版AUPRO@5%88.11%，AnyUp query-only75.00%，四类均下降；image AUROC91.15→82.81。当前接法停止扩展，M3只有定位取舍，未获整体收益结论。负结果仅限本开发pilot，不否定所有上采样。D027允许必要公开AnyUp权重与本最小范围真实推理，当前结果见[执行回执入口](../ad_upsampling_d027/README.md)。不训练、不扩模型/arm、不跑全量E0、不解码confirmation。
D026 取代 D025 的双开发宿主、A0–A5 执行表与旧 GO 条件。§一–§三保留选择历史、后处理回退与备选设计；其中双宿主 gates、LOO、L2/L3、自动回退不属于本次最小验证，也不会自动启动。

### 研究问题与证据边界

保留 LR-AD05–07 的动机：AnomalyDINO 作者报告较高输入分辨率在 VisA 上更有利，并提出研究 FeatUp 等方法的开放方向。LR-AD06 不证明“缺陷已在特征层丢失”，也未验证我们选择的介入位置。

**LR-H06（D026 修订，OUR_HYPOTHESIS / UNVERIFIED）：** 当粗特征仍含可利用的异常差异、RGB 提供有用空间结构时，图像引导的 query 特征重分配，可能在固定原生 reference bank 下改善小缺陷定位，并在正常误报与端到端成本上形成有意义的折中。必须检验是否超过同一引导权重的 score-map refinement；不预设能恢复已消失的信息。

新增静态证据与推导单独登记在 [D026 审查记录](feature_upsampling_review.json)，含固定 commit、文件、SHA256、访问日和阅读范围，不增加 22 篇全文阅读计数：

| 审查 ID | 类型 / 状态 | 已知或待验证内容 |
|---|---|---|
| UP-C01 | CODE_OBSERVATION / VERIFIED | AnyUp 输入为 RGB image 与 coarse features，attention values 为原始 coarse features；不是仅靠 token 的超分辨率解码器 |
| UP-C02 | CODE_OBSERVATION / VERIFIED | AnyUp 原版 attention 以共享权重加权原始 values，可用同一次权重对 native scores 重采样；匹配对照尚未实现 |
| UP-C03 | CODE_OBSERVATION / VERIFIED | 官方入口提供 DINOv2 ViT-S/14 训练的 `anyup` 与 checkpoint URL；仓库 LICENSE 为 CC BY 4.0。未下载/验权重哈希、未核清权重及依赖的全部许可，未验证运行兼容 |
| UP-C04 | CODE_OBSERVATION / VERIFIED | AnomalyDINO 在检索前对 reference/query 做 L2 normalization；分数、mask 与输出图几何须分别固定 |
| UP-C05 | CODE_OBSERVATION / VERIFIED | FeatUp 的公开 `clip` 是 ViT-B/16；不能据名称推定兼容 AC 的 ViT-L/14 + DPAM |
| UP-C06 | CODE_OBSERVATION / VERIFIED | 当前 AC 配置为 `features_list=[24]`、输入518；336px是backbone权重名称。其global image head独立于local map |
| UP-H01 | OUR_HYPOTHESIS / UNVERIFIED | bank 插值可能扩张正常特征覆盖并压低异常距离；query/bank 相同操作不保证距离关系保持 |
| UP-H02 | OUR_HYPOTHESIS / UNVERIFIED | native score 不可分可能来自特征、评分、reference、mask等；不能单凭score定位信息丢失层 |
| UP-H03 | OUR_HYPOTHESIS / UNVERIFIED | 更密的特征可能只改善边界、也可能稀释缺陷；通用语义任务上的结果不是工业AD收益证据 |
| UP-H04 | OUR_HYPOTHESIS / UNVERIFIED | exact NN 的配对计算量按 Nq×Nb×D 增长；这是复杂度推导，不是实测时间 |

### 固定范围与接入规格

- **唯一开发宿主**：AnomalyDINO，DINOv2 ViT-S/14；K=4、seed17，reference IDs、原版旋转设置与原生 masking 策略沿用已有冻结清单。96 query（48 normal +48 anomaly）和128 calibration normals仍限 pcb1 / macaroni1 / capsules / cashew；不重选有利图、不扩大开发数据。2066 confirmation 继续封存。
- **先固定 bank**：M0–M3 全部使用同一个原生、已 L2-normalize 的 bank；只加密 query。reference 各旋转视图的ID/特征/顺序仍需缓存，但首轮不生成 dense reference bank。这是隔离变量的选择，不声称双侧上采样无价值。
- **RGB guidance**：使用和448 backbone输入严格对齐的、保比例 resize 后裁至 patch14 整数倍的 RGB；448 指短边，不强制448×448。不取原分辨率额外细节，不再中心裁剪；从同一RGB分别生成规范化输入，AnyUp用ImageNet mean/std，不能直接复用CLIP normalization。记录resize/crop、native网格、原图坐标与padding；当前尚无真实缓存。
- **候选固定一个版本**：优先核对官方 `anyup` paper checkpoint、固定commit，原版attention（`use_natten=False`）、eval/no-grad，输出尺寸严格为native网格的(2h,2w)。不自动切multi-backbone、FeatUp/JAFAR/LoftUp或×4；若不可用记 BLOCKED。checkpoint哈希、许可/依赖、dtype、chunk参数须在接入时、看开发标签前冻结；本轮不下载或加载。
- **顺序固定**：原始未作检索L2归一化的query tokens → bilinear或AnyUp → 各输出位置L2 normalization → 对同一原生bank做原版cosine 1NN。M0走原版顺序。AnyUp内部用于keys的normalize保留官方实现，不能与外部检索normalize混为一谈；不额外加ChannelNorm或重拟合PCA。
- **mask隔离**：缓存原生PCA mask及pre-mask scores；M1–M3仅把同一native mask用nearest投影到2h×2w，在评分后应用，不在dense features上重算PCA。原生mask前的所有coarse特征/分数都保留，不能先删掉位置再送AnyUp。记录跨mask混合和被mask删掉的组件，不归因于上采样或Gaussian。
- **几何和末端处理**：M0–M3采用同一原版map输出路径和原图单位σ=4；原版裁边后拉伸的几何与NOT_COVERED分母单列，不能只在候选上修正几何而称上采样收益。GT保留原图，不缩小到native后重建组件。小缺陷按原图component ID及native occupancy分组；占据面积≤1 token不等于只涉及1格或token只看该区域，另报occupied cells和覆盖状态。

### 五个核心对照（M0–M4；旧 A 编号不再用于当前执行）

设原始query特征为F、固定原生bank为B，d(F,B)为原版cosine 1NN分数。W由M2对同一RGB与F计算，为原版多头平均attention；不能在把score当feature重新送入AnyUp后声称权重相同。

| arm | 操作 | 隔离的问题 |
|---|---|---|
| M0 native | 原生448短边特征与bank、mask、native top1% image score；原版score插值与σ4 | 原版锚点；接线后须先逐值一致 |
| M1 bilinear-query | 仅query原始特征bilinear ×2，再L2-normalize、对B打分 | 普通特征插值是否已足够 |
| M2 AnyUp-query | 仅query特征由固定AnyUp产生WF，×2，再L2-normalize、对B打分 | 图像引导的特征重分配是否有净收益 |
| M3 same-W-score | 缓存M2完全相同的W，计算W d(F,B)，再施加同一放大mask及末端处理；不重建bank | 相同RGB引导直接细化score是否已能解释收益 |
| M4 higher-resolution | 默认短边672，原版编码/评分/后处理，reference/query均在该输入尺度原生提取；K、IDs、增强、mask算法不变 | 真实增加编码空间采样的强简单控制；不是同缓存消融 |

M0–M3共享448编码缓存；M2/M3在配对分析中共享W。M4必须新编码reference/query，其bank更大、mask结果可能变化，必须披露，不能称纯query变量消融。首轮只保留672这一档；不在看精度后追加896或shift-stitch寻找有利对照。若接入前仅依无标签成本profiling预注册替换分辨率，另记决策、原因和所有profiling成本；不能承诺672恰好等成本。

M2/M3的代数对照是 `d(normalize(WF),B)` 与 `W d(normalize(F),B)`，由于normalize和nearest-neighbor非线性，二者通常不等价。若M3已解释收益，不支持“必须介入特征层”的主张。AnyUp attention读取/缓存桥尚未实现；将来须在不改变输出的前提下验证W非负、行和约1及WF一致性，可逐chunk累积而不落盘完整W。不能用另一种guided filter替代M3后仍称匹配对照。

### 成本、指标与正常预算

exact NN 的配对工作量约为 O(Nq Nb D)：每轴×2时完整query网格数量×4，**相同有效mask比例与检索范围下，首轮query-only配对量约×4**；若未来query/bank都加密则约×16、bank存储×4；每轴×4的双侧方案约×256。若为pre-mask或同W诊断计算完整网格，而原生部署只搜索mask内位置，实际增量可能更大，须分开报诊断与部署成本。分块只降低峰值存储，不消除配对工作量；这些不是实测加速/减速比。[UP-H04]

报告reference编码/建库一次性成本、query backbone时间、RGB guidance/upsampling时间、NN时间、末端处理时间、端到端延迟、峰值显存、bank项数/字节、缓存及W的大小。记录dtype、设备、同步方式、预热、batch/chunk和样本数。共享缓存/W只用于配对分析，部署成本表不能给M2或M3免费计算；M3单独运行也须计guidance/attention与native NN，且披露AnyUp是否仍执行无用feature输出。M4纳入reference重编码成本并单列摊销，按同硬件精度—时间—显存折中比较；成本未匹配时不声称同预算胜出。

- **主开发定位指标**：四类等权宏平均 AUPRO@0.05；同时报告各类Pixel AP、AUPRO@0.30、课程Pixel AUROC，以及逐图/组件的恢复与损害。积分上限和归一化固定；小样本差异不作显著性证明。
- **大小分析**：按原图GT和固定native几何报≤1、1–4、>4 token面积足迹、occupied cells和NOT_COVERED；多组件同图不作独立重复。以类别分层、图片为单位重采样；组件和类别子表都是探索结果，不挑最好子组作主表。FBFT累计四分位/ρ留为后续可选分析，不成为首轮新增工作依赖。
- **image readout**：M0保留原生masked-full-grid top1%；M1–M3同规则作用于各自评分网格，记录网格、top1%取整和实际选中数量，标成intervention readout。M3不是原生image head；另保留每张图M0原生score用于归因。面积比例相同不保证相关性或有限格数行为相同，不把网格点数当独立证据。
- **正常误报与阈值**：所有arm同用现有每类32校准图；按既有hash切16 fit/16 threshold，阈值仅由threshold normals定，目标FPR=10%。每类12张开发normal的单次FP为8.33个百分点，报告分子/分母和区间；同时报缺陷召回、图外泄漏，不能只展示更锐利热图。不根据异常GT调阈值。没有可靠的1% FPR或selective保证。
- **预算表述**：仅K reference评分与“K reference +32 calibration”决策分开；开发标签用于选方向/方法必须披露，不能称完全无标签适配。首轮不运行LOO、不开发L2/L3或UNCERTAIN。上采样器外部预训练数据及其可查范围另列；不因backbone冻结便声称无辅助学习。

### E1 诊断与 E2 继续 / 停止条件

E1只作问题定位，按pre-mask native → masked native → U（插值未平滑）→ V（原版末端）追踪同一组件，并报告正常背景。区分：

1. **覆盖/mask问题**：GT被裁出或PCA mask删掉，单列NOT_COVERED/mask损害，不当作特征上采样的动机证据。
2. **有粗分数信号、空间处理损害**：支持继续比较M2与M3；不能预定只有旧后处理方案能解决。
3. **native score较弱或不可分**：原因未定，不能宣称特征信息丢失、也不自动GO；保留给M0–M4配对检验。M4改善仅支持输入尺度相关解释，仍需检查其mask/表示/bank变化，不能证明唯一因果。

删除“两宿主各5个组件、两类native不可分即GO”的规则；AC不参与首轮gate。E1进入E2的条件为：原生一致性通过、ID/几何/评分可追踪、各类覆盖分母清楚、W桥和资源配置可用。无足够可分析的小缺陷则记 INCONCLUSIVE；不新选图补足计数。进入E2只是允许完成预先限定的探索比较，不是机制成立。

E2解释规则在看结果前固定：

- **GO_AD（探索性）**：M2相对M0/M1/M3的主定位指标有正向净收益，至少两类方向一致；Pixel AP、正常FP计数/召回及成本同时给出，无明确恶化的折中才建议继续。不以5个漂亮组件或单一峰值变化判胜；不确定性大、指标冲突或M4成本无法对齐时记 INCONCLUSIVE/TRADEOFF，不能升级为普遍有效结论。
- **PIVOT_MAP**：M3达到相近或更好效果，特征层必要性不成立；只保留图像引导map细化结论。若M1已足够，采用简单插值，不继续堆上采样器。
- **NO_GO / NEGATIVE**：M2损害正常误报、主要压低异常距离、无实质净收益或成本劣于强简单控制，保留负结果并结束本轮；不自动转LOO、决策层、另一上采样器或另一模型。
- **有限工作量**：从E0a原生缓存及一致性检查就绪起，E1+E2合计最多3个工作日（定位1天、固定五臂比较与归因2天；按资源可提前结束）。到期仍缺权重/桥/运行资源记BLOCKED，证据不足记INCONCLUSIVE；不靠追加控制、样本或模型延长。当前未启动计时，不承诺真实运行时长。

### 仅在 AD 初步有效后的后续阶段

先冻结上采样器、×2倍率、normalize/mask/readout、阈值协议与指标。确需研究bank扩张时，另作query native/dense × bank native/dense的2×2消融，统一K、IDs、旋转、度量，并配同容量bank抽样/coreset控制及自身选择成本；不与首轮五臂同时铺开。

AnomalyCLIP移至冻结规则后的迁移候选，首轮不编码或调参：沿用已冻结ViT-L/14-336px checkpoint、实际输入518与`features_list=[24]`，不能把默认多层或336输入当现状；AnyUp兼容DPAM特征尚未验证。若改层/几何/上采样器等，记新开发，不能称冻结迁移。local-only介入不应改变独立global image head；若新readout，另列changed head。PatchCore更后置；Part 1方法只作课程baseline。[UP-C05–06]

只有方法和规则冻结、获得新执行/数据授权后才一次性评估confirmation。shift-stitch、×4、其他上采样器、strict-K阈值/LOO、L2/L3和共享机制验证均DEFERRED。本方案允许报告受控负结果，不宣称首个高分辨率AD、首个通用插件或从无信息恢复真实缺陷。

## 一、原主备选择理由（D021，保留作记录）

| 比较项 | 主方向：局部证据保留 | 备选：参考增强准入 |
|---|---|---|
| 要解决的具体问题 | 空间后处理压低了已存在的缺陷响应，或让它扩散到正常区域 | 某些参考变换让真实异常更像正常，扩大了不应有的不变性 |
| 最小接口 | 同一方法的处理前/后 score maps、几何和正常校准统计 | 正常 reference、变换 ID、patch 来源与原生评分过程 |
| 可迁移范围 | 有可追踪空间处理的定位方法；无需增加 CLIP/DINO encoder；Part 1 模板差分 / AE 也输出 map，可作宿主 | reference-based 方法；原生 target-data-free AnomalyCLIP 不适用 |
| 可能改变的课程指标 | 只改 V 时仅 Pixel AP / AUPRO；扩展 readout / 决策层后另有 image AUROC / AP / FPR 与 risk-coverage | 主要经 native image score 与 map 同时变化 |
| 现有准备 | AD / AC 已有 prepost / post 导出接口，尚无真实 maps | AD 已有旋转与匹配来源追踪，尚无真实匹配结果 |
| 创新风险 | 平滑、锐化、图细化、正常校准都已存在，必须超过简单空间控制 | 旋转副作用、augmentation 选择、coreset 都已存在，不能只自动开关旋转 |
| 最主要的不确定性 | 默认 sigma=4 未必造成足够大的可恢复损失；正常统计未必能区分真缺陷与罕见正常尖峰 | K 很小时无法可靠推断合法不变性；禁用增强可能损害正常覆盖 |
| 选择理由 | 更符合不同评分机制间通用插件的目标，可用共享缓存隔离后处理作用 | 机制和反事实归因更直接，但通用范围较窄，适合主方向 no-go 后接续 |

不优先再做 prompt / adapter 堆叠、DINO+CLIP 融合或一般图传播：AA-CLIP / AdaptCLIP / TokenCLIP、ReMP / WinCLIP+ / APRIL-GAN、MuSc / SPDL 已有密集近邻；额外权重、训练和预算也增加归因困难。[LR-AA01, LR-AT01, LR-TK01, LR-RM03, LR-WC01, LR-AP01, LR-MS02, LR-SP01–04]

## 二、对照与回退方案：正常校准的局部异常证据保留（原主方向）

D026 起本节仅保留D021–D025的回退草案，当前M0–M4不包含旧A5七控制全量搜索。下文旧E1、双宿主、LOO和L2/L3规则不用于首轮，不因PIVOT_MAP自动启动；当前判据见§〇。

### 假设与可研究的操作

**LR-H04：** 对至少两种评分机制，在同一批开发图中，部分缺陷在空间处理前有可测响应、处理后变弱；利用正常样本中“尖峰如何被后处理改变”的统计，有机会选择性保留这些响应，同时控制正常误报。现在没有项目实验支持这一假设。

直觉是：细小划痕的局部响应不应仅因为周围大多正常而被平均掉；但背景噪点也会形成尖峰，不能把所有峰值都恢复。

一个待诊断后才具体化的候选结构是：输入处理前 map U、原生处理后 map V，输出 V 加上**经过选择的局部残差修正**。选择信号来自正常图中局部对比度、响应尺度以及 U→V 的变化，不读取 query GT、不依赖其他测试图片，不增加编码器或梯度训练。证据不够时保持原生输出。此处只定义研究接口与目标，不把一条 residual blending 公式当创新，也不声称正常校准提供异常 recall 或有限样本 FPR 的保证。

### 和已有工作的区别

| 近邻 | 已有贡献 | 我们必须额外验证的区别 |
|---|---|---|
| SPDL [LR-SP01–04] | DINO affinity 传播 CLIP maps，语义门控 memory residual；已有跨 CLIP 方法验证 | 拟研究**原生 score-map 层的选择性证据保留**，不加 DINO 图/参考 bank；以小缺陷稀释及正常损害为联合目标，冻结决策规则后跨评分机制迁移。没有结果前不说优于 SPDL |
| MuSc RsCIN [LR-MS01–04] | 测试图 cohort 的全局特征近邻重评分，已有跨方法插件 | 拟处理一张图内部的空间证据，不使用 test cohort，不改变 query 间信息预算；这只是依赖和作用对象的区别，不自动证明创新 |
| EfficientAD / LogSAD [LR-EF02, LR-LG01] | 正常 quantiles / z-score 校准与分支融合 | 单纯重新缩放不是贡献；需要证明**位置/尺度相关的证据选择**超过相同正常预算的简单归一化及固定混合 |
| PatchCore supplement [LR-PC04] | 已分析局部有响应、分类不足、尺度和裁剪等失败 | 逐阶段分析已有；潜在新增在可证伪的正常选择信号与跨方法净收益，不能只重写失败分类 |
| PR-Net（本轮新增线索，非全文审读） | 出版商检索文本已描述正常 residual calibration 与 Laplacian heatmap refinement | “正常校准+边界锐化”也不能笼统声称新颖；具体方法确认前必须补全文/官方实现核对。目前只是 novelty blocker，未计入 22 篇 |

PR-Net 线索：[出版商页面](https://www.sciencedirect.com/science/article/pii/S1568494626017825)。本轮工具可取得 publisher search excerpts，直接打开返回 403；没有全文阅读、补充材料或源码核验，不采用其摘要作为已复现结果。
三条新增线索的来源和阅读层级见 [direction_neighbor_screening.json](direction_neighbor_screening.json)，与22篇原文来源清单分开，不把有限检索当成完整新颖性证明。

### 最小诊断：先确定有没有可恢复的问题

1. **对象**：开发宿主为 AnomalyDINO 与 AnomalyCLIP。AD 先固定 K=4 / seed=17，使用现有原版旋转设置；主诊断中不同时改变 reference、mask、分辨率或层。AC 保持官方 MVTec-trained checkpoint、0 个目标 reference。ReMP 缺任务权重，不能作为本轮运行依赖。Part 1 模板差分 / AE 与 PatchCore 不参与诊断调参，只作冻结规则后的迁移宿主（§二C）。诊断所用 maps 只取自 §四 E0a 的开发子集缓存，不依赖 E0 全量运行；E0 全量中同配置的开发类结果须与 E0a 逐值一致。
2. **样本**：复用冻结的 pcb1 / macaroni1 / capsules / cashew，96 开发 query（48 normal +48 anomaly）、128 独立正常校准图。不得重选有利图；2066 confirmation 只保留元数据。尚未提取真实特征。
3. **分阶段**：native grid → 原版插值但不平滑 U → 原版 Gaussian 后 V。保持几何、裁剪、掩码、插值顺序不变。AD 对 PCA mask 之前/之后另记，避免把 mask 删掉的异常错误归因到 Gaussian。AC 保留各层，不能把相加与平均或不同 score scales 混用。
4. **同一次编码的离线对照**：原版 sigma=4；不平滑；固定 sigma=2；U/V 各 0.5 混合；固定局部 max-preserving 控制；标准 edge-preserving 控制（bilateral，参数在看结果前固定）。所有方法得到相同校准预算。若再设计候选，与这些对照比较；不能给候选更多正常样本。
5. **标签隔离**：先导出 maps，再由 evaluator 按 sample/component ID 接入开发 GT。模型不见 masks；开发标签可用于是否继续研究的决策，不用于 normal-only gate 拟合或阈值搜索。一旦据其设计规则，该集合就是开发集，不再称独立确认。
6. **测量**：逐缺陷记录 U→V 峰值/局部对比度变化、定位命中变化、缺陷外泄漏、正常 query 误报、Pixel AP / AUPRO（FPR 积分上限0.30并归一化）。按同一原图 connected-component ID 对齐；另列相对 token 足迹的大小。峰值变低本身不是性能下降，必须结合分辨力、命中及正常损害。
7. **上游无信号 / 分辨率限制**：若 GT 在 native score 里已经不可区分，后处理插件不能恢复未产生的信息。小于一个 token 的 GT 只说明该 token 足迹与缺陷重叠，不是已得到精确边界。被裁出的 GT 标 NOT_COVERED、单独计分母，不算后处理 FN。

已有静态接口位置：`research/diagnostics/interface.py:77–87`（AD U/V 导出），`research/diagnostics/adapters.py:24–54`（AC native/prepost/post 与独立 global head）。这是代码结构观察，不是模型结果；本轮未修改或执行它们。

**重要评分边界**：AD 的官方 image score 来自 native grid top1%；AC 来自独立 global text branch。它们都不由 Gaussian 后的图直接决定。因此只改 V 时，原生 image score 应保持不变。map 层只验证 pixel localization；image readout 与决策层按 §二A 单列为插件的另外两层，与原生 head、max/top1% 强控制比较，不能把 changed head 冒充原版。

### 正常预算与有限样本限制

每类32张正常校准按 `SHA256('P2-direction-v1|' + sample_id)` 排序，前16张用于正常统计，后16张只选阈值；只在现有校准 ID 内划分，不增图、不解码 confirmation。所有对照复用相同切分。

16张 threshold normals 的经验尾部分辨率约为1/17，12张独立开发正常图的每次误报使该类 FPR 变化8.33个百分点。因此本次只能作**粗粒度、10%目标误报水平的开发诊断**并报告分母/区间，不能承诺可靠的1% FPR或把像素当独立校准样本。正常统计跨图聚合时按 image 分组，禁止 patch 级随机拆分造成伪独立。

AD 这条轨道叫“K reference +32 calibration”；AC 叫“0 reference +32 calibration，另有辅助监督”。不称严格总预算 K-shot。只做一个全局严格单调变换通常不改善单类 ranking；有意义的候选必须改变局部证据使用，而非仅调色。低预算轨可保留无需拟合的固定控制；在 K=1 时不拿 reference 自匹配替代独立校准。只用 K 张 reference 的严格轨定义见 §二B，与本轨并列报告。
AC 没有 reference 检索不等于没有目标数据；使用32张目标正常校准后，整个系统不再是严格 target-data-free。指标不确定性按类别分层、以图片为重采样单位，不能把同图多个缺陷/patch当独立重复；小pilot的区间和计数只作探索。

### 继续 / 停止条件（设计阈值，不是统计显著性）

- **进入候选设计**：两模型各至少5张不同异常图、覆盖至少两类，出现可复核的处理前有信号而后处理损害定位的案例；其中至少2张同 sample/component 在两模型中出现同阶段可恢复损害。重复阈值是防止只挑漂亮图的开发门槛，不是普遍机制证明。
- **简单控制优先**：如果无平滑、较小 sigma、固定混合或 edge-preserving 控制已达到相同的定位/误报折中，就采用简单控制并停止 map 层插件主张。若没有共享损害，或恢复峰值只能带来正常 FP，则 map 层 no-go。
- **map 层 no-go 后先转决策层**：以开发集上最好的固定控制（或原版 V）作为 map，继续 §二A 的 readout / 决策层诊断；这两层不依赖 reference，四个宿主都能接。决策层也 no-go 时，按课程要求写受控消融与失败分析作为 Part 3 结论；参考增强备选只在剩余时间允许时启动，不与主方向并行。
- **开发集上 L2 / L3 的判断力有限**：每类 12 normal + 12 anomaly、16 张 threshold normals，image AUROC / FPR 区间很宽。E1 对 L2 / L3 只判断“无明显损害且跨两宿主方向一致”；正式结论在 E3 的 confirmation 上给出。L1 的逐组件分析不受此限，是 E1 go/no-go 的主要依据。
- **时间上限**：从 §四 E0a 缓存就绪并通过原生一致性检查起，开发诊断最多 3 个工作日（map 层 2 天、readout / 决策层 1 天），到期必须给出 GO / PIVOT / NO-GO 之一并记入 DECISIONS。到期时证据不足按 INCONCLUSIVE 处理，转入下一层或收尾，不追加新的固定控制、样本或指标来延长诊断。这是工作量上限，不是日历排期；截止日确认后再按剩余时间等比压缩。
- **不能从小 pilot 宣称胜出**：候选只有在 Pixel AP/AUPRO、组件级恢复、正常误报和成本同时报告后才比较；如彼此取舍、置信区间很宽，结论 INCONCLUSIVE。不能挑单一改善指标。
- **通用性验证**：首轮 AD / AC 都属于开发诊断；已经查看的 AC 不能再称独立验证。若候选值得继续，冻结算法与超参数，以 Part 1 模板差分 / AE 和 CNN PatchCore 作为未用于调参的迁移宿主（§二C）；代码/资产审核与实际运行等后续授权。相同开发图片上的未见方法迁移，不等于未见图片的独立确认，后者仍需未来用户授权后才解封 confirmation。AD 另用新的 reference seeds 检查稳定性，但 AC 无 reference，不能伪造三次 seed 重复。不同模型可各拟合正常统计，但算法和超参数不随模型调，这叫“规则冻结、统计重拟合”，不叫零适配。

## 二A、插件输出扩展：map、image readout 与 OK/NG/UNCERTAIN

只改 V 时主表 image 列与阈值处 FPR 不变（见上文评分边界）。插件因此定义为同一份正常校准局部证据上的三层输出，各层独立对照、独立 go/no-go，不能用一层的收益替另一层背书。三层都只消费宿主已导出的 U / V 与原生 image score，不重新编码、不训练。

| 层 | 输出 | 固定对照（看结果前冻结） | 主要指标 |
|---|---|---|---|
| L1 map | 修正后 map M | 现有七个固定控制（[CPU交接](../spatial_cpu_prep/README.md)） | Pixel AP、AUPRO@0.30、组件恢复 / 损害、正常背景误报 |
| L2 image readout | 由 M 读出的 image score | 原生 head；map-max；map top1%；normal-fit 的 median / MAD 标准化后 top1% 均值；原生 head 与该 readout 的等权 rank 平均（不学权重） | image AUROC、AP、阈值处 FPR |
| L3 决策 | OK / NG / UNCERTAIN | 同一 score 的二值决策；原生 score 上相同 coverage 的 UNCERTAIN 带 | coverage、selective risk、固定 FPR 下 FNR、risk-coverage 曲线 |

- **L2 边界**：AC 的原生 image score 来自独立 global text branch，map readout 替代它是换 head，必须与原生 head 及等权 rank 平均并列；AD 原生为 native grid top1%，readout 的对照应包含同一 top1% 在 M 上的版本，以区分“换 map”与“换读出”。表中标注 changed head。
- **L3 规则**：NG 阈值 τ 只由 threshold normals 在目标 FPR 处确定。UNCERTAIN 带为 τ 的 image 级 bootstrap 区间（只在 threshold normals 上重采样），不读取任何异常标签。risk-coverage 曲线通过评估时扫描带宽得到，只作描述；用于主表的带宽在看开发标签前固定。
- **L3 必须赢的简单控制**：在原生 score 上加相同 coverage 的 UNCERTAIN 带。若插件只在 coverage 更低时才有更低 FNR，不算收益。
- **有限样本**：16 张 threshold normals 时 τ 与 bootstrap 区间都很粗（见下文“正常预算与有限样本限制”），开发结论只作 10% 目标 FPR 的粗粒度诊断；不承诺 1% FPR 或 selective guarantee，不把它写成 conformal 保证。
- **近邻**：正常 quantile / z-score 校准已有 [LR-EF02, LR-LG01]，单纯重新缩放不是贡献；L2 / L3 的价值只在“局部证据选择后的读出”能超过同预算的原生 score + 同样校准。

## 二B、严格 K 预算变体

“K reference +32 calibration”轨保留。另设 **strict-K** 轨：除 K 张 reference 外不使用任何目标正常图，与前者并列报告；论文表述中的 “few-shot 插件” 只在 strict-K 轨也成立时使用，否则限定为 “K reference + calibration”。

| 宿主 / K | 正常统计来源 | 阈值与决策层 |
|---|---|---|
| AD，K ≥ 2 | leave-one-reference-out：每张 reference 对其余 K−1 张建 bank 评分，得到 K 份正常 U / V | 同一批 LOO 分数选 τ；fit 与 threshold 无法分开，标注 `LOO_SHARED` |
| AD，K = 1 | 无；只用在开发集冻结的固定参数 | 不可得：FPR 与 L3 标 `UNATTAINABLE`，只报 AUROC / AP / AUPRO |
| AC（0 reference） | 无；只用固定参数 | 同上；有阈值的 AC 结果只在 +32 轨，且不再称严格 target-data-free |

LOO 的 K−1 bank 比 K bank 小，正常分数偏高、阈值偏保守；必须与 +32 轨同一 K、同一 seed 并列，报告阈值和 FPR 的偏差，不能把偏差算作插件效果。K=2 时 LOO 只有两份正常分数，τ 的分辨率极低，按实际分母报告。规则（算法与超参数）在两轨间相同，只有正常统计来源不同。

## 二C、宿主扩展：Part 1 方法作为迁移宿主

本节只适用于回退方案；§〇 主方向的宿主见 §〇“评估、宿主与预算”。

| 宿主 | U（处理前） | V（原 pipeline 输出） | 原生 image score | 角色 |
|---|---|---|---|---|
| AnomalyDINO | 插值后未平滑 | 原版 Gaussian 后 | native grid top1% | 开发 |
| AnomalyCLIP | 插值后未平滑（逐层保留） | 原版后处理后 | global text branch | 开发 |
| 模板差分（配准 + 手工差分） | 配准后原始差分 map | 平滑 + 形态学后 | 待 Part 1 设计时定义并冻结 | 冻结迁移 |
| normal-only AE | 原始重构误差 map | 原 pipeline 平滑后 | 待 Part 1 设计时定义并冻结 | 冻结迁移 |
| PatchCore（候选） | 插值后未平滑 | 原版 Gaussian 后 | 原版 | 冻结迁移，代码 / 资产审核后 |

- 形态学是非线性操作，模板差分的 U→V 与 Gaussian 不同类；L1 的选择规则若只适用于线性平滑，须如实写成适用范围限制，不能把迁移失败归为宿主实现问题。
- AE 的训练图片（K 张 reference 及其增强，或更多正常图）单列预算；用了 K 以外的训练正常图时，该宿主不进入 strict-K 轨。
- Part 1 宿主尚未实现，现有 `research/diagnostics/spatial/` 也没有对应 adapter；实现前不能称插件已覆盖它们。它们在冻结规则前不得用于任何调参或 go/no-go 判断。

## 三、备选：来源可追踪的参考增强准入

**LR-H05：** 某些变换来源对异常的“正常解释”超过了它对合法正常变化的帮助；用正常参考间/独立正常图的证据判断哪些变换可接受，有机会改善 reference-based 方法。该假设为 `UNVERIFIED`；normal-only 信息未必能区分合法变化与缺陷，特别在 K=1 时。
优先级调整：主方向 map 层与决策层均 no-go、且剩余时间允许时才启动；它可复用 §四 E0a / E0 的 AD 缓存，但不与主方向并行。

候选不是“删可疑图”，而是保留原图证据，按**变换来源及匹配上下文**限制新增增强证据的使用。参考原图都是认证正常；不预设其含真实缺陷污染。候选接口可接 NN bank，也可用于正常子空间拟合前的增强准入；两者评分机制不同，需要分别验证。

### 已有重叠与可能的区别

| 已有工作 | 不能再声称的新意 | 需要检验的具体差异 |
|---|---|---|
| AnomalyDINO / SubspaceAD [LR-AD02, LR-SA02] | 发现旋转有害、关闭旋转、按已知类别特例处理 | 不靠测试异常标签或类别手工例外，能否从合法正常数据得到可迁移的准入证据，并解释异常匹配来源 |
| PatchCore [LR-PC01] | 压缩/挑代表 patch | 同 K、同容量控制后，来源条件是否仍有作用，而不是更好的普通 coreset |
| ReMP CTB/GPR [LR-RM01–03] | 动态调参考贡献、去背景、检索加权 | 对变换引入的无效不变性作反事实审查；不能把重命名的 query-reference weighting 当贡献 |
| DT20 [LR-CT01–03] | 清除不可信参考、seed-distance trimming | 这里处理认证正常图的变换语义，不以实际污染为前提，且必须报告丢失的稀有正常覆盖 |
| 本轮新增 augmentation survey / VisionAD 线索 | 增强选择、support/query 双增强已有 | 如决定推进，先补这两篇全文与官方源码，排除自适应增强或来源准入的直接重叠 |

新增线索仅浏览 primary metadata / 摘要及部分 publisher excerpt，不计为新增全文审读：[augmentation study](https://arxiv.org/abs/2304.03294)、[VisionAD](https://arxiv.org/abs/2504.11895)。尚不能宣称新颖性审查闭合。

### 最小诊断与退出条件

1. AD 同一 reference IDs，先 K=4 / seed17，比原版8角度与0度；复用 query 特征、PCA mask、几何和 scoring。再按17/29/43及K=1/4复核稳定性；这些都是未来阶段，当前不执行。
2. 保存每个 query patch 的原图/变换/位置来源，`d0−daug`、最近邻 top1/top2 margin、reflection-boundary 标志，以及对 native image score 的实际影响。非0角度来源、距离下降或单张热图变化都不等于有害。
3. 对纯 NN 路线，增强 bank 包含原 bank、特征/度量一致时必有 `daug ≤ d0`。异常距离下降也可能只是正常覆盖改善的副作用，须在相同正常校准协议下报告异常召回和正常损害。该单调关系不能套用到 PCA 重拟合后的 SubspaceAD。
4. 控制原版、全关旋转、重复原图（验证重复不改变 exact 1NN 距离）、固定少角度，以及相同容量的随机/coreset；有成本差异要披露。若只因原bank更小而赢，不能归因为来源准入。
5. 开发 gates 与主方向相同：至少跨两类/多seed的实际异常损害，且不是简单全关或固定少角度即可解决；正常信号能支持规则时才设计候选。若只是一个 orientation-sensitive 类别的特例、只有单seed优势，或只是减少全部正常覆盖，停止通用插件主张。
6. 迁移候选优先 PatchCore（CNN NN）与 SubspaceAD（PCA），不因 ReMP 权重缺失而补训；实际运行另等授权。原生0-reference AC不适用，若改成AC+reference必须更名并另记预算，不能拿它冒充原生AC迁移。备选最多先声称“reference-based methods通用”，不声称所有detectors通用。

## 四、执行顺序、CPU-only 现状与未来执行闸门

### 执行顺序（D026：先完成 AD 最小验证设计，当前均不执行）

D027已明确授权HPC最小执行及必要接线/公开AnyUp权重；E0a–E2不依赖E0全量，不扩大confirmation。E0是独立课程baseline工作流，只在获准后可并行，不由最小验证自动触发。

| 步骤 | 内容 | 前置条件 / 状态 | 产出 |
|---|---|---|---|
| S0 | 固定AnyUp源码/权重/许可、RGB与特征接口、同W导出规格、成本及五臂表 | SOURCE_STATIC_CHECKED_WEIGHTS_AND_BRIDGE_PENDING；只静态查看获准 | 接入规范；权重/执行仍待授权 |
| E0a | 仅AD，4类96 query+128 calibration；K4/seed17原版旋转；缓存原始native tokens、各reference视图、RGB重建信息、pre-mask/masked/U/V与native image score | WAIT_FOR_USER_GPU_COMMAND；runner接线、原生一致性与资源核验待做；不含AC/LOO | 可追踪的AD原生开发缓存 |
| E1 | AD覆盖、mask、native score和空间处理诊断；不从native不可分推断信息丢失 | PLANNED_AFTER_E0A；与E2合计≤3工作日 | 分阶段案例/分母及未决原因 |
| E2 | 固定bank，M0 native / M1 bilinear-query / M2 AnyUp-query / M3 same-W-score / M4 672原版高分辨率 | WAIT_FOR_SEPARATE_EXECUTION_AUTHORIZATION；W桥、权重及成本设置冻结；E1可追踪 | 配对指标、误报/召回、成本、GO_AD/PIVOT_MAP/NO_GO/INCONCLUSIVE |
| E2b | 如AD初步有效且确需解释bank效应，再做query/bank 2×2及等容量控制 | DEFERRED；新范围和执行授权 | 特征重分配与bank容量归因 |
| E3 | 先冻结AD规则，再核对AC迁移；最终独立confirmation一次性评估 | DEFERRED；兼容/运行/解码另获授权；不在AC上改参数后冒称迁移 | 迁移与confirmation-only结果 |
| E0 | Part 2全量原版：AD 12类×K1/2/4/8×seeds17/29/43；AC 12类各一次 | WAIT_FOR_USER_GPU_COMMAND_AND_DATA_GATES；独立任务，非E1/E2前置 | 课程baseline/稳定性/效率；不用于插件开发 |
| E0′ | Part 1模板差分与normal-only AE | PLANNED；AE训练与数据预算另获授权 | 课程Part 1 baseline |

若未来E0与E0a分别运行，开发类AD K4/seed17必须在相同runner/权重/几何下逐值一致；AC不属于当前E0a，不能虚构其一致性结果。E1/E2只读冻结开发集合的逐图数据。已有Part 1、全量few-shot稳定性和最终交付要求仍保留。

**E0 数据闸门**（需用户决定；只阻塞 E0 全量，不阻塞 E0a / E1）：

1. **confirmation 解码**：12 类全量 test 评估会解码现封存的 2066 张 confirmation。建议规则：E0 只读取原生 baseline 的**聚合**指标；插件规则冻结前不查看 confirmation 的逐图 maps、失败样本或逐类插件结果。最终报告同时给 full test（含 96 开发图，披露）与 confirmation-only 两套数字。
2. **其余 8 类的正常校准图**：目前只有 4 个开发类各 32 张。阈值与 +32 轨需要另 8 类各 32 张，拟从 official train normals 中按 `SHA256('P2-direction-v1|' + sample_id)` 排序选取，排除各 seed 的 reference 候选池；清单需在解码任何 query 前冻结。
3. 失败分析图库：E3 之前只从开发集取样；报告要求的 ≥20 个 FP/FN 分类在规则冻结后再从 confirmation 补足。

### CPU-only 现状与未完成项

22篇综述、原有阶段输出/几何/七个固定控制的合成CPU准备已存在；它们不包含D026的真实token/RGB缓存、AnyUp接入、同W score控制或高分辨率五臂runner。当前这些均为设计，不把旧29项合成检查当成新方案实现或效果验证。

D026仅完成文档/静态来源，LR-H06仍UNVERIFIED。D027开始新增接线、核验公开AnyUp权重并建立HPC运行环境；实时完成/失败和指标以[执行回执](../ad_upsampling_d027/README.md)为准，不把设计或排队当结果。历史CPU回执/固定源码、数据/权重清单及报告不变；不修改或同步Overleaf，不导出报告PDF。

D027已完成指定硬件/权重/dtype/几何/W桥及原生数值核查并运行；D028停止扩展当前M2接法，不自动启动新的GPU阶段。全量E0另等原数据闸门，AE训练、AC迁移和confirmation各保留独立授权边界。三工作日是未来E0a就绪后的E1+E2工作量上限，本轮没有开始计时。
