# 通用插件主备方向与最小诊断

日期：2026-10-21。用户本轮要求：结合 22 篇综述选择一个主方向和一个备选，说明重叠及最小诊断；不启动 GPU。

**建议主方向：正常数据校准的局部异常证据保留。备选：来源可追踪的参考增强准入。**
这是研究优先级，不是已经验证的新算法。两个核心假设均为 `OUR_HYPOTHESIS / UNVERIFIED`；实际实验为 `NOT_RUN`。先诊断问题与强简单控制，再决定具体模块。旧旋转主线不自动恢复，旧 GPU 配额/配置也不构成本轮执行授权。

## 一、为什么这样选

| 比较项 | 主方向：局部证据保留 | 备选：参考增强准入 |
|---|---|---|
| 要解决的具体问题 | 空间后处理压低了已存在的缺陷响应，或让它扩散到正常区域 | 某些参考变换让真实异常更像正常，扩大了不应有的不变性 |
| 最小接口 | 同一方法的处理前/后 score maps、几何和正常校准统计 | 正常 reference、变换 ID、patch 来源与原生评分过程 |
| 可迁移范围 | 有可追踪空间处理的定位方法；无需增加 CLIP/DINO encoder | reference-based 方法；原生 target-data-free AnomalyCLIP 不适用 |
| 现有准备 | AD / AC 已有 prepost / post 导出接口，尚无真实 maps | AD 已有旋转与匹配来源追踪，尚无真实匹配结果 |
| 创新风险 | 平滑、锐化、图细化、正常校准都已存在，必须超过简单空间控制 | 旋转副作用、augmentation 选择、coreset 都已存在，不能只自动开关旋转 |
| 最主要的不确定性 | 默认 sigma=4 未必造成足够大的可恢复损失；正常统计未必能区分真缺陷与罕见正常尖峰 | K 很小时无法可靠推断合法不变性；禁用增强可能损害正常覆盖 |
| 选择理由 | 更符合不同评分机制间通用插件的目标，可用共享缓存隔离后处理作用 | 机制和反事实归因更直接，但通用范围较窄，适合主方向 no-go 后接续 |

不优先再做 prompt / adapter 堆叠、DINO+CLIP 融合或一般图传播：AA-CLIP / AdaptCLIP / TokenCLIP、ReMP / WinCLIP+ / APRIL-GAN、MuSc / SPDL 已有密集近邻；额外权重、训练和预算也增加归因困难。[LR-AA01, LR-AT01, LR-TK01, LR-RM03, LR-WC01, LR-AP01, LR-MS02, LR-SP01–04]

## 二、主方向：正常校准的局部异常证据保留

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

1. **对象**：AnomalyDINO 与 AnomalyCLIP。AD 先固定 K=4 / seed=17，使用现有原版旋转设置；主诊断中不同时改变 reference、mask、分辨率或层。AC 保持官方 MVTec-trained checkpoint、0 个目标 reference。ReMP 缺任务权重，不能作为本轮运行依赖。
2. **样本**：复用冻结的 pcb1 / macaroni1 / capsules / cashew，96 开发 query（48 normal +48 anomaly）、128 独立正常校准图。不得重选有利图；2066 confirmation 只保留元数据。尚未提取真实特征。
3. **分阶段**：native grid → 原版插值但不平滑 U → 原版 Gaussian 后 V。保持几何、裁剪、掩码、插值顺序不变。AD 对 PCA mask 之前/之后另记，避免把 mask 删掉的异常错误归因到 Gaussian。AC 保留各层，不能把相加与平均或不同 score scales 混用。
4. **同一次编码的离线对照**：原版 sigma=4；不平滑；固定 sigma=2；U/V 各 0.5 混合；固定局部 max-preserving 控制；标准 edge-preserving 控制（bilateral，参数在看结果前固定）。所有方法得到相同校准预算。若再设计候选，与这些对照比较；不能给候选更多正常样本。
5. **标签隔离**：先导出 maps，再由 evaluator 按 sample/component ID 接入开发 GT。模型不见 masks；开发标签可用于是否继续研究的决策，不用于 normal-only gate 拟合或阈值搜索。一旦据其设计规则，该集合就是开发集，不再称独立确认。
6. **测量**：逐缺陷记录 U→V 峰值/局部对比度变化、定位命中变化、缺陷外泄漏、正常 query 误报、Pixel AP / AUPRO（FPR 积分上限0.30并归一化）。按同一原图 connected-component ID 对齐；另列相对 token 足迹的大小。峰值变低本身不是性能下降，必须结合分辨力、命中及正常损害。
7. **上游无信号 / 分辨率限制**：若 GT 在 native score 里已经不可区分，后处理插件不能恢复未产生的信息。小于一个 token 的 GT 只说明该 token 足迹与缺陷重叠，不是已得到精确边界。被裁出的 GT 标 NOT_COVERED、单独计分母，不算后处理 FN。

已有静态接口位置：`research/diagnostics/interface.py:77–87`（AD U/V 导出），`research/diagnostics/adapters.py:24–54`（AC native/prepost/post 与独立 global head）。这是代码结构观察，不是模型结果；本轮未修改或执行它们。

**重要评分边界**：AD 的官方 image score 来自 native grid top1%；AC 来自独立 global text branch。它们都不由 Gaussian 后的图直接决定。因此只改 V 时，原生 image score 应保持不变。第一轮主要验证 pixel localization；若将来研究 image readout，须单列新模块，并与原生 head、max/top1% 强控制比较，不能把 changed head 冒充原版。

### 正常预算与有限样本限制

每类32张正常校准按 `SHA256('P2-direction-v1|' + sample_id)` 排序，前16张用于正常统计，后16张只选阈值；只在现有校准 ID 内划分，不增图、不解码 confirmation。所有对照复用相同切分。

16张 threshold normals 的经验尾部分辨率约为1/17，12张独立开发正常图的每次误报使该类 FPR 变化8.33个百分点。因此本次只能作**粗粒度、10%目标误报水平的开发诊断**并报告分母/区间，不能承诺可靠的1% FPR或把像素当独立校准样本。正常统计跨图聚合时按 image 分组，禁止 patch 级随机拆分造成伪独立。

AD 这条轨道叫“K reference +32 calibration”；AC 叫“0 reference +32 calibration，另有辅助监督”。不称严格总预算 K-shot。只做一个全局严格单调变换通常不改善单类 ranking；有意义的候选必须改变局部证据使用，而非仅调色。低预算轨可保留无需拟合的固定控制；在 K=1 时不拿 reference 自匹配替代独立校准。
AC 没有 reference 检索不等于没有目标数据；使用32张目标正常校准后，整个系统不再是严格 target-data-free。指标不确定性按类别分层、以图片为重采样单位，不能把同图多个缺陷/patch当独立重复；小pilot的区间和计数只作探索。

### 继续 / 停止条件（设计阈值，不是统计显著性）

- **进入候选设计**：两模型各至少5张不同异常图、覆盖至少两类，出现可复核的处理前有信号而后处理损害定位的案例；其中至少2张同 sample/component 在两模型中出现同阶段可恢复损害。重复阈值是防止只挑漂亮图的开发门槛，不是普遍机制证明。
- **简单控制优先**：如果无平滑、较小 sigma、固定混合或 edge-preserving 控制已达到相同的定位/误报折中，就采用简单控制并停止新插件主张。若没有共享损害，或恢复峰值只能带来正常 FP，则该主方向 no-go。
- **不能从小 pilot 宣称胜出**：候选只有在 Pixel AP/AUPRO、组件级恢复、正常误报和成本同时报告后才比较；如彼此取舍、置信区间很宽，结论 INCONCLUSIVE。不能挑单一改善指标。
- **通用性验证**：首轮 AD / AC 都属于开发诊断；已经查看的 AC 不能再称独立验证。若候选值得继续，冻结算法与超参数，保留 CNN PatchCore 作为未用于调参的第三方法候选；代码/资产审核与实际运行等后续授权。相同开发图片上的未见方法迁移，不等于未见图片的独立确认，后者仍需未来用户授权后才解封 confirmation。AD 另用新的 reference seeds 检查稳定性，但 AC 无 reference，不能伪造三次 seed 重复。不同模型可各拟合正常统计，但算法和超参数不随模型调，这叫“规则冻结、统计重拟合”，不叫零适配。

## 三、备选：来源可追踪的参考增强准入

**LR-H05：** 某些变换来源对异常的“正常解释”超过了它对合法正常变化的帮助；用正常参考间/独立正常图的证据判断哪些变换可接受，有机会改善 reference-based 方法。该假设为 `UNVERIFIED`；normal-only 信息未必能区分合法变化与缺陷，特别在 K=1 时。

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

## 四、当前 CPU-only 工作与未来执行闸门

本轮已完成：22篇证据交叉检查、相邻工作的补充检索、现有接口静态定位、数据预算回核、主备选择、对照/测量/停止条件的文档化。没有生成真实特征、maps、GPU脚本或候选算法实现；没有重分配/解码任何图片，没有新增模型权重。

后续用户已授权的CPU准备：阶段输出、GT几何、固定简单基线与报表字段已经补齐，见[CPU交接](../spatial_cpu_prep/README.md)。PR-Net本地未找到全文后按用户指示跳过，仅保留[预览级重叠审查](prnet_overlap.md)；精确新颖性仍未排除。备选增强近邻全文/代码尚未补读。现有接口仍未覆盖PatchCore/SubspaceAD，不能把设计接口说成实现完成。

未来收到明确 GPU 命令后，先审核指定主机、平台依赖、原生路径数值一致性、逐模型编码次数/文本编码/峰值显存/时间预算，再给受限诊断执行；任何旧 runner、旧600/608张预算或命令模板都不自动启动/扩展。首轮原生缓存与简单控制即可，暂不运行新插件、不训练。独立confirmation继续封存。
