# 通用插件主备方向与最小诊断

日期：2026-10-21。用户本轮要求：结合 22 篇综述选择一个主方向和一个备选，说明重叠及最小诊断；不启动 GPU。
同日调整（用户要求写入）：插件输出从 pixel map 扩展到 image readout 与 OK/NG/UNCERTAIN；增加严格 K 预算变体与 Part 1 宿主；诊断设时间上限。执行顺序再调整：诊断只依赖开发子集原生运行（E0a），Part 2 全量运行（E0）及其数据闸门与诊断并行。见下文 §二A–二C 与 §四；与旧文冲突处以这些小节为准。
再次调整（D025，用户要求写入）：主方向改为 §〇 的特征层上采样，跟进 AnomalyDINO 提出的后续方向；原后处理主方向（§二–§二C）降为对照与回退方案。与 §一–§二C 冲突处以 §〇 和 §四 为准。

**当前主方向：特征层上采样，跟进 AnomalyDINO 后续方向（§〇）。对照与回退：正常数据校准的局部证据保留（§二–§二C）。备选：来源可追踪的参考增强准入（DEFERRED）。**
这是研究优先级，不是已经验证的新算法。三个核心假设（LR-H04/H05/H06）均为 `OUR_HYPOTHESIS / UNVERIFIED`；实际实验为 `NOT_RUN`。先诊断问题与强简单控制，再决定具体模块。旧旋转主线不自动恢复，旧 GPU 配额/配置也不构成本轮执行授权。

## 〇、当前主方向：特征层上采样（跟进 AnomalyDINO 后续方向）

### 依据：先来自课程必读论文

| 证据 | 原文要点 | 对本方向的作用 |
|---|---|---|
| LR-AD06 | AnomalyDINO 作者在后续方向中提出：把简单 upsampling + smoothing 换成 FeatUp 等方法，并说明尚不知能否改善检测与定位 | 本方向就是跟进这个开放问题，报告中按此定位 |
| LR-AD05 | 同文：672 比 448 的定位优势在 VisA 更明显，作者归因于更小的异常区域（更小的有效 patch size 有益） | 小缺陷受 token 粒度限制的直接动机；也给出最强简单对照 |
| LR-AD07 | 同文：448 是性能与时间的最好折中，更高分辨率可得更高 AUROC | 必须计算量对齐地比较 |
| LR-M204, LR-M203 | MVTec AD 2：提高输入尺寸可使 AU-PRO_0.05 约翻倍，但时间与内存增加一个数量级以上；呼吁研究高效的 tiling / multi-scale | 效率是主指标之一，不是附带 |
| LR-PC05 | PatchCore：局部邻域聚合不损失空间分辨率；增大 stride 降低分辨率并降低性能 | 特征空间分辨率是检索式方法的关键变量 |
| LR-DI04 | DINOv2：密集评测中 token 经双线性上采样，+ms 另用更大分辨率与多尺度 TTA | 双线性上采样即基线 |

课程外近邻只用来划定新颖性边界，见 [direction_neighbor_screening.json](direction_neighbor_screening.json) 的 `feature_upsampling_screening`。其中 FBFT 讨论部分同样把 FeatUp 列为未来方向；TinyAD、DCP-SFR、HiAD、MRF-AD、Tiled Ensemble、Fast-ZSAD 已覆盖小缺陷动机、高分辨率 / 切块、由粗到细细化与自适应计算。它们没有本地哈希全文，未写入证据台账。

### 假设与干预点

**LR-H06：** 在 few-shot 检索式 AD 中，用特征层上采样（FeatUp / AnyUp 等）替换简单上采样，或可在计算量对齐时恢复小于 token 的缺陷证据，而不把缺陷“补”成正常。现在没有项目实验支持这一假设。

干预点在冻结 backbone 的 patch tokens 与最近邻打分之间：reference bank 与 query 用同一种加密操作，之后沿用原生打分、聚合与后处理。不训练 backbone，不改打分规则；上采样器只用公开预训练权重，不在目标数据上训练。

### 对照臂（同一编码缓存，看结果前冻结）

| arm | 操作 | 作用 |
|---|---|---|
| A0 native | 原版 448 输入，token 网格打分后 bilinear + σ4 | 基线 |
| A1 bilinear-feature | patch 特征先双线性 ×2，再打分 | 区分“网格变密”与“上采样器学到的细节” |
| A2 shift-stitch ×2 | 输入平移 0 / 7 px（x、y 组合，共 4 次前向）后交错 | 无学习的真实亚 token 证据；4 倍编码 |
| A3 learned upsampler | FeatUp / AnyUp / JAFAR / LoftUp 中有可用权重者，×2（必要时 ×4） | 主干预 |
| A4 higher resolution | 672 与约 896 输入，至少一档与 A2 / A3 计算量对齐 | 最强简单对照 [LR-AD05, LR-M204] |
| A5 best map control | spatial_cpu_prep 七个固定控制中开发集最好者 | 后处理对照（原主方向） |

所有 arm 报告 memory bank 大小、特征提取 / 打分时间与峰值显存。加密后 bank 约 ×4，最近邻成本随之上升；另设一个把 bank 子采样到与 A0 同规模的对照（PatchCore 式 coreset [LR-PC01]），以区分“更密”与“更大 bank”。

### 评估、宿主与预算

- **指标**：课程规定指标全部保留；另按缺陷大小报告累积四分位 AUPRO@30% / @5% 与鲁棒性 ρ（借用 FBFT 的定义并引用），在原分辨率 GT 上计算，不做 center crop。组件另按 token 足迹分组（≤1 token、1–4、>4）。AD 原生 image score 为 native grid top1%，加密后在加密 grid 上用同一规则计算，并在表中标明。
- **宿主**：AD（DINOv2 ViT-S/14）与 AC（CLIP ViT-L/14-336，逐层 local features）为开发宿主。AC 的局部图来自多层与 DPAM，加密需在每个所用层上进行，成本单列。PatchCore 在上采样器支持 CNN 特征时作冻结迁移候选。Part 1 模板差分 / AE 没有 ViT patch 特征，只作 baseline，不作本方向宿主。
- **预算**：加密本身不使用额外目标正常图，主方法天然属于 strict-K；阈值与 FPR 仍按“K reference +32 calibration”轨。上采样器的预训练数据属于外部辅助数据，与 AC 的辅助监督一样单列披露。

### 诊断与 go / no-go（E1，只用 E0a）

E1 的问题改为“证据丢在哪一层”：对每个缺陷组件，比较 native grid、平滑前 U 与平滑后 V 上的组件内响应与正常背景分位，按 token 足迹分组；现有 `spatial/geometry.py` 已记录 native fractional occupancy。

- **GO（进入 E2）**：两宿主各至少 5 个 ≤1 token 足迹的组件、覆盖至少两类，在 native grid 上已与正常背景不可分。损失发生在特征层，特征层加密有依据。
- **PIVOT**：native grid 上有信号、主要损失发生在平滑，转 §二 的后处理对照方案（及 §二A 决策层）。
- **GO 不等于上采样有效**：E2 必须在计算量对齐时赢 A4 才称收益；赢不了时写成精度 / 效率权衡分析或负结果，课程接受。
- **时间上限**：仍为 3 个工作日（证据定位 2 天、后处理对照 1 天），到期给出 GO / PIVOT / NO-GO 并记入 DECISIONS。

### 风险与不能声称的内容

- 上采样器对 DINOv2 ViT-S/14 与 CLIP ViT-L/14-336 是否有可用权重、许可证是否允许，均 `NOT_CHECKED`；AnyUp 声称不需按编码器重训，是首选核对对象。
- 上采样器在自然图像上训练、目标是保持语义，可能把细小异常平滑掉；这正是要测的问题，E2 另比较 GT 组件处 A2 与 A3 的特征差异。
- 平移输入可能与 DINOv2 的位置嵌入伪影相互作用（DVT 已报告网格伪影），需检查 A2 的正常图误报。
- 不能声称“首个高分辨率 AD”“首个由粗到细细化”或“首个通用插件”。可声称的范围：在 few-shot 检索式 AD 中，按计算量对齐、按缺陷大小分层，系统检验 AnomalyDINO 提出的开放方向。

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

D025 起本节不再是主方向：其七个固定控制作为 §〇 的 A5 对照；E1 判为 PIVOT（损失主要发生在平滑而非特征层）时，按本节与 §二A–二C 继续。下文保留原设计，以便回退时直接使用。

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

### 执行顺序（2026-10-21 调整）

原生运行拆成两段。E0a 只编码已冻结的开发子集，不触及 confirmation，也不需要新的校准清单，因此 E1 诊断只依赖 E0a，可在 GPU 授权、接线和一致性检查通过后立即开始。E0 全量运行是课程必交的 baseline 与 12 类 few-shot 稳定性结果；它要等下方两个数据闸门，并与 E1 并行，不阻塞诊断。每一步仍需用户明确的 GPU / 数据授权，本文不构成执行授权。

| 步骤 | 内容 | 前置条件 | 产出 |
|---|---|---|---|
| E0a | 开发子集原生运行：4 类（pcb1 / macaroni1 / capsules / cashew）的 96 开发 query 与 128 校准图；AD K=4 / seed17（原版旋转），另对这 4 张 reference 做 leave-one-out 评分供 strict-K 轨；AC 一次（0 reference）。同时缓存 AD 与 AC 的 native patch tokens（reference 与 query，AC 为所用各层），供 E2 离线加密 | GPU 授权；runner 接线到 `spatial/stages.py`；原生一致性 smoke 通过 | 开发子集的 native / prepost / post maps、原生 image score、native patch tokens；LOO 正常分数；编码时间与峰值显存 |
| E0 | Part 2 全量原生运行：AD 12 类 × K∈{1,2,4,8} × seeds{17,29,43}；AC 12 类各一次（0 reference）。query 特征与 K 无关，只提取一次并缓存；reference 按 K / seed 提取。与 E1 并行 | GPU 授权；下方 E0 数据闸门两项；与 E0a 相同的 runner 与一致性检查 | 12 类 test 图与正常校准图的原生 image score 和 maps；特征提取 / 评分时间、峰值显存、memory-bank 大小。全分辨率 U / V 导出量大，导出范围按存储预算在 E0 授权时确定，至少覆盖 E3 要评估的配置 |
| E0′ | Part 1 模板差分与 AE 实现，导出同样的 U / V 阶段 | AE 训练授权与训练预算登记 | Part 1 baseline 结果；只在回退方案中作 §二C 迁移宿主 |
| E1 | 证据丢失定位（§〇），只用 E0a 的 4 类 96 开发 query 与 128 校准图；后处理对照为辅 | 只依赖 E0a 缓存；时间上限 3 个工作日 | GO / PIVOT / NO-GO 记录 |
| E2 | GO 时在开发集上跑 §〇 的 A0–A5 及同规模 bank 对照，冻结上采样器选择与倍率；PIVOT 时按 §二 回退方案设计候选 | E1 结论；上采样器权重与许可证核对通过；A2 / A4 的额外编码需 GPU 授权 | 冻结的方法与超参数；开发集计算量对齐对照表 |
| E3 | 冻结后迁移到 PatchCore（若适用），再在 confirmation 上一次性评估；Part 1 方法只作 baseline | E2 冻结；confirmation 评估授权 | 迁移与独立确认结果；按缺陷大小分层的结果；≥20 FP/FN 分类 |

E0 全量结果中 4 个开发类的 AD K=4 / seed17 与 AC 行，应与 E0a 逐值一致（同 runner、同权重、同几何）；不一致时先查原因，不混用两次运行的缓存。E1 期间 E0 只产出原生 baseline，插件诊断不读取 E0 中开发子集以外的逐图结果。

**E0 数据闸门**（需用户决定；只阻塞 E0 全量，不阻塞 E0a / E1）：

1. **confirmation 解码**：12 类全量 test 评估会解码现封存的 2066 张 confirmation。建议规则：E0 只读取原生 baseline 的**聚合**指标；插件规则冻结前不查看 confirmation 的逐图 maps、失败样本或逐类插件结果。最终报告同时给 full test（含 96 开发图，披露）与 confirmation-only 两套数字。
2. **其余 8 类的正常校准图**：目前只有 4 个开发类各 32 张。阈值与 +32 轨需要另 8 类各 32 张，拟从 official train normals 中按 `SHA256('P2-direction-v1|' + sample_id)` 排序选取，排除各 seed 的 reference 候选池；清单需在解码任何 query 前冻结。
3. 失败分析图库：E3 之前只从开发集取样；报告要求的 ≥20 个 FP/FN 分类在规则冻结后再从 confirmation 补足。

### CPU-only 现状

本轮已完成：22篇证据交叉检查、相邻工作的补充检索、现有接口静态定位、数据预算回核、主备选择、对照/测量/停止条件的文档化。没有生成真实特征、maps、GPU脚本或候选算法实现；没有重分配/解码任何图片，没有新增模型权重。

后续用户已授权的CPU准备：阶段输出、GT几何、固定简单基线与报表字段已经补齐，见[CPU交接](../spatial_cpu_prep/README.md)。PR-Net本地未找到全文后按用户指示跳过，仅保留[预览级重叠审查](prnet_overlap.md)；精确新颖性仍未排除。备选增强近邻全文/代码尚未补读。现有接口仍未覆盖PatchCore/SubspaceAD，也未覆盖 native patch token 缓存、§〇 的 A1–A4 加密臂、Part 1 宿主、L2 readout、L3 决策层和 strict-K 的 LOO 统计；这些都只是本文的设计，不能把设计接口说成实现完成。

未来收到明确 GPU 命令后，先审核指定主机、平台依赖、原生路径数值一致性、逐模型编码次数/文本编码/峰值显存/时间预算，再给受限诊断执行；任何旧 runner、旧600/608张预算或命令模板都不自动启动/扩展。首轮即 E0a 开发子集原生缓存与简单控制，暂不运行新插件；E0 全量另等数据闸门，AE 训练另等 E0′ 授权。E0 数据闸门获批前，独立confirmation继续封存。
