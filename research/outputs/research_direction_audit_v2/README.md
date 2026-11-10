# Research Direction Audit v2

状态：**失败机制审计与定向文献排重完成；三个候选和最小验证方案为 DRAFT / NOT RUN**。依据 Notion 第25节、用户本轮指令，对已曝光的四类数据做事后描述和研究设计；不训练、不新增 encoder/GPU、RGB/GT读取、不使用未曝光确认集。用户要求的是审计与方案，未授权运行下面的新机制实验。原 B3/Stage D NO-GO 和 RIA/RCA 决定保持。检索截至 2026-11-10，是多关键词定向检索并追读代表性原始论文，并非穷尽全球所有论文；无全球原创性或完整系统综述主张。

## 1. 失败机制：观察、反例和不能推断的内容

| 因素 | 已封存观察 | 可支持 / 不可支持 |
|---|---|---|
| 特征层 | B1 seed0 的18个 L12-FN 上 L9 的 GT-overlap patch 分离均值较高；但110个原 TP 上 L9 AP 均值不超过 L12，正常区同样可能升高。B2 seed0 L9 45 FP/11 FN 对 L12 51/18；seed1 L9 55/28 对70/21；seed2 L9 77/10 对55/11。| 局部互补和错误交换存在；不证明 L9 对所有缺陷或 reference 稳定有益。|
| Reference identity / bank | RIA seed0 的 capsule K4 5/4，删除参考1后各自重校准 K3 为2/22；pcb1 删除参考1为12/11 对 K4 21/8。RCA 的 source share 与删除分数增量相关，但这是硬 minimum 与 winner margin 的数学耦合；三个有FN类样本仅6/8/4。| 改变参考集会改变结果；LOO 同时改变参考数量和类别覆盖，seed 间也改变参考及校准分布，不能据此断言覆盖不足是根因、或 source share 具有额外因果信息。|
| 正常校准 | 每类每层20张正常的线性 q95 随 reference 改变：capsule L9 seed0→1 为 0.19781→0.25754。按同图分数和交叉阈值检查，21个翻转中，仅换旧分数所用阈值足以复现目标翻转17个；仅换新分数足以复现2个，二者重叠2，4个两者单换均不足。| 阈值位置能描述部分工作点敏感性；交叉阈值与参考条件不匹配，不是合法部署校准，也不是因果归因。20正常点的线性 q95 不自动保证5%总体FPR。|
| 反例 | candle L9 seed0→2 有26个翻转，其中仅换阈值足以复现13、仅换分数9、两者均足以6、均不单独足以10。| 不可把所有变化归为阈值；充分集重叠、不可相加，交叉顺序和参考分布变化存在耦合。|
| 读出和尺度 | B2 各层 native top1% 一致；B3 融合使用 full-resolution top1%，而 L12 基线用 native top1%，还存在 ECDF/cal复用。| B3 的FP/FN变化混合了读出和层的差异，不能完全归因融合；不同层原始距离尺度不能直接对比。|
| 缺陷区域与正常对照 | RCA area 投影的 TP/FN top1% GT重叠均值：candle 42.66%/24.24%，pcb1 39.74%/25.96%，capsule 56.43%/35.00%；nearest投影绝对值显著不同。| 支持值得检查定位响应，但 patch 投影并非 receptive field、GT 外不等于背景，面积和类别构成混杂；并未通过原额外机制门。|

[16组交叉汇总](score_threshold_crossings.csv)来自两个原封存的逐图 CSV，以 `(dataset, class, image, layer)` 一对一匹配，校验 3×379×2=2274条记录、标签、预测和输入SHA；只比较 seed0 对1/2。令 `p_ab = 1[s_a > t_b]`，对 `p00 != p11` 的图像计数 `p10 == p11` 与 `p01 == p11`；不互斥、不加和，均不单独成立还可能由两项联合作用造成。计数含正常和异常，详细标签分组也在表中。代码 [cross_layer_direction_audit.py](../../../scripts/research/cross_layer_direction_audit.py)、[输入/输出及代码哈希](analysis_receipt.json)；运行 `python3 scripts/research/cross_layer_direction_audit.py` 可复现。独立 reviewer 仅重算上文 capsule 与 candle 两组，不冒称全16组独立复核。

先前证据：[RIA](../reference_influence_audit_v1/README.md)、[RCA](../reference_contribution_attribution_v1/README.md)、[B1–B3](../cross_layer_evidence_audit_v1/README.md)、[三 seed](../cross_layer_seed_stability_v1/README.md)。此前像素指标并未独立重排全部像素；三 seed 使用同一批历史图片，不可当作独立测试样本。

## 2. 定向文献排重（原始论文，非复现）

下列使用论文摘要、方法和指定结果/消融片段；网页访问不到全文时明确标注。表内“缺口”是本次检索未在所阅部分看到的差异，不是作者未做或全球首创证明。

| 原始来源、范围 | 问题 / 方法及协议 | 与候选的直接重合及未解决的比较 |
|---|---|---|
| [AnomalyDINO, WACV 2025](https://arxiv.org/abs/2405.14529)，摘要/官方项目说明 | frozen DINOv2 patch 1NN，少量正常参考；本项目的固定对照。 | patch参考距离及基础检测不是新意；必须保留相同参考、backbone、keep/readout和正常校准。|
| [FastRef, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Li_FastRef_Fast_Prototype_Refinement_for_Few-shot_Industrial_Anomaly_Detection_CVPR_2026_paper.pdf)，摘要、§1–2、表1/实验设置 | 对每个query用特征传递及 optimal transport 异常抑制迭代调整正常原型；接入 AnomalyDINO，1/2/4 shot。是 query 条件化原型与测试时优化。 | “query conditioned reference/异常抑制”直接重合；若提出另一可靠性分数，必须说明是否只输出诊断/拒判、与原型自适应如何区别，并最终做相同预算强对照。不能将 frozen backbone 等同完全无测试时拟合。|
| [SubspaceAD, CVPR 2026](https://arxiv.org/abs/2602.23013)，摘要、方法及正文 Table 3/4片段 | few-shot 正常参考拟合 PCA 正常子空间，以残差检测；DINOv2，测试中层聚合与PCA阈值。 | “正常子空间+中间层+训练自由”直接重合；拟合PCA是目标 normal reference fitting，虽无梯度训练。仅在相同骨干与参考数下比较并披露其子空间维数选择。|
| [RegAD, ECCV 2022](https://arxiv.org/abs/2207.07361)，摘要和原论文§4.2 | 辅助类别训练 registration，再在 target normal support 上建模局部正常分布；使用增强。 | 正常多样性与对应关系不是空白；有辅助训练，与 frozen AnomalyDINO 非等预算。候选需区分配准变化与简单匹配候选数。|
| [CFF, Sensors 2026](https://www.mdpi.com/1424-8220/26/7/2164)，摘要/方法 | 跨阶段表示对齐、可学习特征融合；针对 few-shot 多层特征。 | 层间一致性与可靠融合已研究；一般的跨层 disagreement、可学习 gate 不能自动称新。其VLM/训练和本项目 DINO normal-only 条件不同。|
| [Cleaning Contaminated Reference Sets, Electronics 2026](https://www.mdpi.com/2079-9292/15/19/4486)，摘要、§3–4/5.6 | 人为污染 reference；整图 source LOO 的最大patch异常度与稳健阈值用于排查有缺陷参考。 | source LOO、reference可靠性与污染排查已有先例；本轮 K4 为正常参考，不能把 clean-normal coverage 与污染等同。其5–20 references 与本任务K4不同。|
| [Beyond Benchmark Scores, 2026](https://xplorestaging.ieee.org/document/11701006/)，搜索索引可见摘要及 seed/illumination 部分，全文直接获取失败 | 研究分辨率、空间结构、光照、seed，指出高分数相关可同时出现阈值移动后的决策不一致。 | 与本审计的 seed×阈值现象高度接近；不能声称首次发现。其场景及数据协议不同，当前仅索引片段，待正式主张前取得全文核验。|
| [How Many Categories Are Enough?, arXiv 2610.00236 (2026)](https://arxiv.org/abs/2610.00236)，摘要，预印本 | few-shot threshold 的可认证分辨率、shift及类别样本量；明确估计目标是图像分布还是类别分布。 | 阈值可靠性和跨类别证书已有直接研究；本项目20 cal q95没有这类保证，四类不是随机独立类别总体。未独立复算作者理论。|
| [Adversarially Robust Few-Shot Anomaly Detection, arXiv 2510.13643](https://arxiv.org/abs/2510.13643)，当前版本摘要和方法目录 | DINOv2 anomaly detection 的对抗鲁棒/特征净化；预印本版本标题/内容会变化。 | 不将其归为已证明的 calibration 方案；鲁棒性与正常变化/敌手攻击都需划清。当前只做主题筛选，未完成方法与实验的实质排重。|

初步判断：不推荐把 A 的宽泛名称冻结为算法。已有工作的重叠足够强；最值得先检查的是“同一固定 detector 在参考变动下，**可观测的正常条件不稳定性**能否在不访问异常标签时预告错误/拒判成本”，但该组合是否具备非平凡缺口仍 **UNVERIFIED**，且诊断有效不代表改进检测或可靠性已获保证。

## 3. 三个机制不同的候选（均非已提出的新方法）

| 候选 | 可观测信号与差异 | 可证伪预测 / 失败与最近先例 |
|---|---|---|
| A. 参考扰动下的决策稳定性监测 | 在同一 L12 固定读出上，比较固定预算的正常 reference 置换下同图分数/决策；只输出不稳定性或拒判建议，不融合L9，不修改score。候选正常参考池和cal须角色分离。 | 若固定拒判预算下，在未见异常标签选定规则后，错误富集不优于“距离q95的margin”、原始分数、随机拒判，或删掉正常图过多，则停止。接近 seed-sensitivity、uncertainty、LOO/FastRef；与当前事后seed分类不同，需前瞻校验。|
| B. 校准上尾不确定性与工作点审计 | 固定 reference、layer、score，仅改变独立 normal calibration 的抽样/分组，测正常尾部分位数及 FP/FN 不确定性；不把 q95 换为测试标签最优阈值。 | 若不同cal抽样的阈值变化无法解释工作点的不稳定、bootstrap区间过宽或正常分布不交换，则不能支持可靠校准；20点不能保证5% FPR。与 conformal/有限样本类别证书高度重合，优先作为基线或问题界限。|
| C. 局部缺陷证据与正常变化的分离诊断 | 固定同一reference及读出；比较 L9/L12 在同一空间格的异常 GT 与正常、异常非GT响应，并控制 score/rank 与阈值margin；不融合或训练。 | 若 L9 的额外 GT 重叠优势在分数匹配、正常对照、不同投影或 reference 下消失，就不支持证据特异；重叠仍非因果且小缺陷位置可能投影不稳。和 B1、CFF、中层 PCA 高度邻近，不能仅重新测一遍即称新。|

## 4. 最小验证方案：机制优先，设计草案而非执行合同

共同范围：沿用四类、3个已有 K4 seed 的身份，80 cal 与379 test；同一图跨 seed 配对，层和seed不是独立观测。数据已暴露，所有结果为后选开发诊断；原特征和评分封存不可覆盖。任何未来实验先固定其输入 SHA、代码、排序、指标、门槛、预算与停止条件，先封存无标签统计再读取已暴露 GT。因本审计已查看结果，即使今后预注册也不能恢复这些图的盲测性质。未经新的执行授权不运行，不访问 MVTec AD 2 test/GT。

- **M0：只读重放与分解。** 直接复用已有 image scores/thresholds 与 maps；重算 16组 2×2 交叉判定、正反标签的四种交换、原阈值下 margin 排名、每层/每类/每seed 的校准分数分布。以图像为单位配对报告；交叉值只描述量纲一致下的代数敏感性。此项已有本报告表格；未来扩展 rank/map 亦仅复用缓存。0 encoder/训练/GPU；不使用交叉阈值作为模型评估。
- **M1：A 的正常来源扰动与选择性诊断。** 先验固定同样参考数K4、同旋转及匹配（不能把K3 LOO和K4全库解释成纯来源效果）。三组预有 K4 identity 已足够做探索观测，但每组仅4 source，无法给出独立来源总体推断；若需额外匹配来源、图像或reference bank计算，先审计缓存及角色/预算后另立契约。用正常 cal 的 out-of-sample 分数建立不稳定性基线：不得让待评分 cal 参与自身门槛设定，采用预先规定的 leave-one-out 或拆分；同样规则评分历史 test。比较基线：绝对 margin、score、随机拒判和固定预算下无拒判，报告异常错误捕获、正常误拒率、拒判覆盖、剩余 FP/FN，不能只报被拒样本上的结果。预先给出至少两个固定拒判率如 5%/10%，不依据 test 结果选率；均按同图重复测量，分层 image bootstrap 仅描述。若没有独立normal来源支持 out-of-sample 校准，标记 BLOCKED，不将自校准冒充通过。
- **M2：B 的正常cal扰动。** 固定各 seed/层的 score 文件，不重复 encoder 或 1NN；对20个cal预先固定重采样规则、次数（如2,000，seed=20261109），报告 q95 区间、正常 FPR/异常 recall 的共同变化及20点过粗的局限。重采样仅量化现有数据条件下的抽样敏感性；同20图及test已曝光，不能当作新样本或保证覆盖。对照 score-only reference变动（阈值固定）和 threshold-only（score固定），同时记录交互，不把两者加成因果贡献。预算上限建议 CPU 6线程、1800秒、8 GiB RAM、1 GiB输出，尚未经预检；超限停止、无自动重试。
- **M3：C 的同图同格定位反证。** 四类 L9/L12各 seed 距离图、对应 keep/grid 和历史mask的现有文件先核验可用与输入SHA；如果 L9新seed的 native maps、空间同格或mask身份缺失，停止并记录缺口，不隐式重新编码。候选指标是每张异常图 GT-overlap 与 non-GT patch 分离差异；正常图在相同固定 score-rank 分位定义热点对照。固定 area 与 nearest 两个历史投影、同种 grid、每图等权；报告全部 seed/class、空组及差异，不以历史FN挑层；对 rank/margin 的匹配只作相关控制，匹配导致样本删除必须报告数量，不作为因果消混。每层/seed同一图片配对，bootstrap 重采样图像而非patch或seed。目标为筛查是否存在值得独立确认的效应，不凭该集挑最终方法。额外资源预算须经可用资产核实、预检和明确执行授权。

对 A/B/C 均先列明如果结果为负仍会记录；不因任一类别结果差而临时改阈值、挑层或扩数据。若三项不能区分正常变化与异常、无法比强简单基线更有效，或文献核查发现关键重合，停止该候选并回到研究方向选择。前瞻独立确认须单独完成来源、分组、数据角色、normal-only校准和授权；本审计不声称 MVTec AD 2 已具资格。

## 5. 审计范围

本次新分析仅使用已经封存的 image-level CSV，标记为事后、自检；独立复核仅覆盖两组代表性交叉计数和主要科学边界，文献对照为定向审查、无复现。未运行新推理、训练、GPU、像素重算、额外RGB或GT读取；方案中 M1–M3 均 NOT RUN。研究结论不是因果证据、部署性能或最终选题。
