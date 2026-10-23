# P3：参考稳定性与小缺陷定位的独立研究线

2026-10-23，成员 A。交付为已有结果的 CPU 描述性重放、定向文献阅读与候选方案；没有新方法成绩、GPU、模型 forward、训练或新增测试图/GT 解码。查看的是旧实验已导出的案例图。当前状态统一见 [TASKPLAN](../TASKPLAN.md)。


后续实证已单独冻结为[原图裁块与边界/前景研究](../research/outputs/p3_crop_boundary_v1/README.md)，从该入口读最新结果及B交接。本文保留最初文献/机制设计，下面“未运行”按当时版本解释；后续不再在这里重复追加实验进度。
## 1. 与 DPM 的关系及本轮判断

**DPM v1 已完成 S0 并按 NO_GO 停止，另有谱约束审计失败；真实 S1/S2/S3 未运行。** 本研究保持独立，不修改或重启 DPM，完整边界见[DPM结论](../research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md)。 DPM 学习缺陷保留的特征度量；参考线研究固定正常参考下的匹配依赖与稳定性；定位线研究空间信息、裁块上下文及局部证据的读出。共享基线/缓存不等于同一实验版本。

本轮筛出两项值得进一步验证的研究候选：

1. **R：按原始参考来源区分的匹配支持。** 优先做来源依赖与校准贡献的分离诊断，再检验双来源距离聚合。证据支持存在 seed 敏感性，尚不支持“单参考偶然匹配是主因”。
2. **L：参考与查询对称裁块，保留整图上下文。** 空间收益已有较直接依据；裁块和全局/局部融合已有先例，属于有针对性的工程扩展候选，不能声称新骨架。

R 可先核对已有缓存能否支持有边界的 CPU 检索诊断；L 的真正新裁块特征需要以后单独安排 GPU，本轮只完成设计。两条都保持 `OUR_HYPOTHESIS / UNVERIFIED`，不是已冻结执行方案。本轮不预排与已停止 DPM v1 的组合实验；先检验 R 或 L 的独立收益，若未来另行研究组合，须先声明新的依据、版本、控制和成本，不能从本研究稿获得续跑授权。

## 2. 旧结果给出的证据，而非新方法分数

复现命令：

```sh
python3 scripts/research/diagnose_reference_small_defects.py
```

[诊断与来源哈希](../research/outputs/reference_small_defects_review/diagnostics.json)从旧 A–F 的13,320条记录读取分数，按原50阈值图的第49位阈值重放；核对2,016项TP/FP/FN/TN。固定960张旧开发图、四条件、三seed，不重新拟合阈值、不生成候选分数。[逐图seed分歧表](../research/outputs/reference_small_defects_review/seed_disagreement.csv)中的三位依次对应17/29/43，1=判异常。正常fit与threshold虽都标记calibration，已按冻结normal_groups分开，不能直接对100张取第49位。

### 2.1 参考敏感性值得研究，但因果还没隔离

以下为clean；每张异常图只计一次的“判定不同”与跨seed重复FN分开列。`OUR_EXPERIMENT / VERIFIED` 指固定表重放，不是原始预测重新推理。

| 臂 | 三seed Recall（%） | Recall sample SD（pp） | 判定不同的异常图/600 | 判定不同的正常图/360 | 三seed都漏检的异常图 |
|---|---|---|---|---|---|
| AD原生 | 86.33 / 73.17 / 78.00 | 6.66 | 125 | 34 | 62 |
| AD-P | 86.00 / 73.50 / 79.33 | 6.25 | 131 | 30 | 64 |
| A双尺度 | 89.50 / 83.17 / 83.17 | 3.66 | 84 | 20 | 50 |
| E-mean | 86.67 / 77.83 / 83.67 | 4.49 | 64 | 19 | 74 |

E-mean分歧较少却有更多“三seed都FN”，说明只降低分歧可能把错误固定下来。不能把131张分歧图称为新方法可救回131张，更不能用三seed投票事后挑真标签。

18对class×seed参考集合中17对没有共享原图，只有fryum的17/29共享1张；三seed来自不同bank，不能混为同K集成。每seed的原生距离、50fit归一化和50threshold运行点也一起变化。例如pipe_fryum原生阈值为0.20139/0.31127/0.24907，决定第49位的正常图也不同。这是混杂存在的证据，不证明阈值是唯一原因；禁止把一个seed的数值阈值硬套另一seed来归因。

### 2.2 小缺陷失败至少分两种

来自旧components表；FN/TP为600异常图×3seed的重复决策。local hit指独立像素阈值下至少一个像素触及GT，**不是完整、精确定位**。

| clean臂 | FN有local hit | FN无local hit | TP无local hit | 小组件any-hit/4,953 |
|---|---:|---:|---:|---:|
| AD原生 | 91 | 284 | 176 | 2453 |
| 单672（448上采样） | 88 | 230 | 134 | 2693 |
| 仅插值控制 | 76 | 275 | 162 | 2613 |
| A双尺度 | 74 | 191 | 124 | 2859 |
| 前景bank过滤Bmask | 78 | 340 | 205 | 2372 |

A仍有74/265次FN已有阈值定位命中，单纯提升空间分辨率未必解决整图读出问题；另191次FN没有阈值命中，也不能直接推断完全没有语义响应，可能涉及排序、校准或mask。保留强local-max对照AD-B2；此前普通global/local融合和热点抑制已经试过，不能改名再次称新方向。

[原P1/P2几何审计](../research/outputs/course_p1p2/tables/mask_resolution_summary.csv)中，2,078个原始GT组件有364个在nearest resize到448后失去全部标记像素，其中candle为203/714。**这是标签栅格化损失，不是RGB信息消失的直接测量**，也不等于364张图或364次漏检。新定位协议须保留原始组件和可见性，不靠换GT分辨率制造涨分。

### 2.3 具体旧案例和负结果约束

本次实际重看[A的四案例页](../research/outputs/course_p3_af_v1/figures/cases_01.png)及[RDR capsules页](../research/outputs/course_p3_rdr_v1/figures/capsules_cases.png)。图的热度各自归一化，不能直接比较亮度。观察与源图hash见[阅读/视觉记录](../research/outputs/reference_small_defects_review/review_sources.json)。

- cashew/013，seed43，shift：A由FN变TP并出现与GT相邻、表格确认相交的阈值区域；支持空间证据可改善的实例，不代表普遍收益。
- cashew/003，seed17，shift：AD和A均保留缺陷位置的阈值响应，A整图却由TP变FN；支持单列读出失败。
- fryum/400正常图，seed43，bright：A新增整图FP，两臂像素阈值图都为空；更高分数与定位是不同观察。
- RDR capsules/001，seed17：R0/R2整图NG，R6整图OK，缺陷位置仍有可见热度；具体命中以数值回执为准，不能因图上发亮就称检测成功。页面的fallback行并不一定属于标题所述错误类型，未将其当新增FP或救回案例。
- D041固定24图诊断中的六张FN，其GT覆盖patch均被原mask保留；candle/051的GT仅13个448像素、落在2个patch中，最高GT占有patch约5.61%。它提示细粒度信息的困难，但不足以证明上下文错配，也不能外推所有FN都无mask问题。
- [D027 AnyUp](../research/outputs/ad_upsampling_d027/README.md)的query-only接法AUPRO@.05下降13.11pp；普通bilinear-query也退化。不能直接重启该版本，更不能把失败认定为AnyUp普遍无效。
- [RDR](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md)中独立NN控制四条件FP/FN均优于锁定对应的完整法；新裁块不再预设必须锁定跨尺度同一reference patch。

## 3. 定向论文核对及可借鉴边界

只使用原论文/作者来源。主文件hash、版本、阅读页码及未读范围见[来源记录](../research/outputs/reference_small_defects_review/review_sources.json)；不提交第三方PDF。检索覆盖reference/support selection、seed sensitivity、sparse matching、small defect、tiling和feature upsampling，非系统综述、非全面首创性检索。以下为 `AUTHOR_RESULT / VERIFIED_SOURCE_SCOPE_ONLY`，未复现论文成绩。

| 原文 | 本轮阅读范围与相关内容 | 对我们意味着什么 |
|---|---|---|
| Damm等，AnomalyDINO，WACV2025，[原文](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) | §3.1–3.2，PDF pp.4–5：cosine 1NN、top1%读出、PCA masking与reference旋转 | 先隔离匹配/读出/校准；旋转只增加视图，不能冒充独立正常来源 |
| Roth等，PatchCore，CVPR2022，[原文](https://openaccess.thecvf.com/content/CVPR2022/papers/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.pdf) | §3.1–3.3，PDF pp.3–5：局部特征、coreset覆盖、邻域重加权 | 覆盖和邻域支持已有先例；patch coreset不是从更大图片池选K张的公平性证明 |
| Jeong等，WinCLIP，CVPR2023，[原文](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf) | §4.2–4.3：重叠窗口、多尺度参考关联 | 窗口与reference双侧处理不是新概念；CLIP的窗口算子不能直接当DINO裁块等价实现 |
| Xie等，HyperFSAD，[arXiv:2605.10628v1](https://arxiv.org/abs/2605.10628v1)，2026-05-11 | PDF pp.5–8，§3.1–3.3起始与Fig.2；sparsemax聚合support，DINOv3多层及CLS支路 | “用多个近邻替代1NN”已有近期直接先例；本轮只借鉴匹配控制，若使用DINOv2末层应称机制移植，不能冒充原法复现或直接比较论文分数 |
| Rolih等，Divide and Conquer，CVPRW2024，[原文](https://openaccess.thecvf.com/content/CVPR2024W/VAND/papers/Rolih_Divide_and_Conquer_High-Resolution_Industrial_Anomaly_Detection_via_Memory_Efficient_CVPRW_2024_paper.pdf) | §3.1–3.3，PDF pp.3–4，实际看Fig.2–3：位置专属模型、重叠裁块与融合 | 裁块可保留细节，但存在位置假设；峰值显存小不代表总算力、bank或延迟小 |
| Zhang等，HiAD，[arXiv:2508.12931v1](https://arxiv.org/abs/2508.12931v1)，2025-08-18 | PDF pp.3–5，§III及§IV起始，实际看Fig.2：全局/局部、细纹误报和detector assignment；VisA-HD有合成构建 | 整图上下文和裁块已被结合；VisA-HD不是我们的官方VisA12，不能直接借其成绩承诺迁移 |
| Wimmer等，AnyUp，[arXiv:2510.12764v1](https://arxiv.org/abs/2510.12764v1)，2025-10-14 | PDF pp.4–5，§4.1–4.3.1：局部注意力与crop监督，未读全篇实验/补充 | 上采样特征保真是目标，不保证检索异常度量保持；比起直接再换upsampler，先检验输入细节和双侧匹配 |

当前没有确认一个“独有的新算法”。研究价值在于把旧失败机制拆开，用同预算控制检验窄假设，而不是继续堆模块或换更大backbone。

## 4. R：固定K的来源分组匹配候选

### 问题与最小机制

旧方法把4张原图的8旋转及所有patch混在一起取1NN；一个异常patch只要偶然接近某一个正常patch，就可能得到低距离。反过来，正常少见结构可能只出现在一张reference。二者都只是待验证解释，旧seed分歧不能区分它们。

先保留原始图像来源j，将其旋转和patch组成B_j。对query patch q计算：

```text
d_j(q) = min_{b in B_j} [1 - cosine(q,b)]
baseline: d_(1)(q) = min_j d_j(q)
候选R:   d_R(q) = [d_(1)(q) + d_(2)(q)] / 2
```

d_(1)、d_(2)来自两个不同原始参考来源，不能只是同一图片两次旋转。K=1时定义为baseline，不假装可以估计跨来源稳定性。候选直接聚合距离，不先把特征平均成可能接近异常的“正常重建”。第一版只改此一处，backbone、K、rotation、mask、分辨率和readout保持；不同时加入DPM、CLS、prompt或新正常图。

**潜在收益：** 单个偶然匹配不再完全决定正常性。**核心风险：** 只有一个来源覆盖的合法正常结构会被抬高分，重新校准后仍可能压低Recall。因为d_R≥d_(1)，不能直接使用旧阈值，也不能把未校准分数增大解释为更有效。此前RHPM/RDR的反例要求同时跟踪新增FP与丢失TP。

### 先做什么，怎样证伪

1. 核验本地/远端旧特征hash及原reference来源映射；缓存不齐就记录缺项，不触发encoder。固定CPU线程和读取范围，启动前核对当前任务占用。**本轮尚未读取服务器大缓存或执行新NN搜索。**
2. 在原50fit正常图上，按原图分组做leave-one-reference-out，记录完整/移除单来源后距离变化、winner来源比例和跨来源d2−d1；必须同时记录正常稀有结构，不只看异常。先规定抽样、统计和停止规则，再进行该新诊断。
3. 把同一bank的normal-threshold bootstrap与跨bank差异分开报告；重采样区间只用于敏感性诊断，正式部署仍用原50图和固定规则。阈值应在各bank自己的分数坐标中比较，不能交叉硬套。若主要差异可由校准解释，降低匹配候选优先级。
4. 在已暴露旧六类上检验候选前，冻结核心对照：原1NN、普通全bank top2距离均值、不同来源top2均值、同特征的sparsemax重建参考。后者须先核实官方实现/归一化、退化处理和缓存完整性，不能用论文名称掩盖实现差异。图像读出与正常预算全部一致。
5. 若不同来源约束不优于普通top2，撤销来源特异主张；若只减少seed分歧却增加全seed FN、FP或降低小组件命中，则不推荐进入十二类。三seed不足以声称普遍稳定，正式重复数量和非劣界限需在新评价前预声明。

不合并三个seed的K4成为12张参考再称K4稳定。主动选择“最好四张”是另一问题：若从M张正常图选K张，必须计M的访问/编码预算，比较同M预算的随机与覆盖选择；本轮暂不扩大这个信息预算。PatchCore的patch压缩也不能代替image-level support selection对照。

## 5. L：对称裁块与整图保留候选

### 先解决有无信息，再解决如何聚合

第一版候选只改变输入的局部空间尺度：从原始RGB取固定、覆盖全图的重叠窗口；每个窗口编码到448。reference与query使用同一裁块规则、尺度与padding，窗口reference建bank；另保留整图448路径。**不得只裁query而仍匹配整图reference**，也不能只裁旧地图的热点，否则原本没有响应的缺陷不会获得检查机会。

窗口位置不由GT或测试成绩决定。先比较共享window bank与位置约束的差异，VisA多物体/位移使固定位置对应未必成立；第一轮不锁定跨尺度同一NN。重叠区域回到原图坐标后按预定权重融合，记录边界、裁切、padding与组件可见性。

该候选与旧A有实质输入区别：旧A在448 canonical图上放大到672；原图裁块在缩小之前读取局部信息。但“读到更多像素”不保证表征更好，必须用控制证明，而非靠热图更锐利。

### 最小对照与评价目标

- 原AD-P、AD-B2、旧A、原图直接672；单独裁块、整图+裁块；**同一crop坐标但先把原图降到448再放回原尺寸的细节剥夺控制**。后者保持裁块/编码数量，隔离新原始细节与仅改变物体尺度的作用；其插值方法在执行前固定。
- 源图原始分辨率不同时固定有效视野/窗口预算规则；没有实测前不指定最佳窗口大小。固定裁块数、重叠率、融合、mask、校准公式、GPU预算后才能跑，不以GT选窗口或挑大小。
- 整图判断与定位分开：第一阶段可以固定AD-P图像分数，仅评价裁块是否增加原始小组件覆盖并控制背景FPR。这个阶段不得声称image Recall改善；要改变整图读出，另加明确的L-readout消融与独立正常校准。
- L-readout优先检验固定小窗口的空间连通响应是否比top1%更保留小缺陷，必须对比原top1%、map-max、等面积但不要求连通的top-k。该想法未实现；不能把74次已有local hit的FN全部计为预期收益。若不优于map-max，就保留简单法，不包装复杂模块。
- 主定位指标为原始等效面积≤196小组件的命中与覆盖、AUPRO@.05、Pixel AP；同时记录大区域完整性、背景像素FPR、整图联合命中。共同448评价继续保留；native指标另列，不跨几何挑有利数值。
- 若提升仅来自最终resize/平滑、只让热图好看、裁块纹理FP增多，或同成本简单高分辨率已等效，则撤销额外机制主张。精度、成本、读出和几何要逐项归因。

裁块、多尺度、全局上下文都已有先例；目前值得检验的是在本项目K4/DINOv2设置下的可靠性与成本，不是已有充分首创性证据。先不复活D027 query-only AnyUp，也不把低Pixel AP的RDR差分支路作为新裁块证据。

## 6. 冻结前还缺什么及研究顺序

本次完成：来源/失败证据整理、旧分数/组件重放、具体机制及反证控制。未完成且未冒充完成：来源级d1/d2/移除参考重算、正常bootstrap、任何新匹配或裁块候选分数、runtime、正式执行参数与十二类泛化。

建议下一步先R的有边界CPU诊断，再决定R是否值得实现；L先冻结裁块几何与数据/成本接口，实际新特征等待明确GPU安排。两方向的研究价值可以并列，正式实验不要同时改匹配与空间尺度。B继续十二类数据/基线与AD2准备，不为这次选题读取新增六类测试成绩。

十二类共同规则见[协议 PR #1](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/1)；本研究独立于该协议的历史表格审计，不依赖其结果作为方法有效证据。最终候选、主目标和非劣界限必须在新评价前写入冻结版本。若以后选择定位或稳定性主线，明确该主张对应的指标，不把DPM的六类FN计数门槛照搬，也不事后放宽旧NO_GO。

本轮未改变DPM科学源码、原阶段门槛或冻结结果。本文是两个研究方向的一份入口，后续就在这里追加证据和取舍，不另建重复计划。阅读回执中的 `protocol_document_sha256` 和 `D050_text_unchanged` 对应最初研究稿 `0440719` 的验证，不是对本次状态修订重新验收；原回执保留，当前修订与合入核验由 Git/PR 记录追溯。
