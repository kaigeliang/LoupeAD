# D041：固定均值融合，检验正常校准量是否能稳定减少漏检

2026-10-22。用户要求继续寻找提升方向。本轮已完成旧分数诊断、原始 DINO 缓存盘点、有限 CPU 最近邻溯源和四份主来源核查。**下面的校准扩量实验仅为 PLANNED，未提取新特征、拟合新阈值、生成新候选结果或使用 GPU。** D040 的未达标结论保持不变；本轮不是把其均值对照事后改名为成功主候选。

建议优先执行一次有上限的 **E-mean 校准预算实验**：保留原评分公式、50张 fit、K4 reference、全部测试分数和地图，只增加独立于 fit 的正常 threshold 数据。先检验已有排序优势能否转化成稳定的低误报召回。该介入不会进一步提高 AUROC/AP，也不能补出定位信息。若目标是继续提高排序分数或像素分数，参考匹配仍是备选研究方向，目前尚缺支持实施的机制证据。

## 1. 新诊断改变了方向优先级

以下为 OUR_EXPERIMENT / VERIFIED：核对冻结分数及描述性统计，不代表新模型结果或独立确认。数据与复现脚本在 [D041证据目录](../research/outputs/p3_direction_d041/README.md)。

| 原冻结臂 | 当前 Recall | 测试 ROC 上 Recall@FPR≤5% |
|---|---:|---:|
| AD-P | 79.611% | 84.167% |
| AD-B2 | 78.000% | 84.222% |
| AD-B4 | 80.500% | 83.722% |
| E-mean | 82.722% | 89.500% |
| E-soft | 79.889% | 87.833% |

右列使用测试标签按类选择可达到的 ROC 点，整组 ties 不拆分；它是 **test-label oracle 诊断，不是可部署阈值或预期可达到的成绩**。实际离散 FPR 可能小于5%，且5%比下文主实验的有效3.922%更宽。E-mean 在原17个相关划分的该诊断中均高于 AD-P，范围88.778–90.500%。这支持排序互补仍有价值；并不证明 normal-only 校准可以兑现全部差距。

类别证据也不支持只用一个解释：capsules 当前 E-mean Recall为68%、FPR为0，oracle Recall为89.667%；但同口径 AD-P oracle仍为91%。存在运行点保守现象，也有排序损失。E-mean 新增17个FP决策对应12张图，fryum/chewinggum占其中12个决策；104个丢失TP中，capsules/cashew/pipe_fryum占93个。逐类保护继续保留。

定位问题独立存在：E-mean 救回160个FN，其中仅18个原AD地图命中GT；丢失104个TP，其中82个原AD地图命中GT，联合TP净少64。原map不变时，不能用图像AUROC/Recall替代定位改善。

## 2. 为什么暂不直接做上下文加分或再换融合公式

**Reference/context 诊断已实际做过一个有限批次。** 两个 DINO track 各2696个 NPZ，合计5392个NPZ及5392个metadata JSON完成当前SHA盘点；保存的是 mask 前 patch features。原metadata没有历史feature/image SHA，本次哈希只冻结当前文件身份，不能追称历史完整性已被证明。

先按固定哈希规则选择 AD K4/seed17 的六类 FP/FN/TP/TN 各一图，共24图，再追溯45个预定patch的原1NN reference/angle/位置及8邻域。原 native 点值最大复算误差5.36e−7，24图mask比例均与旧导出一致；所选12张异常图的GT像素全部被mask保留。native最大响应patch的“邻域距离−中心距离”均值，FP/FN/TP/TN约为0.0138/0.1128/0.1115/0.1832。TN反而最高，FN与TP接近；目前不能把邻域不一致直接作为异常加分，也没有证明部件错配或mask遗漏是主要原因。

这不否定上下文方法，只限制本批次的推论。后续最低动作是查看同批query/reference的实际旋转邻域，不扩大到新参数搜索；GT只供诊断，不能决定运行时reference。纯粹缩小相同距离下的reference候选集合，最近邻距离只能增加或保持，原阈值下不会自动减少FP。

**纯ECDF融合也不作为下一主候选。** 50个fit值之外的尾部强度会饱和。现有primary三seed重复决策中，1800个异常记录有998个同时超过两位专家各自fit最大值。饱和会丢失强度信息，但仅此不证明AUROC下降，异常内部的ties未必损害AUROC。同一fit集既拟合P又做经验CDF也不能直接称有效conformal p-value；尾部分布外推又增加新的假设。当前没有比固定E-mean校准量更有直接证据的纯缓存新打分。

## 3. 固定的校准量干预：50 → 203，保持有效尾概率

主实验评分始终为 D040 的 E-mean，原50张fit和全部拟合参数不变。只把 threshold normals 从50张增加到203张：原50张全部保留，新增153张/类。新数据只用于threshold，不能加入reference bank、fit统计或修改模型。

203不是在测试结果上搜索出的数量，而是用于精确匹配旧顺位规则的有限样本尾概率。在连续iid正常分数、分数函数独立于threshold数据拟合的理想条件下：

| 条件 | threshold数量 | 升序顺位，严格 `>` | 理想marginal尾概率 | 用途 |
|---|---:|---:|---:|---|
| 旧条件 | 50 | 49 | 2/51 = 3.922% | 原预算对照 |
| **新主条件** | **203** | **196** | **8/204 = 2/51** | 保持有效控制水平的校准量介入 |
| 次级条件 | 203 | 194 | 10/204 = 4.902% | nominal alpha=5%的离散控制 |

新主条件必须直接固定整数rank196；不能写成仍由nominal alpha=.05得出，该公式在203张时得到rank194。次级条件有效水平更宽，不得用它取代主条件宣布成功，也不能把其召回差全部归因于更多正常数据。

理想模型下，固定校准集对应的真实FPR在校准抽样间服从 Beta(2,49) 或 Beta(8,196)，均值相同，标准差约2.692pp→1.356pp。**这只是理论稳定性动机，不保证本次阈值更低、Recall更高或实测FPR不增。** 新主条件FPR的95%分位仍约6.379%，并非“95%置信保证FPR≤5%”；分布漂移、ties及开发选择须另行解释。

## 4. 数据与算力预算

- [normal_budget_plan.json](../research/outputs/p3_direction_d041/normal_budget_plan.json) 已固定918个新增正常ID，按 `SHA256("p3-calibration-budget-d041|"+image)` 取每类前153个。来自原manifest train，排除所有K1/2/4/8、三个seed的reference并集；与原100 calibration、test、每类64 validation IDs均不重叠。最少一类仍有262个可选normal，容量足够。
- 每类总适配信息从100增至 **253个target normals = 50 fit + 203 threshold**。K4不变，但必须报告新预算，不能称strict-K4-only或同旧100-normal预算。此train池用于过历史P1 AE，64张validation也用于AE checkpoint选择；这里只能称相对于AC/AD评分流程保留的数据，不能称项目历史完全未接触。
- ID分离已经核对；**原图内容哈希、近重复及可用拍摄组信息审计仍是新forward前置项**。ID不同不自动等于统计独立。执行前先冻结近重复算法/阈值、拍摄组排除和候补补足规则，再做内容审计；政策冻结与内容审计PASS都是任何新forward的硬前置。当前这些内容级规则尚未冻结，ID清单是预定版本，不代表数据前置已经通过。若碰到重复或组泄漏，按此前冻结规则生成新版本清单再提取，不得根据新分数换图。缺拍摄组元数据时明确保留此限制，不虚报组独立。
- 新增918图没有现成完整预测缓存。需要AC 918次、DINO 918次图像encoder forward；DINO特征在三个AD seed间共享，随后分别检索原K4 bank。不训练，不加K，不更换checkpoint。当前执行数均为0。
- 每类64张、合计384张validation正常图完整预留，不能分给fit/threshold。只有新主条件通过预先门槛后才做正常误报审计，需额外AC384+DINO384次forward。它没有新异常图，不验证Recall泛化。
- 上述校准补缓存是新提出的GPU阶段，不能借用D040已经失败的条件审计许可自行启动。本轮仅完成搜索、诊断和方案；后续按用户新的执行指令实施。

## 5. 固定比较与验收

原13臂全部保留：每个臂共享新增153个ID，比较50/rank49、203/rank196、203/rank194三种校准条件。参考seed17/29/43各自运行，不形成三seed推理集成。主候选在新实验中明确为E-mean203/rank196，D040仍保持E-soft主候选失败的历史。

**先做完整性闸门。** 同一旧split的fit参数、960图连续分数、AUROC/AP、原map及原定位阈值必须逐项与D040一致；有变化即协议漂移。先导出新增正常分数与全部阈值，再统一评价现有development标签。不得用oracle阈值，也不按类别选赢家。

主比较分两层，避免把额外normal预算当成融合创新：

1. **校准介入价值：E-mean203 vs E-mean50。** mean macro Recall至少+1pp，macro/micro FPR及FP总数不增；每seed Recall不降，任一class×seed FPR不得增加超过5pp。配对Recall差95%CI下界>0；macro/micro FPR差CI上界均≤+1pp。只有此层通过才能说增加校准量产生受控收益。
2. **同预算系统价值：E-mean203 vs AD-P203。** 沿用D040目标：Recall至少+3pp、I-AUROC至少+0.5pp、AP不降；macro/micro FPR及FP总数不增，每seed Recall不降，单类单seed FPR增幅不超过5pp；同样的CI保护。同时列AD-B4/AC-P/E-soft及其新旧条件。再核对相对现用AD-P50仍满足这些用户可见目标，不能仅超过一个因扩量而退化的对照。

两个主比较及相对现用AD-P50的第三对照保护都要通过primary；原00–15至少12/16个**同一split同时通过上述三个比较的全部点估计和seed/类别保护**，不能分别挑不同的12个split。第三对照在辅助split使用该split自己的冻结AD-P50。每个split使用它在D040已冻结的50fit，两种预算只改变threshold数量；不同split之间fit仍不同，因此这里只称fit/threshold共同敏感性，不是纯校准方差实验，也不是17次独立确认。

另固定primary fit，做2000次正常threshold bootstrap，种子20261022：各类每次从203个normal IDs有放回抽203个，前50个构成配对小样本；全部模型/seed共用索引，分别取rank196/rank49。只描述203个normal经验分布下阈值与尾部估计的波动，不作为未来FPR的独立估计，不挑最优阈值，不把重采样当新增独立normal或新的效果证据。测试集paired image bootstrap沿用D040的类/normal-anomaly分层与共享索引；它条件于固定参数，不覆盖开发选择。

定位继续固定原AD地图与原pixel threshold，报告rescued FN/lost TP/introduced FP/removed FP、联合GT命中及小缺陷分层。**完整P3推荐另要求primary联合TP相对primary AD-P50不降、每seed联合Recall不降。此定位保护只判primary，不计入上述12/16辅助split通过计数；辅助定位若另报，只能作描述。** 分类通过而联合定位仍退化，只能报告图像判别的有限收益，不称全面改善，也不作为本计划GPU审计的通过条件。只有分类两层及此定位保护同时通过，才启动384正常图审计。

FPR点估计≤0与CI上界≤+1pp是不同要求；后者只是非劣余量，不证明真实误报绝不增加。

完成上述固定矩阵即停止。主条件失败时不改rank、alpha、类别阈值、权重、T或normal IDs；次级nominal5%结果不能补救主失败。正常审计只核对预先冻结模型：整体及逐类/seed FP/FPR、paired差及区间，不据其结果改阈值或选择另一个候选。没有新的异常确认集，所有Recall提升结论仍限于development。

## 6. 主来源及范围

本轮只读取所列方法/理论章节；来源版本、作者、访问日期、阅读范围与PDF SHA见 [sources](../research/outputs/p3_direction_d041/p3_direction_sources.json) 和 [source hashes](../research/outputs/p3_direction_d041/p3_direction_source_hashes.json)。PDF未提交Git；未把文字抽取当作所有图表的视觉审读。

- **AUTHOR_RESULT / VERIFIED（理论条件）**：Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, arXiv v6，§3.2、§4.4及Appendix C区分marginal与给定calibration的波动。本文Beta数字为相应假设下的OUR_ANALYTIC_DERIVATION，不是实测误报。[原文](https://arxiv.org/pdf/2107.07511v6)
- **AUTHOR_RESULT / VERIFIED（理论）**：Vovk & Wang, *Combining p-values via averaging*, 作者2019稿/Biometrika 2020，依赖下合并需要相应规则；不能假设AC/AD独立或把任意平均当有效p-value。[作者稿](https://sas.uwaterloo.ca/~wang/papers/2019Vovk-Wang-BIOM.pdf)
- **AUTHOR_RESULT / VERIFIED（方法与预算）**：Zhe Zhang et al., *CostFilter-AD: Enhancing Anomaly Detection through Matching Cost Filtering*, ICML 2025/arXiv v4，§3.2–3.5及Appendix A。使用cost-volume网络、合成mask训练及动态full-shot模板，不等价于当前固定K4。[原文](https://arxiv.org/html/2505.01476v4)
- **AUTHOR_RESULT / VERIFIED（方法与预算）**：Zixuan Chen et al., *Hard-normal Example-aware Template Mutual Matching for Industrial Anomaly Detection*, arXiv v5/IJCV作者稿，§3.2–3.3。空间候选与中心特征匹配值得借鉴，但原型来自完整正常池，不能据其成绩承诺K4收益。[原文](https://arxiv.org/html/2303.16191v5)

校准预算主线为 **OUR_HYPOTHESIS / UNVERIFIED / NOT_RUN**；reference/context路线为 **MECHANISM_NOT_ESTABLISHED / DEFERRED**。不做新颖性或涨分保证，保留所有已完成负结果和预算差异。
