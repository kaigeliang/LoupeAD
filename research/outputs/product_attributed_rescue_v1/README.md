# 产品像素敏感性补检（AB-004）

**COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE。** 方法实际完成小试与独立数值复算，正常图全部纳入。候选去掉了背景救回，但未达到少漏检且不增加正常误报：FN48/FP7，弱于简单双层42/4，也弱于简单全图前景加权46/4。停止此固定配方，不追加R、支持规则、梯度范数或阈值搜索。

## 为什么旧方法仍区分不开

[旧失败逐项诊断](failure_diagnosis.json)绑定AB-003原始结果：Normal303/s1的分数/阈值由raw0.8156变成coupled1.1056；真正命中缺陷的cashew059/s0、s2由1.1734/1.0830跌到0.9841/0.9473。064三个seed仍靠远处背景亮点报警。共享、独立、错配正常组合没有建立共享配对的优势。这说明旧距离读出没有把罕见外观与任务缺陷区分开，**不证明冻结特征在原则上不可分**。

本轮测试了不同的信息：异常分数对输入产品像素的局部敏感性，而不是再改正常特征距离。假设是背景热点比真实缺陷更依赖背景像素；需要与同一产品支持下的简单位置加权比较。

## 方法、控制和数据

冻结DINOv2 ViT-S/14，448原几何、mid/deep层5/11、原K4×3seed0/1/2及8旋转memory bank不变。产品支持F只由本seed四张正常原图的RGB边框颜色统计估计：5%边框、median/MAD、q99、固定形态学与连通域面积规则；不是语义真值，不使用GT。40张cal只定阈值、不拟合F。

每张图选原rawdual的前2个热点（稳定row-major ties），对各自固定最近邻的双层距离求raw-RGB输入梯度。候选分数为 `raw_score × sum_F |gradient| / sum_all |gradient|`，非候选token为0；零总梯度回退权重1并标无信息。保留官方报警，各补检臂分别与官方OR。梯度表示局部敏感性，不称物理因果或缺陷语义。

对照包括原full/top2 raw、full/top2位置占比加权、同面积半幅滚动错位F归因、总梯度幅度加权，以及位置加权继承raw旧阈值。官方用cal20线性q95，每个补检臂用自己的max20严格大于阈值；旧阈值控制单列。原官方dense pixel maps不改，不宣称分割指标提升。

128张query包含64正常/64异常，两类各32正常/32异常，完整复用历史已暴露开发集；另40正常cal、K4参考分开。3组参考重复观察同一批图，因此下表分别有192正常、192异常判断，**不是384张独立图，更不是未见确认**。本轮未读取182余集。

[原冻结协议](protocol.json)，[修订后实际协议](protocol_l2.json)，[独立预审](pre_review.json)及[数值修订审查](numerical_revision_review.json)。全球原创性尚未建立；[Integrated Gradients作者摘要](https://proceedings.mlr.press/v70/sundararajan17a.html)说明梯度归因已有先例，我们用的是局部原始梯度；[FB-CLIP作者摘要](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_FB-CLIP_Fine-Grained_Zero-Shot_Anomaly_Detection_with_Foreground-Background_Disentanglement_CVPR_2026_paper.html)说明前景/背景分离本身不是新贡献。仅阅读作者摘要，不称全文复现。仓内旧四角donor、paired-response、Otsu/PCA、normal-context不含此次梯度归因，但前景规则本身只作为已知对照。

## 完整结果

| 方法（均保留官方报警） | 漏检FN | 正常误报FP | 相对官方GT格支持救回 | 非GT救回 |
|---|---:|---:|---:|---:|
| 官方受控复现 | 51 | 4 | 0 | 0 |
| 简单双层full | 42 | 4 | 6 | 3 |
| 简单双层top2 | 42 | 4 | 6 | 3 |
| 全图位置占比加权 | 46 | 4 | 5 | 0 |
| top2位置占比加权 | 43 | 8 | 7 | 1 |
| **产品梯度候选** | **48** | **7** | **3** | **0** |
| 错位支持梯度 | 44 | 11 | 2 | 5 |
| 梯度总幅度 | 43 | 5 | 5 | 3 |
| 全图位置加权＋原raw阈值 | 46 | 4 | 5 | 0 |

来源：[所有分组统计](results/evaluation/summary.json)、[完整逐图表](results/evaluation/per_image.csv)、[全部新增报警及firing indices](results/evaluation/changes.json)。官方分数是原BNM受控实现的封存重放，不是作者论文总表。

候选新增3次GT支持救回：capsules008/s1、087/s1、cashew010/s0；**原raw的6次GT支持救回全部丢失，保留0次**：capsules038/s0、cashew007/s1、s2、010/s1、059/s0、s2。不能仅把净差−3写成“只丢3次”。原raw的3次非GT救回均来自cashew064，远处左边缘背景亮点；候选全部抑制，但真正缺陷仍漏检。

新增正常FP为Normal303/s1、Normal525/s1、s2（均capsules）。它们涉及两张原图；303/s2本来就被官方误报，仍不能抵消seed1的新误报。官方原4次FP通过OR保留。候选的3次救回与3次新FP不能包装为净收益。

## 新证据揭示的三个问题

1. **属于产品，不等于有缺陷。** Normal303/s1原第1背景峰权重0.166被压下后，第2个胶囊边缘峰权重0.732接替，触发误报。Normal525/s1、s2的正常胶囊表面/边缘热点权重0.789/0.750。按估计产品区分组，正常热点的梯度权重中位数capsules0.612、cashew0.813，真实GT支持热点为0.603、0.782。分布明显重叠，正常组中位数并不更低；这些是重复token/seed的事后描述，不是独立显著性检验。
2. **真实边界缺陷也可能被正常颜色支持排除。** capsules038/s0的真实缺陷热点位于胶囊端部，所在格F占比为0；梯度仍有0.313来自产品，但加权分数0.09687低于自身阈值0.10534。简单前景控制和梯度候选都丢失此例，不能把前景估计当物体或缺陷真值。
3. **筛峰会改变校准尾部。** capsules/s0全图位置阈值0.25506，先截成raw top2后降至0.15912；全图位置FP4，top2位置FP8。raw full/top2本身max相同，但加权后的排序不同，截断可能丢弃正常cal中原rank>2的新最高峰，造成阈值不均匀下降。这不是自动获得了缺陷区分能力。本轮不通过增R或改阈值重选结果。

[事后机制分组和校准尾源](results/evaluation/mechanism_diagnosis.json)、[逐token诊断](results/evaluation/mechanism_tokens.csv)。A实际查看19张卡片，含7张正常图×seed卡（3张独立正常原图）、3新增GT救回、6丢失GT救回、3去除背景救回；[AI视觉记录](visual_review.json)、[原卡片及hash](results/evaluation/cards/manifest.json)。AI目视不冒充人工标注，正常标签不重新解释为缺陷。背景救回与物内非GT、边界问题分开。

## 数值修订、独立验证和成本

初始RMS=1差分方向在整图累计L2约800–950，部分`AD×h=.224`超过非负基点分数`.180`，不能作为微小线性扰动；原资格仅2/8通过并实际停止。原协议/源码/44操作/失败日志保留于[original_qualification](logs/original_qualification/qualification.json)，不追溯改判。一次B审过的数值修订改为**单位L2方向**，实际扰动确实缩小，不能说原资格协议不变；候选公式、样本、检测阈值和5%容差不变。修订8/8通过，最大小步长相对误差1.49%；随后才跑主预测并seal全部504记录，再读GT。

- A：CPU250 passed / 7 skipped；7候选行为检查；B独立审计器37自测及全合成504记录/3456决策交叉核验。
- B：独立116,676 checks、5,311,022数值比较通过；全部5,289,984地图格、129,604,608支持像素、2016次全bank FP64最近邻复算。地图/阈值/统计差0，cached gradient score差最大3.59e−7。审计106.70秒、0新encoder/VJP。[独立回执](audit_receipt.json)、[预检](auditor_preflight.json)、[B最终复核及8张关键卡AI目视](final_review.json)。B没有重做1008次主VJP，梯度数值资格来自四图有限差分；不把地图复算说成独立梯度复现。
- 实际成功版本208 forward＋1012 backward；加原失败40 forward＋4 backward，累计**248 forward＋1016 backward＝1264操作≤1280**。0训练、0新样本。成功预测558.67秒，peak allocated 1,173,922,304 bytes（约1.09GiB），原特征parity最大1.79e−7。
- 上述耗时包含梯度绝对质量图保存/压缩、读取与hash，是共享设备完整研究运行耗时，不是公平的端到端速度基准。GPU在运行结束后释放。每图的梯度绝对质量图（绝对值后按通道求和，非完整有符号梯度）/大数组在远端run保留，不入Git。

## 版本与复现

原数值版本commit `75fc9a8f47db62cde94840b4767b3a5389b662d6`；实际L2数值修订`57a27d8`。依赖未合并[PR45](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/45)固定df7bc80；本轮[PR46](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/46)不自动合并dev/main。

在具有协议所指原始RGB、封存BNM缓存、原DINO资产及原STOP运行目录的环境，使用协议指定Python执行。审计器要求协议与生产/评价源码同目录；先创建新的source bundle，原字节复制协议：

```sh
python scripts/research/product_attributed_rescue.py --selftest
python scripts/research/audit_product_attribution.py --selftest
mkdir NEW_SOURCE_DIRECTORY
cp scripts/research/product_attributed_rescue.py scripts/research/evaluate_product_attribution.py scripts/research/audit_product_attribution.py NEW_SOURCE_DIRECTORY/
cp research/outputs/product_attributed_rescue_v1/protocol_l2.json NEW_SOURCE_DIRECTORY/protocol.json
python NEW_SOURCE_DIRECTORY/product_attributed_rescue.py --protocol NEW_SOURCE_DIRECTORY/protocol.json --output NEW_RESULTS_DIRECTORY
python NEW_SOURCE_DIRECTORY/evaluate_product_attribution.py --protocol NEW_SOURCE_DIRECTORY/protocol.json --run NEW_RESULTS_DIRECTORY
python NEW_SOURCE_DIRECTORY/audit_product_attribution.py --protocol NEW_SOURCE_DIRECTORY/protocol.json --run NEW_RESULTS_DIRECTORY --output NEW_AUDIT_DIRECTORY
```

原失败源码另保留于logs/original_qualification；原protocol只能配原hash的源码，不能搭当前修订源码伪装重放。实际远端run为`/data/disk1/home/kgliang033/runs/product_attributed_rescue_l2_v1_20261103`，原失败为`product_attributed_rescue_v1_20261103`；source、results/maps、results/gradients、独立audit均保留。一次性绘图/机制分析及B数值复核源冻结于analysis_source，读取封存结果，不参与方法选择。完整日志与结果保留，不改报告、不扩确认、不再扫参。
