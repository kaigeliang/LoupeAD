# 双层共享正常组合解释：固定小试

状态：**COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**。固定小试已完成，新增正常FP且未增加GT支持救回，候选停止。用户已授权针对缺陷证据与正常热点提出新方法并做包含正常图的小规模验证；A实现/执行，B独立预审和结果复算。唯一候选为 **Coupled Normal Simplex Rescue**。这是项目内新配方，不宣称全球原创或已有效。

## 实际结果与停止结论

冻结实现`b4a8ad72724bb44b05975abb6abd2980ba95951d`；128历史开发原图（64正常/64异常）×3参考，共384 query判断，加40校准原图×3参考共504条预测。以下次数不是独立图像数，均在各臂事先规定的cal20工作点。

| 固定臂 | FN / 192 | FP / 192 | 救回官方FN | 新增正常FP | 救回中有GT格支持 | 无GT支持救回 |
|---|---:|---:|---:|---:|---:|---:|
| 官方 | 51 | 4 | 0 | 0 | — | — |
| 简单双层raw_two_layer | 42 | 4 | 9 | 0 | 6 | 3 |
| joint-nearest | 40 | 5 | 11 | 1 | 8 | 3 |
| 独立simplex | 37 | 5 | 14 | 1 | 9 | 5 |
| **共享simplex候选** | **39** | **5** | **12** | **1** | **6** | **6** |
| 固定跨层错配simplex | 37 | 5 | 14 | 1 | 7 | 7 |

**主门失败，停止固定配方。** 候选有12次救回（10个异常原图），但新增1次正常FP：`capsules Normal303 / seed1`，分数0.278685高于该组门槛0.252066。图册显示热点在上方胶囊邻近背景暗点/边缘区域。全部64正常原图/192判断均评价；原有4次FP均保留，新增一次不因原图在另一个seed已经误报而被抹掉。不调整正常标签或剔除难例。

候选相对rawdual新增4次GT支持救回：capsules008/s1、087/s1、093/s0及cashew046/s2；同时丢掉rawdual原有的4次GT支持救回：cashew007/s1、010/s1、059/s0/s2。GT支持净增0，净多3次检出来自另外3个非GT位置。共享约束也没有胜过同顶点的独立重构，错配对照没有更差的二分类计数；不能把normal reconstruction或共享权重解释成已学会可靠区分热点。

全部6次无GT救回已实际目视检查，**不把它们统称为纯背景**：

| 图像 / seed | AI空间分类 | 具体观察 |
|---|---|---|
| cashew064 / 0,1,2 | BACKGROUND_ONLY（3次） | 左侧图像边缘的小亮物远离产品，全部触发格无GT支持；rawdual已有同类反例 |
| cashew070 / 1 | OBJECT_NON_GT | 产品右上端非GT表面热点，GT在另一位置 |
| cashew001 / 2 | OBJECT_NON_GT_GT_ADJACENT | 底部GT邻近格触发，但实际未相交；不以邻近替代GT支持 |
| cashew072 / 2 | MIXED_NON_GT | 触发格跨产品左边界/邻近背景，与GT小点分离 |

A实际查看22张原始渲染卡片，覆盖候选全部13次变化、rawdual全部救回，以及每类/seed最接近门槛的正常控制。见[目视回执及逐图说明](visual_review.json)；它是AI审图，不是正式人工标注或因果归因。正常图的全量数值评价不等于本轮重新目视了全部64张正常图。候选12次救回仅6次GT支持，原dense像素图不改，没有新增分割收益。

逐类/seed的`FN / FP`：

| 类别 / seed | 官方 | rawdual | 候选 |
|---|---:|---:|---:|
| capsules / 0 | 6 / 1 | 5 / 1 | 4 / 1 |
| capsules / 1 | 5 / 1 | 5 / 1 | 3 / 2 |
| capsules / 2 | 0 / 2 | 0 / 2 | 0 / 2 |
| cashew / 0 | 13 / 0 | 11 / 0 | 12 / 0 |
| cashew / 1 | 13 / 0 | 10 / 0 | 11 / 0 |
| cashew / 2 | 14 / 0 | 11 / 0 | 9 / 0 |

候选召回率73.44%→79.69%（+6.25pp），正常FPR2.08%→2.60%（+0.52pp）。按原图保留三seed的描述性bootstrap，召回增量95%区间[+2.60,+10.42]pp，新增FPR区间[0,+1.56]pp；这既不能挽救零新增FP门失败，也不能把非GT救回当有效缺陷定位。没有扩到182余集，没有追加配方、层数、归一化或门槛搜索。

证据：[全部2304条臂/图判断](results/evaluation/per_image.csv)、[汇总和分组](results/evaluation/summary.json)、[全部变化及触发格](results/evaluation/changes.json)、[封存阈值](results/thresholds.json)、[预测seal](results/prediction_seal.json)、[图卡清单](results/evaluation/cards/manifest.json)、[独立数值复核](audit/receipt.json)、[B最终结果与7关键图复核](final_review.json)。

## 实际验证与成本

- 预测504条全部成功，先封存所有地图/分数/阈值后才评价标签及既有GT。0新encoder forward、0训练、0新增图。推理总160.10秒（含读取、哈希和写出）；共享GPU重检索12.41秒、CPU重构111.15秒；PyTorch峰值allocated204,430,848 bytes（约195MiB）。包含校准及全部对照共同计算，不能当单方法端到端时延。[预测日志](logs/prediction.log)、[GPU结束快照](logs/gpu_after.csv)。
- B独立审计器不import producer/evaluator：101,881项检查、5,809,888数值比较；全部276,324 kept token直接向量重构、1,105,296 KKT问题，以及576次FP64全来源近邻检查/576次独立SLSQP求解通过。重构最大差1.94e−16、SLSQP最大差2.47e−14、分数/阈值/统计差0，耗时61.73秒。它验证数值与证据完整性，不把工程PASS变成方法有效。
- 本地完整CPU检查250通过/7跳过，主求解器48组独立优化器合成对照通过；B审计器55项自测通过、3类错误权重被拒绝，仓外完整合成评价互核78,471项通过。见[自测回执](auditor_selfcheck.json)、[CPU日志](logs/cpu_checks.log)、[启动前B复核](pre_review.json)。
- 首次SSH启动传输超时，已保留[原记录](logs/launch_transport_failure.log)；核验无launch/status/results并确认上传hash后，唯一启动PID1683863。没有失败预测后根据结果重试；正式预测/评价/独立审计均一次通过。空的本地launcher日志副本已移除，服务器原日志保留。
- 完整特征、顶点索引/权重及504地图保留在`/data/disk1/home/kgliang033/runs/coupled_normal_simplex_v1_20261103`。旧BNM/C2PR/余集结果、冻结阈值及报告无修改。

## 单一假设与方法

正常热点有时距离每个离散正常patch都较远，但可能位于若干正常外观之间；缺陷可能留下正常组合也解释不了的残差。这只是可证伪假设：K4缺失的正常模式无法凭空生成，凸组合也可能解释掉缺陷，单位球上的真实外观变化未必沿欧氏线段。

每个query token，从原K4的每张reference（含该图8个旋转）各选一个双层联合距离最近patch，得到4对中/深层顶点。相同4对顶点供所有重构臂使用，32个旋转不算32张正常来源。使用FP64枚举4维simplex的15个非空面，求解：

`J = min_{w>=0, sum(w)=1} [||q_mid - P_mid w||² + ||q_deep - P_deep w||²] / 4`。

两层输入各自单位化；重构向量**不再次单位化**。同一组非负权重同时解释两层，不能分别选不相关的正常组合。J本身作为残差图，原keep外置0，图像补检分数取max。所有臂保留原官方报警，最终为官方OR本臂补检。原dense像素图不改；零新增FN是OR的构造性质，不是学会保护TP。

## 固定数据、对照与验收

原BNM两类capsules/cashew、128历史开发query（64正常/64异常）、每类20正常cal、原3组K4；504条cal/query记录。cal只定阈值，不入memory或拟合。**不读182余集、不称独立确认**。零新encoder/训练/图像；复用冻结特征与银行。推理最多1800秒、8GiB GPU allocated，评价/独立审计各900秒；共享调度成本如实记录，不作端到端加速主张。

| 臂 | 统计 / 差别 |
|---|---|
| official | 原top1%与cal20线性q95，不变 |
| raw_two_layer | 已有两层原距离几何均值max，强简单补检对照 |
| joint_nearest | 原joint-mean地图max，单个共同正常patch解释 |
| independent_simplex | 同4对顶点，两层各自独立凸组合；平均重构残差 |
| **coupled_simplex** | 同4对顶点，唯一候选：共享凸组合的联合残差 |
| mismatched_simplex | 中层4顶点固定循环错位一格，深层不动；边缘顶点集合不变 |

每个补检臂均严格`score > 自己20张cal分数最大值`。不同臂阈值不同，不将原始分数高低直接解释为改善。共享残差≥独立残差、≤最佳单顶点残差是数学约束，不是异常识别证据。错配只有一个固定置换，不构成穷尽因果证明。

主门：相对官方至少救回1次FN，新增正常FP=0；全部64正常图/192判断完整评价。空间门：全部超过门槛的格子有GT相交即记GT格支持；比rawdual有更多此类救回，或保留同样数量并减少无GT救回。机制门另要求GT支持救回数量超过joint-nearest与independent-simplex；所有对照都披露，不事后挑最好对照改名。

同时报告每类/seed、唯一原图身份、原FP与新增FP、真实GT支持/非GT救回，以及保留3seed的原图分层2000次描述性bootstrap。GT相交只支持粗空间位置，不证明响应因果来源；任何无GT救回必须实际看图后分背景/物体非GT/混合/不确定，不能仅靠argmax自动判背景。正常零新增误报只是样本观察，不是总体保证。失败停止固定配方，不扫归一化、K、权重、层或阈值。

## 先例与旧失败的区别

- [FastRecon（作者摘要）](https://openaccess.thecvf.com/content/ICCV2023/html/Fang_FastRecon_Few-shot_Industrial_Anomaly_Detection_via_Fast_Feature_Reconstruction_ICCV_2023_paper.html)已有少量正常参考特征重构与分布正则化回归；本轮未复现该论文，不把重构家族说成新范式，全球新颖性尚未建立。
- [BNM](../bnm_pilot_v1/README.md)检验单个共同token的双层瓶颈距离；本轮允许4个正常来源之间的有界插值。共同约束并不天然可信，BNM负结果仍是反证。
- [参考局部密度](../reference_density_screen_v1/README.md)是标量密度扣除；[Δ-Memory](../delta_memory_pilot_v1/README.md)在层间残差空间匹配；本轮不减邻域标量、不将不同层向量直接相减、不改变encoder上下文。
- [C2PR](../closed_peak_rescue_v1/README.md)依赖局部闭峰，已因新增正常FP停止。本轮不恢复其半径或阈值扫描；不使用局部峰形。

任务[PR #45](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/45)已推送、待人工合并决定；本轮结果不自动合入dev/main。

## 复现与冻结

[机器协议](protocol.json)绑定原输入、求解器和评价源码。先运行合成退化/KKT及独立SLSQP对照，再由B预审。正式预测一次性写新目录；全部504地图、分数和阈值seal成功后才允许评价标签/GT。

```bash
python source/coupled_normal_simplex.py selftest
python source/coupled_normal_simplex.py predict --protocol protocol.json --output results
python source/evaluate_coupled_simplex.py --protocol protocol.json --run results
```

完整map/顶点索引/权重留在协议绑定服务器run，Git只保留紧凑回执、逐图评价、变化图和独立审计。旧源码、协议、阈值、结果、原失败日志和报告不改。
