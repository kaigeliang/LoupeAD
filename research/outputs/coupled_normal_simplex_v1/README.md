# 双层共享正常组合解释：固定小试

状态：PREPARED，尚未运行真实预测。用户已授权针对缺陷证据与正常热点提出新方法并做包含正常图的小规模验证；A实现/执行，B独立预审和结果复算。唯一候选为 **Coupled Normal Simplex Rescue**。这是项目内新配方，不宣称全球原创或已有效。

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

## 复现与冻结

[机器协议](protocol.json)绑定原输入、求解器和评价源码。先运行合成退化/KKT及独立SLSQP对照，再由B预审。正式预测一次性写新目录；全部504地图、分数和阈值seal成功后才允许评价标签/GT。

```bash
python source/coupled_normal_simplex.py selftest
python source/coupled_normal_simplex.py predict --protocol protocol.json --output results
python source/evaluate_coupled_simplex.py --protocol protocol.json --run results
```

完整map/顶点索引/权重留在协议绑定服务器run，Git只保留紧凑回执、逐图评价、变化图和独立审计。旧源码、协议、阈值、结果、原失败日志和报告不改。
