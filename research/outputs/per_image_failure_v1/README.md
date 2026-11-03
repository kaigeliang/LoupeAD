# 已有失败逐图分析

完成128张query（64正常＋64异常）、40张cal20正常及24张reference原图审阅；每张query对齐3组K4参考。**值得优先解决的问题：少量正常样本下，局部缺陷响应与正常纹理／边界热点存在重叠，部分已有局部响应未转成图像报警。** 这是问题定位，不是已验证的新方法或原创性声明。

直接打开[逐图浏览器](review/index.html)：128图均可按正常／异常、持续错误／参考翻转筛选，查看原图、同尺度三组热图、原分数／阈值及正常对照。失败图有放大图，另附全部校准原图、校准高分正常热图、参考原图和[分数分布](review/score_distributions.png)。浏览器的正常对照按平均score/threshold接近选取，只供查看，非因果匹配。

## 已确认的现象

本轮只重新逐图检查最新同设定的capsules/cashew队列。其他历史路线仅作为[解释与排重约束](prior_constraints.md)，不声称重新审阅了所有历史数据。主事实为`OUR_EXPERIMENT / VERIFIED`，视觉外观为有来源的AI目视观察；物理成因未知，非人工annotation。

| 官方实现的原cal20 q95判定 | 唯一图像数 | 三组判断总数 |
|---|---:|---:|
| 至少一次漏检 | 22 / 64异常 | 51 / 192漏检 |
| 三组持续漏检 | 12，全部cashew | 36漏检 |
| 异常随参考组翻转 | 10 | 其余15漏检 |
| 至少一次误报 | 2 / 64正常 | 4 / 192误报 |
| 三组持续误报 | 1，capsules Normal 427 | 3误报 |
| 正常随参考组翻转 | 1，capsules Normal 303 | 1误报 |

同一原图的三个seed不是独立样本。上述“官方”是已保存的官方实现复现输出，不是论文表格分数。

1. **不能把漏检统一解释为模型完全没看到缺陷。** 51次FN的GT均位于保存的前景mask内；44次top1%评分格与GT相交，23次GT平均响应高于同图非GT前景的99%分位数。cashew059三组持续FN，但GT附近都有紧凑强响应；seed0/2的GT峰值甚至高于同类全部52张正常图的全图峰值。它支持研究“局部证据如何变成报警”，不证明某种新读出已有效。
2. **正常反例限制了“直接取max即可修复”的推断。** 仅对32张query正常图，12次FN的GT峰值超过全部正常全图峰值；补入20张校准正常后，只剩8次（6个唯一异常）。其余43次未超过至少一个正常峰值，不等于所有局部判据均不可能。cal cashew017的沟纹附近、019的边缘／邻近阴影都有强响应；capsules Normal303的热点与邻近背景暗点重叠，427的热点也靠近胶囊端部／背景，成因不清。保留正常标签，不能将难正常删除成“污染”。
3. **阈值变化可同时救回异常和制造误报。** capsules Anomaly065由seed0→2，score仅增加0.0000616，阈值下降0.0149879，FN→TP；Normal303的score反而下降0.004253，仍在同样阈值下降后TN→FP。18次FN的image score高于同组全部32张query正常，却低于cal20阈值；不能据此用query重选阈值。cashew三组校准前两名始终是Normal017/019；20样本线性q95为0.95×第二大＋0.05×最大，并非由最大值单独决定。
4. **确有另一类弱响应，不能与读出损失混为一谈。** cashew063/069的细小深色点在RGB里可见，但热图弱或偏移，跨图分数与正常明显重叠。063的GT面积只有约0.092个display-grid cell（面积等效量，不是ViT感受野）。这不证明特征完全没有信息，也不能把它说成低对比缺陷。相反capsules065的GT覆盖大部分一颗胶囊，并非细小点。
5. **image TP也可能由非GT热点支持。** cashew023和capsules078虽然均报警，图上仍有明显非GT强响应；因此只提升图像召回而破坏缺陷定位不能算解决问题。

完整逐图记录：[64张异常AI目视](visual_anomaly_review.json)、[104张正常AI目视及参考补充](visual_normal_review.json)、[384条官方数值](results/per_record.csv)、[128图分类与五臂判定](results/cases.json)、[384个参考对](results/seed_pairs.csv)、[校准尾部](results/calibration_summary.json)、[52正常峰值对照](review/calibration_peak_controls.json)。红轮廓是GT，不是模型响应；放大框由GT或正常seed0峰值选择，仅供事后诊断。

## 为什么优先这个问题

同条件五臂已经显示召回与误报的交换：

| 方法 | FN / 192异常判断 | FP / 192正常判断 |
|---|---:|---:|
| 官方AnomalyDINO | 51 | 4 |
| 双层独立平均 | 31 | 15 |
| 双层独立max | 44 | 12 |
| 联合平均 | 34 | 13 |
| BNM | 43 | 10 |

少漏检并不等于在相同正常误报成本下更好。这些是各臂原cal20阈值下的描述，不是matched-FPR比较。简单调低阈值、增大局部峰值或重复mean/max，均尚未解决正常热点的代价。原有正常上下文、参考残差和校准路线的失败及局部阳性信号保留在约束表，不能换名重启。

下一步应先把研究问题锁定为：**在不增加目标异常监督、明确K4＋cal20正常预算时，能否利用距离幅值之外的局部证据，区分真实缺陷和正常外观热点，减少漏检，同时守住正常误报、定位与参考稳定性？** “存在可用的额外证据”仍是`OUR_HYPOTHESIS / UNVERIFIED`。当前数据支持提出问题，尚未支持某种机制、算法或通用解法。

后续方法资格检查应同时覆盖059/038这类有局部响应的漏检、063/069这类弱响应，以及017/019/303/427正常反例，并保留原TP定位。主要评价应是normal-only固定阈值下FP/FN、缺陷命中／定位、跨参考翻转；AUROC、成本作研究筛选的补充；课程报告原定Image AUROC主指标要求不变。必须使用未参与本轮选题的数据作冻结后验证；当前两类历史开发图不能重命名成confirmation。诊断GT、query正常rank、最有利seed均不得进入部署规则。现在不启动新的训练或模型实验。

## 范围、复核与复现

- 冻结协议：[protocol.json](protocol.json)，主源码冻结commit `a5f4217874c368ffc7bd462199cc0e968191f691`。主分析56.51秒，CPU，零新encoder、训练和NN。原504预测、192张不同角色RGB及64张GT身份校验后读取，结束再校验。
- [主回执](results/receipt.json)绑定178个产物；[独立审核](audit/receipt.json)56,199项检查、18,834个数值复算通过，标量差0。几何使用独立像素积分：最大格面积误差9.50e−8，小于预声明1e−6容差。42条记录的OpenCV浮点面积有微小>1现象；旧工具显式clip、新工具保留raw的区别已披露，按旧定义复算差0，不影响原分数和报警。
- 审核器首轮旧clip定义不匹配与第二轮NumPy整数序列化错误，分别保留[原失败](audit/initial_failure.json)、[序列化失败](audit/serialization_failure.json)及服务器原源码／输出。修正的是审核器；原主分析和所有旧实验字节不变。
- [独立五臂分数分析](independent_scores.json)另做26,054项检查；[展示与校准对照回执](review/receipt.json)绑定补充图册和40张cal原图×3组的120张地图统计；[补充独立复核](support_audit.json)核对正常峰值与浏览器覆盖。AI逐图目视与数值审计分别记录，不把数值通过称为人工看图。
- 主分析：`python scripts/research/analyze_image_failures.py --protocol <protocol.json> --output <协议output_root>`；审核：`python scripts/research/audit_image_failures.py --protocol <protocol.json> --run-root <任务run根目录> --output <新审核目录>`；展示：`python scripts/research/build_failure_review.py --protocol <protocol.json> --results <results> --output <新review目录>`。所有输出目录必须新建；需要原协议引用的数据／预测，不能只凭仓库小图声称重跑原模型。
- 本地轻量CPU CI通过：141 tests passed、7个CUDA用例skipped；新增主分析4例selftest、独立审核18检查＋5拒绝用例通过。178主产物＋12展示产物传输后SHA全匹配，浏览器128索引及JavaScript语法检查通过。
- 本轮整理：原执行中说明合并为本页完成结果，只有一个结果索引入口；一次性检查临时目录清理。原实验、冻结源码／协议／数组／回执和两次审核失败均保留；未改报告、Overleaf或课程提交。
