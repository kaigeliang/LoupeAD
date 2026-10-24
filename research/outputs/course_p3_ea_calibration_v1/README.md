# EA_split：203-normal 校准的召回收益与剩余误报代价

本轮确认扩量正常校准改善了 capsules 及整体召回，但 bright 误报与部分类别保护仍未守住，**不能全面替换 EA50**。保留原[EA_split候选](../course_p3_subspace_v1/README.md)，EA203列为有实测收益的待改进候选。当前任务状态只维护 [TASKPLAN](../../../TASKPLAN.md)。

## 实测结果

六类×3seed；箭头为EA50→EA203。FP/FN是三seed重复判断合计，不是独立扩样。PixelAP/AUPRO继承固定Amulti地图，与EA50恒等，不宣称新的像素排序收益。

| 条件 | capsules Recall % | 整体 Recall % | macro FPR % | FP/FN | 联合TP |
|---|---|---|---|---|---|
| clean | 68.00→72.67 | 82.72→84.39 | 4.17→3.28 | 45/311→40/281 | 1335→1351 |
| dim_070 | 74.33→80.00 | 82.11→84.11 | 3.17→2.89 | 33/322→32/286 | 1328→1352 |
| bright_130 | 66.33→71.33 | 79.56→80.89 | 5.33→5.78 | 70/368→90/344 | 1282→1287 |
| shift_12_m8 | 69.33→74.00 | 83.67→85.56 | 4.44→4.17 | 50/294→53/260 | 1354→1367 |

所有capsules配置的FPR仍为0；其四条件平均Recall恢复4.67–5.67pp，但clean72.67%仍低于原AD50的76.00%，不能称完全恢复。整体clean Recall增1.667pp，按原图聚类的条件95%区间[0.667,2.667]pp；dim/bright/shift的整体Recall差区间也在0以上。clean FPR差区间上端数值约−4e−19，应视为触及0，不能宣称严格显著降低误报。完整[配对区间](evaluation03/paired_intervals.csv)条件于固定校准与已选方法，不覆盖采集组和开发选择。

相同203-normal预算的AD控制也保留：clean AD203 Recall79.22%、FPR4.11%，EA203为84.39%、3.28%。AD自身扩量并未改善召回，必须同时报告EA203−EA50的真实干预收益及EA203−AD203系统差异，不能全部归于新融合机制。

[冻结门槛](plan.json)与[评价回执](evaluation03/receipt.json)：clean/dim相对EA50、AD50、AD203全部整体点估计保护通过；bright相对三者的FP保护均失败，shift相对EA50总FP增加3。相比AD203，10/72配置Recall下降，其中3项超过2pp；5项FPR增加超过2pp，类别保护未通过。不能用新的比较口径将历史23/72退化直接宣称减少到10/72，因为AD基线预算也变了。

新增误报集中于candle：bright +32 FP，其他类合计−12，净+20；shift candle +11 FP，整体净+3。fryum clean/bright平均Recall分别下降4.33/5.67pp，反映新阈值更保守。[分类汇总](class_summary.csv)及[逐配置保护](evaluation03/class_protection.csv)保留所有代价。bright联合any-hit TP仍+5，但实际命中的组件合计3766→3726，说明any-hit计数不能替代完整定位覆盖。

## 协议与来源边界

复用D041预先固定的153张/类正常图，将旧50 threshold扩成203，50fit、K4、三seed、图像分数、权重及Amulti像素阈值均不变。第196顺位严格 `>`，有效尾概率8/204=2/51；rank194仅为次对照，不替代主候选。原13个分类臂均获得同预算的[clean对照](evaluation03/all13_clean_controls.csv)。没有测试标签选阈值、换臂或调参；测试分数文件保持原字节，288项AUROC/AP恒等检查通过。

[内容审计](preflight/receipt.json)检查3004张图：918新增图与受保护集合无精确文件/像素重叠；capsules无pHash近重复候选，其他类8980对pHash相似标记保留于[明细](preflight/near_pairs.csv)。近外观相似不能判定独立性，采集组UNKNOWN，旧六类已用于开发。253张正常adaptation预算额外披露，不称strict K4-only；新增train normals曾用于P1 AE。

[旧正常尾部诊断](diagnosis/threshold_sensitivity.csv)中capsules E-mean的bootstrap阈值宽度为fit IQR的4.76–5.78倍，仅是敏感性描述。实测收益以上述独立203-normal结果为准，不采用bootstrap最佳阈值。

## 工程修复、成本与独立核验

原运行405790c的1872次encoder forward已完成，但在正常parity决策断言退出，[失败日志](execution/failed01/produce.log)原样保留。具体是capsules/015.JPG的旧分数精确等于阈值，fresh AC导致三个seed的E-mean均增加约1.427e−6，从相等变为略高；不是显存不足或超时。[边界明细](scores02/boundary_cases.json)保留实际差异，不声称fresh normal决策bit-identical。

[修复协议](repair_plan.json)只接受“旧值精确等于旧阈值且原0.002容差内”的正常parity边界变化，所有原标量2e−5检查仍保留，其他偏差停止；测试分数及严格比较规则不改。恢复先认证DINO缓存SHA，只补算936次AC。另一次标准库queue模块遮蔽失败未启动GPU，重命名server_queue.py后恢复；NumPy bool回执序列化错误仅重跑CPU评价，新目录evaluation03保留旧失败日志。

成功评分源码671db6346df03da66c9de52d5d14f35a6ea4dc45，序列化包装源码e75ad48；[评分回执](scores02/receipt.json)、[阈值封存](thresholds02/receipt.json)、[评价](evaluation03/receipt.json)、[独立审核](audit03/receipt.json)完整。恢复评分273.36秒，峰值allocated约1.87GiB；两次GPU计算合计2808 forward（1872+936），不是最初1872预算内一次成功。共享GPU经过用户明确授权，其他用户进程未动；并发计时不是独占效率。

独立审核35,802个变换分数、702个整数rank、1440个配对计数通过；另从冻结原始score/GT组件重新验证138,240项逐图/联合判断、648项原EA50身份指标，[本地复核回执](review_receipt.json)通过。4项单元测试通过。旧EA/PCA的40份封存产物未改变。GPU阶段已结束，无排队或运行任务。

## 结论与下一步

保留EA203的capsules召回恢复与clean/dim整体收益证据，但当前全条件/类别保护门槛未通过，不执行条件式64/class正常审计或扩展十二类。下一步应先解释candle对亮度的正常分数漂移及fryum阈值上升，再冻结只用正常数据的修正与同预算对照；不得按当前测试结果给类别手调阈值、切换专家或以rank194取代主候选。

复现：冻结初始produce.py保留；恢复使用recover.py和已认证dino_source，seal.py封存thresholds，evaluate_portable.py调用原evaluate逻辑仅转换JSON标量，audit.py及review_completed.py独立复核。大型原数据/模型保留服务器，所有新便携分数与回执在本目录。原始执行与修复失败分别在execution/failed01、execution_import_failure、recovery_execution中追溯。
