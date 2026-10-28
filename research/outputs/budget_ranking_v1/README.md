# 固定正常样本预算下的方法排名摸底

状态：**COMPLETE / INCONCLUSIVE_STOP**。本次对校准子集取平均后的总体排名没有反转；预设FPR可比条件未满足，不能将正式状态改写为NO_SIGNAL，也没有晋级后续实验。唯一主比较为现有 common448 的 AnomalyDINO K4 与 AnomalyCLIP target K0；先回答计入校准成本后运行点TPR排名是否稳定反转，再决定是否值得独立确认。机器协议见 [protocol.json](protocol.json)。本轮不寻找K*、不训练、不访问新图像/像素GT、不扩展探针或加入弃权。

## 已完成结果（OUR_EXPERIMENT）

协议/代码在运行前封存并推送为 `535e4cc92c4c5ec1e018f597509c977ef5748d01`，协议SHA256 `f6bf5f45ccb482a5ef2019c06c4e788647ed66e2bc2e0774bb0bb2ec8914dd07`；机器文件中的NOT_RUN是冻结时历史状态。2026-10-28执行一次CPU分析，6.07秒（controller 7.24秒），新GPU forward/训练均为0。6240条metadata身份检查通过，旧AUROC/阈值/FPR/recall最大复算差1.11e-16。

下表均为固定正常校准池上精确子集平均、先平均AD三seed再六类等权macro，primary alpha=.10。它们是冻结阈值的实际运行点，不是用测试ROC调整得到的等FPR比较。

| 条件 | AD TPR | AC TPR | AD−AC TPR | AD FPR | AC FPR |
|---|---:|---:|---:|---:|---:|
| 原100图校准（成本104/100） | 87.33% | 73.50% | +13.83pp | 10.69% | 13.11% |
| 总预算20 | 78.12% | 70.73% | +7.38pp | 6.95% | 11.10% |
| 总预算40 | 85.01% | 72.34% | +12.67pp | 9.37% | 11.89% |
| 总预算60 | 86.36% | 72.99% | +13.36pp | 9.88% | 12.25% |

原对照的AC FPR13.11%超过预设12%上限，AD/AC误报差2.43pp也超过2pp匹配容忍。三个保守读出预算都未通过风险匹配；smoothed仅B20自身通过，原对照仍未通过。因此正式停止原因是风险比较资格缺失，不是TPR方向的置信区间不确定。

| 条件 | 保守读出TPR差及同时CI | smoothed期望TPR差及同时CI |
|---|---|---|
| 原100图校准 | +13.83pp [8.83,19.00] | +13.86pp [8.87,19.00] |
| B20 | +7.38pp [3.09,11.79] | +13.07pp [8.80,17.44] |
| B40 | +12.67pp [8.12,17.32] | +14.19pp [9.68,18.86] |
| B60 | +13.36pp [8.74,18.20] | +14.15pp [9.55,18.91] |

八个99.375%区间全部在AD>AC一侧，Bonferroni覆盖这一组八项比较；它们只条件于本次校准池、reference集合和已曝光类别，不是新域的排名证明。六个类别的seed平均差、三个reference seed的macro差均没有发生平均方向反转。

**离散化与偶然部署。** B20的保守读出差距缩小到7.38pp，smoothed后回到13.07pp，说明差距对有限秩规则敏感。B20的500次配对具体部署里，保守读出49次反转（9.8%），smoothed仅1次（0.2%）；B40/B60均为0次，远低于预设80%稳定性门槛。不能写成“每次部署都不反转”，也不能把这些模拟当作500个独立数据集。smoothed仍只是诊断，不是被选中的新算法。

**等校准数量对照。** B20时给AC与AD同样16张校准图，AC保守TPR为63.00%，而AC使用全部20张时为70.73%；smoothed分别为70.34%和71.37%。这支持把4张memory占用与分位数档位变化分别披露，不支持宣称存在新的普适预算规律。alpha=.05完整诊断与全部class/seed明细也保留，未用于替代主分析。

![固定预算下的平均检出率差与误报率](figures/budget_screen.png)

**研究判断：本轮没有为“计入正常样本预算会稳定改变方法排名”提供推进证据，不据此扩大矩阵或启动CVPR方向的新实验。** 数据支持的是这两个固定流程在当前开发集上的描述性结果。不能推广成所有预算方法无价值；也不能放宽12%或2pp门槛、改K/alpha/类别来追求反转。该结果可以作为课程P3的预算与校准限制分析，尚不是已验证的改进，也不能单独替代P3要求的改进实现及受控消融。

## 冻结问题与预算

沿用六个已曝光development类别、三个既有AD reference seeds和960张既有测试图。复用的是有manifest/K/reference身份的官方基线metadata，不使用交接文档中K身份未知的scores文件。每类100张正常calibration与memory/test分离；新增读出不改变encoder或AUROC。

| 条件 | AD正常样本成本 | AC正常样本成本 |
|---|---|---|
| 原100图校准对照 | 4+100=104 | 0+100=100 |
| B20 | 4+16=20 | 0+20=20 |
| B40 | 4+36=40 | 0+40=40 |
| B60 | 4+56=60 | 0+60=60 |

预算只匹配目标类别正常图数量，不是相同图像集合，也不匹配预训练/辅助监督。AC仍使用原MVTec监督prompt checkpoint，AD仍为原DINOv2；这些成本不能用K0抹掉。重复模拟可访问研究者已有100图池，但单次流程只使用其选定n图；不能声称研究只接触了B张图。

primary alpha=.10；alpha=.05只作分辨率诊断。固定保守conformal规则及含ties的smoothed p值期望对照；后者只判断离散化敏感性，不是新部署方法。精确超几何积分给出所有size-n子集的平均报警概率；500个配对排列只报告部署波动，各方法/seed/预算共享排列并取嵌套前缀。AC在三seed槽位重复不增加独立样本量。

区间按同一测试图像配对bootstrap10000次，固定六类、100图校准池和三个reference集合；不估计换一批正常校准图、采集组或新类别的不确定性。八个主TPR差值采用Bonferroni同时区间（单项99.375%）。校准重复不是独立测试集。

## 停止条件

工程/身份错误记INVALID；支持不足记INCONCLUSIVE。各可比较运行点要求两方法macro FPR≤.12、每类seed平均FPR≤.20、macro FPR差≤2pp；这些是描述性摸底容忍门槛，不是可靠性认证。原排名与至少两个预算都要有≥3pp TPR差和同时区间支持，且方向反转；各自≥4/6类、≥2/3固定AD seed方向一致，≥80%配对部署重复发生反转。相同预算在smoothed对照中也须通过，旧/新方向须一致，才记ELIGIBLE_FOR_INDEPENDENT_CONFIRMATION_ONLY。

只有保守读出反转记DISCRETIZATION_SENSITIVE_STOP；在原对照和预算均具风险比较资格等前提下，区间已排除至少两个预算存在相反≥3pp差值记NO_STABLE_REVERSAL_STOP；其余INCONCLUSIVE_STOP。完整优先级以机器协议为准。不改变alpha、seed、类别、readout或门槛以救结果；通过也不自动启动后续或宣称CVPR_GO。

附加对照给AC同样n=B−4张校准图，区分一般小样本影响与计入4张memory成本的影响。AUROC必须不随预算变化。主要局限是仅两个固定流程、一个K、clean数据、历史开发暴露、有限正常测试图及条件化区间；不能据此建立普适排名或自然分布保证。

## 执行与复核

入口：`scripts/research/run_budget_ranking.py export|check|evaluate`。先export原metadata并封存hash，按旧规则复算历史AUROC/FPR/recall/threshold检查身份，再执行一次冻结分析。新GPU forward=0；CPU主分析上限1800秒，无效果驱动重试。`tests/test_budget_ranking.py`覆盖分辨率、ties、穷举子集积分、风险可比性、判决和合成端到端数组轴。

相关工作：[最优训练/校准拆分](https://arxiv.org/abs/2606.31600)、[异常检测重采样校准](https://arxiv.org/html/2402.16388v4)。本轮是已有视觉流程的预算诊断，不是提出这些统计方法；后续若提出新方法，必须纳入已有resampling方案对照。

## 审核与复现产物

- [主统计回执](run/results/summary.json)、[class/seed明细](run/results/cells.json)、[等校准数量对照](run/results/equal_calibration_control.json)、[旧指标复算](run/results/preflight.json)。
- [事前独立协议/代码审核](source_review.json)与13项CPU测试通过；[事后独立组合数学审核](run/independent_audit.json)用stdlib+numpy的math.comb计算全部期望概率、500次部署、10000次bootstrap、区间及判决，12650项检查通过，最大差1.33e-15。独立代理审核不是人工科学验收，也未重跑encoder。完整本地CPU CI通过：154 passed、7 skipped（CUDA相关），资料/链接检查及既有保存分数审核通过；不代表新方法有效。
- 原metadata导出保留于[输入回执](run/inputs/receipt.json)和压缩metadata；6240份原JSON的当前哈希已记录，旧逐文件字节连续性没有原始独立hash清单认证。新输出哈希见[files.json](run/results/files.json)。
- 完整本地运行：`/Users/kaigeliang/course/y3/cv/outputs/budget_ranking_screen_20261028_v1/`。`results/calibration_orders.json`的300000个排列索引保留该路径及服务器副本，未入Git；冻结seed/算法可以重建，文件hash仍在回执中。其余便携输入、分数数组和统计已入`run/`。
- 服务器原始导出与冻结源码：`/data/disk1/home/kgliang033/runs/budget_ranking_screen_20261028_v1/`；完整结果、图、执行日志及独立审核已同步至该专属目录，18个新增文件逐项SHA256一致；历史模型产物不覆盖。
- 统计复现：`python scripts/research/run_budget_ranking.py evaluate --input <inputs> --output <fresh results>`；完整复算：`python scripts/research/audit_budget_ranking.py --inputs <inputs> --results <results> --protocol research/outputs/budget_ranking_v1/protocol.json --manifest research/outputs/course_p1p2/manifest.json --output <fresh audit dir>`。独立审核需要原完整results，包括未入Git的排列文件。
- 作图：`python scripts/research/plot_budget_ranking.py --summary <summary.json> --output <fresh figure dir>`；PNG/SVG已视觉检查；Git保留PNG，原始SVG保留完整运行目录及服务器，避免重复归档自动生成的字体路径。输出生成命令是复现说明，不是自动重跑或扩实验授权。

本轮沿用一个入口维护计划、结果和复现，移除了入口中的已过期NOT_RUN状态；冻结协议及原始回执不回写。没有改已有报告、Overleaf、其他任务文件或历史失败。新研究方法/进一步确认保持未运行。
