# 固定正常样本预算下的方法排名摸底

状态：协议与CPU实现准备完成，真实结果 NOT_RUN。唯一主比较为现有 common448 的 AnomalyDINO K4 与 AnomalyCLIP target K0；先回答计入校准成本后运行点TPR排名是否稳定反转，再决定是否值得独立确认。机器协议见 [protocol.json](protocol.json)。本轮不寻找K*、不训练、不访问新图像/像素GT、不扩展探针或加入弃权。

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

只有保守读出反转记DISCRETIZATION_SENSITIVE_STOP；区间已排除至少两个预算存在相反≥3pp差值记NO_STABLE_REVERSAL_STOP；其余INCONCLUSIVE_STOP。完整优先级以机器协议为准。不改变alpha、seed、类别、readout或门槛以救结果；通过也不自动启动后续或宣称CVPR_GO。

附加对照给AC同样n=B−4张校准图，区分一般小样本影响与计入4张memory成本的影响。AUROC必须不随预算变化。主要局限是仅两个固定流程、一个K、clean数据、历史开发暴露、有限正常测试图及条件化区间；不能据此建立普适排名或自然分布保证。

## 执行与复核

入口：`scripts/research/run_budget_ranking.py export|check|evaluate`。先export原metadata并封存hash，按旧规则复算历史AUROC/FPR/recall/threshold检查身份，再执行一次冻结分析。新GPU forward=0；CPU主分析上限1800秒，无效果驱动重试。`tests/test_budget_ranking.py`覆盖分辨率、ties、穷举子集积分、风险可比性、判决和合成端到端数组轴。

相关工作：[最优训练/校准拆分](https://arxiv.org/abs/2606.31600)、[异常检测重采样校准](https://arxiv.org/html/2402.16388v4)。本轮是已有视觉流程的预算诊断，不是提出这些统计方法；后续若提出新方法，必须纳入已有resampling方案对照。
