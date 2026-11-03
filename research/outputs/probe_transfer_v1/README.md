# 局部探针跨算子预测小规模验证

**实验完成：INCONCLUSIVE；独立结果复算通过。** 协议、对照和停止条件先经独立复核并封存推送，再执行一次固定矩阵。共3400/4000次image-forward，无失败或重跑，剩余600未使用；96来源全部complete。研究收益、局部位置机制、baseline替换分别判定。

## 结果与解释

单位为各类fit-only正常ROI分数IQR。正Δ表示probe误差更低。

| 判断对象 | 结果 | 冻结判定 |
|---|---|---|
| 唯一主效应：MAE(simple)−MAE(probe) | +0.01342985，95%CI [−0.02937664, +0.05594610] | INCONCLUSIVE；区间跨0 |
| 描述性相对改善 | MAE 2.17151844 → 2.15808859，下降0.61845% | 点估计小，不能单独据此晋级 |
| 次要位置证据：MAE(shuffle)−MAE(probe) | +0.05337444，95%CI [−0.01173542, +0.11755954] | 位置特异性未建立；不能替代主终点 |
| baseline替换 | NOT_ASSESSED | 未测真实异常召回、FPR或定位，不作替换判断 |

![配对效应与来源图置信区间](summary.png)

| 类别 | fit算子 → screen算子 | simple MAE | +probe MAE | +shuffle MAE | probe相对改善 |
|---|---|---:|---:|---:|---:|
| candle | shift → flip | 0.8677 | 0.8939 | 0.8670 | -3.02% |
| candle | flip → shift | 1.0986 | 1.1226 | 1.1309 | -2.18% |
| capsules | shift → flip | 1.2830 | 1.2629 | 1.3310 | +1.57% |
| capsules | flip → shift | 1.7104 | 1.7190 | 1.7400 | -0.50% |
| cashew | shift → flip | 5.4772 | 5.2804 | 5.4798 | +3.59% |
| cashew | flip → shift | 4.4673 | 4.4620 | 4.4936 | +0.12% |
| pipe_fryum | shift → flip | 1.3978 | 1.4152 | 1.4947 | -1.25% |
| pipe_fryum | flip → shift | 1.0701 | 1.1088 | 1.1547 | -3.61% |

各类先平均两个方向的MAE，再计算相对改善：candle −2.55%、capsules +0.38%、cashew +2.03%、pipe_fryum −2.27%；这些是描述性异质性，不作为新的并联通过门。未改变类别权重、剔除不利方向或重选λ。raw MAE、目标range/std及全部预测见[机器结果](run/results.json)和[predictions](run/predictions.json)。

本轮没有得到稳定的跨算子预测增益；也没有足够证据断言探针毫无价值。准确范围是固定ridge、固定fit/reference、选定四类及shift/flip两种相关重排。64张screen来源做分层cluster bootstrap，32张fit来源固定；CI不包含重拟合/新类的不确定性，采集组和近重复关系未知。

先封存这一轮，不自动进入真实缺陷阶段或加样重试。它可作为P3受控消融和失败分析的证据，但单独不足以完成课程的改进及完整检测评价，也不足以支持CVPR主线升级。研究收益的判定没有使用替换baseline所需的召回/FPR保护门。

## 对照、预算与验证

- 27列simple：原图ROI/全图分数、纹理/颜色/位置，以及已知编辑强度和真实像素改变量；+probe多4列响应，+shuffle同维度，仅置换同图位置的完整响应向量。
- 所有目标/探针都用signed map delta，不共用位置RMS分母；原图ROI分数在simple中控制共享clean项。fixed ridge λ=0.1，仅fit标准化，两个训练算子分别留出另一算子评价；无目标异常标签。
- 32 fit +64 screen +16 reference +8 parity正常来源，ID/文件/解码RGB无重叠；排除旧probe与全部reference共174来源。旧开发暴露和近重复限制保留。
- 前向账：reference128 +parity8 +clean/sham192 +probe1536 +challenge1536 = **3400**。每位置4次probe编码（每图4位置共16次）不是零成本预测器；简单对照不需额外encoder。
- 推理矩阵及收尾208.945秒，shared RTX A6000，torch峰值allocated350,862,336 bytes。GPU进程已退出，见[释放回执](run/release.json)。计时不含初始化/输入身份校验，不称独占效率。
- 96次identity sham max error=0；8张历史分数parity最大误差1.49e−8，独立FP64局部NN parity最大误差7.66e−7，均通过预设2e−5。初版和封存版均通过5项CPU回归检查。
- 独立结果审核：[全量回执](audit/receipt_02.json)与[40项逐类/方向复核](audit/summary_review.json)通过。3072编辑SHA/能量/controls/map响应一致（响应最大误差0）；3072个预测独立增广最小二乘误差≤2.19e−13；64来源图汇总/CI误差≤1.58e−15；203份运行输入哈希不变。审核未重新运行DINO/PCA/全库NN。此处工程/AI复核不替代人工科学验收。

## 冻结身份、完整证据与复现

执行源码commit：`12669d220f09c9aa82191939ff7e97758a6ad2ab`（运行前已push且核对远端SHA）。[科学协议](protocol.md)、[机器配置](protocol.json)、[独立协议审核](protocol_review.json)、[freeze](freeze.json)绑定源码和输入。原始AnomalyDINO、历史负结果及报告文件未变。

服务器：`kliang-server`；固定根：`/data/disk1/home/kgliang033/runs/probe_transfer_v1_20261028`，`source/`是冻结执行快照，`run/`是完整推理/分析产物。仓库保留所有紧凑逐图测量、预测、ledger、日志与SHA；96份raw32/keep NPZ仅在服务器完整run中保存，见[inference/artifacts.json](run/inference/artifacts.json)。本仓的紧凑副本不能直接冒充完整raw重算环境。

生产入口：`python scripts/research/run_probe_transfer.py {prepare,infer,analyze} --data RAW --assets ASSETS --output RUN`。prepare是CPU身份制备，infer只在封存后运行且拒绝既有ledger/inference，analyze验seal/全部推理SHA后只读重算并拒绝覆写结果。重算必须在完整run副本上操作，不能重启原任务；本轮不授权再次GPU执行。

独立CPU复算入口：`python scripts/research/audit_probe_transfer.py --repo FROZEN_SOURCE --run COMPLETE_RUN --data RAW --output NEW_AUDIT_JSON`，不导入生产计算模块，不运行encoder。首轮审核器因float32 top10求和顺序产生1 ULP容差失败，保留[audit/receipt_01.json](audit/receipt_01.json)与初版代码；[审核器修正](audit/auditor_amendment_01.json)采用独立float64均值和明确float32舍入误差界，第二次全量审核通过。修改仅涉及审核器，冻结实验源码与输出未变。

本次收尾：协议、结果、成本、复现集中在本入口；保留失败审核回执、冻结依赖与原始数组身份，不清理历史实验或其他任务工作。临时绘图与审核工作副本在归档核验后精确移除。

## 设置审核：post-hoc CPU诊断（2026-10-28）

用户要求核查是否为设置问题，及微小正增益是否代表值得继续研究。原冻结协议、源码、结果和INCONCLUSIVE结论保持。新增诊断只读已有响应，0新增encoder/GPU前向；不扫λ、不选最有利对照、不把post-hoc结果当独立确认。范围在[诊断脚本](../../../scripts/research/audit_probe_transfer_settings.py)运行前写明：聚合/来源影响、同算子与跨算子预测、逐个删除fit来源、设计矩阵与编辑能量。机器结果见[settings_audit/results.json](settings_audit/results.json)，[独立复核](settings_audit/review.json)用SVD公式重算329项，最大误差1.60e−14，105项输入SHA匹配；结论限于事后诊断。

| 设置问题 | 实际检查 | 审核判断 |
|---|---|---|
| 95%CI是否把有价值方向直接判死 | 当前仅screen-source重采样，fit/reference/类固定；CI半宽0.04266，大于主点估计0.01343 | INCONCLUSIVE是证据状态，不能独自决定是否值得继续探索；也不能说CI已经把所有不确定性算得太保守 |
| 双留出是否掩盖了明显收益 | 同一固定ridge：训练集MAE改善4.079%；同算子新来源改善0.852%；跨算子新来源改善0.618% | 跨算子确实增加绝对预测误差，但去掉算子留出也没有出现大的增量改善；不能把当前弱信号主要归咎于这一要求 |
| 每类8张fit是否足够稳定 | 保持λ与原IQR单位，逐次删除1张fit来源；32种干预中4种使总体Δ变负，范围−0.01491至+0.03945 | 对少量fit来源敏感有实际证据；不能因此断言过拟合已被证明或增样必然改善 |
| 27/31列是否不合理 | simple矩阵rank23–24，probe27–28；ridge有效自由度（不含截距）约11.66–15.49与13.44–17.83；含确定关系/近冗余特征 | 参数化可改进，重复特征会影响ridge惩罚；不能直接用列数>8证明模型不可用，也未验证去重必定提升 |
| +0.618%是否普遍存在 | 33/64来源图改善；cashew占simple标准化总误差57.24%；各类相对改善均值−0.601%，与冻结总体相对改善定义不同 | 正信号局部且聚合敏感。保留原主终点，不用新指标追溯改判，也不把0.618%解读为四类普遍改善 |
| 探针/挑战强度是否处在相近范围 | challenge/probe像素RMS中位数比：candle0.86、capsules4.89、cashew8.09、pipe_fryum0.82 | 类间干预尺度不同是可见设计限制，但最大比值的cashew恰是正收益主来源，不能直接据此归因失败 |

诊断初次启动因把完整run路径误指向封存source内的紧凑输入副本，读取results.json前失败；随后增加显式`--run`路径后一次完成。该路径修正未产生任何拟合结果/前向，也未改变科学计算。

值得保留的正线索：cashew原始类内MAE相对改善2.033%，删除该类任一fit来源后，8个类内Δ仍全为正（0.01761至0.17582，原IQR单位）。这是事后观察的局部适用性线索；8次删除共享大部分数据，不能称8次独立复现，也不能将事后选中的cashew当作预注册阳性组。

综合判断：未发现原实验失效的数学/泄漏错误；已发现拟合来源敏感性和归因不足。可复现的小增益当然具有研究价值，但本轮只有弱而局部的正点估计，尚不能认定潜力已获证实。上一阶段“暂停GPU扩展”保留；“是否继续低成本方法诊断”应另外判断。优先保留正常图探针方向，下一设计聚焦小样本拟合稳定性与基本可预测性：删去确定冗余表达，按来源分组交叉拟合，若调正则仅用训练折；先同算子，再跨算子。该设计建议随后已按新合同完成[分组交叉拟合CPU验证](../probe_refit_v1/README.md)；本节设置审核本身仍只描述原诊断。旧screen已暴露，不能用于择优后再冒充独立确认。

统计解释参考[ASA 2016声明，第3/5原则](https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf)：显著性不直接衡量研究重要性，决策不应只由单一阈值决定；这也不意味着正点估计就证明真实收益。我们的mean-loss λ=0.1在64训练行下等价于sum-loss α=6.4；[Ridge目标函数文档](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html)给出后一约定，未发现λ被误实现。两来源本轮读取范围分别为3页声明、目标函数和参数说明。

复算：`python scripts/research/audit_probe_transfer_settings.py --repo FROZEN_SOURCE --run COMPLETE_RUN --output NEW_JSON`。诊断和原实验单独保存，原始run各输入SHA前后相同。
