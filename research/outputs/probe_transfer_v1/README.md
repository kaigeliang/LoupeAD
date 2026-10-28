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
