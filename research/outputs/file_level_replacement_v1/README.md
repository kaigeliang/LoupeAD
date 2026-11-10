# Fixed-K4 File-Level Replacement Diagnostic

状态：四类资格通过，完整251正常query诊断完成，独立结果复核通过。用户在视觉审计后同意文件级诊断；来源是图像文件身份，不假装物理对象或scene独立，不继承 Phase 1 的来源独立 GO。固定seed0四参考、每次以seed1/2之一替换一个，每类32组、每源8旋转，原B2各类各层q95不重校准；251 historical normal query，L12主、L9次。阈值、query keep、native top1、模型及grid不变。0 encoder/GPU/training/GT/anomaly query，8032图像-bank组合/16064层分数均是重复测量。

资格：四类各首张正常query、两层，每类两个替换bank直接完整四文件FAISS对照，共16项；逐格误差0，原baseline重放误差0。[资格回执](qualification01/qualification_receipt.json)、[逐项](qualification01/parity_checks.json)。这不是全量替换的独立重算，主执行保持同代码及合同SHA。

## 文件级正常图结果

唯一成功 run [attempt02 封存](attempt02/execution_seal.json)：251张图、两层502条逐图记录、16,064个 layer×query×replacement 值；CPU wall 1401.60秒、进程峰RSS 1,360,388 KiB，0 encoder/GPU/训练/GT。四类所有251×2原bank maps 和 score 对B1/B2封存误差均0；每类首图两层各2个完整K4替换bank直接对照共16项误差0，不能说全量16,064项都独立重算。

| 类别 | L12 原报警数 | L12 替换后各 bank 报警数范围 | 至少有一个替换发生判断翻转的正常图 | L12 0→1 / 1→0 配对翻转 | L9 原报警 → 替换后范围 |
|---|---:|---:|---:|---:|---:|
| candle | 16 | 8–18 | 18/100 | 36 / 125 | 12 → 8–18 |
| pcb1 | 21 | 11–27 | 25/100 | 39 / 116 | 24 → 9–24 |
| capsule | 5 | 2–11 | 12/23 | 63 / 49 | 2 → 2–9 |
| carpet | 9 | 8–10 | 4/28 | 12 / 12 | 7 → 6–10 |

四类合计L12有59/251张正常图在至少一个替换下发生翻转，452/8032图像-bank配对发生翻转（0→1:150，1→0:302）；L9为73/251张、552/8032配对。每图的32个bank、不同bank的参考与query高度复用，配对比例仅是本有限文件矩阵的描述，不是独立样本、总体发生率或置信保证。L12的 capsule 平均绝对score变化约0.02198，单配对最大0.24048；不同类score和视觉构成差异存在，不据此认定物理来源/覆盖的因果效果。

距离固定阈值≤2e-5的替换分数，L12有2个、L9有2个；其中L12 carpet一项为翻转。2e-5只是资格对照容差，不是所有替换的已证实误差上界；四项阈值邻近结果均已独立重建完整K4 bank，score误差0且判定一致，包含这一个报警翻转。结果包含[逐图逐bank记录](attempt02/file_replacement_records.json)、[逐类汇总](attempt02/summary.json)、[抽样对照](attempt02/parity_checks.json)。各类独立阈值是既有seed0正常cal q95；只测正常图的报警不稳定性，不能报告异常FN、检测收益或风险预测价值。

首次attempt01在SSH中断后无进程且无分数封存，仅candle和pcb1的处理进度写入[日志](attempt01/launch.log)，不可作为结果；保留[中断回执](attempt01/interruption_receipt.json)。手动建立相同范围attempt02并在脱离SSH的进程完整重算；没有GPU计算或自动无界重试。

[独立复核](attempt02/independent_review.json)核对502逐图层记录、全部16,064项的身份、差分、固定阈值判定、逐类汇总及相关系数；另取四类各一张不同于资格样本的正常query、两层，独立重建8个32视图全bank，并追加4个阈值邻近案例，12个score误差均0、判断一致。未独立重算全部NN；LOO标准差使用生产记录，未独立重算。
