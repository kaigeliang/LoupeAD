# Cross-Layer Evidence Audit v1 — Stage A

[Notion 计划](https://app.notion.com/p/4137f2177a27811ea1a3f1b8274b8080)。用户要求查看最新计划并开始实现；本轮完成只读资产盘点、资格门和多层 tap 的合成测试。当前状态 **FULL_EXTRACTION_COMPLETE / 独立保存特征审计通过**；以下资产盘点为A.2前的历史状态。这不是逐层表征或模型效果实验。

目标为四类 K4 seed0：128个参考旋转视图（16个原文件×8）、80张正常 calibration 和379张历史 test，共587个不同 view。实际逐一核对目标 L12 NPZ 的 SHA、dtype、内容有限性、记录的输入hash和shape；独立地按原始尺寸、短边448和右下裁剪验证全部grid。目标清单和 contract 的 SHA 绑定 RIA 封存；权重、AnomalyDINO wrapper、DINOv2 transformer 字节与历史冻结值一致。RGB的原图 SHA 是历史期望值，本轮未重读原图，input SHA 是缓存与清单一致，不是重新执行预处理。

| 数据/角色 | candle | pcb1 | capsule | carpet |
| --- | ---: | ---: | ---: | ---: |
| 参考旋转视图 | 32 | 32 | 32 | 32 |
| calibration | 20 | 20 | 20 | 20 |
| test | 132 | 132 | 55 | 60 |

已检查的587个目标缓存只有 `features/grid/input_sha256`，没有 L3/L6/L9；[待资格确认清单](stagea_attempt02/missing_layer_assets.csv)有1761个 layer-view 条目。若未发现可资格复用的其他缓存，单次 forward 同时读取四层，目标清单需最多587个 view forward，不是1761次。另做 smoke 或重试若不复用其结果，会额外增加次数。按现有实际网格、384维float32计算，保存3个新增层的原始tensor payload为 3,095,396,352 bytes（2.883 GiB），不包含元数据、压缩与临时副本；L12若另行保存还需额外空间。

历史 crosslayer 文件仅31个 pcb1 图像 ID 重合（1cal、30test、0参考视图），仅 L6/L12 且存前已逐行L2；现存文件/身份及grid核查通过，L12与当前final行L2后最大误差 8.94e-8。这并不证明未L2中层tensor可按本计划直接复用，也不排除其他未搜索目录有合格缓存。历史归因或检测结果不能当作本次跨层互补实验。

## 实现与验证

- [资产检查器](../../../scripts/cross_layer_audit/inspect_assets.py)与[完整manifest](stagea_attempt02/layer_asset_manifest.json)：按固定身份逐文件检查；第一次只读attempt01保留，补上RIA绑定与独立尺寸门后使用attempt02。
- [tap原语](../../../scripts/cross_layer_audit/taps.py)：L3/L6/L9/L12 对应零基 `[2,5,8,11]`。官方 `get_intermediate_layers(..., norm=True)` 使用模型输出 LayerNorm 并排除 CLS/register；后续1NN前的逐行L2是另一步。无明确调用授权时拒绝，检查eval、冻结参数、ViT-S结构、14步长、无register、网格和float32，置于 `torch.inference_mode()`。
- 七项合成测试通过，覆盖零基索引、矩形网格、未授权拒绝、训练态/寄存器拒绝、显式L12容差、尺寸与封存篡改。独立只读复核见 [independent_review.json](independent_review.json)，未独立复跑模型或远端全部缓存。
- 既有459图 Full-K4 cache score/parity 回执最大误差0，是历史缓存评分资格，不是本轮新提取的逐元素L12对齐。当前 [extractor_qualification.json](stagea_attempt02/extractor_qualification.json) 明确 NOT_QUALIFIED；真实模型 forward、逐元素容差和性能均未验证。

上述资产盘点阶段0 encoder forward、0 GPU、0训练、0新增RGB/GT解码；后续已获准四张cal smoke，见下文。四类首张正常cal的[smoke候选](smoke_proposal.json)仅供制定方案，当时真实提取执行器、容差及GPU预算尚未完成；现四图smoke已实施，详情见下文。当时 Stage B/C、完整提取与研究结论均 NOT RUN；A.4最新提取状态见文末，历史test不得用于挑层或融合权重。

## Stage A.2：四张正常 calibration 提取资格

用户明确要求执行每类一张 calibration 的 A.2 smoke；[执行契约](a2_execution_contract.json)在运行前绑定4个身份、源码、权重、GPU UUID和预算，L12逐元素最大绝对误差预先固定为 `atol=2e-5, rtol=0`。本轮恰好4次 forward，四层同次提取；无 test/GT、无训练。执行使用共享 RTX A6000，同卡预先有约470 MiB其他进程，不宣称独占。

| 类别 | Grid | 每层 tensor shape | L12最大绝对误差 |
| --- | --- | --- | ---: |
| capsule | 32×32 | 1024×384 | 0 |
| carpet | 32×32 | 1024×384 | 0 |
| candle | 32×35 | 1120×384 | 0 |
| pcb1 | 32×41 | 1312×384 | 0 |

四层均为有限的float32；CLS/register排除、冻结eval、`norm=True`、`torch.inference_mode()`，保存的是层输出而非后续检索的行L2特征。原图字节hash、预处理tensor hash/grid、原final缓存hash均一致；新NPZ保存后读回逐数组一致，文件SHA已绑定[特征manifest](a2_attempt01/layer_feature_manifest.json)。4份NPZ约25 MiB保留在服务器 `runs/cross_layer_evidence_audit_a2_20261110/attempt01/`，并未随Git提交。以后仅在新执行契约再次核对全部输入/模型/源码/hash兼容后可复用，不自动授权剩余583次。

A.2结果 **FOUR_IMAGE_SMOKE_PASS**，仅说明四张正常cal的提取资格：L12与官方缓存逐元素完全相等；不证明其余视图、跨层检测收益或新方法有效。独立agent只读复核4份新NPZ及4份原缓存SHA、全部层shape/dtype/finite和L12 bitwise equality，未独立重跑encoder，见[独立复核](a2_attempt01/independent_review.json)、[原始回执](a2_attempt01/qualification.json)、[forward ledger](a2_attempt01/forward_ledger.json)。

总wall **16.58s**（含源码和权重核验、模型加载、输入与文件写入）；逐图同步前向/特征转回时间 **1.357、0.015、0.017、0.020s**，首张包含冷启动/预热，四图不足以估算完整587-view吞吐。PyTorch peak allocated **122.13 MiB**、reserved **152.00 MiB**，不是整卡或进程外显存总量，不能当成未来大批量峰值。当时尚未实现剩余583视图完整批处理或断点续传；现已准备待验证的受控实现，见后续Stage A收尾。当时 Stage B/C未运行，且未授权额外前向；后续 A.4 已另行授权。

## Stage A 收尾：复用资格和完整执行准备

用户要求完成Stage A后，对服务器4份 A.2 保存特征重新检查：四层shape/dtype/finite、文件SHA、输入身份与原L12 bitwise 一致，确认4个 smoke 与583个剩余view互斥、并集为587。剩余按角色是128 reference rotations、76 calibration、379 historical test。唯一逐view清单为[reuse plan](reuse_preflight01/reuse_plan.json) / [CSV](reuse_preflight01/remaining_views.csv)；新执行不会因此前4次自动获得授权。

Stage A预期的 manifest、缺失清单、四图逐元素资格和单图资源测量均已交付。现有 smoke 的三个热身后前向均值0.01748秒；把它机械乘583约10.19秒，仅为GPU forward量级算术，不含输入解码、hash、模型加载、压缩写盘或并发波动，不能作为实际完工时间预测。若把四图含冷启动的总wall 16.58秒按每图线性外推约40.3分钟，也不是可靠的性能预测。需要实际全流程数据才能估算吞吐。剩余583 view若每个保存四层float32，raw tensor约 **3.818 GiB**；只保存新增三层则约2.864 GiB，均不含元数据及临时文件。四图共享A6000的PyTorch峰allocated122.13MiB/reserved152MiB不代表整卡或未来完整任务峰值。

已准备[顺序batch=1提取器](../../../scripts/cross_layer_audit/extract_features.py)与[独占锁/持久ledger](../../../scripts/cross_layer_audit/state.py)：冻结输入及A.2权重/源码/身份，逐view原图和角度、预处理hash、原缓存、四层shape及L12逐元素校验；调用前持久STARTED，原子写出并验证后COMMITTED。续传只接受身份和hash一致的已提交数据；未知状态、孤儿或变更立即停止，不自动重试。起止重核封存和文件，失败日志保留；wall预算包含预检和停机时间。模板[full execution contract](full_execution_contract.template.json)默认禁用，预算只是建议上限（7200秒、8GiB GPU、16GiB RAM、12GiB输出），不是实测性能或运行授权。

独立agent核对了[4+583清单与大小](reuse_independent_review.json)，并审阅源身份、资源门、续传状态及封存代码；本地及服务器各21项合成测试通过，覆盖复用篡改、锁冲突、未知前向、孤儿文件、预算、源权重身份与完成seal。当时实际583图的wrapper、旋转和中断恢复尚无端到端实测；锁取得前失败须由外部启动器保存stderr。阶段A资产和四图资格见[Stage A回执](stagea_completion_receipt.json)；后续A.4运行状态见文末，Stage B/C、test评分/GT评价均未运行。

## Stage A.4：完整特征提取（独立保存特征审计通过）

用户明确要求进入 A.4，授权[执行契约](full_execution_contract.attempt01.json)：复用四图、最多583次新forward、batch1、7200秒、8GiB GPU、16GiB RAM和12GiB输出。一次运行完成583次新forward且583条ledger均为COMMITTED，复用四份A.2，生成587条唯一视图的[特征manifest](a4_attempt01/layer_feature_manifest.json)及[提取seal](a4_attempt01/extraction_seal.json)。四类每类32个参考旋转和20cal，test为132/132/55/60；逐新view在生成时执行L12与冻结官方缓存的逐元素比较，运行回执最大绝对误差0，`atol=2e-5`。0训练、0 GT解码、0方法评分。

共享 RTX A6000，最终seal时间减运行起点约 **789.65秒**（含preflight、图像读取/变换、hash、编码、压缩、保存和结束封存）；583次同步forward计时合计10.26秒、中位数0.01653秒，并非完整处理吞吐。PyTorch记录峰值allocated 122.13MiB、reserved 152.00MiB，不代表整卡或进程外显存。新run文件约 3,827,174,971 bytes，4份smoke另约25,699,498 bytes，均留服务器，不随Git提交。

一次运行正常退出，没有发生真实中断，因此本次真实运行不能证明中断恢复；相关锁、ledger、未完成状态和篡改行为仅有合成测试。Full feature manifest记录中间层为 `get_intermediate_layers` 的 `norm=True` patch tokens、float32，未经检索前逐行L2。独立agent只读逐文件复核全部587份NPZ及对应原缓存SHA、四层shape/dtype/finite，L12全部与原缓存逐字节相同，16个原参考各8角齐全；seal、ledger、合同和manifest一致。独立审核未重跑encoder，详见[独立回执](a4_attempt01/independent_review.json)。没有启动Stage B、GT评价或算法选择。历史test仍属开发集。

## Stage B1：CPU 资格与预GT评分准备

用户授权「开启stage B吧」；按 Notion 第16节冻结协议，先对379张历史开发test的四层native距离封存，再读取GT。单个正常test、32个参考旋转视图 CPU 探针通过，L12 native grid 与 RIA attempt02 差为0；耗时10.07秒、峰值RSS 621592 KiB，不能代表全量性能。使用六线程共享CPU，预算上限7200秒、4GiB RAM、1GiB输出；不新增encoder或GPU。详细[资格回执](b1_preflight.json)、[执行合同](b1_execution_contract.json)。

评分器经独立只读代码审查，核对A.4 seal/ledger、583+4与RIA test集合；每图同时要求L12 native grid及image score对原回执误差为0。合成检查覆盖Python优化模式非法授权、预算、零向量和单一相同token并列；并不证明所有真实并列的最近邻来源身份。当前不宣称379图评分或GT结果完成。

## Stage B1：探索性表示审计

B1 完成，满足预冻结 B1→B2 探索性推进门；B2尚未运行。CPU 对379张历史test的四层距离先封存（1570.04秒、peak RSS 659628 KiB），L12 native map与原RIA及image score逐图零误差；先完成预GT seal，随后读取已有GT。独立复核379输出及507输入特征哈希、18 FN/110 TP/51 FP/200 TN；独立读取18张FN mask并逐图重算四层两投影指标，重算36组bootstrap，均与回执一致。未独立重跑encoder或1NN。

L9 vs L12 在18张FN的area投影：图内AUROC paired delta +0.03783（95% CI [0.02096, 0.05610]，13/18正），AP +0.10187（[0.03586, 0.16534]，15/18正）；capsule、candle、pcb1三类均为正，carpet无FN。nearest 16/18有效，AUROC +0.04719、AP +0.11658，同向；nearest candle AP均值移除一个样本后变为约 -0.001。正常TN及FN的zero-overlap响应亦有层间尺度差异；raw distance不可跨层直接比较，不能推断FPR是否增加。逐图排序优势不能归结于所有patch统一加性/正比例升高，但也不是可部署收益或独立泛化证明。[指标和案例](b1_attempt01/b1_audit.json)；[独立复核](b1_attempt01/independent_review.json)；[评价封存](b1_attempt01/b1_evaluation_seal.json)。

## Stage B2：逐层校准与异常图

B2 完成并经独立复核，满足预冻结的 B2→B3 探索门。每类20张正常cal的四层q95先封存，再封存379张test的四层距离及确定性像素map hash；B1之前已读取历史GT，这里保证的是B2评价前重新核验全部1,516张渲染hash，不声称整个研究从未见GT。四类L12 image/pixel/AUPRO及区域计数与RIA严格一致。B2评分wall 594.39秒，评价wall 989.81秒；评价采样父子RSS和峰值约7.71GB，可能重复计共享页，非物理内存唯一占用。

按图合计，L12 FP/FN 51/18；L9 45/11，救回10个原FN、丢失3个原TP、新增13 FP、移除19 FP。L9按candle、pcb1、capsule、carpet的FP/FN分别为12/5、24/2、2/4、7/0；例如pcb1救回6 FN、丢失0 TP，新增8 FP、移除5 FP。各类图像/像素指标和2,000次图像单位bootstrap见[完整结果](b2_attempt01/b2_image_evaluation.json)、[像素结果](b2_attempt01/b2_pixel_evaluation.json)、[配对变化](b2_attempt01/b2_paired_changes.csv)及[独立复核](b2_attempt01/independent_review.json)。复核重算所有逐图分类及bootstrap，像素部分为L12基线对照而非独立重新排序全部GT像素；未重跑encoder或1NN。结果是历史开发证据，不证明泛化或融合有效。

## Stage B3：固定等权融合与 Stage D 门

B3 完成并独立复核。固定两臂 L12+L9、L12+L6+L3：每类每层以20张正常cal全部原分辨率像素构造right-inclusive ECDF，逐像素等权融合并存float32，每臂同一20张cal独立定q95。较大图因像素数贡献更大；同一cal同时定义ECDF和阈值，非独立校准。融合image score是全分辨率top1%，L12原对照是native-grid top1%，因此图像比较包含读出差异。GT及历史test在B1/B2已暴露；B3先封存自身预测再评价不改变其开发集性质。

| 固定臂 | FP / FN（总计） | 原FN救回 | 原TP丢失 | 新增正常FP | 移除原FP | 四类macro Pixel AP |
|---|---:|---:|---:|---:|---:|---:|
| L12 | 51 / 18 | — | — | — | — | 40.49% |
| L12+L9 | 71 / 12 | 13 | 7 | 26 | 6 | 41.39% |
| L12+L6+L3 | 72 / 15 | 15 | 12 | 48 | 27 | 48.59% |

跨类代价明显：capsule FN由4升至11/15（两融合臂分别丢7/12个原TP）；candle FP由16升至32/37；pcb1 FN由8降至1/0但FP由21升至27。不可将较高macro Pixel AP写成无代价的检测改进。单seed、历史暴露、cal自复用及image读出混杂仍限制解释，未取得独立类别/采集组或seed确认；**Stage D 新架构门未满足，不设计新模块**。这不否定B1局部互补信号，但当前不能证明可重复的净收益。

评分wall 2500.51秒，输出约5.75GB；评价wall 462.52秒，采样父子RSS和峰值约7.57GB，可能重复计共享页且可能漏瞬时峰值。独立复核全部758条图像融合预测与8组bootstrap、封存链；每类抽1张正常test重算两臂逐元素一致。像素指标未独立重排全部GT像素，未重跑encoder或1NN。见[图像结果](b3_attempt01/b3_image_evaluation.json)、[像素结果](b3_attempt01/b3_pixel_evaluation.json)、[逐图变化](b3_attempt01/b3_paired_changes.csv)及[独立复核](b3_attempt01/independent_review.json)。

下一步仅为[独立确认设计与资格准备](../cross_layer_independent_confirmation_v1/README.md)：候选 AD 2 物理场景及项目曝光尚未证明，协议为 DRAFT，未读取候选 test/GT 或运行评分。

用户随后明确可继续使用已暴露数据；已启动 [原四类 seed 稳定性准备](../cross_layer_seed_stability_v1/README.md)，不称独立确认。
