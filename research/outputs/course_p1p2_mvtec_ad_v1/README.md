# P1/P2 第二基准：经典 MVTec AD

主流水线已于 **2026-10-25 04:38（北京时间）**完成。本轮已完成全量独立公式复算及30例模型视觉检查，结果可用于带边界的基线分析；**已按用户于2026-10-27修订的共享效率标准完成补测与基线收尾**。当前工作与待审PR只维护在 [TASKPLAN](../../../TASKPLAN.md)，本页为结果唯一入口。

## 已核验结果与收尾边界

执行源码固定为 `009a6ea9da76eb87e33f2f734d15f8bcd0c8c146`。[执行回执](execution_receipt.json)确认全部阶段正常退出；[汇总回执](evaluation_receipt.json)包含435个class-config、29个完整配置宏平均；[分数冻结](score_freeze.json)对应58,725条预测（50,025 test +8,700 calibration），复用1,725张唯一test图，不能把重复配置当作新增样本。原数值与模型视觉收尾的新增模型forward为0；2026-10-27共享效率补测完成7,890次图像forward，无训练。

[独立公式审核](result_audit/review.json)逐份校验并解码全部58,725份预测，重算全部图像阈值、AUROC/AP、FPR/recall及宏平均/三seed样本标准差。图像指标最大绝对差 `4.4408920985e-16`，汇总最大差 `5.5511151231e-16`。审核工具原13项数值/损坏输入测试再次通过；[测试日志](closeout/tool_tests.log)和[执行记录](closeout/launch.json)区分工具资格与真实数据验收。

[固定像素oracle](result_audit/pixel_oracle.json)的21组全部通过：3类×7配置，每组8图，共168个map实例、24张唯一图；比较精确排序/区域积分与原直方图算子，最大绝对差 `0.00006012669`，低于预先固定的 `.001`。这仅资格化固定数值子集，**不等于全15类像素指标全部做了精确排序重算**。审核采用另一套公式，由本执行者运行，不称为另一人的端到端复现。

以下均为15类等权宏平均、百分数；DINO为三个reference seeds的均值，完整K=1/2/4/8及标准差见[总表](tables/macro_mean_std.csv)，逐类见[全部配置](tables/per_class_all_configurations.csv)与[DINO逐类均值/标准差](tables/ad_per_class_mean_std.csv)。

| 方法与几何 | K | Image AUROC | Pixel AP | AUPRO@0.30 | FPR | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Template，common448 | 4 | 69.84 | 20.71 | 56.76 | 8.80 | 23.80 |
| Template，无配准，common448 | 4 | 68.41 | 18.18 | 53.69 | 8.78 | 24.14 |
| ConvAE，common448 | — | 69.83 | 21.65 | 64.07 | 12.14 | 39.23 |
| AnomalyCLIP，common448 | 0 | 91.29 | 34.18 | 85.21 | 4.08 | 67.12 |
| AnomalyCLIP，native518 | 0 | 91.55 | 34.54 | 85.22 | 1.01 | 65.68 |
| AnomalyDINO，common448 | 4 | 97.94 | 58.32 | 92.85 | 7.98 | 87.11 |
| AnomalyDINO，common448 | 8 | 98.17 | 58.39 | 93.10 | 8.06 | 89.34 |
| AnomalyDINO，native448 | 4 | 97.94 | 57.27 | 92.58 | 8.67 | 87.33 |
| AnomalyDINO，native448 | 8 | 98.24 | 57.42 | 92.84 | 8.27 | 89.17 |

观察限于本基线：DINO排序指标强于本轮其他基线，但较高AUROC不意味着固定阈值下没有漏检。common448/K4的screw、capsule、transistor三seed平均recall分别为51.26%、53.82%、58.33%；整体FPR约7.98%，不能把校准目标5%写成测试FPR保证。native448/K8的Image AUROC为98.24±0.29%，common448/K8的Pixel AP为58.39±0.24%；两种几何各有取舍，不只挑单一最好数值。该结果是第二基准覆盖，不是新方法有效或CVPR创新性证据。

## 错误案例与模型视觉检查

[全量错误索引](result_audit/fp_fn_index.csv)含9,382条图像—配置错误记录，涉及1,242张至少被一个配置误判的唯一测试图；不是9,382张不同图。图册按图像哈希选择不同图，先覆盖7配置的FP/FN，再覆盖全部15类，最后补至30例；属于事后解释样本，不用其比例估计总体错误率，也不据此选超参数。

已实际查看6页全部30例（8 FP、22 FN），[逐例视觉记录](closeout/visual_review.json)已完成；这是模型视觉检查，human_review=false。原始[渲染回执](closeout/gallery/receipt.json)保持生成时的pending状态，后续视觉检查由独立回执承接。

[第1页 M01–05](closeout/gallery/cases_1.png) · [第2页 M06–10](closeout/gallery/cases_2.png) · [第3页 M11–15](closeout/gallery/cases_3.png) · [第4页 M16–20](closeout/gallery/cases_4.png) · [第5页 M21–25](closeout/gallery/cases_5.png) · [第6页 M26–30](closeout/gallery/cases_6.png)

可见的不同问题包括：M01/M03正常皮革纹理误报，M18正常晶体管的板边热点，M08胶囊小印字缺陷附近已有响应但未过阈值，以及M14/M26/M29已有局部响应却只覆盖约5.19%/0.46%/19.24%的GT。22个选中FN中有19个二值mask为空。这些例子区分连续热图、图像判断和固定像素决策；热图逐图自动缩放，亮色本身不表示过阈值。单次图像观察不能确定是参考匹配、表征还是决策规则导致错误，未做因果干预或参数调整。

图册使用MVTec AD原图、GT及冻结预测；原图/GT哈希和图像身份在生成时复核，沿用下文数据来源与许可。

## 效率评价与协议修订

[历史成本表](closeout/historical_cost_components.csv)已逐份核对50,025条test预测元数据，覆盖435组；[成本回执](closeout/historical_cost_receipt.json)保留各阶段秒数、显存峰值及memory-bank信息。这些来自原共享流水线，DINO的encoder/参考距离曾跨K和seed摊销，显存峰值包含驻留参考并集，**不能相加包装为独占端到端延迟**。

2026-10-26的历史[资源检查](closeout/efficiency_availability.json)发现其他用户进程PID1100978；新隔离测时工具的[CPU preflight](closeout/efficiency_preflight/preflight.json)也在加载模型前返回阻塞。没有停止他人进程，没有执行额外GPUforward。固定[补测方案](closeout/efficiency_preflight/plan.json)为15类、seed17、13配置/类、每组8个等距官方test ID与2个warm-up，共1,560次测量/390次warm-up；图像forward上限5,250（含正常参考），45分钟、6GiB allocated上限。每个query必须同时通过冻结score与map的`2e-5`数值一致性检查；准备完毕不代表GPU算子资格或效率测量已通过。

2026-10-26原[收尾回执](closeout/receipt.json)明确 `full_closeout_complete=false`：数值与模型视觉材料已完成，独占效率仍为外部阻塞项，人工验收、课程/论文提交另计。以下保留原独占方案的复现方式，独占测量现为可选，不再阻塞共享标准下的收尾；若选择运行独占版本，仍须无其他GPU计算进程：

```bash
python scripts/mvtec_ad/benchmark_isolated.py --root <frozen_MVTec_root> --out <fresh_preflight_dir>
# --run 是显式执行开关；先满足资源/来源条件并检查已冻结方案。
python scripts/mvtec_ad/benchmark_isolated.py --root <frozen_MVTec_root> --out <fresh_measurement_dir> --run
```

2026-10-27用户明确将收尾效率条件改为 **shared**。[共享协议修订](closeout/shared_efficiency/protocol.json)在运行前冻结：保留相同15类/195组/seed17和8个等距test ID，每组2次warm-up后顺序测3遍，共4,680次计时、390次warm-up，7,890次图像forward上限，45分钟及6GiB allocated上限。原始模型、阈值、参考、热图与`2e-5`数值门槛不变；每2秒及每组前后记录并发进程/显卡资源。原独占方案、阻塞回执和上述历史记录原样保留，独占测试仍为NOT_RUN，不作为新收尾条件。

[共享启动回执](closeout/shared_efficiency/launch.json)与[来源preflight](closeout/shared_efficiency/preflight.json)记录实际执行，317份来源/权重绑定检查通过。[完成回执](closeout/shared_efficiency/execution.json)确认195/195组、4,680次计时和390次warm-up完成，共7,890次forward，用时1,202.98秒（20.05分钟）。[共享结果审核](closeout/shared_efficiency/audit.json)通过：全部计时记录score/map最大误差均为0，二值mask差异0；独立重读1,560份冻结metadata/map对及4,680条评分，哈希匹配，三遍分数最大差0。warm-up也受相同运行时门槛保护。

| 配置（全部为shared） | 平均端到端 ms/图 | pooled p95 ms | 峰值 allocated GiB | 最大bank MiB |
|---|---:|---:|---:|---:|
| `template_common448` | 109.73 | 226.86 | 0.000 | 9.19 |
| `template_noalign_common448` | 67.26 | 82.69 | 0.000 | 9.19 |
| `ae_common448` | 69.39 | 118.06 | 0.010 | 0.00 |
| `ad_common448_k1_s17` | 86.89 | 104.06 | 0.121 | 12.00 |
| `ad_common448_k2_s17` | 90.48 | 112.72 | 0.146 | 24.00 |
| `ad_common448_k4_s17` | 93.05 | 165.33 | 0.201 | 48.00 |
| `ad_common448_k8_s17` | 92.24 | 107.94 | 0.310 | 96.00 |
| `ad_native_ad448_k1_s17` | 141.72 | 168.69 | 0.122 | 12.00 |
| `ad_native_ad448_k2_s17` | 137.29 | 169.38 | 0.147 | 24.00 |
| `ad_native_ad448_k4_s17` | 142.89 | 171.44 | 0.202 | 48.00 |
| `ad_native_ad448_k8_s17` | 143.05 | 177.31 | 0.311 | 96.00 |
| `ac_common448` | 170.12 | 229.92 | 1.844 | 0.00 |
| `ac_native_ac518` | 217.73 | 232.76 | 2.003 | 0.00 |

[完整成本总表](closeout/shared_efficiency/summary.csv)另列特征/重建、评分kernel、完整scoring/map、配准时间、bank构建及模型加载；[逐类表](closeout/shared_efficiency/per_class.csv)包含每组的三遍均值范围与样本SD。端到端时间从解码/预处理到score/map，含同步；不含模型加载、bank构建和冻结结果校验。模型加载和bank构建为单次观测，bank构建主机wall-time在末尾GPU归一化dispatch后截取，参考encoder时间另有同步计量。显存为本进程PyTorch峰值allocated，包含模型/当前bank，排除CUDA context与其他进程；CPU模板的0不表示服务器总显存为0。

[583次资源快照](closeout/shared_efficiency/resources.jsonl.gz)记录了常驻服务及两项同期自有GPU作业；观察到GPU利用率0–100%。三遍重复衡量同一小样本的测时波动，不扩大独立样本数。方法按阶段顺序测量，背景负载随时间变化，因此这些成本是本次共享条件下的描述性结果，不据此给严格硬件加速比。[压缩原始记录与保护哈希](closeout/shared_efficiency/evidence_manifest.json)可核对，解压后与远端原JSON逐字节相同。

[修订后的收尾回执](closeout/receipt_shared.json)确认基线收尾通过；原[收尾回执](closeout/receipt.json)、独占方案/阻塞记录、历史成本与冻结结果全部保持原字节。独占测量仍NOT_RUN，按用户新标准不再是必需门槛。此处为工程/数值和模型视觉验收，不冒充独立人工验收、方法创新或已提交课程/论文；报告和Overleaf未修改。

```bash
python scripts/mvtec_ad/benchmark_shared.py --root <frozen_MVTec_root> \
  --protocol research/outputs/course_p1p2_mvtec_ad_v1/closeout/shared_efficiency/protocol.json \
  --out <fresh_shared_measurement_dir> --run
python scripts/mvtec_ad/summarize_efficiency.py --source <shared_measurement_dir> \
  --protocol research/outputs/course_p1p2_mvtec_ad_v1/closeout/shared_efficiency/protocol.json \
  --out <audit_dir> --frozen-root <frozen_MVTec_root> \
  --expected-freeze-sha a927de8e59fed1616782834c7146373aea267beff7be1aa09ab2126807674bac
```

源码SHA由冻结协议绑定；benchmark复现使用启动回执固定提交，审核脚本版本由证据manifest绑定。

## 范围与比较边界

使用经典 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 全部 15 类、官方 train/test 和像素 mask。官方训练均为正常图，3,629 张；测试正常 467 张、异常 1,258 张；[计数来源为原论文 Table 1](https://link.springer.com/article/10.1007/s11263-020-01400-4/tables/1)。许可为 CC BY-NC-SA 4.0。MVTec AD 2 保持独立准备范围。

沿用 P1 配准/差分（含不配准对照）与正常 ConvAE；P2 为 AnomalyDINO K=1/2/4/8 × seeds=17/29/43，以及 AnomalyCLIP。共同 448 几何与作者 native 几何分开报告。共 29 配置/类、435 class-configurations、58,725 条 calibration/test 预测。完整机器配置见[执行协议](../../course/mvtec_ad_baselines/protocol.json)。

VisA 已有结果与 MVTec 的第二基准结果能检验方法排序和失败模式是否跨类别/数据集重复，但不会自动证明方法创新或独立泛化；两个基准的目标正常图预算不同，AnomalyCLIP 也使用相反来源的官方 prompt checkpoints。不能把这轮写成单一 checkpoint 的跨域迁移。未来 P3 仍需先冻结方法、超参数与对照，并另行记录开发/确认用途。

## 数据与正常图预算

[数据协议](../../course/mvtec_ad_v1/protocol.json)固定每类从官方 train/good 留出 20 calibration、10 AE validation，其余为 fit；全部类别使用同一规则。最小类别 toothbrush 有 60 张 train/good，因此剩余 30 张 fit，可以容纳最大 K=8。不能复用 VisA 的 100 calibration +64 validation 配额，也不能借用正常测试图。

分区与 reference 顺序由固定 seed、类别及相对路径散列决定，具体序列化由版本化 preparer 固定。三个 reference seeds 的 K8 集合必须不同，各 seed 内 K1⊂K2⊂K4⊂K8；references 只从 fit 选。总计 fit 3,179、validation 150、calibration 300。

图像与定位阈值都只用 calibration normals。α=.05、n=20 时 order statistic 为 ceil(21×.95)=20，以严格 `score > max(calibration)` 判异常。分辨率为 1/21≈4.76%；报告测试 FPR 及 Wilson 区间，不声称能可靠设定 1% FPR。AE checkpoint 仅用 10 张 held-out normal validation 的 MSE 选择。

数据准备器安全解包、核对官方计数和 mask、记录 encoded/decoded SHA256，并检查角色泄漏。完整性自检 `PASS` 与独立 review `VERIFIED` 分开；执行协议须同时绑定 manifest 和独立 review 的实际 SHA256，未绑定时拒绝正式运行。官方归档若触发重复图等异常，保留失败记录并检查来源，不删图或重抽来通过检查。

## 作者实现与权重来源

AnomalyDINO 使用固定源码版本和 DINOv2 ViT-S/14；遵循作者 MVTec `agnostic` 的类别 query-mask 策略：仅 capsule、hazelnut、pill、screw、toothbrush 开启，其余十类关闭，全部类均八角度参考增强。common/native 使用同一 mask policy，几何差异单独披露。[作者固定源码](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/utils.py#L97-L118)。

AnomalyCLIP 必须使用作者 `9_12_4_multiscale/epoch_15.pth`，SHA256 `94ce202da3e6486a864b904fdfed5057de75846c5834e446fd1d2fe7f97acb44`：它由 VisA 辅助数据训练，用于 MVTec。VisA 实验现有 `9_12_4_multiscale_visa` 权重由 MVTec 辅助数据训练，不能拿来作为目标零样本 MVTec 对照。辅助训练含相反数据集的异常图和 mask；“target zero-shot”不表示没有辅助异常监督。[作者 train.sh](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/train.sh)、[test.sh](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.sh)。

## 获取与运行

官方申请表已于 2026-10-25 提交并成功进入[官方下载页](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)。表单个人信息不写入仓库。官网归档链接经重定向返回 404，因此允许从可校验公开副本获取原始归档；仅元数据相符不代表字节校验已通过。

原始归档预期 5,264,982,680 bytes，SHA256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`。哈希来自 [Anomalib 固定源码](https://github.com/open-edge-platform/anomalib/blob/dac2a62544d17f5cfef8152dc40f4ccafdc01df6/src/anomalib/data/datamodules/image/mvtecad.py)，源码文件 SHA256 `7c6fae68eb588a7d554065a93b3d4ba29fc3ef75d08c2371c81a67ca573f6a42`。[公开归档副本固定 revision](https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/tree/eb692b36147a3b3f12c561b879a062104c1f20b8) 的 LFS SHA256/size 与之相符；最终以完整下载后的本地 SHA256 为准。

```bash
python scripts/mvtec_ad/prepare_dataset.py \
  --archive data/mvtec_ad/downloads/mvtec_anomaly_detection.tar.xz \
  --data-root data/mvtec_ad/raw \
  --out research/course/mvtec_ad_v1/audit_run \
  --protocol research/course/mvtec_ad_v1/protocol.json
```

模型执行前先 CPU tests/preflight、独立数据复核、权重/源码校验和 normal-only parity。运行绑定固定 commit，使用独立 `runs/course_p1p2_mvtec_ad_v1/`，不改写 VisA 结果。共享 GPU 时保留并发 PID/归属，耗时标为 shared，不作为 isolated 效率证据。模型阶段预算上限 4 小时、单进程 allocated GPU memory 上限 6 GiB；CPU 指标阶段另计。失败即保留回执并停止，不自动扩大矩阵或调参重试。

实际归档已在本地与实验服务器分别通过完整 SHA256；[获取回执](../../course/mvtec_ad_v1/acquisition.json)保留固定来源。准备器[原始审计](../../course/mvtec_ad_v1/audit_run/audit.json)通过；独立代码随后重新核对完整 archive 的 6,644 个 payload、全部 raw 文件 SHA256、6,612 个 PNG 解码及 180 组有序 references，结果见[独立审核](../../course/mvtec_ad_v1/independent_review.json)和[接受回执](../../course/mvtec_ad_v1/review_receipt.json)。其中 1,213 张原图为灰度、4,141 张为 RGB，模型统一 RGB 转换；未发现 encoded/decoded exact duplicates。源组/近重复和 foundation pretraining overlap 仍未获独立认证。

数据审核脚本和原始 manifest 副本保留为机器可追溯材料；正式 runner 读取的[接受 manifest](../../course/mvtec_ad_v1/manifest.json)与审核原件字节完全相同。本地与服务器均通过 15 项数据测试、37 项 runner 测试；6 组 synthetic metric/provenance 自检见[CPU 回执](cpu_preparation_receipt.json)。准备阶段缺数据时的[拒绝执行回执](preflight_missing_data.json)保留，不能将其历史状态当作当前状态。

```bash
python scripts/mvtec_ad/run_pipeline.py --preflight --output /tmp/mvtec_preflight.json
python scripts/mvtec_ad/run_pipeline.py
```

第二条命令仅在已绑定且授权的协议中运行；会串行执行 RGB 缓存、四个 normal-only parity 阶段、P1/P2 全矩阵、评分冻结与 CPU 评价。启动需要至少 100 GiB 可用磁盘，运行中低于 20 GiB 则停止自有子进程。最终还需独立审核全部图像组，以及预先固定的 bottle/carpet/toothbrush ×7 配置 ×8 张测试图的像素指标子集，选择规则已在协议中于任何模型 forward 前冻结。

## 验收与结果

完成标准是 435 个 class-config 与 58,725 条预测齐全，嵌套 references/缓存身份正确，全部图像与定位指标完成，并独立检查阈值、代表性 FP/FN 和作者算子一致性。只在实际回执存在后添加成绩；不能用计划数量填充完成数量。

[独立结果审核脚本](../../../scripts/mvtec_ad/review_results.py)对全部预测的身份/数组做一次流式核验，独立重算 n=20 阈值、tied-score 图像指标、macro 和三 seed sample SD，并输出 FP/FN 索引。固定 21×8 像素子集以 exact 排序/region oracle 对照 histogram kernel，容差 .001 于正式结果访问前固定，失败不换样本。脚本在本地和正式服务器各通过 13 项 synthetic tests，并经另一 agent 复核，见历史[工具资格回执](result_audit_tool_receipt.json)；本轮真实结果审核通过的证据另见[实际审核回执](result_audit/review.json)。

```bash
python scripts/mvtec_ad/review_results.py --root . \
  --out research/outputs/course_p1p2_mvtec_ad_v1/result_audit
```

仅在主流水线结束、全部分数冻结和评价齐全后执行。原实验源码保持 `009a6ea`，本轮结果审核工具从独立路径执行，未改变模型源码身份；上述审核已完成，不需重复运行。
