# 深层特征跨位置／严格同格缓存对照

**已完成：相同深层特征下，硬同格候选限制明显损害本轮总体检测。数值与身份独立审计通过；评价进程有已确认的CPU线程配置偏离，不能标为资源协议完全合规。** 原ContextMixture仍为NO_GO，不据此推进第二阶段或全量，也不重跑原实验。当前状态只看[TASKPLAN](../../../TASKPLAN.md)。

用户2026-11-08授权核对等价历史、复用缓存并补缺项。仅原candle/pcb1（VisA）、capsule/carpet（经典MVTec AD）K4seed0，**全部251张正常test＋128张原预选异常**；另80cal、16个正常reference来源，8旋转后128个reference特征视图。全部历史暴露；异常沿用每类排序前32，有类型偏差，不是独立确认、鲁棒性或27类全benchmark。

## 历史与实际复用

[历史去重](history_reuse.json)与[B历史复核](b_history_review.json)没有在已查索引、相关协议/脚本与Git主题中找到严格等价结果；不声称穷尽远端/未合并历史。旧[spatial_reference_screen](../spatial_reference_screen_v1/README.md)是identity K4、归一化邻域半径.125，旧cohort/seed/校准及patch-grid AP；原NO_GO保留。覆盖聚合、位置尾部校正、raw/stem同格也不是当前控制。

复用原attempt03的全部587份whole深层特征（128reference视图＋80cal＋379test）、官方native和W-map图像分数/阈值，以及ContextMixture阶段精确计算的同名单跨位置像素指标。**不是重新编码、重新训练、重跑官方全量或引用论文分数。** [目录SHA](cache_inventory.json)绑定当前特征字节、grid、角色与input hash；这些缓存原先未全部在提取时独立seal，本次来源还依赖原producer记录、上轮逐图fresh whole一致性及本次normal CPU probe，不以文件名代替来源证据。

## 冻结干预

[协议](protocol.json)SHA `08d50021`；[源码](../../../scripts/context_mixture/deep_position.py)SHA `37698a65`，冻结提交`2a8c59c`；[缓存目录](cache_inventory.json)SHA `3ae33ed1`。原参考/cal/test名单、所有角色预算及旧ContextMixture原字节保持。

- 相同最终DINO whole patch特征，FAISS FP32逐token L2归一化；距离为half squared L2。同格直接FP64差分，跨位置CPU FAISS FP32，与独立FP64 oracle固定2e-5资格。
- Cross在全部32×Gh×Gw参考tokens中NN；Same仅在32个source-angle的同一个patch索引p中NN，无偏移、配准、context prior、posterior或区域混合。参考不作keep过滤；query沿用同一个官方PCA keep，379张逐图与旧keep完全相同。相同尺寸和网格不保证物理对应。
- 每patch参考候选实际从32768–41984个缩到32个；**范围与候选数一起改变**。这个对照能检验限制候选的效果，不能单独拆物理配准和候选数。
- 主对照Cross_native／Same_native都用原patch-grid top1%；读出控制Cross_rendered／Same_rendered都用相同原图map top1%。两种匹配共用grid-to-original cv2 INTER_LINEAR＋Gaussian sigma4地图，包含keep外零值。每臂只用同20cal的linear q95、score>tau；不扫参、不把cal入bank或看test调阈值。

[A7项CPU](cpu_qualification.json)、B独立5项toy与[最终预审](b_pre_run_review.json)通过后才启动。[normal资格](execution/attempt01/qualification.json)四类各first2cal共8pair，CPU全库NN的native/rendered分数与官方封存值最大误差0；每pair8个固定kept格的FP64全bank距离oracle最大误差3.18e-7。全部四类资格先于任何新test评分。所有459query另外各16个固定kept格验证全库距离≤同格距离＋2e-5，所有587特征SHA首尾一致。

## 完整结果

[score seal](execution/attempt01/score_seal.json)在新GT评价前冻结459条cal/test分数、图索引、各阈值及输入；[evaluation seal](execution/attempt01/evaluation_seal.json)绑定[完整评价](execution/attempt01/evaluation.json)。所有正常图及其全零mask进入图像与原尺寸精确像素评价，不裁背景、不分箱、不逐测试图归一化。FP/FN是总张数，其余列四类等权macro百分数。

| 方法 | FP /251正常 | FN /128异常 | Image AUROC % | Pixel AP % | Pixel AUROC % |
|---|---:|---:|---:|---:|---:|
| Cross_native | 51 | 18 | 91.69 | 40.49 | 99.00 |
| Same_native | 43 | 63 | 84.80 | 31.65 | 97.74 |
| Cross_rendered | 54 | 14 | 92.97 | 40.49 | 99.00 |
| Same_rendered | 49 | 57 | 86.08 | 31.65 | 97.74 |

Cross两臂物理地图相同，Same两臂物理地图也相同；仅图像读出和相应正常阈值不同，因此各自像素指标相同。Cross像素指标复用匹配旧exact seal，Same按每类一次完整排序计算，**不是给两个相同地图重复计算或用旧近似像素值代替**。

主对照Recall85.94%→50.78%，Pixel AP下降8.84pp，Image AUROC下降6.89pp。43FP少于51FP不构成无损收益：相对Cross_native救7／丢52，新增27FP／移除35FP，净增加45FN。相同rendered读出救4／丢47，新增30FP／移除35FP，净增加43FN。原图读出没有消除限制候选的损失。

[配对bootstrap](execution/attempt01/image_bootstrap.json)2000次、seed20261108，按类别/标签对source image成对重采样，仅条件于固定reference/cal。native的FN差95%区间[35,55]，FP差[-23,7]；rendered的FN差[34,53]、FP差[-20,11]。不包含reference/cal不确定性，不给Pixel显著性或未暴露泛化结论。

## 类别差异、正常图与校准

主native读出，表中FP/FN为该类全部正常＋32异常：

| 类别 | Cross FP/FN | Same FP/FN | Pixel AP % |
|---|---:|---:|---:|
| candle | 16/6 | 0/29 | 22.47 → 15.86 |
| pcb1 | 21/8 | 36/7 | 17.84 → 0.52 |
| capsule | 5/4 | 0/27 | 38.95 → 26.10 |
| carpet | 9/0 | 7/0 | 82.71 → 84.14 |

- candle/capsule各净增加23FN、正常FP降到0；不能把少报警等同于学会区分正常热点。pcb1主对照全部27个新增FP均在该类，尽管其FN净少1，Pixel AP从17.84%降到0.52%，是图像判定与缺陷证据脱节的明显反例。
- carpet全部32异常仍检出，Pixel AP82.71%→84.14%、FP9→7。**位置限制并非对每类都坏**，不能把此开发窗口写成所有位置方法无效。
- Same异常全局峰在GT内55/128，Cross为74/128；pcb1从10/32变成0/32，carpet则28/32→31/32。缺陷响应排序也变化，不能把所有损失归为阈值或单纯汇总。
- [封存分数诊断](score_diagnosis.json)显示candle/capsule正常q95分别上升2.78倍/2.65倍，而异常分数Same/Cross中位数仅1.87倍/1.67倍。所有分数同向升高，不代表相对正常上尾的分离增益；这是现有规则下的校准后果描述，不是调低τ的依据。三类Image AUROC亦下降，不能只靠改τ修复排序。

## 救回是否真由缺陷支持

[全部配对](execution/attempt01/paired_changes.json)：native7次、rendered4次图像救回，**两者并集7张；7张均无GT全局峰支持**。native4次、rendered1次top1%完全不碰GT；无GT不自动等于背景。

[A封存后AI审图](visual_review.json)审阅全部7张独立救回＋各类首个native lost/newFP/removedFP，总15例（5正常、10异常），非人工标注、非随机代表样本。7张救回主峰外观均为非GT的物体结构：capsule/crack/002是logo，pcb1/002、004、011、027是传感器环/网面，006在R字板面，025在板边/环附近；没有观察到纯背景内部主峰。不能把这7张列作“真实缺陷峰补检”，但保留其原图像TP和FP/FN统计，不改指标定义。新增27个正常FP仅选阅了首个，不能把所有27张统一归因同一种语义热点。

[图册索引](execution/visuals/manifest.json)及4页全部已AI审阅：[胶囊/纹理](execution/visuals/page_000.jpg)、[蜡烛/PCB](execution/visuals/page_001.jpg)、[PCB救回](execution/visuals/page_002.jpg)、[PCB救回及正常图](execution/visuals/page_003.jpg)。显示按每方法p99.9独立色阶，只用于可视化，不改变分数。旧ContextMixture地图只提供上下文，其表示/距离/grid/区域混合与读出不同，不构成单因素比较；本轮两个新深层臂都没有KL项。

## 能定位什么、不能定位什么

**支持：** 在相同深层特征及匹配读出下，严格同格候选限制足以造成这轮明显退化；恢复深层特征后仍有63FN，所以此前崩塌不能只归咎raw/stem或KL。正常候选覆盖被过度收窄，是下一版必须避免的设计风险，当前不宜整体替换官方跨位置正常解释能力。

**保留边界：** 深层同格Pixel AP31.65%仍远高于旧ContextMixture5.17%，说明两者的完整证据分支差异也重要；但它还混有归一化距离、grid分辨率、逐格NN与区域Gibbs差异，不能算出特征或位置各占多少，更不能证明真实物理配准就是唯一主因。本轮没有新增low-level跨位置、深层区域Gibbs、随机等量32候选或正常图重拟合，不以未做的因果分离作结论。没有新方法GO，旧ContextMixture NO_GO不变。

## 独立复核、资源偏离与复现

[B原始审计](b_result_audit.json)、[分列结论](b_result_review.json)状态`NUMERICAL_IDENTITY_PASS_WITH_EXECUTION_RESOURCE_DEVIATION`。587feature／475RGB／128mask SHA首尾、459条角色/最小值/索引/keep/分数/16阈值、1516个test判断、GT诊断、配对及2000bootstrap均核；459×固定8kept格×32模式FP64 oracle误差0，**不是每query全部格的独立距离重算**。四组固定两图（共8图）像素估计器与sklearn核对通过，**未独立重复四类全像素排序**。全部四臂判断距τ都>2e-5。B审计113.30秒，独立/tmp，0模型/GPU。

[run回执](execution/attempt01/run_receipt.json)内部评分153.33秒；[外层workflow](execution/workflow_receipt.json)run158.45秒、evaluate191.17秒，总349.62秒（进程开销口径）。外层GNU timeout KILL7200秒覆盖两个进程，均return0。0新encoder／权重读取／训练／GPU，未运行StageB/full。producer峰值RSS约1.26GiB，仅评分进程，评价峰值未持久化；不把它报作整个流程峰值。baseline复用缓存，整个耗时含资格、存储和exact评价，不能用来宣称部署速度优势。

**执行疏漏如实保留：** 协议CPU6线程，scorer显式OpenCV1，OMP/BLAS配置6；独立evaluate进程漏设OpenCV上限，同venv/ENV冷进程默认12/pthreads，未充分保证6线程上限。[资源实查](resource_review.json)和[偏离回执](execution_deviation.json)单列，不声称测到了历史同时活跃12线程，也不声称本轮完全符合6线程配置。主FP/FN来自此前OpenCV1评分seal；B用OpenCV1重放分数和GT诊断一致。协议、冻结源码、分数/阈值不回写，不为补资源记录而重跑实验。后续复用评价入口应显式设OpenCV线程并另记执行身份。

远端run：`kliang-server:/data/disk1/home/kgliang033/runs/deep_position_control_stageA_v1_20261108/attempt01`；冻结源码`projects/deep-position-control-src-20261108`。所有587原始特征与新459份32-mode距离/网格留远端，不入Git；metadata/seals/日志/图册归档本入口。独立postprocess源`projects/deep-position-control-postprocess-20261108/visualize.py`按manifest SHA保留，不改冻结计算源。任务分支普通push，不合并dev/main，不改报告或启动后续阶段。
