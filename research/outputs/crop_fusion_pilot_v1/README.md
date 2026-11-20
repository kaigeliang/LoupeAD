# 裁块融合：官方资格、缓存资格与四类小试

[VisA 专项响应与阈值复审](#visa-专项正常响应与阈值复审)已完成。B 的现有证据支持误报机制诊断，暂不晋级为 Main Conference 方法主线。

当前执行入口。完整设计仍为 `research/course/crop_fusion_v2`，冻结文件未改；本次用户只授权资格检查后的小试。

- 四类：VisA candle/pcb1、MVTec capsule/carpet；K4、seed0、clean，251全部正常测试图＋128异常（每类路径排序前32），80cal、16参考来源，0训练/额外拟合。
- 异常子集按路径取样可能偏向部分缺陷类型；历史测试已暴露。两类均值仅称各数据集的小试均值，不称12/15类成绩、鲁棒性或独立确认。
- 直接官方runner在27类first2cal×K1/K4做fresh双路径资格；keep严格相同，输入相同，特征/距离/分数/原尺寸热图2e-5门。MVTec2090候选逐视图核哈希/输入/来源；额外28正常视图probe，不用于拟合，grid因缺旋转正常probe预先拒用。
- 六臂：Template、AD_official、CropFusion_K、W_map_top1、HiCrop_only、LoFusion_K。官方分数保持native patch top1%；裁块和读出消融使用全尺寸热图top1%。每臂同20cal独立q95；测试图不选参数。
- 上限8000编码视图、总workflow7200秒、24GiB GPU/64GiB RAM/60GiB新磁盘、6CPU线程；资格2376＋probe28＋pilot5283＝7687上界，合格缓存仅可减少实际前向。共享GPU不做独占效率结论。AUPRO与正式效率矩阵不在此小试中运行。

实现入口：`scripts/crop_fusion/run.py` 先资格、再cache审计、通过才pilot并封存；`evaluate.py` 只评价封存结果，正常图用零GT，原分辨率pixelAUROC/AP含全部正常像素，固定hist+双精度/精确子集资格。`test_contract.py` CPU回归覆盖坐标/重叠、mask投影、官方读出分母、距离单位、模板几何、像素ties/正常标签。

A实现执行；B独立只读预审/结果复核，不修改A工作树。任务分支push不等于合并，报告保持不变。计算与独立审核已完成，状态COMPLETE_VERIFIED / ORIGINAL_FIXED_GATE_NOT_MET。379张test（251正常＋128异常）和80cal全部处理，原尺寸像素评价资格通过，11页变化图册生成；未进行全量扩展。

以下原小试读数已经B独立结果审计核对：

| 方法 | 正常误报FP /251 | 异常漏检FN /128 |
|---|---:|---:|
| Template |49|89|
| AD_official |51|18|
| CropFusion_K |71|7|
| W_map_top1 |54|14|
| HiCrop_only |77|11|
| LoFusion_K |53|10|

裁块主候选少11次漏检但多20次误报，当前读数未满足“不增误报”的目标。B独立结果审计PASS（24559项、475原始RGB＋128mask末尾SHA、全部24阈值/2274预测/379map/像素指标/100配对变化一致）；A已审11页41变化观察含全部24新增正常FP。原“少FN且不增FP”门仍失败，不据此调参或扩大实验。运行回执累计记账7565前向上界（含保守1次）、123旧缓存复用，墙钟4748.26秒（含正常资格、暂停修复等），GPU allocated峰值890845696字节，0训练。机器结果见evidence/evaluation.json、run_receipt.json及postprocess_receipt.json；大数组与完整图册在远端原目录保留。

执行中发现并保留两次技术停止：attempt01为无.git的vendored目录误读外层commit，在模型前停止；attempt02在第4张正常cal、0test时因局部CPU检索约60秒/图主动停止。执行修订 `execution_amendment.json` 仅把Hi/Lo全库精确L2转GPU FP32（TF32禁用），whole官方CPU FAISS保持；使用四类firstcal的32crop逐格CPU/GPU及8张组装图/分数误差2e-5门，全部通过才进test。321已有正常视图特征只读续用、未封存分数/阈值不复用。此前2725已完成前向加1可能在途中前向保守计入原8000上限，原7200秒墙钟继续计时（含编码暂停），不重置预算。此混合后端不能支持方法速度提升主张。

用户随后要求让已启动实验自行运行，停止聊天中的持续监控。单次 `scripts/crop_fusion/finish_run.py` 等待封存，依次调用冻结attempt03源码的评价器和图册生成器；不启动新实验、不重试失败、不重置原deadline。运行目录为 `kliang-server:/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03`。完成后看 `postprocess_receipt.json`；当时自动计算完成仍待A/B结果验收；后续已完成的复核与误报定位见本页。


## 新增误报定位与修复候选（CPU缓存分析）

本轮用户授权研究误报来源并准备修复。0新encoder/GPU/训练，原20cal只保留原q95用途，没有将cal或test加到bank。证据在 [诊断回执](fp_diagnosis/analysis_receipt.json)、[逐正常图分数归因](fp_diagnosis/numeric/normal_changes.json)、[校准分布及上尾身份](fp_diagnosis/numeric/summary.json)、[参考覆盖probe](fp_diagnosis/numeric/coverage_probe.json)、[A审图观察](fp_diagnosis/visual_observations.json)。

| 类别 | 官方→裁块 FP | 新FP / 移除FP | 主要观察 |
|---|---:|---:|---|
| candle |16→30|14 / 0|正常蜡面、烛芯和边缘响应；Hi相对Lo多9FP，校准上尾收缩贡献明显|
| pcb1 |21→24|6 / 3|正常板面、板边和引脚根部；Hi相对Lo多7FP|
| capsule |5→6|1 / 0|正常胶囊印字/表面；也丢失1个有GT峰值支持的真实裂纹|
| carpet |9→11|3 / 1|正常织纹与图像边缘；Hi相对Lo的新增3例分数实际升高|

**数值/实现错误未检出。** B核对官方keep/距离/热图/阈值、原尺寸几何、源身份及缓存。主候选新增FP与异常救回不涉及4e-5数值临界行；主候选另有pcb1/0363当前TN的margin -7.344e-6须标临界，不能作为稳健消警证据。审计技术通过不证明方法没有设计问题。

**热点与校准共同作用，不能只说高细节提高分数。** 对相同读出的W_map_top1，新FP23、移除6；其中9个新FP的融合分数不高于W_map分数，是阈值降得更多后报警。每方法按同20cal正确重算q95，不是误用另一臂阈值。candle正常0985：W分数0.131940＜阈值0.135728，融合分数降至0.123861，但融合阈值降至0.123613，变成FP。不能用跨臂换阈值的算术反事实当新合格检测器。

**校准上尾有明显单图杠杆。** Hi/Lo的q95分别为candle .123613/.128536、pcb1 .099744/.104171。两者都由同两张校准图的最高两分数决定（candle0001/0003，pcb10002/0009），95%权重落第二大值。相对Lo，Hi新增19FP、移除1；candle9例中8、pcb1的7例中5的Hi分数即使未超过Lo原阈值也已经超过Hi自己的阈值。这仅分解算术贡献，不能据test选择更高阈值。

**正常外观的参考覆盖也有限，但不是充分解释。** 在每张融合峰值的一个缓存局部token上，20/24新增FP可在20cal局部池找到比K4×8旋转参考池更近的正常邻居；12个固定顺序不变TN控制中也有10个如此。cal池token仅为参考池的5/8，但包含更多正常来源。该结果支持K4对正常外观覆盖有限，不能据此区分FP/TN，也不能证明把cal加bank就能无损修复。此probe不是完整bilinear/Gaussian/top1归因；校准图没有加入部署bank。

20cal的linear q95不保证新正常样本FPR为5%；官方自身已有16%/21%/21.7%/32.1%的类内FPR，有限样本波动和排序样本外推均可能参与，尚未证明物理拍摄分布漂移。历史303/272的局部收缩已失败，本轮不重启那条配方。

**修复候选已实现，尚未独立验证。** [decoupled.py](../../../scripts/crop_fusion/decoupled.py)固定用LoFusion_K分数及其原20cal q95决定图像报警，高细节CropFusion_K热图负责定位；不删热图边缘、不拟合新权重、不增加正常来源。8项CPU测试PASS、GPU测试1项跳过。旧缓存组合 [回放](fp_diagnosis/replay.json) 为53FP/10FN，像素图和其指标逐字沿用高细节map：比原裁块少18FP、多3FN；比官方仍多2FP、少8FN。它是看过小试结果后提出的工程候选，不是原创贡献、独立确认或已解决误报的证明，不能替换原主候选的结论。

## VisA 专项正常响应与阈值复审

### 同量纲小试：新误报的四格分解

仅使用 VisA candle/pcb1 历史测试，每类 100 正常、路径排序前 32 异常，K4 seed 0，各 20 张正常校准。Whole 为同全分辨率 top1% 读出的 `W_map_top1`，Hi/Lo 为 `CropFusion_K`/`LoFusion_K`。三臂地图使用共享的近邻距离单位，Hi/Lo 同几何和融合规则，各用自己的参考视图特征与原线性 q95。复算 q95 和全部 792 项图像判断一致。分析合同在 `2e9fd9f6` 冻结。

定义旧/新图像分数 S0/S1，旧/新阈值 T0/T1。新增 FP 满足 S0≤T0 且 S1>T1。下表将这些翻转按 S1>T0 与 S0>T1 的真假做互斥分解，交叉工作点只供诊断。分数未升与前四格重叠，不能相加。

| 对照 | 新增 / 移除 FP | 仅换分数足够 | 仅换阈值足够 | 两种单换均足够 | 必须两项同换 | 其中分数未升 | 救回 / 丢失原 TP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Whole → Hi | 17 / 6 | 0 | 9 | 2 | 6 | 5 | 4 / 0 |
| Whole → Lo | 5 / 10 | 0 | 0 | 2 | 3 | 0 | 3 / 1 |
| Lo → Hi | 16 / 0 | 0 | 9 | 3 | 4 | 3 | 2 / 0 |

Whole→Hi 的 17 个新增 FP 中，11 个旧分数已超过新阈值，15 个在旧阈值下即使用 Hi 分数也不会报警，5 个连图像分数都未升高。以固定旧阈值作反事实，2 个可由新分数单独触发，其中 2 个也可由阈值单独触发。六个翻转需要两项一起变化。两类合计 Whole、Lo、Hi 的 FP/FN 分别为 43/6、38/4、54/2。

### 同位置正常响应与热点重排

逐个核验 200 张正常图的 sealed NPZ，使用各臂最高 1% 像素的坐标，分别在两张地图上读取同一批坐标。对旧热点集合 R0，图像分数变化严格等于 R0 上均值变化加上候选图重新选 top1% 的分数增量。对新热点集合 R1，图像分数变化等于 R1 上均值变化减去基线用 R1 代替 R0 的分数损失。两种恒等式全部逐图通过。top1% 区域随比较臂而定，新热点统计存在选择效应，未做纹理、边缘或物体部位的人工标签。

| 对照 | 新增 FP 中旧热点上升 | 新增 FP 中新热点上升 | 稳定 TN 中旧热点上升 | 稳定 TN 中新热点上升 | 旧热点固定后仍超过新阈值 |
|---|---:|---:|---:|---:|---:|
| Whole → Hi | 5/17 | 16/17 | 6/140 | 110/140 | 2/17 |
| Whole → Lo | 1/5 | 5/5 | 12/152 | 118/152 | 1/5 |
| Lo → Hi | 8/16 | 14/16 | 24/146 | 96/146 | 9/16 |

Whole→Hi 新增 FP 的旧热点响应差中位数 −0.00567，新热点差 +0.01273；稳定 TN 对应 −0.01110 和 +0.00547。新增 FP 中有 4 张图在 Hi 热点坐标的响应上升，但全图 top1% 分数反而下降或持平。即使采用 Hi 的新阈值，冻结 Whole 热点坐标后，17 个新增报警中仅 2 个还能触发。这里能识别同位置响应和读出重排的算术作用，无法为物理纹理、边缘、参考覆盖或阈值各自分配一个相加为 100% 的因果比例。

### 旧六类：阈值不动，分数依然能触发误报

另复算旧 VisA 六类 K4 seed17/29/43，360 张唯一正常原图、每条件 1,080 次重复判断。三臂各自采用 normal-fit 的独立 median/IQR 标准化与 max(top, peak) 读出，沿用 50 张 clean normal-threshold 的 rank49。旧六类用于同臂 clean→扰动，跨臂交换标准化阈值不具同量纲解释。216 个 class×seed×condition×arm 工作点与原账本一致。

| 条件 | Whole 新增 / 移除 | Lo 新增 / 移除 | Hi 新增 / 移除 |
|---|---:|---:|---:|
| 变暗 | 7 / 12 | 7 / 12 | 5 / 5 |
| 变亮 | 42 / 13 | 74 / 18 | 80 / 16 |
| 位移 | 30 / 16 | 108 / 8 | 134 / 7 |

位移下 Hi 的 134 次新增中，chewinggum 84、capsules 29。Lo 在 chewinggum 同样新增 76 次。旧图册显示 capsules 的画布边缘/反射条带热点与 chewinggum 的物体周围响应是两类形态，前者不足以解释后者。早期边界接管降低误报，同时损失部分边缘异常定位。[位移热点证据](../p3_crop_boundary_v1/evidence/crop6_shift_cpu_preflight_v1/README.md) · [边界接管反证](../p3_crop_boundary_v1/evidence/crop6_boundary_foreground_v1/README.md)

### Main Conference 判断

**保留 B 为可靠性诊断，暂不晋级为方法主线。** 两组数据分别建立了阈值位移与固定阈值下正常响应变化的作用。现有结果尚未给出能在多个类别和条件区分有用缺陷细节与正常热点的规律。旧六类在同一 5% 测试正常误报上限的诊断中，Hi 较 Whole 平均多 +3.74 pp 召回，但 Lo 全条件与位移召回均不低于 Hi。这个结果支持裁块有排序收益，额外原图细节的图像检出增量仍缺证据。已有边界接管也未同时保护边缘定位。[同误报预算回执](../p3_crop_boundary_v1/evidence/crop6_fpr_analysis_v1/README.md)

相关工作已经覆盖重叠裁块采样、分辨率/校准/光照对照和上下文造成的正常 patch 特征变化。更强的主张需要一个事前定义的正常响应来源，在固定真实缺陷信号与配准条件的对照下得到验证，并在 VisA 同预算强 Whole/Lo 对照下兼顾误报和缺陷召回。当前两个历史 cohort 无独立确认；以结果支持 B 的分析价值和课程讨论。[Beyond Benchmark Scores](https://xplorestaging.ieee.org/document/11701006/) · [Multi-view Patch Inference](https://link.springer.com/article/10.1007/s00530-026-02685-0) · [BoundarySupport](https://arxiv.org/html/2608.23299v1)

[冻结合同](visa_response_audit/contract.json) · [小试汇总](visa_response_audit/pilot.json) · [600 条逐图对照](visa_response_audit/pilot_normal_rows.csv) · [旧六类逐单元账本](visa_response_audit/old_six.json) · [CPU 脚本](../../../scripts/crop_fusion/visa_response_audit.py)。仅使用封存分数、校准、标签和正常图地图。未做新 NN、encoder、GPU、训练、RGB/GT 解码或阈值拟合。

独立算术复核覆盖 600 行四格及空间分解、54 组空间汇总和旧六类 1,296 项计数。两条空间恒等式最大残差均低于 6.2e−17。复核读取本地封存账本，未独立重放原始热图。复算时对脚本传入 `--contract` 与新 `--output`，小试另传原封存根目录为 `--pilot-evidence` 和 `--pilot-maps`，旧六类另传其归档目录为 `--old-six`。

实际新头需传入两张最终融合热图，不能误用未融合crop分支。部署需whole＋4Hi＋4Lo共9个query视图，对原Hi的5个视图增加80% encoder视图；离线回放0forward不等于部署免费，也未做正式测速。

下一验证先冻结此单一配方，在另一个未用于这次选择的cohort比较官方、Hi、Lo和解耦头；历史暴露如实披露，同参考/20cal，完整正常图及异常一起评价，单列GT外救回。当前0新模型实验，未扩全量。正常阈值不从test选；本轮仅完成诊断、候选实现及离线回放。
