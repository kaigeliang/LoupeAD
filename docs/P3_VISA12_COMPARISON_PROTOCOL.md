# VisA 十二类 P3：共同对比协议与已有证据

2026-10-23，成员 A。本文件交付共同规则与历史证据整理，**候选尚未选定，十二类 P3 尚未运行**。DPM v1 已完成固定 S0，结论为 **NO_GO / CONSTRAINT_AUDIT_FAILED**，本协议不再等待其结束，也不将其列为十二类候选。本轮仅做旧证据核对与协议准备，没有模型 forward、GPU、训练或新图像/GT 解码。

当前任务进度只在 [TASKPLAN](../TASKPLAN.md) 维护；成员 B 的十二类数据协议先行。本文不会替代或修改 D050 六类实验的冻结定义，也不授权提前读取新增类别结果来选方法。

## 1. 要回答的问题与证据边界

主问题：在同参考、正常信息预算与固定 clean 阈值下，候选能否在更多产品类别上保留检出/定位能力，同时控制光照及位移条件下的误报？

分别回答三件事：**系统是否改善、机制是否有额外贡献、收益是否跨类别保留**。实现正确、合成资格通过、真实缺陷有效、独立泛化确认四者不能互相替代。课程 Part 3 允许受控负结果和失败分析；下述工程判据不是课程评分规则，见 [课程要求](COURSE_REQUIREMENTS.md)。

本轮对六轮已有 per_class.csv 的 primary split 做标准库 CPU 重聚合：3,306 行、193 个宏平均组、3,420 项 mean/SD/count 对照，以及 64 项跨轮图像基线一致性检查通过。产物为 [历史汇总 CSV](../research/outputs/p3_visa12_protocol/historical_summary.csv) 和 [来源哈希/核对回执](../research/outputs/p3_visa12_protocol/evidence_audit.json)。它验证表格算术与来源，**没有重新计算原始预测、像素 GT 或置信区间**；历史完整核验状态引用各轮原回执。

## 2. 历史证据入口与协议约束

完整结果只维护[实验结果索引](../research/outputs/README.md)及各轮结论，本协议不复制逐轮成绩表。此次[历史汇总](../research/outputs/p3_visa12_protocol/historical_summary.csv)只核对六轮 primary 表的算术和来源，不是新预测重放；均值按类别再按 seed，计数是重复决策，不能当独立图像数。

共同约束：A 保留为空间强对照、AD-P 保留为运行点强对照、E-mean 保留为分类强对照；过滤、抑制、融合、拒判及效率收益均须披露漏检/定位代价。D035/P1P2 的 AC B0 使用100-normal阈值，P3 B1只用50；早晚像素近似路径不同，不能把微小评估差异当算法改善。

[DPM 最终结论](../research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md)和[完成回执](../research/outputs/course_p3_dpm_v1/completion_receipt.json)已确认 S0 NO_GO 与谱约束审计失败；真实 S1/S2/S3 未运行。本协议不等待 DPM，也不启动其十二类扩展。三类中心化 q90 比值不可辨识不能等同误报恶化，独立标量重建通过也不等于约束合规或真实检测有效。这一事实引用最终回执，不属于上述六轮表格审计。

## 3. 数据、划分与成员 B 的交付接口

原六类为 candle/capsules/cashew/chewinggum/fryum/pipe_fryum；新增六类为 macaroni1/macaroni2/pcb1–4。数量与内容身份统一引用[十二类数据审计](../research/course/visa12_v1/README.md)，此处不复制清单或逐类数量表。

使用 `research/course/visa12_v1/` 的版本化清单；A 不另抽一套同名数据。每条至少含 dataset_version、class、官方split、image_id、content_sha256、source_group、mask路径/可用性、历史暴露状态及依据；另有按class/seed列出的reference、normal_fit、normal_threshold及用途分配。缺少拍摄组信息明确记UNKNOWN，不能默认图片独立。现有清单仅通过路径、文件与RGB像素精确重复检查；全部source_group按UNKNOWN解释，来源/近重复组资格仍是P3执行前缺项，数据审计合入不解除该条件。

- 参考 K=4，seeds=17/29/43，承接 B 的1/2/4/8嵌套抽样；本轮 P3 主矩阵只做K4。P1/P2四shot基线仍由B完整交付，不能用P3 K4代替课程shot曲线。
- 100张独立正常图分为50 fit与50 threshold；与reference、官方test按源图/近重复组分离。旧六类ID原样复用；新增六类由B按预定确定性规则一次生成，固定seed并记录哈希。
- K4、normal fit、threshold、适配/合成来源及其去重并集数量逐臂披露。目标正常预算通常为K4+100，不能宣称只有4张数据；AC没有reference，但有原辅助训练与正常校准/拟合预算。
- 若新候选需要拟合/源留出，只能在预定 fit 预算内划分，阈值50独立；生成器、有效来源及排除另计，不读真实GT筛编辑，不静默增加正常图补足失败。DPM v1 的40+10分法仅作历史说明，不自动移植或重跑。
- B 的P1/P2额外normal-val/AE训练池不自动成为P3额外信息。样本不足或组泄漏时停在数据准备，先修订协议并记录影响，不能静默借测试数据或删难类。

**开发与确认：** 原六类已开发；pcb1/macaroni1也有历史pilot，新增六类不能整体标为unseen。必须把“新增类别”“历史已暴露样本”“未暴露样本”分别标记。候选和配置冻结前，A不读取B新增六类的测试表现来选方法；若已经看过，登记日期/范围并将受影响证据降为development。normal-only目标类适配不是跨类zero-shot。

## 4. 固定共同设置与阈值

共同轨沿用 [P1/P2协议](../research/course/protocol.json) 的canonical RGB448和 [D043执行约定](P3_AF_EXECUTION.md)。官方native几何和原图直接672只能另列轨，不能混进同分辨率主表。

- DINOv2-S/14、官方AnomalyDINO既定权重、八旋转reference、原query mask规则保持；AC沿用既定权重/辅助监督来源，披露双backbone成本。未来执行前固定权重与源码SHA。
- 双尺度A在448 canonical RGB上bilinear到672，reference/query两侧编码；不是恢复448已丢细节。网格融合、normal fit、最终resize448和sigma4沿用冻结实现；分数与展示归一化分开。
- 四条件固定为 `clean`、`dim_070`、`bright_130`、`shift_12_m8`。复用 [stress/shift_gt](../research/course/p3_af.py)：光照使用float64乘0.7/1.3、rint/clip到uint8；位移在448上(+12,−8)、nearest、RGB reflect101，GT按原尺寸对应位移且constant0。
- reference、拟合和阈值只用clean正常图；测试四条件使用同一clean阈值，不按条件或测试类别结果重新校准。新增类别正常fit可按同一预定公式拟合，不据测试成绩改公式/参数。
- 图像阈值为50个独立normal-threshold分数中升序第49个：`ceil((50+1)*(1−0.05))`；严格 `score > tau` 判NG，相等判OK。每臂单独按同一规则校准。
- 像素阈值在同50图的map-max上独立取第49位；不能拿image阈值当pixel阈值或依据image判OK把地图清零。原100-normal阈值只作context，不能当同预算主比较。
- IQR退化按各臂冻结实现处理并披露；拒绝NaN/Inf，不能为过关临时加epsilon或改变scale floor。名义alpha不是实际FPR保证，报告正常测试样本数、误报数与区间。

新增类别位移后若出现所有GT被裁尽，必须按数据几何检查发现并登记，不因为原六类没有出现就假设不存在。相关图不参与该条件“可见异常”的主检测/定位统计；所有臂统一排除并列原标签完整集敏感性结果、排除数量及变化后的分母。保留原始区域与缩放/裁切后可见性，不能静默丢小缺陷。

## 5. 对比矩阵：共同对照先固定，候选后确定

### 5.1 必备核心对照

| ID | 定义 / 冻结来源 | 必须回答的问题 |
|---|---|---|
| B-N | AD原生448读出、同50-normal阈值；D043 `AD` / D035 `B1` | 相对基本检索是否改善；“原生读出”不代表采用不同native几何 |
| B-P | D035 max融合AD-P；D043 `AD_P` | 能否超过已有强运行点，而非只超过较弱B-N |
| B-L | AD局部map-max；D035 `B2`，D043补齐的 `AD_B2` | 新机制是否只是更换局部读出，误报/召回代价如何 |
| B-A | D043 `Amulti` 双侧448+canonical672 | 能否保留已有空间收益并解决误报代价 |
| B-F | D040/D043 `E_mean`，地图保留AD | 相比分类强融合能否提供真正定位/成本价值；额外backbone与辅助监督必须披露 |

这些是共同对照，不宣称B-F与单DINO在训练来源或计算量上相同。其AC子路径至少保留正常数值检查和独立分数/地图，使融合错误可诊断；不把跨seed重复的AC预测当三次独立模型重复。

共同对照为12类×3seed×4条件×5臂＝**720个类别指标行**，不是720次encoder运行。每增加一臂为144行；实际图像决策数取决于B的manifest，可共享特征但必须分别计bank构建、适配、评分和部署成本。原六类可复用条件见第8节，不能把720行全称为新增计算。

### 5.2 新候选与必要消融

DPM v1 已按原 S0 门槛停止，不保留“等待 S0/S1 后入选”的活动分支。新候选依据现有结果另行确定；不能放宽旧门槛、改名控制臂或借本协议启动 DPM 续跑。

候选确定后就在本文补齐最小反证对照：单/双尺度须有单672与仅插值，新增原始RGB细节须有同输入identity，配对机制须有普通/打乱控制，额外normal须有同normal预算简单法，压缩须有等容量随机控制。只启用与所选机制相关的一组，不重跑历史A–F全部路线。完整臂数、预算与机制判据在看新结果前冻结；当前不把旧DPM的11臂假设矩阵当作待执行任务。

候选确定前不将E/F成本或拒判结果变成主优化目标。若未来明确选择拒判路线，固定coverage/risk规则与人工复核成本后另补协议；UNCERTAIN不得计TP，不能从测试曲线选择delta。

## 6. 指标、统计和可支持的结论

### 6.1 输出口径

- 每类×seed×条件×臂保留 I-AUROC、I-AP、TP/FP/FN/TN、Recall、macro/micro FPR；单独列每类正常/异常数、阈值及条件排除数。
- 定位保留 Pixel AUROC/AP、AUPRO@0.05/@0.30（8-connected、区域等权并声明积分上限）、背景像素FPR、原始小区域命中/覆盖和“整图判异常且触及GT”的联合计数。any-hit只是宽松覆盖，不能写成精确定位。
- 主像素轨统一448；原图组件按等效448面积≤196、(196,784]、>784分组，报告缩放消失和位移裁切。不把不同几何、原图/native和共同轨混算。
- 原六类、新增六类、全部十二类分别等权macro；先每seed类均值再三seed mean±sample SD(ddof=1)。列最差类别、每seed及每条件，不能仅报十二类平均。
- counts是重复决策计数，独立图像数另列。与每个主对照成对列救回FN、损失TP、新增FP、纠正FP；所有臂共享图像集合和排除规则。

### 6.2 配对区间与数值质量

2000次bootstrap，固定重采样seed=20261023。在每类normal/anomaly内按原始独立来源组重采样，同一抽样跨臂、reference seed、条件共享；若无来源组，只能按图像并明确独立性局限。pixel统计也以来源/图像为单位，不能把像素或三seed当独立样本。每次先算每类指标再macro，使用百分位95%区间。

区间条件于已固定类别、reference、fit/threshold和模型，不覆盖方法开发选择或未观察类别总体。旧六类只支持development描述；新增类资格由暴露台账决定。多臂区间用于诊断，不挑显著的一个臂宣布普适成功；主比较固定为候选对B-P及B-A，其余为机制/上下文证据。

图像指标采用同一精确ties处理；像素沿已有65536/131072-bin及确定性exact子集校验，最大绝对误差门槛0.001（fraction）。超限配置全量exact重算并保留原失败记录；不放宽门槛、不修分数。若精度差足以改变“无退化”结论，对相关臂/配置统一exact裁决或标INCONCLUSIVE，不用近似数值争取过关。

### 6.3 预声明的共同工程判断

以下规则在看新增类别成绩前固定；候选特有机制门槛仍待完整方案冻结。历史NO_GO原样保留，不能用新规则重判旧实验。主结果即使不满足工程替换条件，仍完整报告。

1. **误报保护：** 相对B-P，在十二类汇总与新增六类分组的四条件，各自总FP和macro FPR均不增加；每类每seed的FPR退化≤2pp，并披露对应的整数FP变化及置信区间。
2. **检出保护与收益：** 同两组四条件macro Recall不降；clean三个seed各自Recall不降。只有clean候选−B-P Recall差的条件95%区间下界>0，才记为有正向检出证据，否则记有限/不确定；不能通过降低coverage达到此条件。
3. **空间收益保留：** 相对B-A，两组四条件Pixel AP和联合命中率不降；同时相对B-P报告改变量。该条件约束“保留A空间收益”的主张，不要求候选在A已高误报的运行点上也进一步提高Recall。数值精度不足时按上一节裁决。
4. **类别迁移与机制分开：** 即使全十二类通过，只要新增组不通过，就不声称新增类别同样受益。机制是否成立取决于预定反证控制；普通一致性/打乱控制同样好时撤销独立机制主张。历史六类门槛保留原结论，不挪用六类的FN≤285作为十二类计数门槛。
5. **成本独立披露：** batch1 p50/p95、吞吐、encoder/读出、冷bank/适配、峰值allocated/reserved/进程显存、bank字节及缓存磁盘分别列；无同机同负载实测不能宣称加速。最终候选的成本上限须在执行冻结页写明，当前不猜GPU小时或承诺速度。

按上述结果分别标 `SYSTEM_PROTECTION_PASS/FAIL/INCONCLUSIVE`、`MECHANISM_SUPPORTED/NOT_SUPPORTED/PENDING` 和 `NEW_CLASS_EVIDENCE_SUPPORTED/LIMITED`；不是单一“涨分成功”。

## 7. 冻结、运行与失败处理

依次为：B数据审计 → 共同协议复核 → 候选及消融/成本上限冻结 → 正常数值/生成器检查 → 固定矩阵导出分数与阈值 → 冻结哈希 → 统一GT评价 → 独立复核与结论。

- 只完成正常前置、没有真实异常结果时不得提前写模型成功。预先声明的资格失败可停止后续阶段；真实矩阵一旦启动，按固定矩阵完成，不根据部分test结果只留好臂。
- 工程故障记录原退出/源码/日志和数值影响，在配置边界恢复且核对已完成checkpoint/输出；不能通过故障修复修改科学门槛。改变方法须新版本，不覆写本轮。
- 真实异常表现不用于调整阈值、normal IDs、曝光强度、rank、损失权重或类别专属参数。追加实验须先声明新问题与协议，不把追加后的赢家冒充预设候选。
- MVTec AD 2只准备接口；预留384正常图、新扰动和其他数据集评价不属于本轮十二类共同协议的自动步骤。

## 8. 冻结前清单、复用与交付

尚需填写而非假装已完成：B的十二类manifest/hash、官方数据版本与类别键、实际样本/来源组数量、历史暴露台账、候选ID与依据、完整机制臂及资格规则、源码/权重hash、输出schema、同等预算成本上限、资源排期和执行命令。任何缺项都不进入正式十二类P3评分。

旧六类复用需逐项匹配：源图/GT/特征hash、reference及normal split、权重、几何/变换、评分与阈值公式、训练checkpoint/用途、指标实现及排除规则。匹配就复用并记录来源；差异只补跑受影响配置，禁止用相似文件名判断等价。旧结果不移动、不改写；若升级像素评价，保存新评估版本并同时对齐候选和对照。

正式新产物约定 `research/outputs/course_p3_visa12_v1/`，原始数组/模型/日志在独立runs/cache；此次 `p3_visa12_protocol/` 只有历史表格重聚合，不是十二类运行结果。未来交付包括协议/manifest来源、完整指标矩阵、配对变化/区间、固定规则选取的FP/FN及成功/退化案例、成本、退出记录与独立核验；不按热图好看程度挑案例。

本轮复核命令（标准库CPU，无模型导入）：

```sh
python3 scripts/research/audit_p3_visa12_evidence.py --output-dir research/outputs/p3_visa12_protocol
```

A负责共同规则、候选与机制对照；B负责数据协议和新增六类P1/P2。本文为共同规则入口；候选待数据审计和机制取舍后追加同一文件并冻结，避免新建重复计划。合入协议不代表候选有效、数据审计完成或获得GPU执行授权。

### Luna 独立研究分支的资源范围（2026-10-27）

本条只约束本分支授权的实验资源，不改变上文十二类协议的科学门槛：本 Goal 的GPU作业仅允许部署到 `kliang-server`（kgliang033）；不使用或为本任务检查 TAI、school-server 或其他服务器GPU。运行前重新读取UUID、显存、利用率和进程快照；按仓库 `AGENTS.md` 的共享策略安排有用作业和并行度，不终止他人进程、不空转占卡，并记录共享测时。截止本条写入时，本任务未启动GPU进程。2026-10-27曾只读查询TAI（在本限制收到前）：四张卡当时100%利用率；后续不再查询。

### PhotoMaxCal-v1 候选冻结（2026-10-27）

状态：**G1 候选协议冻结；尚未完成 CPU preflight，也未启动新 GPU 推理。** 原“旋转 reference 归因”候选因 AnomalyDINO 作者论文/补充材料及官方代码已直接包含 rotation informed/agnostic 对照而撤出主线；不得把它写成新机制。PhotoMaxCal 是 `OUR_HYPOTHESIS`，不是新颖性或普适性主张。

**问题与范围。** 对同一 E-mean detector，只用每类既有 50 张独立正常 threshold IDs，在 clean、dim_070、bright_130 三种图像上计算冻结的 E-mean 连续图像分数；不读 GT、不用异常图、不改特征、score、排序或 map。测试仍使用同一阈值评估四个既定条件。阈值是正常开发集上的 operating-point calibration，不是模型/表征改进。本轮限原六类 candle/capsules/cashew/chewinggum/fryum/pipe_fryum、K4、seeds 17/29/43；全部明确为 development，测试异常已历史暴露，不作确认集。

**校准公式与臂。** 对图像 ID `i` 定义 `m_i(S)=max_{c∈S} E_mean(i,c)`。按类、seed 独立计算：`tau(S)=sort({m_i(S): i in 50 normal-threshold IDs})[49]`（一基序，严格 `score > tau` 判异常，等于阈值判正常）。五臂为：`clean_only`（S={clean}，旧阈值/复用旧分数）；`clean_dim_max`（{clean,dim_070}）；`clean_bright_max`（{clean,bright_130}）；`clean_dim_bright_max`（{clean,dim_070,bright_130}，唯一 primary）；`paired_max_shuffled_ids`（clean 原图与按类固定 SHA256 排序循环移位后的另一 ID 的 dim/bright 分数逐 ID 取最大；permutation 对所有 seed 固定，作为破坏图像配对的 negative control）。threshold IDs 是同50张，normal fit、reference bank与 test 集保持旧冻结 split，不增样本、不重选ID。clean-only 值必须与历史阈值精确一致。

**预声明判据。** 唯一 primary endpoint 是 `bright_130` 正常测试图上的每类 FPR，先类内计数再六类等权 macro；唯一 primary contrast 是 `clean_dim_bright_max − clean_only`。最小有意义变化 `δ=−1.0 percentage point`（方向为FPR下降）。以同一图像配对 bootstrap 2000 次、seed `20261027`、按类内原始图像重采样并在每次重采样后先类后 macro，报告百分位95%区间；来源组缺失，明确是 image-level 区间且独立性未知。筛选支持需 macro 点估计≤−1pp、95%区间上界<0，且 clean macro recall loss≤1pp、每类×seed×condition recall loss≤2pp、任一条件 macro FPR 增幅≤2pp；各量同时列整数TP/FP/FN变化。否则记 `NO_GO` 或 `INCONCLUSIVE`，不改规则。检验只是development筛选；不做“holdout confirmation”。五臂都报告，不按结果删臂或另选 primary。

**不变项与小缺陷限制。** 阈值更改不影响连续 score 排序、I-AUROC、I-AP、map及像素指标，应逐字节/数值证明其不变；不得声称排序或定位改善。当前逐图 `small-component joint TP` 所需的完整图像级 map-hit 交叉表不可用，因此本轮不把小缺陷联合保护判为通过；在取得可哈希匹配的冻结 per-image map-hit 表前，不得声称阈值臂已保护小缺陷联合检出，也不得据小组件汇总表推断图像级交集。线性亮度纠偏 NO_GO、EA203 与 JOINT203 结果保持原结论。

**计算、输入与资源边界。** CPU预检从已冻结分数产物导出单独的900行 clean normal-threshold score 文件；远程采分只读该文件用于clean-only阈值和parity，不加载测试分数。新模型推理只覆盖同一批threshold-normal IDs的dim/bright条件。另在18张固定 clean threshold 图（每类3张，按 SHA256(`photomaxcal-parity-v1|` + image ID) 排序取前三张）做 DINO/AC clean score parity。旧 reference bank 缺失时，只在独立新 runs 根下按原 K4×8-angle reference 规则重建 PhotoMaxCal 所需的 common448 full bank；不重建未用于E-mean的672 bank、coreset或其他arm，不访问或覆盖旧 runs。执行前 CPU 核对数据身份、split不交叠、参考/阈值源图内容SHA、公式、输入SHA、代码/权重SHA、forward数和输出schema；无异常结果访问。预算硬上限：DINO 1,194 forward（600 photometric threshold + 最多576 bank + 18 clean parity），AC 618（600 photometric threshold + 18 parity），墙钟3600秒、GPU空闲显存至少12GiB；2个CPU线程、每进程CUDA allocator上限20%、batch1、原精度与确定性配置。数量有变即停止并修订新版本；不以空转等待资源。GPU仅可用 kliang-server/kgliang033，本次启动时重新快照；共享运行计时标`shared`。

**已知输入缺口。** 服务器旧 `course_p3_af_v1/{banks,features,predictions}` 不存在，故需从冻结源码/权重重建最小 banks；在新作业中对固定 clean parity 子集比对历史 E-mean，任何超过预注册容差 `1e-6` 的差异停止。最终阈值计算及全部测试对照需在服务器输出与冻结旧逐图分数的哈希/ID对应核对通过后才运行。六类属于已暴露 development；即使筛选通过，也只能提出另一个独立、合资格数据源的确认协议，不能将 VisA 新类别或历史暴露样本改称确认。
