# VisA 十二类 P3：共同对比协议与已有证据

2026-10-23，成员 A。本文件交付共同规则与历史证据整理，**候选尚未选定，十二类 P3 尚未运行**。DPM v1 已完成固定 S0，结论为 **NO_GO / CONSTRAINT_AUDIT_FAILED**，本协议不再等待其结束，也不将其列为十二类候选。本轮仅做旧证据核对与协议准备，没有模型 forward、GPU、训练或新图像/GT 解码。

当前任务进度只在 [TASKPLAN](../TASKPLAN.md) 维护；成员 B 的十二类数据协议先行。本文不会替代或修改 D050 六类实验的冻结定义，也不授权提前读取新增类别结果来选方法。

## 1. 要回答的问题与证据边界

主问题：在同参考、正常信息预算与固定 clean 阈值下，候选能否在更多产品类别上保留检出/定位能力，同时控制光照及位移条件下的误报？

分别回答三件事：**系统是否改善、机制是否有额外贡献、收益是否跨类别保留**。实现正确、合成资格通过、真实缺陷有效、独立泛化确认四者不能互相替代。课程 Part 3 允许受控负结果和失败分析；下述工程判据不是课程评分规则，见 [课程要求](COURSE_REQUIREMENTS.md)。

本轮对六轮已有 per_class.csv 的 primary split 做标准库 CPU 重聚合：3,306 行、193 个宏平均组、3,420 项 mean/SD/count 对照，以及 64 项跨轮图像基线一致性检查通过。产物为 [历史汇总 CSV](../research/outputs/p3_visa12_protocol/historical_summary.csv) 和 [来源哈希/核对回执](../research/outputs/p3_visa12_protocol/evidence_audit.json)。它验证表格算术与来源，**没有重新计算原始预测、像素 GT 或置信区间**；历史完整核验状态引用各轮原回执。

## 2. 已有实验告诉了我们什么

以下已完成实验属于 `OUR_EXPERIMENT`；CSV 中的指标及计数通过本轮 `VERIFIED_TABLE_REAGGREGATION`，区间、机制判断、成本与拒判结论仍引用原报告，没有在本轮重算。百分比先按六类 macro 再按三个 reference seed 平均；AD 的 FP/FN 是同一 960 图跨三个 seed 的重复决策合计。AC 独立结果只算一份，不与 AD 的三份计数直接比较。

| 证据 | 可引用的结果 | 对十二类协议的约束 |
|---|---|---|
| E01 [D035 读出融合](../research/outputs/course_p3_readout_v1/README.md) | AC 的 P 相对同50阈值预算B1：Recall 57.50→74.00%，FPR 2.17→3.33%；AD Recall 79.17→79.61%，原配对区间跨0 | 必须保留局部最大值与强 AD-P 对照，同时报告新增FP/救回FN/丢失TP；不能把更积极报警当成净改善 |
| E02 [D037 热点校正](../research/outputs/course_p3_hotspot_v1/README.md) | AC 的 H Recall 74.00→55.83%；AD 的 C/H Recall 79.61→77.28/65.89%。C 的 AC Pixel AP 有有限改善，但整图及划分保护未通过 | 正常响应抑制须同时测异常保留、定位和逐类退化；不自动扩展已停止的C/H |
| E03 [D040 融合](../research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md) | AD-P→E-mean：FP/FN 57/367→45/311，Recall 79.61→82.72%；但旧辅助划分仅6/16通过，联合定位TP由1318降至1254。E-soft仅净少5个FN | E-mean保留为分类强对照；整图指标不能冒充定位增益，总体收益不能掩盖逐类/seed回退 |
| E04 [D043 A 双尺度](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) | AD-P→A：FP/FN 57/367→63/265，Pixel AP 48.65→53.11%；亮光FPR 6.19→16.37% | A是空间能力对照，AD-P是运行点对照；候选必须同时比较两者，不能只挑较弱原生读出 |
| E05 [D043 B/C](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) | Bmask相对原生AD：FP82→63但FN375→418；CutPaste融合Pixel AP48.65→51.28%，Recall仅79.17→80.33%；scar的Recall69.89% | 过滤/合成不能仅看误报或单个像素指标；生成器覆盖、有效来源与排除必须披露，不自动扩scar |
| E06 [D043 E/F](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) | E25将bank48→12MiB，Recall79.17→79.22%，属于成本收益；F/E-mean的92.88%自动coverage仍有复核和自动漏检代价 | 效率与拒判另表；不将UNCERTAIN计TP，也不将较少报警称为更可靠检出。此处成本/拒判数引用原报告，不属于本轮CSV重算 |
| E07 [D046 RHPM](../research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md) | clean FP/FN57/367→49/377；bright70/399→43/447；区域留出相对共享无可靠额外收益 | 保留已停止负结果；若主张对光照不变，必须验证缺陷响应/召回保留和机制控制 |
| E08 [D048 RDR](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) | clean FP/FN57/367→47/411；独立NN控制R4四条件FP/FN均优于完整R6；细节单图Pixel AP5.213%（原报告） | 配对/锁定对应本身不证明有效；相同算力的普通/打乱/去组件控制不可省略 |
| E09 [D048 原图672控制](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) | R2相对旧A：FP63→73，FN265→239；更多细节仍有误报代价 | 严格区分448上采样672与原图直接672；若新方法改变输入细节，补同输入的identity对照 |
| E10 [D050 DPM 完整结论](../research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md) | 固定 S0 完成，3/6 类通过（要求≥5）；另有谱约束审计失败。M5 正常 FP 13→14、copy 合成 FN 197→193；相对普通一致性仅少2次合成FN、区间跨0 | NO_GO，真实 S1/S2/S3 未运行；没有真实 AUROC/Pixel AP 提升证据。DPM v1 不进入十二类扩展，不把控制臂临时改为主方法 |

DPM 行引用[最终完成回执](../research/outputs/course_p3_dpm_v1/completion_receipt.json)与原完整结论，不属于上述六轮历史表格重聚合。三类的中心化 q90 比值不可辨识，不等同误报恶化；108 个适配器中 8 个超过原 0.250001 检查界，最大 0.250001779155。独立标量重建通过不等于约束合规，也不能由 S0 停止推出真实缺陷已验证无效。

历史量纲注意：D035/P1P2 的 AC B0 使用100-normal阈值，P3 B1只用50；不能混用漏检基线。早期与后期像素评估存在分桶/exact路径差别，不能直接把48.59%和48.65%当算法改善。本次发现后期 AD-P 图像指标/计数一致，但像素摘要最大差约1.12e-6（fraction），已在回执逐项保留，未强行归零或改旧表。

## 3. 数据、划分与成员 B 的交付接口

原六类为 candle/capsules/cashew/chewinggum/fryum/pipe_fryum；新增六类为 macaroni1/macaroni2/pcb1–4。**图像总数不在此猜定**，以 B 对官方 split、实际文件及内容哈希的核验为准。

B 提供 `research/course/visa12_v1/` 的版本化协议及清单；A 不另抽一套同名数据。每条至少含 dataset_version、class、官方split、image_id、content_sha256、source_group、mask路径/可用性、历史暴露状态及依据；另有按class/seed列出的reference、normal_fit、normal_threshold及用途分配。缺少拍摄组信息明确记UNKNOWN，不能默认图片独立。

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
