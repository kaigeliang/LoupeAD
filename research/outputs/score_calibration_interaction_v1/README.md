# Score Perturbation × Calibration Interaction

状态：**M1/M3完成、M2四类资格与完整正常校准交互完成 / 独立结果复核通过**。用户要求按 Notion 第33节开始下一步；本轮只复用已曝光正常数据与既有封存图，不读异常GT、不做新1NN/encoder/GPU/训练，不改第32节固定阈值。原物理来源资格仍 BLOCKED，同一 query 跨32个 bank 是重复测量。

## M5：强基线与描述性增量比较

用户授权 M5；运行前冻结 [合同](m5_attempt01/execution_contract.json)（提交 `066e93a0`），仅使用已封存的 251 张历史正常 query，按四类分别做 L12 留一 query 交叉验证。连续目标为同一 query 32 个固定 bank 的平均 |score delta|，另一个目标为联合报警翻转比例。固定 ridge alpha=1；每折只用训练 query 的均值/标准差、回归系数和截距；无特征选择，32 个 bank 不拆分。对照训练均值、固定 seed 的训练标签随机抽样、raw score + absolute margin，以及再加入 LOO SD + ordinary bootstrap SD 的强基线；增量组再加入 replacement SD/MAD。LOQO 训练均值随留出真值反向变化，其秩相关天然接近 −1，不能视作排序能力；仅将其作为 MAE/RMSE 对照。rank range 因预先使用全体 query 排名，只作同样本描述，未进入 LOQO；阈值变化幅度在同类各 query 相同，不提供图间辨别。完整结果见[单变量相关](m5_attempt01/m5_univariate_correlations.csv)、[逐图预测](m5_attempt01/m5_loqo_predictions.csv)、[模型比较](m5_attempt01/m5_model_comparison.csv)、[执行回执](m5_attempt01/m5_execution_receipt.json)、[独立复核](m5_attempt01/m5_independent_review.json)。

| 类别 | 连续扰动：强基线 → 加 replacement，MAE | 连续扰动：MAE 相对下降 | 联合翻转率：强基线 → 加 replacement，MAE | 联合翻转率：MAE 相对下降 |
|---|---:|---:|---:|---:|
| candle | 0.00212 → 0.00081 | 61.9% | 0.07711 → 0.07700 | 0.1% |
| pcb1 | 0.00183 → 0.00112 | 38.6% | 0.07476 → 0.07111 | 4.9% |
| capsule | 0.00528 → 0.00173 | 67.3% | 0.14833 → 0.15443 | −4.1% |
| carpet | 0.00043 → 0.00027 | 38.6% | 0.05218 → 0.05060 | 3.0% |

连续目标与 replacement SD/MAD 都由同一32个替换分数组成，幅度改善体现同源数学信息，不能称可事先预测、独立新信息或未来来源上的增益。对联合报警翻转率没有跨类一致的明显增益；强基线自身也不总优于简单基线。Capsule 23、carpet 28 query 仅描述，不判模型优胜。留一 query 并未隔离同一批 reference bank、校准和采集来源，也没有独立异常风险标签；该结果不能证明机制因果或方法价值。M4/M5 支持保留为历史正常工作点的诊断，而不支持目前晋升新方法；严格物理 source 资格依旧 BLOCKED，不自动进入方法开发。0 新 NN/encoder/GPU/GT。

## M4：Mechanism Discrimination Audit

只读复用封存 M1/M2/M3，先校验哈希链、502 条 query-layer、16,064 个 bank 的身份、分数、阈值及四格报警；未调用新 NN、encoder、GPU 或异常 GT。每个图像的 32 bank 是重复测量，按类和层描述。L12 replacement SD 与 raw score / absolute margin / LOO SD / bootstrap SD 的 Spearman：candle 0.509 / -0.314 / 0.557 / 0.406；pcb1 0.486 / -0.130 / 0.612 / 0.611；capsule 0.224 / -0.088 / 0.967 / 0.897；carpet 0.750 / 0.233 / 0.652 / 0.740。它们是同源同图描述，不能证明独立增量或预测能力；L9 bootstrap 未评价，L9 LOO 仅生产者回执。

| 类别 / L12 | query数 | score-only 翻转 | threshold-only 翻转 | joint 翻转 | joint − score，query bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| candle | 100 | 5.03% | 5.50% | 6.84% | [0.09, 3.53]百分点 |
| pcb1 | 100 | 4.84% | 3.84% | 6.09% | [0.09, 2.47]百分点 |
| capsule | 23 | 15.22% | 9.38% | 12.64% | [-7.07, 1.91]百分点 |
| carpet | 28 | 2.68% | 1.23% | 3.35% | [-0.89, 2.23]百分点 |

bootstrap 按 query 重采样、固定 bank 与校准集，未覆盖物理来源或校准不确定性；capsule 极低精度。四格的交叉格是诊断反事实，score/threshold 同时变化时有单因素翻转被抵消，也有两者单独均不翻转但联合翻转；连续 margin 交互恒等为零，不能作因果归因。当前只能观测文件级正常分数波动和工作点翻转；未来异常错误风险未观测。类别差异和同源关联尚不足以断言简单基线已解释全部变化，也不足以宣称独立信息；M5 尚未运行，物理 source 独立性 UNKNOWN。

[逐图特征](m4_attempt01/m4_query_level_features.csv) · [逐类汇总](m4_attempt01/m4_class_mechanism_summary.csv) · [四格重叠](m4_attempt01/m4_factor_overlap.json) · [敏感性与封存核验](m4_attempt01/m4_sensitivity_audit.json) · [独立复核](m4_attempt01/m4_independent_review.json)。

## M1：连续分数和排序

绑定 [第32节运行封存](../file_level_replacement_v1/attempt02/execution_seal.json) 与 records SHA，按251张正常query×两层×32个文件级K4替换，共16,064配对。替换bank在同类同层的query间完全一致；native top1%、keep和seed0 q95不变。分位数是整个有限query×bank矩阵的**描述分位数**，不是将配对当独立样本所估计的置信区间。

| 类别 / L12 | signed Δ均值 | 绝对Δ均值 | 绝对Δ P95 | 32 bank的排序相关均值 / 最低 | 正常图至少一次翻转 |
|---|---:|---:|---:|---:|---:|
| candle | −0.00106 | 0.00620 | 0.01852 | 0.948 / 0.918 | 18/100 |
| pcb1 | −0.00231 | 0.00639 | 0.01836 | 0.918 / 0.785 | 25/100 |
| capsule | +0.00777 | 0.02198 | 0.12469 | 0.794 / 0.400 | 12/23 |
| carpet | +0.00044 | 0.00295 | 0.00935 | 0.941 / 0.868 | 4/28 |

`Δ = S_replacement − S_base`；在**固定**阈值时 `(S_replacement−T0)−(S_base−T0)` 恒等于Δ，不能把 signed margin delta 再当独立机制。另独立记录 `|S_replacement−T0|−|S_base−T0|`；正负 crossing分别计算。每个 query 的32 bank score SD 使用 `ddof=0`，MAD为不乘缩放因子的中位绝对偏差。rank 是**在每个固定bank中，对同类同层全部正常query**作average-ties排名；再逐query报告32个rank的 min/max/range，逐bank报告对原排序的Spearman。数值单位因类/层score尺度可不同，不直接作标准化跨类效应量。

结果显示本有限文件组合确有连续score变化和排序变化，并非只有阈值附近才有变化；但方向并不一致（L12前两类平均为负，后两类为正），capsule仅23张正常图，其尾部及最低排序相关不能外推总体。数据已暴露，不能由此断言变化原因是物理参考覆盖、异常风险或稳定机制。完整 [逐图](m1_attempt01/m1_query_metrics.csv)、[逐类](m1_attempt01/m1_class_summary.csv)、[统计/定义](m1_attempt01/m1_score_perturbation.json) 与 [审计](m1_attempt01/m1_audit.json)。

## M3：已有基线与普通文件 bootstrap

每类以 query 为单位，报告原始score、绝对阈值margin、K3 LOO SD 与该图平均 |Δ| 的 Spearman。以rank残差对原始score和绝对margin做线性调整是**描述性关联**，不能识别因果、也不是对未见查询的预测。替换score SD/MAD与目标从同一32个分数组成，关系高度数学耦合，不能声称该相关证明新指标有效。L12 的LOO SD独立由RIA四个K3已存score重算误差0；L9 LOO SD仅复用生产记录，未独立重算。

另从已封存RIA的每图4个seed0参考文件的 L12 `source_distance` 地图，无需新NN精确穷举有放回抽4次的 `4^4=256` 个有序draw；按不同非空文件子集压缩为15组、multiplicity分别为每个1/2/3/4文件子集的1/14/36/24。8角始终绑定同文件，重复的文件不会改变hard-min。每图结果核验RIA map SHA、4文件顺序、`min(source_distance)==full`和base score；输出有251图×15子集。bootstrap SD与同图 observed replacement mean |Δ| 的 Spearman：candle 0.314、pcb1 0.459、capsule 0.872、carpet 0.766。它们是同一已曝光query、部分参考共享的**同样本描述性相关**，不是held-out预测性能或与物理独立source比较。K4 bootstrap的唯一文件数通常小于4；和固定K4 replacement的估计对象不同。L9未找到RIA逐来源距离，保持 NOT_EVALUATED，不额外运行NN。随机拒判因本轮没有预先冻结拒判预算，NOT_EVALUATED。

[完整文件bootstrap](m3_file_bootstrap.json)、[汇总](m3_bootstrap_summary.json)。[独立审计](independent_review.json)：M1全部502逐图层记录、16,064项配对、8组/256个bank排序及9,684项数值重算最大误差0；L12 bootstrap独立重算251张图3,765个子集，score误差0、均值/SD最大误差8.33e−17；不声称新NN或异常GT复核。

## M2：授权前资产预检（历史）

[M2资产回执](m2_asset_preflight.json)在服务器只读检查464份特征：128 base参考视图、256候选参考视图、80 normal calibration；全部SHA、grid、L9/L12 shape、float32、finite通过。80个cal的RIA与B2 sealed keep全相同，从B2旧map按原native top1%重放两层分数均0误差；4类20cal在已有manifest中与query/reference的**文件身份**互斥。上述文件和数组及keep、旧分数由独立reviewer再检查；相同文件身份不代表采集来源独立。预检耗时38.42秒，峰RSS 48,128 KiB，无新NN/GT/encoder/GPU。

RIA仅有seed0的L12四来源cal距离；新seed1/2的cal仅有两个整K4 bank的聚合分数，不能还原每个新增参考文件各自的距离，更不能精确还原32个单替换bank的20cal分数与q95。该判断限定当前盘点清单，非服务器全域穷尽搜索。M2需要合格的新增逐文件cal距离缓存或新的CPU 1NN；四类1图 parity和 M2 2×2 交互**NOT RUN**。不能使用历史query代替cal，不能把过去两个完整seed bank阈值伪装成单替换bank阈值。

[执行合同草案](m2_execution_contract.draft.json)不可执行：建议先四类各1个cal、两层96次单文件距离搜索＋24次完整bank直接检查；若正式不复用资格结果，全量上限1920次源距离搜索，加资格总上限2040次。正式构造5,120个replacement cal分数、256个bank-specific q95，仅用封存的16,064正常query分数做2×2描述性组合。候选上限6 CPU线程、总7200秒、16 GiB RAM、2 GiB输出；这是可审议上限，非实测或最终授权。源码/执行器尚未实现，parity和吞吐未实测，正式合同及输出空间须重新核验。

2026-11-11 09:40/09:41 Asia/Shanghai的只读服务器检查：原 `/data/disk1/.../runs` 挂载仅 **87,117,824 bytes 可用（约83 MiB）**，低于拟议2 GiB上限，因此原输出路径资源预检 **BLOCKED**；同次 `/tmp` 所在根分区显示约84 GiB可用，但权限/配额、生命周期、容量预留与迁移尚未资格化，不据此宣称可执行。磁盘读数会变化。不得清理其他任务数据或覆盖封存运行；只在未来新执行前重查并资格化输出位置。用户本轮授权M1与M2预检，不自动启动新的calibration 1NN。

## 授权前的继续 / 停止判断

**M1/M3 描述完成；M2 BLOCKED / NOT RUN；研究方向 NOT DECIDED。** M1 有连续扰动和类别差异，但既有query已曝光、无严格 held-out、普通bootstrap和replacement共享原参考、LOO存在数学耦合；因此不满足“跨类别稳定、超越强基线且可迁移”的方法证据，更不能宣称简单基线已解释全部变化。若继续，应先完成真实输出空间资格，审阅独立执行器和具体合同，再做正常cal的小规模数值资格；仍不能用这些数据宣称独立来源或异常FN预测。


## M2：用户授权后的执行与 2×2 正常图结果

用户明确要求“先完成执行器和小样本 parity，通过后再运行完整校准分析”。执行器与合同先冻结、经独立静审；四类各1张 normal calibration，两层各2个替换完整K4 direct，加baseline共16项替换对照，地图/score误差均0，资格耗时89.12秒，峰RSS 1,359,348 KiB。资格回执独立核查通过但未独立重跑NN，不能代表全体5120个cal替换score均独立直接复算。随后一次完整CPU运行完成，wall 467.83秒，峰RSS 921,844 KiB；两阶段合计2040次reference-distance查询（qualification 120＋full 1920），0 encoder/GPU/训练/异常GT。

80张 normal calibration 的 5120个K4 replacement score 和256个逐bank/层 linear q95先封存，再读取原有251正常query×32 bank×2层的16,064个已封存分数，构造同图同bank配对：`D00=(S0>T0)`、`D10=(S1>T0)`、`D01=(S0>T1)`、`D11=(S1>T1)`。原和新阈值分别由相应bank的20张normal cal计算，cal/query在文件身份层互斥，物理来源独立未证明。两个交叉格只作代数诊断，不是可部署方案、独立样本或因果干预；20张cal也不提供5% FPR保证。

| 类别 / L12 | base 正常报警数 | 各bank S1/T1 正常报警数范围 | S1/T0 相对base翻转配对数 | S0/T1 相对base翻转配对数 | S1/T1 相对base翻转配对数 | 至少一种S1/T1翻转的图 |
|---|---:|---:|---:|---:|---:|---:|
| candle | 16/100 | 9–33 | 161 | 176 | 219 | 35/100 |
| pcb1 | 21/100 | 10–31 | 155 | 123 | 195 | 30/100 |
| capsule | 5/23 | 2–9 | 112 | 69 | 93 | 12/23 |
| carpet | 9/28 | 6–10 | 24 | 11 | 30 | 4/28 |

总L12：`S1/T0` 452/8032配对翻转，`S0/T1` 379/8032，`S1/T1` 537/8032；后者新增报警272、移除265，81/251正常图至少一种bank发生翻转。每图32个bank重复出现，三个数的事件可重叠，**不能相加也不是独立观测数**。candle重校准后替换bank的报警范围由固定T0的8–18变为9–33；capsule由2–11变为2–9。这说明calibration可抵消也可放大同一文件替换下的判断变化，不证明单一因果机制。L9完整逐类和逐图结果在[汇总](m2_summary01/m2_summary.json)及[逐图](m2_summary01/m2_query_metrics.csv)。

示例：capsule L12替换bank的T1相对原T0的平均变化为+0.02442，范围约−0.03153至+0.15289；这只是32个高度相关bank的描述，不能把极端值视为独立校准样本。signed margin的`m11−m10−m01+m00`在定义上恒等0（浮点误差范围），不能声称一个新的连续交互机制；二元判定的交互可以非零，但仅为工作点的非加性描述。query级2000次bootstrap的区间条件于固定32个bank和固定calibration，未覆盖采集来源或20张cal的不确定性，且图片独立性未证明。

[完整运行seal](m2_attempt01/execution_seal.json)、[calibration seal](m2_attempt01/calibration_seal.json)、[cal和阈值](m2_attempt01/thresholds.json)、[逐bank四格](m2_attempt01/interaction_records.json)；[合成/资格和合同](m2_qualification01/qualification_seal.json)、[真实执行合同](m2_execution_contract.attempt01.json)。原 runs 空间启动时约7.4 GiB可用，运行中仍监控剩余空间；单次运行上限和安全余量均未触发。

结论：**正常文件级 score 与校准工作点都可能随bank改变；这不支持独立物理来源泛化、不证明异常FN或可靠性预测，研究方向仍未通过方法门。**

[独立结果复核](m2_attempt01/independent_review.json)重算全部5120个calibration score的q95汇总、256阈值、16,064组四格/身份与8组各2000次query-bootstrap；另对每类一张未用于资格的正常cal、每层两个bank重建16个完整K4 score和8个base score，误差0；再对16个阈值邻近case中的2个，逐例独立重算query及决定q95的2张cal，共6次full-bank 1NN，阈值及判定一致。未重跑全部5120个NN或所有邻近case；不读取GT、不运行encoder/GPU。

测试环境说明：执行器 min组合、四格判定和 tied q95 的合成检查在服务器指定环境通过；本机运行四格合成检查时因缺少 faiss import 失败，不将本机环境记为通过。独立review只核算已封存记录和抽样完整K4，未重算所有NN。
