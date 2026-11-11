# Score Perturbation × Calibration Interaction

状态：**M1完成及独立复核通过 / M3已有分数基线和L12文件bootstrap完成 / M2资产预检通过、数值资格与正式运行未执行**。用户要求按 Notion 第33节开始下一步；本轮只复用已曝光正常数据与既有封存图，不读异常GT、不做新1NN/encoder/GPU/训练，不改第32节固定阈值。原物理来源资格仍 BLOCKED，同一 query 跨32个 bank 是重复测量。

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

## M2：资产预检和明确未运行边界

[M2资产回执](m2_asset_preflight.json)在服务器只读检查464份特征：128 base参考视图、256候选参考视图、80 normal calibration；全部SHA、grid、L9/L12 shape、float32、finite通过。80个cal的RIA与B2 sealed keep全相同，从B2旧map按原native top1%重放两层分数均0误差；4类20cal在已有manifest中与query/reference的**文件身份**互斥。上述文件和数组及keep、旧分数由独立reviewer再检查；相同文件身份不代表采集来源独立。预检耗时38.42秒，峰RSS 48,128 KiB，无新NN/GT/encoder/GPU。

RIA仅有seed0的L12四来源cal距离；新seed1/2的cal仅有两个整K4 bank的聚合分数，不能还原每个新增参考文件各自的距离，更不能精确还原32个单替换bank的20cal分数与q95。该判断限定当前盘点清单，非服务器全域穷尽搜索。M2需要合格的新增逐文件cal距离缓存或新的CPU 1NN；四类1图 parity和 M2 2×2 交互**NOT RUN**。不能使用历史query代替cal，不能把过去两个完整seed bank阈值伪装成单替换bank阈值。

[执行合同草案](m2_execution_contract.draft.json)不可执行：建议先四类各1个cal、两层96次单文件距离搜索＋24次完整bank直接检查；若正式不复用资格结果，全量上限1920次源距离搜索，加资格总上限2040次。正式构造5,120个replacement cal分数、256个bank-specific q95，仅用封存的16,064正常query分数做2×2描述性组合。候选上限6 CPU线程、总7200秒、16 GiB RAM、2 GiB输出；这是可审议上限，非实测或最终授权。源码/执行器尚未实现，parity和吞吐未实测，正式合同及输出空间须重新核验。

2026-11-11 09:40/09:41 Asia/Shanghai的只读服务器检查：原 `/data/disk1/.../runs` 挂载仅 **87,117,824 bytes 可用（约83 MiB）**，低于拟议2 GiB上限，因此原输出路径资源预检 **BLOCKED**；同次 `/tmp` 所在根分区显示约84 GiB可用，但权限/配额、生命周期、容量预留与迁移尚未资格化，不据此宣称可执行。磁盘读数会变化。不得清理其他任务数据或覆盖封存运行；只在未来新执行前重查并资格化输出位置。用户本轮授权M1与M2预检，不自动启动新的calibration 1NN。

## 继续 / 停止判断

**M1/M3 描述完成；M2 BLOCKED / NOT RUN；研究方向 NOT DECIDED。** M1 有连续扰动和类别差异，但既有query已曝光、无严格 held-out、普通bootstrap和replacement共享原参考、LOO存在数学耦合；因此不满足“跨类别稳定、超越强基线且可迁移”的方法证据，更不能宣称简单基线已解释全部变化。若继续，应先完成真实输出空间资格，审阅独立执行器和具体合同，再做正常cal的小规模数值资格；仍不能用这些数据宣称独立来源或异常FN预测。
