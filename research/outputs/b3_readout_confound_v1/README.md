# B3 全分辨率读出与融合混杂审计

状态：**重渲染、校准及配对分析完成，独立结果复核通过。** 用户要求核验跨层地图并检查B3混杂；[执行合同](contract.json)及评分器在commit `6056e2e1`先冻结。范围是四类历史已曝光正常251＋路径前32异常/类＝128，K4/seed0；每类20张normal calibration；所有结果为历史开发诊断。

## 资产和流程

- 输入绑定A4 manifest、B1/B2预测与校准封存和B3银行、阈值/分数封存。80个cal和379个test的key/角色/类别/原图几何、地图SHA、L9/L12 grid/finite/native top1全量核对。逐图以`cv2 INTER_LINEAR`上采样至原始H×W，Gaussian σ=4，float64；**758张test层地图全部匹配原B2完整渲染SHA**。cal无既有逐图render SHA，核原grid文件及尺寸而非冒称有该哈希。
- 逐类从B3既存像素加权正常cal bank读取L9/L12 right-inclusive ECDF；对每张render map前1%像素逐像素应用ECDF，float32后取均值。每类首张cal的两个层以完整像素CDF再取top1对照，误差<1e−7；不是对原始top1均值只做一次CDF。bank和q95均基于同一20cal，cal自身进入bank，存在self-inclusion；不是独立cal。
- 80张cal先得到raw render与single-layer rank四臂（L9/L12）并各类各臂linear q95封存，之后才处理379个test；join既有封存历史标签及B3融合分数前再核seal。每个比较臂使用自己阈值，不跨不同分数尺度套阈值。原B3两条融合臂沿用其已封存scores/q95。
- 全过程CPU，0新NN、encoder、GPU或原始GT解码；主体wall 108.69秒、峰RSS 612232 KiB，单线程设置，资源上限3600秒/8 GiB/100 MiB输出。CPU峰值/运行时间并不代表完整模型推理效率。回执见[预测封存](attempt01/prediction_seal.json)、[校准封存](attempt01/calibration_seal.json)及[独立复核](attempt01/independent_review.json)。独立复核8个bank SHA、全部379图7臂报警与24个q95、8123项断言；另每类1 cal＋1 test共8真图×两层独立复算。全图ECDF与先选top再ECDF误差0；与生产者rank结果的抽样最大差1.19e−7（float32求和次序），样本差不是全量误差界。

## 图像级结果

| 数据类别 | L12 native FP/FN | L12 rendered FP/FN | L12 ECDF FP/FN | L9 rendered FP/FN | L9 ECDF FP/FN | B3 L12+L9 FP/FN | B3 L12+L6+L3 FP/FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| candle（100正常/32异常） | 16/6 | 18/3 | 20/3 | 23/1 | 36/0 | 32/0 | 37/0 |
| pcb1（100/32） | 21/8 | 25/3 | 23/1 | 29/2 | 39/0 | 27/1 | 27/0 |
| capsule（23/32） | 5/4 | 4/8 | 3/11 | 2/5 | 2/11 | 2/11 | 0/15 |
| carpet（28/32） | 9/0 | 7/0 | 6/0 | 7/0 | 7/0 | 10/0 | 8/0 |
| 合计（251/128） | 51/18 | 54/14 | 52/15 | 61/8 | 84/11 | 71/12 | 72/15 |

各臂的图像AUROC及类别分层见[完整汇总](attempt01/analysis.json)，每图各分数、阈值与报警见[配对记录](attempt01/paired_predictions.csv)。总数是不同类别的图像数合计，不是跨seed扩增。

## 各步工作点的配对迁移

| 配对 | 正常新增 / 移除 FP | 异常救回 FN / 丢失 TP |
|---|---:|---:|
| L12 native → L12 rendered raw | 6 / 3 | 8 / 4 |
| L12 rendered raw → L12 rendered ECDF | 3 / 5 | 3 / 4 |
| L12 rendered ECDF → B3 L12+L9融合 | 22 / 3 | 4 / 1 |
| L12 native → B3 L12+L9融合 | 26 / 6 | 13 / 7 |

以上是顺序对照的**配对判断差异**，每一步也改变对应正常q95；不能将这些数量相加当因果贡献，也不能认为单靠读出解释B3全部差异。与其同层、同ECDF、同全图读出的 L12 rank 对照相比，融合仍有22个新增FP、3个移除FP、4个异常救回和1个TP丢失，说明融合对实际历史工作点仍有可观察的附加变化；capsule的FN从render raw 8增至L12 rank 11，而融合也为11，提示该类部分退化在融合前已出现。因为cal固定且已曝光，这些差异仅说明该有限数据的混杂与代价，不能证明泛化能力、独立异常风险或因果机制。

L9单层变化亦与融合不同：在历史数据，render L9为61FP/8FN、ECDF L9为84FP/11FN，简单单层对照没有免除FP/FN权衡。继续研究时需预先固定新物理来源、cal样本与异常评价角色，不能按本次已见标签调权、改阈值或把现结果重标为确认集。
