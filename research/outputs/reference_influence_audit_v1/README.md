# Reference Influence Audit v1

用户授权：2026-11-09「继续完成 audit，验证流程后运行 LOO 并报告结果」。范围是 [Notion 冻结计划](https://app.notion.com/p/4137f2177a27812c9180d7c9972bbaa0)：四类历史开发集、K4 seed0、每来源8旋转、80 calibration / 379 test；不训练、不做新 encoder/GPU 前向、不加入辅助数据或独立确认集。预测及阈值封存后评价 GT。Source 是参考文件，不代表独立物理采集；硬 minimum 的 influence 等于带 source 标签的 best–second margin。

状态：COMPLETE / 技术重放通过 / 固定假设 NO-GO。初步[缓存核查](cache_qualification.md)完成；CPU source/full、直接 K3 LOO 与固定阈值单调性合成检查通过，像素 AP/AUROC/AUPRO tie-group 算法与 sklearn 合成对照通过。真实运行在 kliang-server `runs/reference_influence_audit_v1_20261109/attempt02`；原缓存与历史结果均只读。脚本分别负责[评分封存](../../../scripts/reference_influence/run.py)、[图像评价](../../../scripts/reference_influence/evaluate.py)、[像素评价](../../../scripts/reference_influence/pixel.py)。完整来源顺序为参考路径、角度、token index；top-1%格在分数并列时采用排序后的高索引确定成员。独立审查发现 attempt01 在阈值封存前开始 test 评分，已停止并保留，不纳入结果。attempt02 先封存全部80cal和阈值，再进入 test；绑定输入、源码哈希并增加 LOO 重复性检查。像素大同分组采用有界分块并通过210万元素对照。最终结果与限制见下文。

## 已封存图像结果

attempt02 459条预测及maps封存，末尾587个缓存hash不变；Full-K4 native grid、native image score、历史test rendered map 最大误差均为0。4类80cal的K4阈值逐类等于旧值。LOO重复性和直接K3是每类首张cal抽检；并非所有459张独立重算。一次运行耗时1848.99秒，CPU共享，0 encoder/GPU/GT mask解码。评分器读入包含标签字段的历史contract，但不使用标签字段；四类阈值在test评分前封存，预测封存后才进行图像评价。

| 类别 | Full-K4 FP/FN | LOO1 own FP/FN | LOO2 own FP/FN | LOO3 own FP/FN | LOO4 own FP/FN |
|---|---:|---:|---:|---:|---:|
| candle | 16/6 | 21/3 | 16/3 | 14/8 | 19/5 |
| pcb1 | 21/8 | 12/11 | 19/10 | 22/11 | 19/12 |
| capsule | 5/4 | 2/22 | 5/4 | 5/4 | 9/3 |
| carpet | 9/0 | 10/0 | 9/0 | 8/0 | 8/0 |

编号按该类参考路径排序，不能视为类别间共享来源。以上为各LOO使用独立20-normal linear q95；对应固定K4阈值与逐图变化见 [image_evaluation.json](image_evaluation.json) / [paired_changes.json](paired_changes.json)。例如 candle LOO2 救回3个原FN，同时新增1个FP、移除1个原FP；capsule LOO1 救回1个原FN，却丢失19个原TP，其q95由0.19557升至0.35208。固定K4阈值下所有删除都未消除原FP或丢失原TP；如pcb1 LOO1救回2 FN但新增22 FP。完整四类未显示跨两个类别一致、净代价可接受的FN救回；仅单seed且图像统计是探索性证据。独立审查重算全部3,032条配对记录，32个组计数一致，459条原始score逐项一致，固定阈值单调性成立。固定假设为 NO-GO：仅一个类别的一个来源达到救回多于新增FP，未满足至少两类的预设门；结果受单seed与历史开发集限制，不能后选来源作为算法。像素结果见下表。

## 像素结果（%，历史开发集）

每个单元格为 Pixel AP / Pixel AUROC / AUPRO@0.30。四连通区域等权、包含全部正常像素；区域权重 float32，分数组内精确合并。

| 类别 | Full-K4 | LOO1 | LOO2 | LOO3 | LOO4 |
|---|---|---|---|---|---|
| visa/candle | 22.47 / 98.69 / 95.23 | 21.62 / 98.61 / 94.70 | 24.35 / 98.70 / 95.32 | 22.20 / 98.66 / 94.88 | 20.51 / 98.61 / 95.03 |
| visa/pcb1 | 17.84 / 99.39 / 93.05 | 19.33 / 99.29 / 91.89 | 15.76 / 99.28 / 91.91 | 16.89 / 99.42 / 95.13 | 17.08 / 99.31 / 92.10 |
| mvtec_ad/capsule | 38.95 / 98.26 / 98.18 | 24.76 / 97.80 / 97.28 | 39.16 / 98.21 / 98.18 | 39.05 / 98.19 / 98.14 | 36.87 / 98.18 / 97.94 |
| mvtec_ad/carpet | 82.71 / 99.64 / 98.85 | 81.96 / 99.63 / 98.81 | 82.54 / 99.64 / 98.93 | 82.65 / 99.64 / 98.85 | 82.95 / 99.64 / 98.85 |

Full-K4 四类等权 Pixel AP 为 40.49%。按各类路径排序的同一 LOO 编号并非可跨类比较的共同来源；未以历史 test 挑选来源。[完整机器结果](pixel_evaluation.json)及[封存](pixel_evaluation_seal.json)。像素计算使用已封存native grids、原几何线性插值和 sigma=4 Gaussian；normal mask全零，异常mask逐个验证SHA。

本轮核实的是缓存反事实敏感性，不是独立推理或因果证明。原始 attempt01 因 test 先于阈值封存而中止保留；仅 attempt02 计入。四类均为历史开发集、seed=0，无法证明跨seed泛化。winner份额只在足够非零 kept 格时解释；459中test诊断均满足该条件。AUPRO权重float32可能带微小数值舍入。

独立复核：20组像素结果及封存/源码SHA一致，Full-K4四类Pixel AP/AUROC与历史Cross_native逐类一致（最大绝对差分别3.33e-16、4.44e-15）；这是结果复核，不是独立重跑全量像素排序。历史对照无可直接比较AUPRO。
