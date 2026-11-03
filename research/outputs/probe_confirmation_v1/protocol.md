# Capsules 新来源冻结模型确认协议

本轮只检验开发结果提示的 capsules 跨编辑算子预测增量。类别及跨算子终点由此前开发结果选定，随后在新图片评价前冻结。旧 probe_transfer 的 INCONCLUSIVE 与 refit 开发结果保持。研究收益、机制解释、baseline 替换分别判断。

## 输入与固定预测器

从课程 manifest 的 capsules/train/normal 按 SHA256(selection_salt|image) 排序，选择16张。排除旧 probe manifest 的 exclusions、96个来源、所有 references 与 parities；对排除池及新选图片核查 ID、文件 SHA、含尺寸的解码 RGB SHA、448 RGB SHA。无结果驱动筛选；不能据难度替换样本。这里的“新”只指未进入此前探针/重拟合开发池，不保证整个课程历史未曝光、近重复组或采集组独立，也不是外部数据集。

直接固定 probe_refit 的 capsules/dedup_nested 全部72个状态：12个(seed,fold) × 2个训练算子 × simple/probe/shuffle。保留各自预处理均值、标准差、系数、截距与既有正则参数。本轮零拟合、零参数选择、零模型挑选。simple含23个去冗余控制量；probe增加4个探针量；shuffle使用此前固定置乱规则。全部来源与状态在 manifest/models 中冻结。

每图完整保留旧版4个位置、line/chroma两强度探针、shift/flip两强度挑战，原生编辑后448处理；clean PCA mask对编辑固定，ROI与raw signed delta目标原样复用；编辑RMS能量作为控制量，不将目标除以RMS。完整来源要求4个anchor有效，全部编辑描述存在且能量>1e-6；不完整来源整体排除、不补抽。少于12个完整来源停止为 INCONCLUSIVE_SUPPORT；否则使用全部完整来源。

## 终点与不确定性

主终点为 cross：shift训练模型预测flip，flip训练模型预测shift。每张图先对每个模型预测计算绝对误差，再等权平均12个模型、2个训练方向、4个位置与2个强度，得到每个arm的来源级损失。整体相对改善=1−mean(L_probe)/mean(L_simple)。不平均每图比值、不先平均预测；12个相关拟合状态不当作独立重复。

固定seed20261029、10000次 paired source bootstrap。每次有放回抽取n个来源索引，所有arm、模型、方向、位置与强度一起抽取；重新计算均值之比，取2.5%/97.5%分位。此区间以固定模型组/参考库为条件，n=16为近似小样本精度，不保证检验功效或覆盖率。主cross simple→probe的点估计或bootstrap分母<=1e-12导致 INCONCLUSIVE_METRIC，不改epsilon、不重抽bootstrap。次要终点或描述量退化仅记null与原因，不改变主判定。

主CI下界>0：PROSPECTIVE_SOURCE_INCREMENT_SUPPORTED；上界<=0：NOT_SUPPORTED_NEW_SOURCES；否则 INCONCLUSIVE。零是无增量边界，不要求达到替换baseline的幅度。必须同时报告点估计和区间，INCONCLUSIVE不等于证明无潜力。同算子、probe对shuffle、双方向结果、来源胜数及逐来源leave-one-out影响均为次要/描述性分析，不反过来改变主判定。没有多终点择优通过。

## 预算、工程门禁与停止

旧forward ledger锁定3400次。新增16×34=544查询 + K4×8旋转=32参考 +2旧图full-grid parity=578，计划累计3978；新硬帽600、累计硬帽4000。调用encoder前记账，失败调用计入，无自动重试，不使用剩余22次追加来源。CPU整理和固定模型预测不消耗encoder预算。

parity取旧capsules来源按image排序前2张，raw grid与旧NPZ最大误差<=2e-5且keep mask逐项相等；每张新图clean/sham最大误差<=1e-6。权重、第三方版本、GPU UUID、旧模型/ledger/数组及新代码/输入哈希都要匹配；任何工程门禁、非有限值、OOM、预算超限则 STOP_ENGINEERING。模型初始化后至产物封存上限600秒；共享GPU时间标为shared。运行前记录GPU及进程归属，完成确认释放。

协议、源码、模型与来源清单经独立复核、提交并推送后才开始新推理。分析后独立重建固定预测和配对指标，核查编辑/数组与预算账本。本轮不以真实异常标签选参数，不能证明真实缺陷收益、一般跨族机制或CVPR可发表；replacement=NOT_ASSESSED。结果无论正负均结束本轮，不自动扩展阶段B。
