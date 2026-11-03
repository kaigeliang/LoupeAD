# 分组交叉拟合与正则化：CPU开发性验证合同

2026-10-28用户授权落实上一轮建议。此轮使用[旧probe-transfer](../probe_transfer_v1/README.md)保存的96张normal来源响应，0新增encoder前向、不读取图像/GT/权重、不GPU。旧冻结协议/结果与3400累计前向不变。旧32fit/64screen均已暴露，现合并为开发重分析池，不能命名独立确认。

## 固定问题与对照

主问题为同算子、新来源预测的增量是否具有跨划分的一致方向；其次检验跨算子与空间打乱。模型仍是ridge，目标是原始signed ROI map delta，保留原图mask/ROI和全部编辑输出。每类单独拟合，不需旧class IQR归一化；目标缩放不是本轮新选择变量。所有位置/强度/编辑派生图按来源图片分组，参考bank继续为原K4/seed17，17/29/43在本轮仅为划分seed。

三recipe在完全相同来源划分上比较：raw_fixed(旧27controls，λ0.1)，dedup_fixed(固定删除四列，λ0.1)，dedup_nested(相同去冗余列，内层选λ)。每个recipe均有simple、+4 probe、+4 shuffled-probe三arm。shuffle沿用旧salt的图内非零循环置换，完整四维响应移位，其他controls/targets保持。

删除indices3 image_margin、4 local_margin、6 gray_mean、26 challenge_clipped_fraction。前三列有原图分数/ROI max/RGB均值的确定语义对应，保留其信息而去掉重复参数化；最后一列由shift/flip凸组合保证为0。浮点实现可能有微小舍入差，预检容差分别1e-6/1e-12，clip精确0。不删除其他高度相关但非确定冗余的列。raw→dedup改变的是ridge参数化及惩罚结构，不能预设收益。新旧实验同时改变训练来源数、评价集合、任务及聚合指标，不能把新旧差异单独归因于更多fit图；新三recipe的配对对比才对应具体设置差异。

## 嵌套分组与隔离

每类24来源，三个预定seed×4outer folds，每次18来源训练/6来源评价。按SHA256(salt|seed|image)排序后轮流分配fold，精确ID在prepare生成的splits.json封存。每个outer训练集再固定分3个inner folds，每次12来源训练/6来源验证。

每个class/seed/outer fold/训练算子分别拟合；shift模型的λ选择仅用shift的inner响应，flip同理。每个arm独立从mean-MSE目标λ=[0.01,0.1,1,10]中选择，所有arm享有相同搜索合同和来源划分。按inner验证来源等权MAE最小选λ；与最小值相差≤1e-12时取更大的λ。只在inner-train计算X均值/标准差（std<1e-12→1），截距不惩罚；选完在全部18 outer-train重新标准化并拟合。任何outer-evaluation来源或另一算子响应不得进入调λ。

同一个outer模型同时预测留出6来源的同算子和另一算子，不因同算子结果好坏跳过或追加跨算子配置。所有图在每次重复中恰有一次outer评价。完整保存inner划分、四λ验证损失、选择、outer标准化/系数与OOF预测。评估时先平均绝对误差，不能先平均预测构成额外ensemble。

## 效应定义与解释

对每类、每repeat、每arm、每mode，绝对误差按4位置×2强度×2训练算子×24来源等权平均得到MAE(c,r,a,mode)。主点值是dedup_nested同算子的

`Δ = mean_c [1 - mean_r MAE(c,r,probe,same) / mean_r MAE(c,r,simple,same)]`。

它是四类相对改善的宏平均。每repeat另计算`Δ_r = mean_c [1 - MAE(c,r,probe,same)/MAE(c,r,simple,same)]`，只用来描述划分敏感性；`mean_r Δ_r`不冒充主点值。raw_fixed与dedup_fixed按相同公式报告。分母≤1e-12时终点不可评、停止，不临时加epsilon。报告每类raw MAE、类相对改善、逐repeat效应、96个来源上的改善计数、同/跨算子与shuffle差异。

三个划分共享来源且训练集合重叠；本轮不把重复OOF当独立样本，也不计算忽略重拟合依赖而声称无条件有效的新置信区间。原实验CI与结论保持。新继续标记只是探索政策：

- 主Δ>1e-10且至少2/3 Δ_r>1e-10：EXPLORATORY_SIGNAL_FOR_CONFIRMATION，形成预定方向一致性线索，可考虑新数据确认；仍须结合实际效应和成本，不自动扩GPU。
- 否则若任一类平均相对改善>1e-10，且该类至少2/3划分同正：CLASS_SPECIFIC_EXPLORATORY_SIGNAL，仅类别局部线索。完整报告所有类别，不称预注册阳性组或空间机制。
- 否则NO_CONSISTENT_EXPLORATORY_SIGNAL，本轮未形成预设一致性线索，不等于已经证明无增量。

1e-10只避免浮点符号抖动，不是实用收益门槛。三个重复的符号不等于三个独立复现。主判断只针对nested同算子；跨算子与shuffle分别解释，不能用它们择优替换主终点，也不要求所有类/方向都正。baseline replacement=NOT_ASSESSED，无真实检测/FPR/召回/定位结论。

## 预算、冻结与停止

先将96测量文件核对原已审artifacts清单（清单SHA写死在protocol.json）；输入manifest、97份紧凑来源/manifest SHA、splits与科学源码经独立复核后封存并push，再执行一次完整CPU矩阵。外层模型864个，内层选λ拟合3456次，共4320次闭式ridge拟合；这些不是encoder前向。共82944个scalar预测，0新encoder/GPU，CPU矩阵墙时上限600秒。

身份变化、来源重叠、非finite、分母退化、预算/时间上限均STOP_ENGINEERING，保留失败，不自动重试/换参数。固定矩阵完成后停止；不加seed/λ/模型/类别，不择优重划分。数值结果独立CPU复核后交付。若需恢复，另存工程修订，不改变本合同的科学设置。原始source/run与其他任务/报告/Overleaf保持。
