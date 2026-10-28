# 能量参数化与稳健读出：冻结CPU探索协议

假说：以已知编辑能量控制响应幅度，并使用Huber损失，可能缓解跨算子readout失配；在修正读出后，局部探针可能仍有额外信息。energy模型是结构约束/交互参数化，不是纯单位变换；收益不自动证明尺度差的因果解释。

## 数据与矩阵

只复用capsules旧24来源与已曝光16来源的保存编辑响应。旧24沿用seeds17/29/43、4个outer source folds（18训练/6评价），训练18内沿用3个inner source folds（12训练/6验证）。后16从不用于拟合或选λ，但此前结果参与了新设计，因此称exposed16 replay，不称独立确认。旧冻结判定/产物保持。

完整2×2：raw_ridge、energy_ridge、raw_huber、energy_huber；每个recipe都有simple/probe/shuffle三个同条件臂。输入沿用23去冗余controls；后两臂分别增加4个原始探针响应或固定位置置乱响应。主recipe事先指定energy_huber，主评价cross，另三recipe为消融，same为次要。不能看结果后改主recipe。

## 参数化与拟合

训练折内重新计算x均值、SD（SD<1e-12置1）；t=mean(abs(y_train))，m=median(edit_energy_train)。t或m<=1e-12或能量非正即停止，不调floor。raw的s=1，energy的s=e/m。预测为 t*s*(b+z beta)，目标残差是 y/t−s*(b+z beta)。测试时使用该模型训练算子的t/m/均值/SD，不读取测试目标。energy强制e=0时输出0，且引入能量与controls/probes的乘积作用。已知合成编辑能量不等于真实未知缺陷的可用输入。

优化 mean(loss(residual)) + lambda*||beta||²/2，截距b不惩罚。ridge loss=r²/2；Huber delta固定0.1：|r|<=delta时r²/2，否则delta*(|r|−delta/2)。不把残差改成y/(t*s)形式，不额外按能量加权。四recipe都在原始响应单位按来源等权MAE选择lambda=[0.01,0.1,1,10]；误差差<=1e-12选较大lambda。每个inner训练折独立重算所有尺度，禁止复用outer尺度。固定grid边界命中如实报告，不扩grid。

ridge直接线性求解。Huber固定零斜率、median(y_train/t)截距初值，使用SciPy L-BFGS-B，maxiter1000/maxfun20000/maxls40/ftol1e-14/gtol1e-8；必须success且最终无穷范数梯度<=1e-5，非有限或失败即STOP_ENGINEERING，不自动换优化器/重试。优化选项含义依据[官方文档](https://docs.scipy.org/doc/scipy/reference/optimize.minimize-lbfgsb.html)，实际版本记入attempt。

## 强简单参考与归因

每个outer训练集单独建立：zero固定响应0；train_median为训练响应中位数；energy_only预测e*a，a为y/e按权重e计算的加权中位数（累计权重首次>=一半取左值）。后两者分别是原始MAE的最优常数/纯能量比例参考，不使用评价目标。均按同一个模型组/评价来源聚合。

“读出修正收益”=energy_huber simple相对raw_ridge simple的MAE改善；“探针增量”=energy_huber probe相对matched simple，并同时对照shuffle、zero、train_median、energy_only。读出修正不能冒充探针贡献。完整报告四recipe、两方向、old OOF/replay两表，先绝对误差后模型组平均，再来源等权，禁止先平均预测。3旧split/12新state group相关，正负计数仅描述。

主探针增量、校准收益及对照给paired source bootstrap10000次、seed20261030；每次重新计算均值之比，完整模型/算子/强度/锚点随来源抽样。区间仅是固定设计/已知数据条件的描述，不校正反复开发选择，不是独立有效性证明。分母<=1e-12记未定义，不改指标。

事先设置探针额外改善5%、读出修正10%为实用目标，分别报告是否达到及连续效应；这些不是研究价值、显著性、baseline替换或投稿门槛。最终仍需检查强简单参考及方向代价，不能只以某一个目标通过宣布方法成功。

## 预算与停止

24个outer/算子组合×4recipes×3arms×(4lambda×3inner+1outer)=3744次readout拟合；每个outer/算子另2个参考估计，共48次，合计3792。拟合调用前记账，失败也计数；CPU上限600秒；新增encoder=0，累计科学前向仍3978/4000。独立审核复算成本另计，明确不产生新数据证据。固定矩阵完成即停止；不追加类别、子集、lambda、模型或GPU阶段B，不因结果边界而重跑。

所有输入、源码、协议与独立复核回执在执行前封存并提交。重复调用拒绝已有输出目录；完整保留失败记录。科研结论只标EXPLORATORY_REPLAY，replacement=NOT_ASSESSED，不能宣称真实异常检测或CVPR贡献已获确认。
