# 固定正常锚点的局部结构残差

当前状态：FROZEN / READY_TO_RUN，无检测收益结论。相位配对响应固定方案失败后，继续检验独立的空间邻域假设；仅 `kliang-server/kgliang033`，复用封存特征，0新增模型前向、0训练。

[协议](protocol.json)与[查重记录](prior_art.json)在本候选实际评分前冻结。PNI已有邻域条件正常建模，PatchCore已有局部特征聚合，CPR已有几何约束参考检索；不将“使用邻域”称为创新。这里仅检查原1NN锚点周围的定向特征差能否补充原检测距离：`mean_right/down ||(q_neighbor-q_center)-(r_neighbor-r_center)||²`。共同特征向量偏移在差分中抵消，但不能保证真实图像光照不变或缺陷因果解释。

对照为三个对应位置的距离均值、三个特征求和后归一化的描述符距离、右下方向交换、参考图局部梯度能量（非kNN密度）、正常参考库的逐维典型梯度，以及phase0距离；全部固定原锚点，不重新检索。各自normal-fit标准化后与既有TTA取max，留单路分数；主臂与控制集合预先指定。上下邻域之外的半径、权重和融合不扫描。

上游相位实验保存271张图片的全部特征，本次只用phase0并保持原坐标、有效reference bank、nearest index和query共同前景支持。四类/三seed/96历史开发查询、16fit＋16cal预算与上游相同；图像及分数封存身份由上游receipt/scoreseal及每个feature哈希绑定。异常标签在新分数封存后才用于性能评价，不读取GT mask。既有TTA八角度bank/四旋转query的支持和成本仍不同，不称同支持TTA；无独立确认或像素定位结论。

入口 [screen_anchor_neighborhood_residual.py](../../../scripts/research/screen_anchor_neighborhood_residual.py)：`--protocol protocol.json --phase-root UPSTREAM_ATTEMPT --output NEW_DIR`；独立审核 [audit_anchor_neighborhood_residual.py](../../../scripts/research/audit_anchor_neighborhood_residual.py)。`--self-test`只验证合成合同。共享服务器CPU最多2线程、600秒硬超时，0新GPU前向；失败保留并停止此固定版本，不调参。

远端run根 `/data/disk1/home/kgliang033/runs/terra_anchor_neighborhood_20261027_v1`。科学结果待真实评分及独立审核后填写；代码就绪不等于方法有效。
