# Global descriptor complementarity screen v1

**状态：SCREEN_CRITERIA_NOT_MET，固定候选停止；广义研究目标继续。** 对既有开发漏检的事后检查提出一个固定问题：冻结 DINOv2 的全图 CLS 距离是否能补充 patch top1% 基线，并且优于同一次前向得到的 patch 均值全图描述符？CLS/均值是简单已有表征，不作新颖性主张，也不能单独给出缺陷定位。

[协议](protocol.json)固定三臂：原有八旋转 K4 patch top1%，CLS 32参考视图1NN，未遮罩 patch 向量均值的32参考视图1NN。后两臂同输入、同模型、同正常参考和全图特征预算；patch臂保留原查询PCA mask。选择清单的图像角色在评分前加载，评分公式不依赖标签；分数封存后使用开发图像标签比较两个全局臂各自与patch阈值决策作 OR 的漏检救回及新增误报。每臂独立normal-only阈值，OR 没有联合 FPR 保证；筛查门槛、随机seed和输入不事后调整。预检与执行按清单对48份已选开发GT mask读取字节计算SHA，但本筛查不解码或使用mask像素；不读取确认数据。

[运行器](../../../scripts/p1/run_global_descriptor_screen.py)和[分析器](../../../scripts/p1/analyze_global_descriptor_screen.py)已哈希冻结；预算604次前向（含4次官方patch特征parity）、900秒、零训练，使用 kliang-server / kgliang033。结果解释前检查672个patch基线分数、4次特征和36次距离parity。数据为已暴露开发样本，三seed重用同一图；不作定位、因果、独立确认或方法有效性结论。

## 开发筛查结果

CLS 与 patch 基线按各自正常校准阈值作诊断 OR：跨三个参考 seed 平均挽回 **2.33/48** 个异常漏检，新增 **1.33/48** 个正常误报；预设挽回门槛为至少 3，因此未通过。均值 patch 对照分别为 1.33 和 3.33。每类 CLS 挽回/新增误报依次为 pcb1 1.33/1、macaroni1 1/0.33、capsules 0/0、cashew 0/0。三个 seed 使用同一批图片，这不是 144 个独立异常。不能由此认定 CLS 没有价值，也不能视为方法有效性或定位结果。

[汇总](attempt01/analysis/summary.json)、[逐组指标](attempt01/analysis/metrics.json)、[成对决策](attempt01/analysis/comparisons.json)、[独立算术复核](attempt01/analysis/independent_audit.json)和[传输哈希清单](attempt01/transfer_manifest.json)保留固定结果。604 次前向、2,016 行评分、672 行 patch 基线最大差 0；4 次特征 parity 最大差 0，36 次距离 parity 最大差 1.11e-6、最近邻索引分歧 0。独立复核 36 组指标、24 组成对比较及门槛，最大算术误差 2.23e-16。运行使用共享 A6000，约 103.7 秒，无训练。

每个阈值独立由 32 个正常校准样本设定，OR 的联合误报率没有保证；48 个正常和 48 个异常均为已暴露开发图像，未使用确认数据。文件预检哈希读取了开发 GT mask 字节，评分和本次分析均未解码 mask 像素。候选不做事后阈值或融合调参，后续寻找独立机制。
