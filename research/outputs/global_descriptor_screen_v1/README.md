# Global descriptor complementarity screen v1

**状态：FROZEN / NOT_RUN。** 对既有开发漏检的事后检查提出一个固定问题：冻结 DINOv2 的全图 CLS 距离是否能补充 patch top1% 基线，并且优于同一次前向得到的 patch 均值全图描述符？CLS/均值是简单已有表征，不作新颖性主张，也不能单独给出缺陷定位。

[协议](protocol.json)固定三臂：原有八旋转 K4 patch top1%，CLS 32参考视图1NN，未遮罩 patch 向量均值的32参考视图1NN。后两臂同输入、同模型、同正常参考和全图特征预算；patch臂保留原查询PCA mask。选择清单的图像角色在评分前加载，评分公式不依赖标签；分数封存后使用开发图像标签比较两个全局臂各自与patch阈值决策作 OR 的漏检救回及新增误报。每臂独立normal-only阈值，OR 没有联合 FPR 保证；筛查门槛、随机seed和输入不事后调整。预检与执行按清单对48份已选开发GT mask读取字节计算SHA，但本筛查不解码或使用mask像素；不读取确认数据。

[运行器](../../../scripts/p1/run_global_descriptor_screen.py)和[分析器](../../../scripts/p1/analyze_global_descriptor_screen.py)已哈希冻结；预算604次前向（含4次官方patch特征parity）、900秒、零训练，使用 kliang-server / kgliang033。结果解释前检查672个patch基线分数、4次特征和36次距离parity。数据为已暴露开发样本，三seed重用同一图；不作定位、因果、独立确认或方法有效性结论。
