# K4 reference-source consensus screen v1

**状态：FROZEN / NOT_RUN。** 该固定筛查比较全库1NN与每个参考文件分别1NN后的四值中位数，检验单一参考近邻是否掩盖异常信号；正常图之间的真实外观差异也可能使该选择增加误报。参考文件的采集组独立性未知，不能称为独立采样。本方案没有新颖性主张。

[协议](protocol.json)固定三个臂：全库1NN、四参考文件组的最近距离中位数，以及将完全相同的 bank token 随机打乱后按相同组大小分组的中位数。每类和seed只使用一个预先确定的打乱分组；每个查询的两种分组最小值须复现全库距离。K4、三seed、四开发类、查询 mask 与正常校准保持原 RotRef 预算。完成所有评分并封存后才读取开发GT；分析前须核对672行K4全库基线分数。[运行器](../../../scripts/p1/run_source_consensus_screen.py)与[分析器](../../../scripts/p1/analyze_source_consensus_screen.py)已哈希冻结，预算600前向/900秒、不训练；仅 kliang-server / kgliang033。完整定位、独立确认和因果/有效性结论均不在首轮范围内。
