# 深层特征跨位置／严格同格缓存对照

协议与缓存身份已冻结，A7项CPU通过、B独立5项CPU通过；**尚未运行新的同格对照，等待最终预审**。用户2026-11-08授权原四类stageA，正常test全部251张、128张原预选异常、80cal、K4 seed0；不运行第二阶段、全量、新encoder、训练或GPU。当前状态只看[TASKPLAN](../../../TASKPLAN.md)。

问题：在相同最终DINO特征、归一化距离、query keep、地图后处理和同一读出下，把跨位置NN限制成32个source-angle同格候选，会损失多少？本轮是已曝光数据的归因对照，不是改进方法或独立确认。

[历史去重](history_reuse.json)与[B历史复核](b_history_review.json)：旧spatial_reference_screen是identity K4半径.125的邻域约束，旧cohort/seed/校准和网格AP；原负结果保留，不能替代当前严格同格32候选。覆盖聚合、位置尾部校正和raw/stem同格也不等价。复用已有跨位置分数/精确像素指标与所有whole深层特征；缺少的同格控制从缓存计算。

四臂为Cross_native／Same_native与Cross_rendered／Same_rendered，分别在原patch-grid top1%和原图map top1%内配对。后两项是固定读出控制，不用它们事后替换主要结果。每臂仅同20cal linear q95；同格检索不使用GT或test标签。候选范围和候选数量一同改变，因此本轮不能把全部差异单独归因物理配准。

[协议](protocol.json)、[587份特征目录](cache_inventory.json)及[A CPU回执](cpu_qualification.json)已冻结；原生网格、reference/cal/test身份、8旋转和环境通过缓存元数据检查。所有四类官方正常probe资格通过后才运行新的同格test评分；GT只在新score seal后用于精确全正常像素评价和配对诊断。旧ContextMixture NO_GO及所有原封存字节保持。
