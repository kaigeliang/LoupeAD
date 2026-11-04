# 裁块融合：官方资格、缓存资格与四类小试

当前执行入口。完整设计仍为 `research/course/crop_fusion_v2`，冻结文件未改；本次用户只授权资格检查后的小试。

- 四类：VisA candle/pcb1、MVTec capsule/carpet；K4、seed0、clean，251全部正常测试图＋128异常（每类路径排序前32），80cal、16参考来源，0训练/额外拟合。
- 异常子集按路径取样可能偏向部分缺陷类型；历史测试已暴露。两类均值仅称各数据集的小试均值，不称12/15类成绩、鲁棒性或独立确认。
- 直接官方runner在27类first2cal×K1/K4做fresh双路径资格；keep严格相同，输入相同，特征/距离/分数/原尺寸热图2e-5门。MVTec2090候选逐视图核哈希/输入/来源；额外28正常视图probe，不用于拟合，grid因缺旋转正常probe预先拒用。
- 六臂：Template、AD_official、CropFusion_K、W_map_top1、HiCrop_only、LoFusion_K。官方分数保持native patch top1%；裁块和读出消融使用全尺寸热图top1%。每臂同20cal独立q95；测试图不选参数。
- 上限8000编码视图、总workflow7200秒、24GiB GPU/64GiB RAM/60GiB新磁盘、6CPU线程；资格2376＋probe28＋pilot5283＝7687上界，合格缓存仅可减少实际前向。共享GPU不做独占效率结论。AUPRO与正式效率矩阵不在此小试中运行。

实现入口：`scripts/crop_fusion/run.py` 先资格、再cache审计、通过才pilot并封存；`evaluate.py` 只评价封存结果，正常图用零GT，原分辨率pixelAUROC/AP含全部正常像素，固定hist+双精度/精确子集资格。`test_contract.py` CPU回归覆盖坐标/重叠、mask投影、官方读出分母、距离单位、模板几何、像素ties/正常标签。

A实现执行；B独立只读预审/结果复核，不修改A工作树。任务分支push不等于合并，报告保持不变。结果及实际成本待回执填写。
