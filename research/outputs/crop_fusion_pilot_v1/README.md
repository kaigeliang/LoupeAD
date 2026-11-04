# 裁块融合：官方资格、缓存资格与四类小试

当前执行入口。完整设计仍为 `research/course/crop_fusion_v2`，冻结文件未改；本次用户只授权资格检查后的小试。

- 四类：VisA candle/pcb1、MVTec capsule/carpet；K4、seed0、clean，251全部正常测试图＋128异常（每类路径排序前32），80cal、16参考来源，0训练/额外拟合。
- 异常子集按路径取样可能偏向部分缺陷类型；历史测试已暴露。两类均值仅称各数据集的小试均值，不称12/15类成绩、鲁棒性或独立确认。
- 直接官方runner在27类first2cal×K1/K4做fresh双路径资格；keep严格相同，输入相同，特征/距离/分数/原尺寸热图2e-5门。MVTec2090候选逐视图核哈希/输入/来源；额外28正常视图probe，不用于拟合，grid因缺旋转正常probe预先拒用。
- 六臂：Template、AD_official、CropFusion_K、W_map_top1、HiCrop_only、LoFusion_K。官方分数保持native patch top1%；裁块和读出消融使用全尺寸热图top1%。每臂同20cal独立q95；测试图不选参数。
- 上限8000编码视图、总workflow7200秒、24GiB GPU/64GiB RAM/60GiB新磁盘、6CPU线程；资格2376＋probe28＋pilot5283＝7687上界，合格缓存仅可减少实际前向。共享GPU不做独占效率结论。AUPRO与正式效率矩阵不在此小试中运行。

实现入口：`scripts/crop_fusion/run.py` 先资格、再cache审计、通过才pilot并封存；`evaluate.py` 只评价封存结果，正常图用零GT，原分辨率pixelAUROC/AP含全部正常像素，固定hist+双精度/精确子集资格。`test_contract.py` CPU回归覆盖坐标/重叠、mask投影、官方读出分母、距离单位、模板几何、像素ties/正常标签。

A实现执行；B独立只读预审/结果复核，不修改A工作树。任务分支push不等于合并，报告保持不变。计算已完成，状态COMPLETE_EVALUATED_AWAITING_INDEPENDENT_REVIEW。379张test（251正常＋128异常）和80cal全部处理，原尺寸像素评价资格通过，11页变化图册生成；未进行全量扩展。

未经最终独立复核的初步读数：

| 方法 | 正常误报FP /251 | 异常漏检FN /128 |
|---|---:|---:|
| Template |49|89|
| AD_official |51|18|
| CropFusion_K |71|7|
| W_map_top1 |54|14|
| HiCrop_only |77|11|
| LoFusion_K |53|10|

裁块主候选少11次漏检但多20次误报，当前读数未满足“不增误报”的目标。最终B结果审计及A对新增FP/非GT救回的审图仍待完成；不据此调参或扩大实验。运行回执累计记账7565前向上界（含保守1次）、123旧缓存复用，墙钟4748.26秒（含正常资格、暂停修复等），GPU allocated峰值890845696字节，0训练。机器结果见evidence/evaluation.json、run_receipt.json及postprocess_receipt.json；大数组与完整图册在远端原目录保留。

执行中发现并保留两次技术停止：attempt01为无.git的vendored目录误读外层commit，在模型前停止；attempt02在第4张正常cal、0test时因局部CPU检索约60秒/图主动停止。执行修订 `execution_amendment.json` 仅把Hi/Lo全库精确L2转GPU FP32（TF32禁用），whole官方CPU FAISS保持；使用四类firstcal的32crop逐格CPU/GPU及8张组装图/分数误差2e-5门，全部通过才进test。321已有正常视图特征只读续用、未封存分数/阈值不复用。此前2725已完成前向加1可能在途中前向保守计入原8000上限，原7200秒墙钟继续计时（含编码暂停），不重置预算。此混合后端不能支持方法速度提升主张。

用户随后要求让已启动实验自行运行，停止聊天中的持续监控。单次 `scripts/crop_fusion/finish_run.py` 等待封存，依次调用冻结attempt03源码的评价器和图册生成器；不启动新实验、不重试失败、不重置原deadline。运行目录为 `kliang-server:/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104/attempt03`。完成后看 `postprocess_receipt.json`；自动计算完成仍待A/B结果验收。
