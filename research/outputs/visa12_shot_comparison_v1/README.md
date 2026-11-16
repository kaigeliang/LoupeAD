# 完整 VisA12：1/4-shot 四方法对比

用户明确授权扩大至全部十二类；当前状态只维护于 [TASKPLAN](../../../TASKPLAN.md)。本目录保留冻结协议、代码与回执，运行结束后在这里汇总结果。

## 范围与方法

- VisA 全部12类、2162张测试图，seeds17/29/43；同一官方test图像在clean与shift_12_m8下评价。完整manifest既有K1=K4首张，四方法匹配参考身份。
- 原 HiFusion、AnomalyDINO_controlled、SubspaceAD、新结构 ContextRouteHi。baseline沿用前轮square448/native top1%受控实现，不冒称官方保长宽比实现；Subspace保留作者giant672、7层均值、30旋转、99% PCA及原始两次参考特征遍历。
- ContextRoute保持冻结的5/7上下文选择参考源、4/7细节匹配与原HiFusion融合读出。K1只存在一个参考源，必须与HiFusion所有分数、阈值和决策完全相同。不会为K1额外改方法。
- HiFusion/Context每类额外50正常图拟合尺度、50正常图校准阈值。baseline/Subspace不使用fit50；50cal仅用于固定阈值结果。因此本表的shot指参考库大小，不是总正常样本量，不能直接声称严格复现论文few-shot结果。

## 指标与复用

主指标按类取宏平均再汇总三个seed：Image AUROC、Recall@FPR≤5%，同时报告实际FPR；补充1/2/10%。每类seed的test正常分数降序取floor(alpha*N)下标为阈值，严格>，并列时保留实际短缺。此为描述性ROC工作点，不能解释为部署阈值。另以50张clean正常校准第49顺序统计量固定阈值，报告clean及shift实际FP/召回。

复用原Subspace全12类K4 clean及已封存三类K4 shift/cal；补跑其他9类K4 shift/cal及全部12类K1 clean/shift/cal。小模型原查询特征未完整保存，为共享K1/K4编码并计算扩展结构，统一重算12类；K4 clean原HiFusion逐图分数必须匹配历史封存值。参考和查询编码跨K与seed共享，共60012前向；Subspace新63单元30186前向，复用9单元shift与36单元clean。0梯度训练。

## 执行与审计

[protocol.json](protocol.json)冻结代码和全部输入SHA；prepare.py在kgliangserver核对数据字节、依赖源码/权重、划分互斥、位移像素与精确forward预算。独立代码复核后，controller.py顺序执行小模型、Subspace、最终评价，所有候选和Subspace封存后才读取标签计算指标。Subspace每个K4新单元先过2张clean正常旧分数parity，保留之前eager/不返回attention修改的资格限制，不能据此称与作者所有配置数值等价。

运行目录 `~/runs/visa12_shot_comparison_20261116`，GPU UUID在协议中。显存小模型上限8GiB；Subspace使用既有0.48 allocator配额，启动前要求24GiB空闲。顺序运行以限制占用；不停止他人任务。小模型12小时、Subspace36小时、合计51小时，Subspace单元90分钟；32GiB本任务文件上限；失败保留日志并停机，不自动改算法、增预算或重试。

这十二类均已有结果暴露，是扩大开发集覆盖，不是独立确认。seed标准差不等于独立测试置信区间。最终结果须核对完整144个类别×shot×seed×condition单元，再讨论是否提升；当前没有新结果。
