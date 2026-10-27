# Local score contrast screen v1

**状态：FROZEN / NOT_RUN。** 事后K4开发检查发现15张跨seed持续漏检图的最高1%分数网格均含GT阳性格，但任何命中只要求单格内GT占用大于零，并不代表充分定位。该观察引出固定的 query-score-space 局部对比假设，不能作为确认或因果证据。

[协议](protocol.json)固定同样的 K4 特征与mask，比较原始1NN、减全图kept-cell中位数、减9×9去中心3×3环内中位数、以及同mask下打乱邻域分数的局部中位数；少于8个环内邻居时用全图中位数，逐查询记录回退。该已知风格的局部算子不作新颖性主张；它不是此前已停止的参考见证 ContextNormal，旧 top-only 和 ContextNormal 的 NO_GO 不改变。资格同时要求超越打乱与全图简单对照、保护原始基线和网格定位；参数、单次打乱与停止规则不事后调整。

[执行器](../../../scripts/p1/run_local_contrast_screen.py)和[分析器](../../../scripts/p1/analyze_local_contrast_screen.py)已哈希冻结。预算600 encoder前向/900秒、无训练，kliang-server / kgliang033；评分全部封存后读取开发GT，分析前核对672行K4原基线。报告 mask 回退率、GPU/FAISS parity和共享GPU时长；不读取确认集或声称完整像素定位。
