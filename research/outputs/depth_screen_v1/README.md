# DINOv2 depth screen v1

**状态：FROZEN / NOT_RUN。** 原末两层 attention 限制实验检查固定中心的合成上下文漂移，未做中间层参考检索的缺陷筛查；不能将它的 NO_GO 外推为本次结果。此前将二者等同是错误，本方案独立检验层深对同预算检索的影响，不声称该比较有新颖性。

[冻结协议](protocol.json)固定第6层和第12层、相同八旋转参考及末层前景掩码、四个已暴露开发类、三 reference seed、K1/K4；604个前向上限含四个官方末层特征 parity。完整分数封存后才读取开发 GT，报告图像 AUROC/AP 与异常图 patch-grid AP，后者不是 pixel AP/AUPRO。执行前须通过固定文件/数据哈希及 GPU/FAISS parity，并在结果解释前将末层分数与已封存 RotRef A0 的1,344行比较；失败停止，不调参。候选资格门槛、预算及不确定性见协议。无训练、确认数据或泛化主张。

运行器 [run_depth_screen.py](../../../scripts/p1/run_depth_screen.py)，分析器 [analyze_depth_screen.py](../../../scripts/p1/analyze_depth_screen.py)。所有 GPU 工作限定 kliang-server / kgliang033；保存独立运行目录、PID、日志和结果后更新本入口。
