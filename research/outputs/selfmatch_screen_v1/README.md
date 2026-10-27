# Same-image nonlocal matching screen v1

**状态：FROZEN / NOT_RUN。** 事后查看两张已暴露 macaroni1 持续漏检图发现多个相似实例；这不代表其他样本。固定筛查检验同一图像中远离当前patch的特征是否提供额外信号，而不是把网格距离等同于不同物体。查询图自身参与参考，因此本方法是逐图 transductive；异常重复、单物体及同一物体远处区域都可能导致错误匹配。

[协议](protocol.json)固定五臂：外部正常参考1NN、同图非局部1NN、同图等候选数随机1NN，以及外部距离分别与两种同图距离取逐格最大值。每个自查询patch严格排除自身；空间距离 Chebyshev >4，随机控制对每个patch保留同样候选数。所有输入、查询mask、K4、三seed和normal-only阈值保持一致；低于8个候选即停止，不能静默放宽。数据驱动的筛查线要求融合臂胜过匹配数量的随机控制并保护外部基线；只有一个固定随机抽样，不能估计抽样方差。

同图参考的思路已有 [INP-Former](https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf) 近邻；该论文通过学习的原型和重建利用测试图内信息，本筛查只是无训练的简单距离机制，不复现论文、不主张新颖。这里没有部件语义mask或人工标注，不恢复此前撤回的RGB部件代理任务。

[运行器](../../../scripts/p1/run_selfmatch_screen.py)和[分析器](../../../scripts/p1/analyze_selfmatch_screen.py)哈希冻结；预算600次前向/900秒、零训练，只用 kliang-server / kgliang033。分数全部封存后才读取开发GT；比较672行外部基线、12项外部FAISS及64项同图FAISS检查，记录同图候选数。无确认集、正式像素定位或方法GO。
