# 同参考锚点的跨深度距离差：固定开发筛查

**状态：FROZEN / NOT_RUN。** 先前单独第6层检索未达筛查条件，本轮不改判旧结果；提出新假设：末层选中的正常patch在浅层可能仍与查询细节不符，即使另一个浅层patch可以很好匹配。候选将该“同参考锚点浅层距离−浅层自由最近距离”的非负差，按固定0.5权重加到末层1NN距离。没有真实缺陷标签参与定义。

| 相关方法与控制 | 已有内容及本轮检验 |
|---|---|
| [PatchCore官方实现](https://github.com/amazon-science/patchcore-inspection) | 已组合多层patch特征并近邻匹配；因此简单多层融合不是创新。候选与等权同patch联合检索直接对照。 |
| [PNI](https://openaccess.thecvf.com/content/ICCV2023/papers/Bae_PNI__Industrial_Anomaly_Detection_using_Position_and_Neighborhood_Information_ICCV_2023_paper.pdf) | 已研究以邻域与位置作为条件的正常特征建模；本轮不拟合位置或MLP，测试深层选中参考上的浅层额外距离。仍需进一步查重，不作新颖性确认。 |
| 层间错配/独立最近邻 | 保持各层参考特征边缘分布，固定置换破坏同token层间对应；如候选没有超越错配则机制缺乏支持。另保留独立最小值均值、浅层单臂、末层及四视角TTA。 |

[冻结协议](protocol.json)覆盖历史曝光四类、K4、3个重复查询seed、32正常校准及96开发查询，预算604编码、0训练；预检会读取48开发mask字节作SHA，评分期间不解码或使用GT，封存后使用既有GT网格。原末层672分数必须与旧运行匹配；36次FAISS检查及4次官方末层特征检查用于核验。粗网格AP不是像素AP/AUPRO，未做小缺陷保护或独立确认。通过门槛也仅允许进一步研究。

原首次执行 **FAILED_IMPORT_BEFORE_MODEL_LOAD**：新运行器在 `load_frozen_model()` 将依赖路径加入Python前导入 `src.utils`，导致ModuleNotFoundError；进程在编码及训练前退出，没有分数或模型效果结果。原日志和PID见[attempt01](attempt01/)。采用独立[工程修订v1.1](../cross_depth_anchor_engineering_v1_1/README.md)，只调整依赖导入顺序和版本路径，保持科学公式、输入、控制、门槛和预算。
