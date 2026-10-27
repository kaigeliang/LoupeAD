# DINOv2 register 骨干替换固定开发筛查

**状态：FROZEN / NOT_RUN。** 十个既有筛查大多复用原DINOv2特征，不能排除表征本身的限制。这里比较官方 ViT-S/14 register checkpoint 与原checkpoint，作为受控骨干替换及强简单对照，**不是新方法或 register 的因果消融**；官方两套预训练权重和位置插值设置不同。

[协议](protocol.json)固定原基线分数和粗网格AP复用已审核来源，register模型8旋转K4检索的主臂使用原模型生成的查询PCA mask；另报register模型自己的PCA mask，仅用于诊断，不能挽救主臂失败。两臂同查询、参考和32正常校准；声明两个模型计算成本。官方公开checkpoint经HTTPS下载，大小与本地SHA固定，CPU strict load 176项、4 registers、patch14通过；未找到作者签名SHA，不冒充官方签名核验。

预算824次前向、1500秒、零训练，限定4个已暴露类别与3个参考seed。评分前读取48份开发GT mask字节作SHA，封存分数后才解码；不使用确认数据。冻结门槛同时保护图像AUROC、FP/FN、粗网格AP及逐类别，未达则停止这一固定骨干替换；网格AP不是pixel AP或AUPRO。
