# DINOv2 register 骨干替换固定开发筛查

**状态：SCREEN_CRITERIA_NOT_MET；停止该固定骨干替换，广义目标继续。** 十个既有筛查大多复用原DINOv2特征，不能排除表征本身的限制。这里比较官方 ViT-S/14 register checkpoint 与原checkpoint，作为受控骨干替换及强简单对照，**不是新方法或 register 的因果消融**；官方两套预训练权重和位置插值设置不同。

[协议](protocol.json)固定原基线分数和粗网格AP复用已审核来源，register模型8旋转K4检索的主臂使用原模型生成的查询PCA mask；另报register模型自己的PCA mask，仅用于诊断，不能挽救主臂失败。两臂同查询、参考和32正常校准；声明两个模型计算成本。官方公开checkpoint经HTTPS下载，大小与本地SHA固定，CPU strict load 176项、4 registers、patch14通过；未找到作者签名SHA，不冒充官方签名核验。

预算824次前向、1500秒、零训练，限定4个已暴露类别与3个参考seed。评分前读取48份开发GT mask字节作SHA，封存分数后才解码；不使用确认数据。冻结门槛同时保护图像AUROC、FP/FN、粗网格AP及逐类别，未达则停止这一固定骨干替换；网格AP不是pixel AP或AUPRO。

## 同条件开发筛查

register模型共享原模型查询mask，相对原基线的图像AUROC差：pcb1 **−0.0509**、macaroni1 **+0.0625**、capsules **+0.0023**、cashew **−0.0069**。只在一类达到 +0.02，且pcb1低于 −0.02 保护线。相对基线的异常粗网格AP差依次为 **−0.0033、−0.0182、+0.0667、−0.0217**；cashew略低于 −0.02，平均增益也不足0.01。粗网格任一GT占用即为正，不是pixel AP、AUPRO或完整缺陷区域评价。

各臂用独立的32正常校准最大值设阈值；每48张正常/异常图、三个参考seed平均FP/FN：原基线 **3.00/16.33**，register共享mask **2.33/21.67**，register自身mask诊断为 **1.00/22.67**。原checkpoint更强在这个具体工作点上不是对整个register模型的普遍结论；两套checkpoint预训练及位置插值不同，不能把差异归因于register。native mask诊断不改变主臂资格判定。

[结果](attempt01/analysis/summary.json)、[图像指标](attempt01/analysis/metrics.json)、[粗网格指标](attempt01/analysis/patch_metrics.json)、[独立复核](attempt01/analysis/independent_audit.json)与[证据清单](attempt01/evidence_manifest.json)均已保存。原基线672条分数和144组网格AP从已哈希封存运行复用；独立复核144组异常旧/新共享mask以及GT occupancy，逐格分歧均为0，并复算36组图像指标、144组网格AP及门槛，最大算术误差3.34e−16；未独立重编码或重算完整像素定位。12次register GPU/FAISS距离检查最大差1.02e−6、索引分歧0。16份本地副本SHA与远端一致，144个网格map、48个GT网格及执行后checkpoint SHA也已记录。

本轮824次前向、零训练，共享GPU约117.5秒；含原模型224次查询前向、register模型376次参考和224次查询前向，原基线参考分数复用，不能视为独占效率。所选48份开发mask在评分前读取字节做SHA、分数封存后才解码；确认数据未用于选择。四类样本均已暴露，三个seed重用查询；未进入独立确认或完整消融。
