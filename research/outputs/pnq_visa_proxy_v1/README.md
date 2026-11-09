# VisA：合成正常扰动 PNQ 代理最小机制实验

用户授权以VisA为主实现并运行最小机制实验。当前任务状态见[TASKPLAN](../../../TASKPLAN.md)。[冻结协议](protocol.json)只适用于本轮新候选，不恢复历史停止的PCA/Context等配方。

两类capsules/cashew、K4 seed0，复用BNM历史128 query（各类32正常/32异常）与40正常cal，非独立确认。仅K4参考用于basis，cal20/类另披露，不称全部正常信息仅K。基线原8旋转bank与query mask/预处理/末层特征不变；查询和校准复用哈希验证缓存，新参考合成图做新鲜DINO前向。

四臂：原AnomalyDINO；clean普通centered PCA；同全部增强特征的centered PCA；synthetic差分uncentered二阶矩。后三臂rank8固定，对同baseline最近邻residual正交投影，平方Euclidean/2。故分数降低是数学必然，不能视为成功；各臂仅normal cal20独立取q95阈值。为隔离子空间机制，本轮不加Mahalanobis whitening或分数融合；不能称完整PNQ-AD。O单独输出，低O不改判正常，零residual另记。

合成仅gamma .8/1.25和brightness .8/1.2，4张原参考逐位置差分；严格称数字代理，不称物理多光照。额外32合成+8API/cache parity前向，cap48、1800s/2GiB，零训练。同增强PCA用于控制额外合成预算，clean PCA成本较小另披露。

先保存预测/normal阈值及hash seal，再读GT。原图pixel AUROC/AP、AUPRO.30（131072 bins）、逐组件native hit与O能量保留、FP/FN及2000次原图bootstrap。组件像素阈值为normal cal各图max的q95，10%覆盖视为命中；非test-normal oracle。GT→token按shortedge448最近邻、右下裁至patch14、any overlap诊断。所有正常图参与pixel评价。

预设联合门：每类FP/FN均不增，总FP至少少1；每类PixelAP和AUPRO下降不超过1pp；总错误严格少于同增强PCA。否则固定版本NO_GO，不扫rank/增强/阈值，不因失败换类；通过最多development signal，非通用确认。

复现：`python scripts/research/pnq_visa_proxy.py infer --protocol <protocol.json> --run <new-run>`；封存后运行同脚本 `evaluate`。需要协议固定的服务器父缓存/模型/数据；不覆盖历史输出。
