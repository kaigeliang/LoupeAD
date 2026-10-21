# AnomalyDINO 阅读卡

## 0. 阅读状态与版本
Metadata / main / supplement / key failure figures / code：READ / READ / READ / READ / READ(static)。
Simon Damm, Mike Laszkiewicz, Johannes Lederer, Asja Fischer. **AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2**. WACV 2025, pp1319–1328。
首次公开2024-05-23；另取得 arXiv v3 2025-03-13。访问2026-10-20。
主要依据为 [CVF会议正文](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) 和 [独立补充材料](https://openaccess.thecvf.com/content/WACV2025/supplemental/Damm_AnomalyDINO_Boosting_Patch-Based_WACV_2025_supplemental.pdf)，不把 arXiv 与会议文件视为字节相同。哈希见 `../source_manifest.json`。
官方代码 [dammsi/AnomalyDINO](https://github.com/dammsi/AnomalyDINO)，固定 `b9d1c2648e3a5247437d4d953d907a8f3d994457`。

## 1. 任务与信息预算
K张目标正常图；无AD辅助训练，冻结DINOv2（其大规模自监督预训练仍属外部数据）。S/14为默认；小边448/672，保持比例并裁到14的倍数。MVTec/VisA，论文每shot三次，实际为前三个连续K图块，并非随机抽样。AD01、ADC02、ADC05。
论文AUROC/AP/F1-max/PRO是作者结果；F1-max不能当作课程部署阈值。无需把batched zero-shot分支混入普通few-shot。

## 2. 方法流程
原图 → DINOv2最后层patch → 可选8角度reference增强构bank → query PCA foreground mask → cosine 1NN → raw native grid → top1%整图分数；另一路bilinear+Gaussian sigma4输出像素图。AD01、ADC03–ADC06。
整图分数不经过Gaussian。mask位置先填0，top1%在完整网格上算；应记录分母，不能把论文口头“有效patch”与实现混用。

## 3. Motivation / Addressed / Residual
|角色|结论|证据|范围与反证|
|---|---|---|---|
|Motivation|少量正常样本难覆盖正常外观|AD01|不是三模型共有结论|
|Addressed|DINO表征、reference旋转、PCA masking、robust tail聚合|AD01 AD05 AD06|均已有，不作为新模块|
|Residual|reference不含印字时，正常印字会误报|AD02|Fig9是MVTec Capsule；VisA只有seed变异证据|
|Residual|局部存在不等于组合正确，Cable Swap近chance|AD03|MVTec类别特例，不直接外推VisA|
|Residual|旋转增强让姿态异常patch有“正常”近邻|AD04|VisA PCB1/2/3、macaroni1消融；MVTec transistor实例|
|Residual/边界|mask可能错删前景、输入网格可能限制定位|AD05 AD07 ADC05|错mask已有masking test；具体小缺陷因果需pilot|

## 4. 失败图、消融、效率
已视觉检查补充Fig8/9（p4）、Fig12（p6）、Fig13–15（p7）、Table10（p9），并读取Table7（p2）。Fig9两张参考的文字可见性不同；Fig8正常蓝线重复能逃过局部匹配；Fig13旋转bank使misplaced transistor信号消失。它们是作者例子，并非本项目复现。
Table7：VisA PCB4 1-shot I-AUROC 79.9±13.7，8-shot98.0±0.3；只说明reference依赖，不区分缺失覆盖和利用失败。AD02。
Table10对照raw max与smoothed max后仍支持top1%，故任何聚合改进必须包含该强基线。AD06。
补充Table9报告A40计时；本机没有跑计时，不据此承诺课程硬件时延。

## 5. 代码接口与复现约束
ADC01–ADC06完整定位见 `../code_audit.md`。可在1NN前保留未mask grid，导出match索引和增强来源，比较mask前后、native/upsampled/smoothed图。现有npy只有mask后的距离；provenance尚需后续最小instrumentation。
Apache-2.0；动态torch.hub依赖与实际DINO权重SHA尚待固定；不下载backbone权重、不执行模型。

## 6. 项目意义
优先做H01：固定reference的增强语义消融，严格先打败“直接关闭旋转”。它可能最后只成为可靠的negative result和课程改进，不预先承诺创新。覆盖问题H03保留；不从这篇推导AnomalyCLIP需要memory purification。
