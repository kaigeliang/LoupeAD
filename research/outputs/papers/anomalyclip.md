# AnomalyCLIP 阅读卡

## 0. 阅读状态与版本
Metadata / main / appended supplement / relevant figures / code：READ / READ / READ / READ / READ(static)。
Qihang Zhou, Guansong Pang, Yu Tian, Shibo He, Jiming Chen. **AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection**. ICLR2024；首次公开2023-10-29。
读取 [v12 2026-01-01](https://arxiv.org/pdf/2310.18961v12) 全文和附录A–F；另读取 [会议时期作者v8 2024-03-16](https://arxiv.org/pdf/2310.18961v8) 比较方法和A.1/D。
OpenReview论坛/PDF均遭403验证页，故不宣称取得其camera-ready原件。访问2026-10-20。
代码固定 `3911738c0867544f545a076ad78f3f11d9ecbfdf`；v8与v12不能混称同一版本。

## 1. 任务与信息预算
Target-data-free zero-shot scoring，学习发生在辅助AD数据上。VisA评估对应MVTec-AD test partition的图像、正常/异常标签和异常mask；反方向另训练。冻结CLIP ViT-L/14@336，学习正常/异常prompt和多层text tokens。AC01、ACC02、ACC05。
输入518×518；不是DINO的448小边比例缩放。当前test.sh用layer24，parser可接受多层。官方clone附带30个prompt checkpoint（单个epoch15约22MB），本轮随源码取得；未反序列化、未执行、未另下载大型CLIP backbone。checkpoint监督来源由脚本和论文交叉支持，未独立验证二进制训练历史。

## 2. 方法流程
原图 → frozen CLIP双路径视觉表征/DPAM → learned object-agnostic normal/abnormal text → 全局cosine softmax输出image score；local token/text相似度 → layer sum → bilinear → Gaussian sigma4输出map。AC05、ACC01、ACC03–ACC04。
层融合已支持；“multiscale”目录名不证明多输入分辨率。关闭Gaussian不能改变当前全局image score。ACC01。

## 3. Motivation / Addressed / Residual
|角色|结论|证据|范围/反证|
|---|---|---|---|
|Motivation|原CLIP偏object语义，local alignment不足|AC05|不能当作本方法仍原封不动存在的缺陷|
|Addressed|object-agnostic prompts、glocal loss、text refinement、DPAM|AC01 AC05|已有设计|
|Residual|换辅助域会改善某些域、损害另一些域|AC02|作者医疗实验；不冒充VisA reference不足|
|Residual|VisA category-level image score仍弱且与pixel结果不同|AC03|candle98.8 pixel AUROC vs79.3 image；不同指标不能直接证明某张图FN|
|Residual假设|patch有信号但global route未利用|H02 ACC01|UNVERIFIED；需同图导出中间量|
|Later diagnosis|single-space token alignment，空间噪声|RW03 RW06|后作诊断；不是2024作者自述|

本轮没有找到作者系统标注的VisA失败原因taxonomy；不凑两个“作者承认”的原因。AC02/AC03分别是域依赖与结果差距，不等于已识别两种因果机制。

## 4. 图表与版本差异
v12 Table3（p9）显示ColonDB辅助训练的得失；Tables14–16（p22）按类报告VisA分割/检测；Table8/9（pp19–20）测试5个异常近义词相对稳定。AC02–AC04。
已视觉检查v12 p22与p27（Figs19–22）：PCB map存在多处非标注响应，capsules细粒度标注难从整页确认所有命中；只把它们作定性观察，不从颜色推导阈值FP/FN。
AC06：v8 A.1列6/12/18/24层、lambda1；v12 A.1改top layer、lambda4；text-token插入描述也调整。官方README说明2025-04修复中间层相同输出并声称不影响性能；这里只验证公告与当前clone实现，未重跑历史结果。

## 5. 官方代码与复现约束
见ACC01–ACC05与 `../code_audit.md`。MIT；预训练CLIP另核许可，cache路径硬编码需后续修正。已附带prompt checkpoint候选路径 `checkpoints/9_12_4_multiscale_visa/epoch_15.pth`；SHA256 `415c5dcb52668b8c33fb9c1a351c686d632b919df5b384d63fa9ce7a2338ced4`，不能仅凭后缀visa误判其训练域。

## 6. 项目意义
H02可先检查global/local证据脱节和simple max/top1%融合；不是默认重训prompt或加图传播。SPDL已覆盖DINO引导CLIP map refinement；需与其区分，并把严格zero-shot评分和使用目标正常图的阈值校准分栏。AC01、RW06。
