# ReMP-AD 阅读卡

## 0. 阅读状态与版本
Metadata / main / supplement / key figures / code：READ / READ / READ / READ / READ(static)。
Hongchi Ma, Guanglei Yang, Debin Zhao, Yanli Ji, Wangmeng Zuo. **ReMP-AD: Retrieval-enhanced Multi-modal Prompt Fusion for Few-Shot Industrial Visual Anomaly Detection**. ICCV2025 pp20425–20434。
[CVF正文](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf)；[补充材料](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_ICCV_2025_supplemental.pdf)，访问2026-10-20。CVF HTML经web抓取403；标准公开PDF经本机HTTP成功，无权限绕过。补充材料不是BLOCKED。
首次公开确切日期尚未核验；官方代码当前commit日期2025-08-16不能代替论文first-public date。代码固定 `d3fbc46adfd91406859b90dece65c221343096c7`。

## 1. 任务与监督预算
K张目标正常reference + 冻结CLIP ViT-L/14-336 + 辅助数据训练的MLP/linear projection。VisA target使用MVTec test partition及mask训练3epochs；MVTec target用VisA15epochs。不是training-free，与AnomalyDINO的监督预算不同。RM02。
输入518×518；1/2/4-shot三seed主表；1到16-shot CTB消融。官方VisA sampler有放回，名义K与unique K必须分开。RMC05。

## 2. 方法流程
reference/query frozen CLIP → CTB class-token权重+GPR阈值收缩prototype → prototype距离+nearest-reference距离构memory map；另一query forward加VPK attention → trained projection → VPK/LPK交集连通域 → 区域均值与patch融合 → 文本概率图；逐层/逐支相加，上采样后max与global score融合。RM01、RMC01–RMC04。
现有region并非像素级mask边界恢复；小于2个native cells的连通域不生成region feature，但原patch仍在，不能据此断言小缺陷一定漏检。RMC02。

## 3. Motivation / Addressed / Residual
|角色|结论|证据|适用性/反证|
|---|---|---|---|
|Motivation|references相关性差异、噪声与细节不足|RM01|Fig1与Intro是前作问题|
|Addressed|CTB/GPR管理reference；VLPF区域视觉/语言融合|RM01|Supplement §11明确写addressing related work，不是自身限制|
|Residual结果|CTB1-shot image AUROC略降，非全指标单调增益|RM03|VisA91.2→90.9；无std不可称显著|
|Residual结果|lambda改变pixel/image tradeoff|RM04|VisA4-shot；不是“噪声问题未解决”的因果证据|
|Residual假设|tiny-component region path弱化；batch归一化影响deployment稳定性|RMC02 RMC04 H02|静态结构可见，实际伤害未验证|

## 4. 图表、效率与不足
已读正文§1–5、supp§7–11，视觉看正文Fig3/Table4（p7）、Table5–6（p8）、suppTable7–10（p1）、Fig6（p3）。Fig3 candle wick相对前作减弱；Fig6仍可见正常位置激活，但没有阈值或样本ID，不能计算FP率。RM05。
Table5是重要反证：CTB在1-shot并非全部指标提升。suppTable9明确按VisA P/I AUC/F1的AVG选择lambda0.72；未找到独立validation partition说明，课程协议必须另行冻结参数，不能在最终test标签上重选。
论文给出4060Ti训练环境，但本轮未得到同硬件完整runtime/显存复现；两次query编码+memory应实际计费，不能按一个CLIP forward估算。RMC03。
作者没有提供足够系统failure taxonomy来确认两个具体剩余机制；两项实证问题为非单调CTB结果与阈值敏感性，原因仍待诊断。

## 5. 代码与可复现性
MIT；ICTR、VLPF、已有区域融合、reference采样、test-cohort min-max见 `../code_audit.md`。
默认 `run_visa.sh` 会先训练，本轮未执行。`dataset.py`包含MPDDDataset定义（line211），本轮没有运行import或依赖检查。未找到随仓分发的trained projection checkpoint，config要求`./result/visa/epoch_3.pth`。只需记为运行前阻塞，不自动训练。

## 6. 项目意义
作为监督预算不同的可选对照；不将ICTR重新命名成新reference refinement。当前不优先复现此模型，先验证AnomalyDINO/AnomalyCLIP诊断。只有接口可接入不证明共享机制或跨模型迁移。
