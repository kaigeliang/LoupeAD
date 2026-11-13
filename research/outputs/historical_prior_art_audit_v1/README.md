# Historical Evidence × Prior-Art Experimental Audit

2026-11-13 资格复审：**A 已结束主方法资格审查，B 保留为可靠性诊断，暂不晋级。** 同读出、B3 回放和课程缺口见 [§7](#7-机制资格复审2026-11-13)；Main Conference 主张、逐图 seed 复现和配对数据资格见 [§8](#8-main-conference-主张筛查)。B 的阈值与空间证据见[VisA 裁块复审](../crop_fusion_pilot_v1/README.md#visa-专项正常响应与阈值复审)。[§9](#9-下一候选筛查)记录 VisA 候选 C 的初筛、空间复现和真实缺陷检出对照。以下 §1–6 为 2026-11-11 初轮审计；其中后续计划以更新和实际运行回执为准。

## 1. SGCAD 原文机制核对

来源：Zhong 等 [Semantically Guided Counterfactual Model for Multiclass Anomaly Detection](https://www.researchgate.net/publication/403189411_Semantically_Guided_Counterfactual_Model_for_Multiclass_Anomaly_Detection)，IEEE TII 2026，DOI 10.1109/TII.2026.3665617；本轮查看 ResearchGate 页面显示的文章全文文本（accepted manuscript 排版页码 1–11），**未获取可截图的正式 PDF，图表具体数值未逐图复核**。论文页面未发现代码链接；有限定向检索未找到作者官方仓库，不等于证明不存在。补充材料未找到。下述按文章自身表述区分作者解释与可确认设计。

- **DBB（§III-A.1，pp.3–4，式4–9、图2/8/9）**：encoder 两尺度输入，semantic branch 下采样至 H/64、detail branch H/16；位置编码、变分采样/KL 约束和向量量化后融合，交 decoder。作者解释是限制异常被重建同时保留正常细节；是训练式重建，不能直接等同项目 DINO intermediate features/crop。主干/细节单独及不同下采样是结构消融，作者称过强下采样损失细节（p.10）。
- **HAP（§III-A.2，pp.4–5，式10–16、图3/7）**：在解码层由当前特征生成输入自适应提示，采用多头注意力与 FFN 修正 feature；是共享多类别模型内学习的特征纠正，不是多 reference 少样本选择。作者在 grid 报告 pixel AP 14.4→53.4、16 prompt 优于过多 prompts（§IV-D，pp.9–10）；这不证明对我们的类别或训练预算有效。
- **训练目标（§III-A.3，p.5，式17–22）**：重建项含 L2、SSIM 与颜色一致性，另有变分与 VQ 约束；正常图训练，不凭术语推断异常标签使用或零监督迁移。实际学习率/损失权重和完整数据身份需代码或补充文件确认。
- **CFO（§III-B，pp.6–7，式23–31、图4）**：先组合颜色、纹理、VGG 深层语义残差，原输入与原重建得到 anomaly map；从正常训练图抽校准子集，对 SSIM 结构和深度特征融合残差计算像素均值和标准差，阈值 θ=μ+σ；对初始高响应区域遮挡，再重建遮挡输入，以原图对遮挡输入重建的残差与原残差之差绝对值定义偏差并作减法。image score 为 map top-512 均值。**避免把第二个残差写成“遮挡图与其重建”**；式30对应原图 I 与遮挡图的重建；引言一处又写遮挡图与遮挡图的重建，存在记号不一致，须代码澄清。作者假设真实异常对遮挡更稳定、模型误差更敏感，是机制假设，并非由干预本身证明的因果识别；符号正负和裁剪等实现细节需代码复核。
- **预算/结果（§IV，pp.7–11）**：MVTec AD/VisA 256²，WideResNet-50 重建 encoder、ImageNet VGG-16 检测投影，所有类别训练 2000 epochs、AdamW，报告 RTX 4080 S 型 GPU（不是时长）；另 MVTec LOCO AD、Real-IAD。论文报告 MVTec I-AUROC/P-AUROC/AUPRO 98.4/98.7/95.2；对 UniAD 的差值为作者表内对比，不与我们的四类 K4 数值排名。正文报告 DBB/HAP/CFO 消融，CFO 修正 capsule 偏差，θ=μ+λσ 的 λ 敏感性及过度遮挡风险（§IV-D），但 Table V–VIII 数值图形尚未人工逐格核验。作者明确的限制为 prompt 数量敏感、模型容量成本、固定训练类别（§IV-G）；small structural defects 的普遍失败不应当作已验证作者结论。论文现实示例自述“117张测试=101异常+17正常”算术不一致，需正式原件澄清，不能引用该样本总数作严谨结果。

## 2. 先行工作与项目的可比性矩阵

缺项标 UNKNOWN，非相同协议不按结果排名；引用是原论文/官方作者源。P-AUROC、AP、PRO 的像素定义、全图/缺陷图、阈值和汇总不一致时必须 separately harmonize。

| 方法/原始来源 | 任务与方法 | 数据/骨干/输入 | 正常数据、监督及校准 | 输出、重复/消融、效率 | 与本项目 |
|---|---|---|---|---|---|
| [SGCAD](https://www.researchgate.net/publication/403189411_Semantically_Guided_Counterfactual_Model_for_Multiclass_Anomaly_Detection) | 多类训练式重建，DBB/HAP/CFO | MVTec、VisA、LOCO、Real-IAD；256²（前两者），WRN50+VGG16 | 所有类别正常训练，2000 epochs；正常训练子集估计 mask θ；样本数/seed UNKNOWN | I/P AUROC、AP、F1、AUPRO；组件、prompt、尺度、θ 消融；4080s；全成本/代码 UNKNOWN | NOT_COMPARABLE：训练、预处理、backbone、reference 预算不同；CFO已覆盖候选 mask + 重建残差反事实 |
| [DCP-SFR](https://openaccess.thecvf.com/content/CVPR2026/papers/Jiang_Defect_Cue-Preserved_Structural_Feature_Refinement_for_Few-Shot_Anomaly_Detection_CVPR_2026_paper.pdf) | few-shot 的 CACA cue 放大、ACL 重建定位、SSR 结构细化 | MVTec/VisA；frozen CLIP ViT-L/14@336 与 DINOv2；DINOv2型号/尺寸 UNKNOWN | K=1/2/4；跨域在一个数据集训练另一个测试；训练用图像类别及像素GT损失；25 epochs；reference外训练样本数/seed/calibration UNKNOWN | 图像AUROC/AUPR/F1和像素AUROC/PRO/F1/AP；表1、2及模块消融；RTX3090，延迟UNKNOWN | NOT_COMPARABLE：异常/像素监督、训练、双骨干和跨域设置不同；早期 cue 保留已被直接覆盖 |
| [SubspaceAD](https://openaccess.thecvf.com/content/CVPR2026/papers/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.pdf) | training-free DINO 特征的 PCA 正常子空间残差 | MVTec/VisA；DINOv2-G，层22–28，672px | K=1/2/4，30旋转（transistor除外）；PCA99；normal calibration UNKNOWN | 图像AUROC/AUPR、像素AUROC/PRO；5 seeds；分辨率、层、PCA消融；H100约300ms/图 | NOT_COMPARABLE：我们的 PCA_NN 为 S/14末层、448、8旋转、PCA+1NN，非官方复现 |
| [UniAD](https://arxiv.org/abs/2206.03687) | unified multi-class，阻止重建 identity shortcut | MVTec AD，多类训练；细配置 UNKNOWN | full-normal multiclass 重建训练；K-shot/cal UNKNOWN | I/P AUROC等，原文表格待核 | NOT_COMPARABLE：多类训练 vs 冻结少样本 |
| [AnomalyDINO](https://arxiv.org/html/2405.14529) | DINOv2 frozen patch 1NN，reference rotation/mask；training-free | MVTec/VisA；作者按不同设置变化；官方代码有开源 | 1/2/4等少样本，不训练；normal threshold calibration并非论文评分定义 | 图像/像素 score、backbone、mask、rotation、聚合消融；seed/设备按具体表核 | 项目主要基线；我们的课程要求 S/14、448、agnostic、K1/2/4/8、seed0/1/2；历史结果不自动满足该协议 |
| [PatchCore](https://arxiv.org/abs/2106.08265) | full-normal memory-bank patch retrieval | MVTec；特征骨干/尺寸依具体实验而定 | 多正常训练图 memory bank 与 coreset；非 K4 | 图像/像素指标及内存/取样消融；具体公平效率待复核 | NOT_COMPARABLE：正常参考量、backbone、memory 策略不同 |


**DCP-SFR 原文补充核验**：官网下载 PDF 10页，SHA256 `509b97b2673e5aca577a4ff62f0ba05b78aee90c073c514c87331a23138fb266`；已阅读方法和实验，视觉检查 PDF pp.6–8（出版页35612–35614）的监督损失、主表和消融表。§3.4 式12、14–17明确训练目标使用图像标签及像素GT/边缘一致性，因而不能标为纯正常无监督；训练样本来源/身份、具体DINO型号和随机种子仍未核实。§4.1–4.4 报告CLIP ViT-L/14@336和DINOv2冻结，25 epochs、batch 8、Adam；在MVTec训练→VisA测试以及反向跨域。Table 2 VisA 1-shot：full 的 i-AUROC/p-AUROC/p-AP 为92.0/98.2/39.9；去掉 SSR 为91.1/97.1/35.0，去掉 ACL 为89.7/96.7/37.7，去掉 CACA 为91.5/97.4/39.0。这是论文自身消融，不与本项目历史值直接比较。

## 3. 历史证据与反例（OUR_EXPERIMENT）

- [Cross-Layer B1–B3](../cross_layer_evidence_audit_v1/README.md)：B1 18 历史 FN 中 L9−L12 面积 AUROC +0.03783、AP +0.10187，13/18、15/18为正；另一种 nearest 投影仅16/18有效，移除一个 candle 后 AP 差约−0.001。B2 L12→L9 为 FP/FN 51/18→45/11（救10、丢3，新增13 FP）；B3 组合为71/12及72/15，capsule FN 4→11/15。B3融合读出与官方 native-grid top1% 不同，20cal参与 ECDF 和阈值，不能将失效单归于层表达。仅历史四类开发样本。
- [Crop 小试](../crop_fusion_pilot_v1/README.md)：251正常、路径前32异常/类；官方 51FP/18FN，Hi融合 71/7，Lo 53/10；固定相同图像 map 读出的 W_map 为54/14。对 W 的23个新FP中9个分数未升但阈值下降更多；24个新FP中20个峰值 token 有更近正常 cal 邻居，但12个 TN 控制中也有10个，不能证明覆盖差异足以识别 FP。20cal q95不保障总体5% FPR。已看过数据后提出的53/10解耦回放不是独立验证。
- [六类 crop 课程资产](../../../docs/COURSE_REQUIREMENTS.md)：旧 K4、seed17/29/43、50fit+50threshold；clean 同读出 whole→HiFusion I-AUROC 96.243→97.572%、pixel AP 48.593→54.066%、AUPRO@0.30 95.623→96.898%；AD-P改变读出，不是未修改官方对照。新版课程指定 seed0/1/2、20仅demo校准，不能重命名旧seed或报告为新版完整主表。
- [PCA_NN/EA_split](../course_p3_subspace_v1/README.md)：同路径 clean AD-P→PCA_NN I-AUROC 96.0248→96.7191、pixel AP 48.5927→51.8620，但 AUPRO@0.05 81.6406→80.9215；random subspace控制更差，仍未过保护门。EA_split 是旧图像/地图读出的工程组合：clean Recall 79.611→82.722、FPR 5.407→4.167，但72个类×seed×条件有23个 Recall退化；使用两模型，未独立确认，不能包装新机制。不同 GT 最近邻投影和联合命中定义不可跨表混算。
- [Reference/Calibration M1–M5](../score_calibration_interaction_v1/README.md)：同图替换/重校准导致正常工作点变动；强基线加 replacement SD/MAD 对同源连续目标误差改善，但目标与输入共享分数；对 joint flip MAE 四类变化 +0.1%、+4.9%、−4.1%、+3.0%（正为下降），没有一致明显增量。原来源物理独立 UNKNOWN；bootstrap重复文件会改变有效唯一K。

## 4. 竞争解释与最小可区分证据

| 现象 | 假设 H1 | 对立解释 H2 | 最便宜区分检查 / 结果如何解读 | Prior art 范围 |
|---|---|---|---|---|
| L9 局部救回但 B3 FP/FN 增 | L9保留 L12 缺陷不敏感的局部差异 | 同层的读出、空间插值、ECDF和20cal阈值差造成表观救回/失败 | 如封存map/keep与cal足够，统一 native 或 full-map top1% 且同一固定读出、保留各自cal；先只读核验可重放性，按类别报告匹配分数、GT内外及FP/FN；若需开GT/新评分，先单独冻结合同 | DCP-SFR已研究早期 cue；当前不能声称新机制 |
| Hi crop 更多救回同时误报 | 分辨率扩大使正常边缘/纹理及缺陷均高响应 | 正常cal尾部与融合读出/阈值移动足以解释部分报警变化 | 复用已封存 W/Hi/Lo 每图分数与20cal，固定同读出分解 score 与 threshold 的四格配对，并列正常热点；先不将cal入bank；二者同时存在时保留混合解释 | SGCAD DBB处理 detail/bias；但重建模型与匹配模型不同，差异本身非创新 |
| PCA_NN AP升但AUPRO降 | 子空间减少正常噪声却牺牲区域覆盖 | 空间投影、稀有缺陷尺寸/区域权重与同图聚合造成指标差异 | 在相同GT投影/后处理下读每类/seed已有pixel/AP和组件表，必要时按预固定尺寸分层；缺记录先停止 | SubspaceAD已有 PCA 残差及消融；PCA本身非新贡献 |
| reference/calibration造成正常翻转 | 有独立的参考来源不稳定性信号 | 距阈值近及有限cal上尾决定大多数翻转 | 已有M4/M5强基线筛查；只有合格独立来源后才可验证 held-out physical-source 稳定性 | bootstrap/LOO已有，M5无独立增量证据 |

## 5. 两个不同的候选：均为待资格化方案

**A. 同读出下的多层局部证据归因（机制优先）**。最接近 DCP-SFR，区别只限“冻结视觉1NN、同一原图位置在中/末层何时出现异常/正常混淆”的可检验问题，**不是原创性结论**。强对照：L12、L9、简单固定融合、相同grid/读出与cal，另比较相同位置正常热点。预测：在匹配读出与校准后，若 L9 的 GT内优势仍在多个类别、同时正常热点代价可解释，才支持继续；若优势主要消失或单图驱动，则停止“层本身恢复证据”主张。第一步仅封存缓存的只读完整性核验，0 GPU/NN/新GT；随后最多四类既存视图的CPU重放为候选预算，实际可复用资产、GT边界、时间/磁盘及预设门槛需另立合同。Part3 可形成实现的中间层基线/对照，但新版 6类×K×指定seed 与正式评测缺口仍在。不能因旧test再调权。

**B. 局部放大与阈值上尾分解（定位/工作点优先）**。最接近 SGCAD DBB 与各类多尺度检测；问题是冻结检索器中 Hi/Lo 的正常分数和有限cal上尾如何共同改变工作点。强对照：official、统一读出 whole、Hi、Lo；同文件/同cal；固定阈值与每臂重校准四格仅作诊断。预测：若新增FP主要由阈值移动且分数未升，纯局部纹理解释不足；若固定阈值下正常高响应也上升，则两机制并存。第一阶段只核验既存逐图和cal账本、0 GPU/NN/新GT，预算以已有资产可读性为准；再按合同进行 CPU replay，缺少原始cal不能猜测。Part3 最接近已实现 crop 主线，但需要不变官方基线、官方固定参考及新版seed完成公平对齐；不能用历史test确定融合/阈值。

两条不强行合并：A比较表征层与定位，B分解裁块与校准工作点。两者都不自动形成算法或CFO替代。继续的门：冻结数据角色、同读出、阈值、评价与资源；检查先行工作的精确边界；若只复述已有基线、无法区别主要混杂或依赖已暴露test选超参，停止对应具体主张而保留上层问题。独立来源/异常验证另行资格。

## 6. 待完成而非猜测

1. DCP-SFR 官方全文已取得并复核训练设置、表1/表2；代码、补充、类别抽样与seed、正常参考以外训练图和GT来源仍须核实。
2. SGCAD正式图表、确切训练/cal 样本数、运行seed、推理时间定义和官方代码/补充材料继续核实；作者现实样本总数的自相矛盾不能擅自修正。
3. UniAD/PatchCore 实验矩阵的分辨率、监督、seed/效率进一步按原文表格核齐；当前标 UNKNOWN。
4. 冻结各候选量化通过门及具体计算预算，并做缓存资格检查；本审计不授权或声称已运行后续实验。

独立复核：B 独立复查历史链、核对主要混杂和反例；已按B意见修正 nearest 投影和 SGCAD 记号冲突；DCP PDF 由A补充读取与表格视觉核验，B审查先于该补充，未冒充全部文献独立复现。

## 7. 机制资格复审（2026-11-13）

### 已有证据与反例

| 证据 | 固定对照与结果 | 仍待判别 |
|---|---|---|
| B1：历史 L12 漏检 | 18 张中 L9 图内 AP 的 area 投影均值差 +0.10187，15/18 为正。nearest 投影仅 16 张有效，去掉一个 candle 后均值约 −0.001 | 按 L12 FN 条件化，投影及个例敏感。图内 AP 描述缺陷区和同图非缺陷区的排序 |
| 同读出最小 A | 相同 native top1% 读出、既有 area 投影，128 张异常中只有 capsule 的类内 AP 差中位数为正，未过预设至少 3/4 类门槛。总体均值差 −0.00061，去掉最大正差后 −0.00355 | 反对 L9 的普遍局部优势，允许预先定义的缺陷类型有条件互补 |
| B2 参考敏感性 | seed 0/1/2 的 L12→L9 FP/FN 分别为 51/18→45/11、70/21→55/28、55/11→77/10。pcb1 在 seed 1/2 的 Pixel AP 均下降 | 相同测试图和正常校准图反复使用，评估的是 reference 身份敏感性 |
| B3 全图读出 | 固定 L12 后切换 native→rendered raw→ECDF，capsule 的 FN 为 4→8→11；L12+L9 融合仍为 11。四类从 L12 ECDF 到融合新增/移除 FP 22/3、救回/丢失 TP 4/1 | 每臂各自重估 q95，且同一批 20 张正常图同时用于 ECDF bank 和阈值。顺序差异无法拆成独立因果贡献 |
| Hi/Lo 裁块 | 同 full-map top1% 读出的 Whole→Hi 新增 23 个 FP，其中 9 个分数没有升高，2 个只换分数并固定 Whole 阈值就会翻转。相对官方 native 的 Hi 结果 71/7、Lo 53/10 | 9 个翻转需要阈值变化；正常纹理、边缘或结构的响应来源尚未识别。两个 Whole 对照的 FP 口径不同 |
| PCA_NN | 旧六类 clean 的 AD-P→PCA_NN 提高 Image AUROC 和 Pixel AP，AUPRO@0.05 下滑，联合门未过 | 子空间可改变检测与定位的权衡；本地 PCA+1NN 与论文的 PCA 残差方法不同 |
| M1–M5 | 文件替换和校准都能移动正常工作点；加入同源扰动统计，对联合翻转率没有一致的跨类增量 | 只观测了历史正常 query；物理来源独立性和异常 FN 风险未知 |

回执：[B1–B3](../cross_layer_evidence_audit_v1/README.md)、[参考 seed](../cross_layer_seed_stability_v1/README.md)、[最小 A/B](../evidence_mechanism_diagnostic_v1/README.md)、[全图 B3](../b3_readout_confound_v1/README.md)、[Hi/Lo](../crop_fusion_pilot_v1/README.md)、[PCA_NN](../course_p3_subspace_v1/README.md)、[M1–M5](../score_calibration_interaction_v1/README.md)。

**本次新增的只读逐图核对。** 按 dataset/class/image/label 连接 [B3 预测](../b3_readout_confound_v1/attempt01/paired_predictions.csv) 和 [最小 A 定位表](../evidence_mechanism_diagnostic_v1/a_query.csv)，两表各 379 个唯一键且全匹配。在各自读出下比较 L12→L9，按原表的二值预测统计 0→1 和 1→0。

| L12→L9 | 新增 / 移除 FP | 救回 FN / 丢失 TP | 救回图中 native 图内 AP 上升 |
|---|---:|---:|---:|
| 同 rendered raw | 20 / 13 | 7 / 1 | 7 / 7 |
| 同 rendered ECDF | 40 / 8 | 6 / 2 | 4 / 6 |

两种读出共有 3 张救回图、17 张新增 FP 图。raw 的 7 张救回均伴随 native 图内 AP 上升，给出了值得保留的局部线索。它们是事后按救回选出的样本，图内排序改善也不能保证触发报警的热点位于 GT 内。两种读出各自定义 L12 漏检集合，重叠数反映工作点依赖。本段是 A 自检的描述性重算；原回执的独立核验范围按原文。

### 原文对照与排重

| 原文及核对范围 | 机制、实验和对当前主张的约束 |
|---|---|
| [DCP-SFR](https://openaccess.thecvf.com/content/CVPR2026/html/Jiang_Defect_Cue-Preserved_Structural_Feature_Refinement_for_Few-Shot_Anomaly_Detection_CVPR_2026_paper.html) §3–4、Table 2（沿用 §2 的全文复核） | 早期 cue 放大、定位重建和边界细化已有直接先例。使用跨域训练及异常/像素监督；逐模块消融支持作者方法。冻结 K4 1NN 的局部证据存留仍需要本项目自己的控制 |
| [SubspaceAD](https://arxiv.org/html/2602.23013v1#S4.SS7) §4.7 Table 3、App. F | 同一 4-shot PCA 残差框架中已做 DINOv2-G 中间七层、末七层、末层和 concat 消融。VisA 中间七层平均 I-AUROC 94.5，末层 89.1。作者列出缺失器件与正常变化/杂乱背景的失败例。中间层有效、无需训练均已有先例 |
| [AnomalyDINO](https://arxiv.org/html/2405.14529) §3、§4.2、App. C.2 | 正常参考 patch 1NN，官方读出是 native patch top1% 均值。作者已对比分辨率、mask/rotation、native max 与渲染 max，并报告 cable/transistor 前景错剔、旋转可能遮蔽方向缺陷。项目的 full-map top1% 和 q95 应单列 |
| [UniAD](https://arxiv.org/html/2206.03687) §§3.3、4.2、4.6、App. C | 224² 输入，固定 EfficientNet-B4 的四个 stage 对齐并拼接成 14² 网格；用全量正常训练共享重建模型，1000 epochs、五个评价 seed，消融 query embedding、neighbor mask、feature jitter。提供重建 shortcut 的对照解释，训练预算与少样本检索不同 |
| [SGCAD](https://www.researchgate.net/publication/403189411_Semantically_Guided_Counterfactual_Model_for_Multiclass_Anomaly_Detection) 作者稿 §III、§IV.B/D/G | 多类正常数据训练重建；DBB 的双尺度及 CFO 的遮挡后残差修正覆盖宽泛的细节保存、误报偏差主张。作者明确指出 LOCO 的 Screw bag 小结构异常表现弱、提示数敏感及训练类固定。正式图表逐格、代码和校准子集规模仍待核 |
| [Calibrated Feature Fusion](https://www.mdpi.com/1424-8220/26/7/2164) §§3.2、4.1、4.3–4.4 | 直接研究跨阶段尺度/语义不对齐。CLIP ViT-L/14@336，跨数据集训练 affine adapter，有 Focal/Dice 及阶段对齐损失；目标 K1/2/4 用于推理适配。Table 4 对照无 CFF、affine、MLP；四样本 MVTec affine 的分割 AP 57.9，无 CFF 为 54.9。其 feature alignment 与项目的正常分数 ECDF/q95 是不同环节 |
| [Structure-Aware Photovoltaic EL Anomaly Detection with Frozen DINOv2](https://www.mdpi.com/2071-1050/18/20/10677) §§3.4–3.7、4.6–4.8，补充表索引 | 已扫描相同 L3/L6/L9/L12，在冻结 ViT-S/14 上结合 L9 全局、L6 局部检索及正常验证图 ECDF。PVEL-AD 的正常训练图、框级定位、异常验证用于融合权重和阈值选择，均与本项目不同。迁移分数饱和及有局部命中仍漏检已有实证先例 |

### 判别方案及停止条件

仅保留一个可重启的 A 问题：**固定检索协议后，预先定义的缺陷类型中，中间层在同一缺陷位置的排序优势能否跨参考来源保持，并超过面积及位置匹配的正常区域响应？** 竞争解释是读出和参考覆盖改变排序或工作点，或中间层对正常边缘也有同幅度提升。

现有历史筛查已失败。若未来有先验可定义的缺陷类型和合格的独立来源，先用固定 L9/L12、相同网格/keep/距离/读出、两种事前规定的 GT 投影，按全体合格缺陷报告成对局部排序，并设同图非 GT 及匹配正常区域两个反证。原 L12 FN 仅作次级分层。用同参考预算的不同来源重复，正常 ECDF（若使用）与阈值分开估计。报警比较用独立正常校准冻结的同目标 FPR，实际 FP、FN、救回、TP 丢失按类报告。局部排序与图像报警分别判定。

独立样本量、缺陷分层、最低局部效应、可接受 FP/TP 代价须在接触确认结果前冻结。若优势受单图、单类、参考 seed 或 GT 投影驱动，或同样出现在正常匹配区，停止 A 的主方法推进。即使局部机制通过，工作点若有明显恶化也停在诊断阶段。已有 [确认资格草案](../cross_layer_independent_confirmation_v1/README.md)；候选数据暴露及来源资格仍待建立。本轮保留 B 的阈值四格作对照，B 的正常热点机制和相对先行工作的贡献也未达到主线资格。

### 课程独立交付

以 VisA 原六类为新版课程主表，VisA12 及经典 MVTec 为扩展。Part 3 可用已实现的裁块融合和失败分析。先对照 [课程任务书核查](../../../docs/COURSE_REQUIREMENTS.md) 建立 K1/2/4/8 × seeds 0/1/2 的参考身份和回执对照，模板、官方 Part 2 和 Part 3 同参考，排序前 20 张正常图只供 demo 校准。报告应同时给未改官方 Part 2 与同读出 Whole 消融、六类图像/像素 AUROC 和稳定性、同设备效率、5 个困难例。旧裁块旧 seed 和已曝光四类实验不能填新版主表。GitHub 元数据确认仓库目前为 private。报告逐表回执、真实成员/贡献、demo 打包及人工验收仍待完成或核验。Canvas 提交及任务书在 LMS 的状态未核验。

## 8. Main Conference 主张筛查

**主数据集为 VisA。** 论文的主效应、强基线、消融和停止判据均先在 VisA 上定义。VisA 12 类是研究主评估的目标范围，当前有跨层回执的是 candle 和 pcb1 的固定历史小试，每类异常只包含路径排序前 32 张。课程报告仍按任务书以原六类为主表。以下四类混合历史结果只作探索性背景，独立数据及同件实拍用于补充验证。

### VisA 上能先做什么

只读重聚合封存预测中的 VisA 部分，共 264 张历史图（200 正常、64 异常），每图三个 K4 reference seed。L9 相对同 seed L12 分别救回 9/3/8 张、丢失 2/5/0 个原 TP、新增 12/14/31 个 FP、移除 13/23/7 个 FP。13 张曾被救回的唯一图像中，1 张 pcb1 三个 seed 均被救回。pcb1 的 32 张异常图里，seed 0 native 图内 AP 差均值 +0.0037、中位数 −0.0019；candle 对应为 −0.0465、−0.0491。当前先用这两类定位证据与误报的来源，不能据此挑出 pcb1 作为确认对象或外推到 VisA12。

同位置同面积的正常区域对照已用两类封存地图完成。主 area 投影下 0/6 单元同时满足正缺陷排序增益和正交互。后续固定图对、负 patch 后，pcb1 两投影共同正 patch 的交互仅 2/3 seed 为正，未过继续门，A 主线资格审查结束。VisA 既有测试已有项目曝光。见[对照回执](../visa_cross_layer_matched_normal_v1/README.md)。

### 救回能否跨参考选择复现

按 dataset/class/image 连接 [seed 0 封存判断](../cross_layer_evidence_audit_v1/b2_attempt01/b2_paired_changes.csv) 与 [seed 1/2 封存判断](../cross_layer_seed_stability_v1/scoring_attempt01/paired.csv)。四类 379 张图，三套 K4 参考，L9/L12 共 2,274 行。核验图像键无重复、标签一致、L9 行原 baseline 判断与同 seed L12 一致，逐 seed 交换总数与既有回执一致。以下并集与交集单位均为唯一图像。

| 事件 | seed 0 / 1 / 2 | 任一 seed | 三个 seed 都发生 |
|---|---:|---:|---:|
| L12 漏检 | 18 / 21 / 11 | 34 | 4 |
| L9 救回同 seed 的 L12 漏检 | 10 / 4 / 8 | 15 | 1（pcb1） |
| L9 丢失同 seed 的 L12 原 TP | 3 / 11 / 7 | 19 | 0 |
| L9 相对同 seed L12 新增 FP | 13 / 15 / 36 | 44 | 5 |

在 4 张 L12 三个 seed 都漏检的图里，L9 分别有一张被救回 0、1、2、3 次。低重合同时受 L12 漏检身份变化和 L9 判断变化影响。每个 seed 随参考库重估 q95，无法从这张表分解两者；三次是同图重复，不能当独立试验。本次为封存表描述性自检，未重算分数和地图，不能断言那张稳定救回图的报警来自 GT 内证据。

### 会挡住主线的最近先例

- [DT-FS，§§3.3–3.5、4.2.4–4.2.5](https://www.mdpi.com/2079-9292/15/21/5060) 已固定两层的候选正常 patch 身份和容量，比较两路单层、同一邻居的 concat、各找邻居后做等权分数融合，并在 DINOv2、DINOv3 和多个数据集验证，另比较归一化。来源是全量正常训练图，不等同 K4，仍直接覆盖“同预算跨层融合/共用近邻对照”的宽泛主张。本项目[共锚点筛查](../cross_depth_anchor_engineering_v1_1/README.md)也已比较独立、同 patch 联合和错配，原固定配方未通过。
- [Beyond Benchmark Scores，摘要及 IEEE 索引 Defect-to-Patch Resolution、Illumination Robustness、Reference-Seed Reproducibility](https://xplorestaging.ieee.org/document/11701006/) 已在 MVTec AD 2 研究 DINO 深度、匹配方式、分辨率、光照、正常校准与种子，作者明确将同时改变多项的分支视为配置对照。仅把 A 搬到 AD 2 或增加一个同读出对照，差异仍偏协议。IEEE 正式全文及图表未逐页核验。
- [BoundarySupport，§§4–5](https://arxiv.org/html/2608.23299v1) 已固定像素位置、改变周围上下文，比较 clean 与 altered-context 的特征，并验证正常近缺陷响应和实际定位。它限制了“上下文改变正常特征”的主张。[正常相位探针](../phase_mechanism_v1/README.md)也已表明 token 数与读出可翻转解释；[相位边缘化](https://arxiv.org/abs/2606.08132)及[重叠多视图 DINOv3](https://link.springer.com/article/10.1007/s00530-026-02685-0)覆盖平移相位与重叠采样的宽泛方法。

### A 的同件配对重启条件

**固定同一物理位置和正常参照后，中间层对真实局部缺陷的响应相对于正常重拍波动是否更强？** 若是，再问这种优势在换成实际 K4 检索时保留多少。这个设计可以区分受控配对条件下的表征响应，与实际参考选择、图像聚合及校准下的检测性能。配对响应仍依赖所选距离和测试条件，不能据此声称某层在信息论意义上丢失缺陷。

1. 固定一种可控、预先定义的实体局部缺陷。每个独立工件保留缺陷前、正常重拍或同操作空白、缺陷后的同视角图，记录姿态与光照。用夹具或不受缺陷影响的标记配准，并独立标注缺陷位置。按工件分开发与确认；不同曝光、视角和网格位置归属同一工件。
2. 主比较固定 L9、L12，同网格、同区域及同距离。对每个工件和层，比较缺陷前后在固定区域的距离是否超过该区域的正常重拍距离；以同工件、同位置比较的胜率作为跨层效应，ties 计 0.5，按工件聚合。用正常区域、空白处理以及像素/梯度差分检验成像和处理伪影。[已有空间特异性工作](https://arxiv.org/html/2608.15090v1)使用错配 mask 控制热点偶然重合，可作定位负对照。配对正常图只用于机制诊断。实际检测另用不含待检工件的 K4，包含同源索引的单层、同邻居联合匹配与独立匹配等强对照；统一正常预算，另报固定正常工作点的 FP、FN、原 TP 损失及区域定位。
3. 在确认前固定一个主要效应、最小实际差异、工件数和区间精度。若优势在固定对应后消失，或正常空白也出现同幅度响应，缺陷特异性假设不推进。若仅受控配对成立、实际 K4 不保留，最多形成适用边界结论。要把它写成主会方法贡献，还需展示一个由该机制导出的设计选择，在独立真实数据上胜过同预算强基线。

外部机制验证需先核验**真实缺陷状态 × 正常重复采集**能否按物理 ID 配对。VisA 上的区域对照可检验缺陷定位特异性，同件前后因果主张还需要合格配对。[MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)可作为外部光照验证候选，尚无本项目可核实的同件缺陷前后与正常重拍记录。[PCAD](https://openaccess.thecvf.com/content/WACV2025W/ASTAD/papers/Maack_PCAD_A_Real-World_Dataset_for_6D_Pose_Industrial_Anomaly_Detection_WACVW_2025_paper.pdf)公开说明含移除/互换实体部件、匹配姿态，可补充结构缺陷机制；[既有本地核查](../../../docs/RESEARCH_SCOPE.md)尚未确认真实档案的同件身份及正常重复拍摄。[DeepPCB 作者说明](https://github.com/tangsanli5201/DeepPCB)给出对齐模板与框标注并含人工添加缺陷，可作流程对照。配对资格只影响因果主张和外部确认，不是 VisA 证据审计的前置条件。本轮未接触候选确认数据或运行新模型。


## 9. 下一候选筛查

**当前优先诊断 C**。换一套 K4 正常参考后反复进入高分尾部的正常图，是否仍由同一局部结构驱动？这种空间复现能否提供原分数和位置先验之外的信息，把正常高响应与同部件、相似外观的真实缺陷分开？这是原整图 AnomalyDINO 的参考种子对照。B 的裁块和阈值复审已另行完成。

### 封存分数筛查

使用[扩展六类逐图表](../crossworktree_direction_audit_v1/extended_failure_details.json)，SHA256 `88fb919beca63bb12570952a4f0340a2226ed395f653cbecd6f4e122914d2f08`。36 份历史明细覆盖 1,202 张原图，其中 602 张正常。按类、按配置将正常图按原始图像分数降序，取前 floor(类内正常图数 × 尾部比例) 张，5% 取 5 张、10% 取 10 张。两处比例的截断点均无并列。按配置两两求交集，再跨类别及配置对相加。分母是各配置对单侧名额之和，同图跨对可重复计入。以每图所属尾部次数复算交集，并校验 7,212 个原严格阈值决策；本次 A 自检。

| 类别 | 正常图 | AD seed 对，5%（每类 /15） | AD × 其他配置，5%（每类 /45） | 其他配置对，5%（每类 /15） |
|---|---:|---:|---:|---:|
| macaroni1 | 100 | 8 | 4 | 1 |
| macaroni2 | 100 | 8 | 4 | 0 |
| pcb1 | 100 | 11 | 3 | 1 |
| pcb2 | 100 | 5 | 4 | 1 |
| pcb3 | 101 | 7 | 8 | 1 |
| pcb4 | 101 | 11 | 9 | 2 |
| 合计 | 602 | **50/90** | **32/270** | **6/90** |
| 10% 尾部敏感性 | 602 | 106/180 | 103/540 | 25/180 |

AD 是 AnomalyDINO common448 K4 seeds 17/29/43。其他配置为 common448 模板、AE、AnomalyCLIP。固定尾部名额后，26 张正常图至少两次进入 AD 的类内前 5%，其中 12 张三次都进入，10 张也在至少一个其他配置进入前 5%。这个交集与历史报警阈值无关。其他配置的评分、监督与参考预算不同，只作描述性对照。AD 的共同特征、图像几何、前景筛选、参考来源或近重复仍可能产生重合。样本已曝光，三个 seed 是同图重复，尾部比例也不是独立正常 FPR。

既有[两例地图重建回执](../crossworktree_direction_audit_v1/normal_alarm_rebuild_result.json)给出重要反例。两张图在原图像阈值下三个 seed 均报警，但在 448 网格的平滑地图上，pcb1/0705 的峰从 seed 17 的 (209,356) 移到 seed 29 的 (270,63)，seed 43 回到 (206,356)；pcb3/0363 在 seeds 17/29 的峰接近，seed 43 则移到另一处。它们是按原报警选择的旧案例。平滑峰也只是空间线索，需直接验证贡献原图像分数的 token。另有[pcb4 正常外观覆盖实验](../crossworktree_direction_audit_v1/pcb4_reference_swap_result.json)，同 K4 参考替换使图像 TP 98→93、GT 命中 65→82、正常 FP 10→9；候选 donor 已可由[原分数排到前两名](../crossworktree_direction_audit_v1/pcb4_normal_coverage_rank_result.json)。因此 C 的资格取决于能否在正常与真实缺陷间提供增量，普通 hard-normal 挖掘和参考替换已做过对照。

### 候选去留

| 线索 | 本次决定 | 依据 |
|---|---|---|
| 跨参考 seed 的正常高分图 | 优先做定位资格检查 | 固定名额后同一批图仍反复高分；空间证据与缺陷可分性都待验证。 |
| 多配置共同漏检 | 保留为难例评价组 | 68 张共同未报警的异常中，47 张在每套原分数下，同类正常图达到或超过该分数的比例均大于 10%；只读原角度 0 网格时，即使用 GT 内最高点也仅 3/47 落到该重叠率的 10% 以内。通用降低阈值或改峰值读出缺乏增量证据。[排名回执](../crossworktree_direction_audit_v1/common_miss_operating_point_audit.json)、[GT 峰值回执](../crossworktree_direction_audit_v1/common_miss_peak_audit.json) |
| 同图多缺陷只命中部分类型 | 保留为定位评价组 | 同联合正常预算下，89 张可见多类型图中，raw DAPO 77 张至少命中一个类型、51 张命中所有类型。既有固定组合干预也未触发预定压制信号。公开工作已有多类型检测和独立分数对照。[预算核算](../crossworktree_direction_audit_v1/dapo_completeness_normal_budget_audit.json)、[固定组合对照](../defect_composition_v1/README.md)、[MultiADS](https://arxiv.org/html/2504.06740v1)、[DAPO，§§11.6–11.7](https://arxiv.org/html/2512.09446v2) |

[HETMM，§3](https://arxiv.org/html/2303.16191v3) 已做难正常原型与位置匹配，[BoundarySupport，§§4–5](https://arxiv.org/html/2608.23299v1) 已用像素保留的上下文对照、难正常 patch 和固定 bank 预算。跨模型错误交集也有[先例](https://proceedings.nips.cc/paper_files/paper/2020/hash/9f6992966d4c363ea0162a056cb45fe5-Abstract.html)。这些先例限制可主张的范围。C 仍需建立可迁移的区域信息，以及与原分数、几何先验及正常覆盖对照相比的增量。

### 筛查后拟定的资格顺序

1. 先只读核验六类原整图分支的 native 距离、keep、原图坐标和参考清单能否按原配置核对并对同图跨 seed 配对，记录缺失及重建版本；完整三 seed 地图尚未核验。若覆盖不足，记录资产缺口并暂停该队列的空间结论。
2. 若资产合格，预先固定可用的类与全量图像名单，用 17/29 的原图像分数贡献 token 定候选区，在 43 的同图坐标评价，辅以类别内错配图和同图其他区域作为对照，匹配区域面积、位置先验及前景支持。用像素地图作读出敏感性对照。按类报告效应和跨图重复，原分数、前景和边缘先验作强对照。若能核验物理来源，按来源聚合。seed 43 仅留作这一步的定位对照，历史已曝光。
3. 若位置效应在多个类别稳定，再用相同部件、材质与面积的真实缺陷区域评估可分性。GT 只做评估，正常信号的选择和工作点仅用正常开发数据。若空间复现在错配对照后消失，或增量只来自单类、原分数或几何先验，停止 C。若无法区分真实缺陷或在同正常误报预算下牺牲原检出，C 仅保留为可靠性现象。正式方法资格需要独立来源复验和同预算强基线。

本轮只重聚合既有表并审查文献及历史反例。零新模型前向、检索、训练、GPU 或 GT 解码。VisA12 仍是论文主评估目标。


### VisA 正常高分位置复现结果

**C 通过历史正常图的 native 空间复现门槛，进入真实缺陷对照的准备阶段。** 用户在筛查后回复“开始吧”，按只用已有资产的范围执行。原三处基线目录均只保留元数据，10 月 26 日的[归档回执](../../archive/20261026-server-cleanup/receipt.json)也确认旧地图和特征 payload 已退役。随后从两个独立保存的旧诊断找回查询和参考特征。查询缓存 1,202 张全部能以原特征 NPZ 格式恢复历史 SHA。本轮对 602 张正常查询和 72 张参考的 576 个旋转视图逐份核验，重放 common448 K4 seeds 17/29/43。1,806 张地图与历史 NPZ SHA 逐张一致，原分数、判断与 keep 面积均一致。CUDA 只做最近邻运算，共享 A6000 63.59 秒、PyTorch 峰值 178,790,400 字节。零 encoder 前向、训练和 GT 读取。

[冻结协议](c_spatial_protocol.json)在看空间结果前提交至 `c018a22b`。[机器回执](c_spatial_result.json)记录输入/输出哈希、类别对照、门槛、区间和独立复算。主读出用 seeds 17/29 的平均秩选 10 个 kept token，在 seed 43 上比较相同 10 个坐标与其自身 top10 的重合。同图对照按 8×8 小格和前景边缘距离匹配。跨图对照使用同类、面积与边缘位置匹配且发现 seed 平均分数接近的五张正常图，分母固定为有合格五对照的图。历史 seed 43 仅在本分析中留作定位比较。原图重复、源工件身份未知。

| 类别 | 跨图匹配覆盖 | 同图位置重合 | 同图几何对照 | 跨图同坐标对照 | 高分组匹配覆盖 |
|---|---:|---:|---:|---:|---:|
| macaroni1 | 63/100 | 54.1% | 9.1% | 3.8% | 4/5 |
| macaroni2 | 13/100 | 51.5% | 5.9% | 1.7% | 0/6 |
| pcb1 | 87/100 | 60.1% | 9.8% | 5.2% | 6/8 |
| pcb2 | 91/100 | 64.4% | 9.7% | 8.5% | 4/4 |
| pcb3 | 93/101 | 53.8% | 10.0% | 8.2% | 5/5 |
| pcb4 | 100/101 | 56.9% | 7.5% | 6.0% | 6/6 |

表内三项均在同一批有五个跨图对照的图上计算。四个 PCB 类均通过全正常与发现高分组的预设门槛。高分组定义为同时进入 seeds 17/29 各自类内前十，共 34 图，25 图匹配，其中 PCB 有 21/23 图。两类 macaroni 未达到 80% 覆盖，暂无法作同等强度判断。

全 602 图的六类宏平均位置重合 55.10%。单用 seed 17 或 29 分别为 52.96% 和 51.68%，差 +2.14 和 +3.42 pp。较小增益的图像层描述性 95% bootstrap 区间为 +1.26 至 +3.04 pp，涵盖事前 2 pp 门槛。增益门按点估计通过。固定高分组的宏平均相对更强的单 seed 17 反而低 2.85 pp，故不能把全量增益外推到这批难正常图。平滑图读出仍显示位置复现，但 pcb2 高分组仅 2 张有匹配，使该敏感性分析只有三个类别满足完整门槛。

独立复核重算了 602 个图像身份及 1,806 个 top10 分数、主要对照和门槛。初版用浮点平均百分位排序，让少数实际并列位置产生伪先后。按协议修正为精确整数秩和后，native 截断并列 85 图，7 图的发现位置集合改变、3 图的命中数改变。修正后复现和增益门判定均一致。两个分析版本保留，独立复核未重新执行 CUDA 近邻，也未核验物理来源分组。

真实缺陷的资格核查覆盖四个 PCB 类的 VisA manifest（402 正常、400 异常）及既有定位回执。manifest 缺少部件、材质和实体配对标识。[pcb3 既有部件审查](../crossworktree_direction_audit_v1/bright_part_overlap_audit.json)在 100 张异常中找到 6 个同模板且面积合格的候选，唯一与 GT 相交的配对因板朝向差异落在另一部件上，验证通过数为 0。[pcb4 的 095 病例](../crossworktree_direction_audit_v1/pcb4_chip_trace_review.json)可作保护用反例，来自另一 CLIP 配置。[现存字节一致的病例地图](../crossworktree_direction_audit_v1/missing_support_recovery_receipt.json)只覆盖四个 PCB 类共 7 张按原失败选出的异常图，无法作完整对照。下一步应先冻结至少两个 PCB 类的部件、材质与姿态对应清单，按 RGB 及结构核验并记录排除，封存后才连接 GT 和分数。检出保护及 Main Conference 方法资格目前待证。

复现时用[地图重放器](../../../scripts/research/replay_visa_c_spatial.py)执行冻结协议，已有服务器回放保存在 `runs/visa_c_spatial_20261113/replay/`。用[分析脚本](../../../scripts/research/analyze_visa_c_spatial.py)依次传入协议、`replay.json`、`arrays.npz` 及新输出路径。服务器保留 `analysis.json`（初版）和 `analysis_exact.json`（整数秩和修订版），两版哈希见机器回执。


### VisA PCB 配对与缺陷检出结果

**候选 C 的固定高响应惩罚未通过晋级门槛。** 保留正常图同位置复现的可靠性观察。用 pcb3 和 pcb4 做真实缺陷对照，因为两类 RGB 有可辨认的部件、安装孔和姿态标志。以原始 RGB 固定部件位置与可见表面类型，逐图比较 0° 与 180° 配准，核对多个标志。每张异常图最多选五张姿态接近的正常图。两类均纳入全部 100 异常和 101 正常进行几何筛查。配对在读取地图和 GT 前封存。详见[协议](c_pcb_pair_protocol.json)和[封存回执](c_pcb_pair_freeze.json)。

| 类别 | 可配五张正常图的异常图 | GT 和传输面积合格的异常图／组件 | 区域胜率，原始距离／原百分位／单 seed 惩罚／双 seed 惩罚 | 每类 5 FP 的 TP，原始／单 seed／双 seed |
|---|---:|---:|---|---|
| pcb3 | 42/100 | 21／29 | 92.14%／85.95%／83.10%／82.14% | 67／66／65 |
| pcb4 | 74/100 | 54／127 | 99.35%／95.67%／94.41%／93.94% | 77／77／81 |

区域胜率比较异常 GT 组件与五个同设计位置、相同投影区域的正常对照，先按异常图聚合。双 seed 惩罚在 pcb3 比原百分位低 3.81 个百分点、比单 seed 低 0.95 点，pcb4 分别低 1.73、0.47 点。两类均达到 10 图的预定资格门槛。pcb4 原百分位已有 95.67%，从该点最多只能再升 4.33 点，低于预设 5 点门槛。这一上限不改变两类实际回落的方向。

图像级比较覆盖两类全部 402 图，按每臂同一批 101 张正常图定恰好 5 个误报。与原 seed43 相比，双 seed 惩罚在 pcb3 丢失 3 个原 TP、救回 1 个，在 pcb4 保住 77 个原 TP、救回 4 个。该工作点是历史样本上的等预算比较。图像臂使用乘法惩罚，区域臂使用百分位减法，两者结果不能作直接归因。

旧的 pcb3/053 只通过 180° 配准，因无同方向正常对照被排除。pcb4/063 只有两张合格正常图。人工智能审图抽查了 8 张异常图及其 40 个配对，确认抽查中的设计位置和表面类型对应。实体工件身份、真实材料成分与近重复未核实。几何筛查后 pcb3/pcb4 合格候选占 42%／74%，同一正常图最多作为 21 张异常图的对照，pcb4 合格组件 76/127 来自 USB 区域。配对结果适用于这个已曝光、受筛选的子集。

独立复算核对 402 图、804 个方向判定、580 个合格配对、509 个 GT 组件去留、156 个合格组件的区域胜率和 6 个工作点，未另行重算地图与 mask 变换。602 张正常图沿用上轮回放，200 张异常图的 600 张地图与历史 SHA 逐张一致。共享 GPU 只重放检索，异常回放 19.96 秒，零 encoder 前向和训练。CPU 配对、回放与评价代码见[配对器](../../../scripts/research/qualify_visa_pcb_pairs.py)、[回放器](../../../scripts/research/replay_visa_c_spatial.py)及[评价器](../../../scripts/research/evaluate_visa_pcb_pairs.py)。逐图结果与审图面板保留在 `kliang-server:runs/visa_c_pcb_pairs_20261113/`，汇总与哈希见[机器回执](c_pcb_pair_result.json)。


### VisA 扩展六类图像级复查

用户提出两类可能不足以判断 C 的整体表现。将同一图像级配方扩到有完整封存资产的六类，覆盖 602 正常图与 600 异常图，包含此前两类和额外四类。每个类别的各臂沿用固定 5 个误报预算。原分数、单 seed 和双 seed 三个臂均沿用 PCB 配方与 0.25 惩罚系数，新增比较按原正常图名额取第 5、6 高分中点。六类的正常数均为 100 或 101。AUROC 使用阈值前逐图分数，各类等权。评估未读取 GT 掩膜。

| 类别 | 原始 seed43 TP | 单 seed 惩罚 TP | 双 seed 惩罚 TP | 双 seed 相对原始 |
|---|---:|---:|---:|---:|
| macaroni1 | 50 | 52 | 51 | +1 |
| macaroni2 | 30 | 29 | 25 | −5 |
| pcb1 | 53 | 53 | 53 | 0 |
| pcb2 | 42 | 42 | 41 | −1 |
| pcb3 | 67 | 66 | 65 | −2 |
| pcb4 | 77 | 77 | 81 | +4 |
| 合计，30 FP／602 正常图 | **319** | **319** | **316** | **−3** |
| 六类宏 AUROC | **87.55%** | **87.33%** | **87.42%** | **−0.13 pp** |

原两类图像级 TP 净增 2 张，额外四类净减 5 张。双 seed 在六类中救回 6 张、丢失 9 张。单 seed 救回和丢失各 4 张。配方的绝对表现接近基线，六类复算未见总体增益。此工作点用同一批历史正常图定阈值和比较，属于描述性结果。真实缺陷区域的配对结论覆盖 pcb3 与 pcb4，六类图像级对照不涉及区域可分性。

其余六类 candle、capsules、cashew、chewinggum、fryum、pipe_fryum 共 960 张历史测试图。原基线目录中的三 seed 地图 NPZ 为 0，common448 特征 NPZ 有 3 个单图副本。检查已知研究缓存及归档路径后，仍缺全量同协议资产。该轮仍缺 VisA12 总体结果。后续补齐见[完整 VisA12 复查](#visa12-完整图像级复查)。旧缓存盘点及六类来源可追溯至[课程资产核查](../../../docs/COURSE_REQUIREMENTS.md#4-缓存复用按两个数据集实际文件盘点)和[机器回执](c_image_screen_six_result.json)。

既有 2,406 张正常与两类异常地图继续复用。新增四类 1,200 张异常地图的回放逐张匹配历史 SHA，用时 47.33 秒，零新 encoder 前向或训练。独立复核核对了全部 1,202 个图像 ID、18 个工作点、三臂共 180,600 个异常与正常分数对以及 pcb3/4 逐图历史一致性。逐图分数保留于服务器，汇总与哈希见机器回执。复现用[评估脚本](../../../scripts/research/evaluate_visa_c_image_screen.py)读取三份封存地图回执。


### VisA12 完整图像级复查

**固定双 seed 惩罚在完整 VisA12 上仍略低于原基线。** 按用户要求补齐 candle、capsules、cashew、chewinggum、fryum、pipe_fryum 六类，沿用已测六类的配方。完整队列覆盖官方 VisA12 划分中的 2,162 张历史测试图，含 962 正常与 1,200 异常。固定 K4、reference seeds 17/29/43、0.25 乘法惩罚及每类 5 个 FP。正常图少的类这一工作点为 10%，正常图最多的类约为 5%。每臂用同一批历史正常图定阈值和统计 FP。宏 AUROC 对 12 类等权。[执行前协议](c_image_full_protocol.json) · [汇总和哈希](c_image_full_result.json)

| 范围 | 固定 FP | 原始 TP | 单 seed TP | 双 seed TP | 原始／单 seed／双 seed 宏 AUROC |
|---|---:|---:|---:|---:|---|
| 本轮补齐的原六类 | 30 | 508 | 509 | 507 | 94.97%／94.89%／94.86% |
| 已测扩展六类 | 30 | 319 | 319 | 316 | 87.55%／87.33%／87.42% |
| **VisA12** | **60** | **827** | **828** | **823** | **91.26%／91.11%／91.14%** |

双 seed 相对原始分数救回 7 张、丢失 11 张，净减 4 张。12 类中 cashew、macaroni1、pcb4 的 TP 增加，fryum、pipe_fryum、macaroni2、pcb2、pcb3 下降，其余四类持平。单 seed 多检出 1 张，宏 AUROC 低 0.15 个百分点。此结果评价固定配方的图像级表现，区域可分性证据仍来自先前 PCB 配对。C 的正常响应位置复现保留为可靠性诊断，固定惩罚的主线资格结论保持。

本轮使用旧退役日志的历史 SHA，逐份核验 960 个查询与 568 个参考旋转特征。450 个来自旧诊断或原缓存，1,078 个用原冻结 DINOv2-S/14 补取，所有特征哈希匹配。2,880 张重建地图逐张匹配历史哈希，原始分数、keep 面积和旧判断一致。共享 A6000 回放 234.59 秒，PyTorch 峰值 269,777,920 字节，零训练和 GT 掩膜读取。初次合并触发旧评价器的零前向检查，修正为核对本次已授权的前向账本后复算，地图无需重建。独立复核覆盖全部图像身份、36 个阈值、逐类 AUROC 和补齐六类的 2,880 个图像分数，分数最大误差约 1.11e−16。

[补取和重放脚本](../../../scripts/research/recover_visa_c_original.py) · [完整评价脚本](../../../scripts/research/evaluate_visa_c_full.py)。服务器 `kliang-server:runs/visa_c_full_20261114/` 保留原历史特征 SHA 清单、紧凑地图、回放回执及 `eval_checked/full_evaluation.json` 逐图账本。
