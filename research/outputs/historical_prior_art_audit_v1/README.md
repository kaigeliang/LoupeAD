# Historical Evidence × Prior-Art Experimental Audit

状态：**初轮证据审计及候选设计完成；SGCAD 图表/代码和部分先行工作完整配置仍未完成，创新性和方法选择未定。** 对照 Notion §39。读取已有实验回执及论文文本，未做新模型前向、评分、训练、GPU 或 GT 读取；历史测试均已曝光。外部资料检索截至 2026-11-11。作者声明、项目观测和我们的假设分别标注，所有候选都只是下一轮待冻结设计。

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
