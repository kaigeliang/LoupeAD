# VisA12 官方一致性、像素口径及补跑清单

核查时间：2026-11-17。范围为现有 VisA12 课程配置；所有原正式实验仍暂停。本次仅运行 3 类、各 2 张正常校准图的 AnomalyDINO 作者入口小样本对照，以及从已有地图进行 CPU 像素精确排序抽样；没有恢复全量任务。所有成绩均为开发暴露测试集上的结果，非独立确认。

## 1. 结论与可复用项

| 方法 | 已核验证据 | 复用决定与界限 |
| --- | --- | --- |
| AnomalyDINO 课程适配 | 作者 `run_anomaly_detection` 原始入口、CPU FAISS、相同 4 张课程参考、3 类各 2 张正常校准图；对照已存 6 个对应距离图和图像分数。图最大绝对差 9.24e-7、分数最大差 9.64e-8、非零位置差异 0。 | 144 单元图像及 448 像素结果可作为现有适配版候选复用；不能声称全数据/所有 seed/K 的官方 bitwise 等价。课程正式 Part 2 应补做足够范围的官方原入口 parity 和随机状态核验，不通过才补跑相应单元。 |
| HiFusion 零 fit 版 | 144 单元完整、参考和 20 calibration 身份对齐，历史分数已复用为临时汇总；0.5 Whole + 0.5 HiCrop、top 1%、无拟合。 | 可复用为当前变体的开发分析、配额匹配和非严格输入对齐对比。课程原件 p.2 要求相同 preprocessing / input resolution；目前它的 Whole 是 448 方形缩放，而 AD 官方为短边 448、保持比例并 patch 裁边。因此当前两者不能称严格同预处理对照；同 Whole 几何对齐后需重新计算受影响输出或先证明缓存可用。 |
| WinCLIP Anomalib | 从 Anomalib 2.1.0 `WinClipModel` 官方库文档和源码可核对 ViT-B/16-plus-240、2/3 窗、文本与视觉关联和聚合；原先 3 类正常图×K1/4/8 缓存版与库 forward 的分数/量化地图相等。 | 可以复用为 **WinCLIP（Anomalib 适配、方形 240）** 的开发结果；不能写成作者代码完全复现或严格同输入设置的课程对比。论文附录描述短边 240/OpenCLIP 预处理，现运行直接 Resize(240,240)，非方图的几何处理不同；VisA-specific prompt、完整量化和官方等价未验证。 |
| SubspaceAD | 已有作者代码 K4/seed17/29/43，参考身份强制适配；实现补丁保留，历史结果和条件有记录。 | 只复用为历史方法背景；不能替代 seed0/1/2。官方公开 benchmark 脚本列出 1/2/4 shot；这不是 K8 在所有代码路径上必然不支持的证明，K8 需做接口检查和 smoke 后标为扩展。 |
| Template Difference | 已有旧 K4/seed17 的 Part 1 结果。 | 只作历史背景；当前课程 manifest 的完整 12×4×3 对照尚无证据。 |
| D&C / HiAD | D&C 144 适配单元有结果；HiAD 上次暂停时 90/144 单元落盘。 | 目前并非核心 baseline。D&C 可留历史候选；HiAD 不可当完整结果。是否补跑待 baseline 筛选。 |

AnomalyDINO 的人工核查：VisA agnostic 对 12 类启用旋转和 query 背景 mask；官方使用 8 次参考旋转、L2 归一化 1NN / 2 和 top1% score，与现封装的核心步骤相符。差异是共同参考 manifest 取代官方顺序选样、逐图固定 PCA 随机种子、按参考拆库取 min；生产中 CPU/GPU FAISS 混合。官方入口的小样本采用一个从 0 开始的 NumPy 随机流，而不是逐 query 重置随机种子；其范围不能覆盖其他输入或所有随机状态。

证据：[作者入口小样本回执](ad_official_sample_audit_20261117.json)、[可复现脚本](audit_ad_official_sample.py)、[已有 AD 加速抽样](course_runtime/ad_gpu_normal_parity.json)、[WinCLIP 缓存抽样](course_runtime/winclip_cache_manual_normal_parity.json)。

## 2. 课程口径与像素抽样

课程原件 `/Users/kaigeliang/Downloads/Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf` SHA256 `266206a8b2cc68842a11b4268faca8aa827e9a0f00dd6ff1861b9657be0db994`，已提取正文并视觉检查第 3–4 页。p.4 要求各类所有测试图、正常图全零 mask、逐类 Pixel AUROC 后类别等权平均；AUPRO 若报告使用 0.30，种子 0/1/2 统计 mean/std。原件**没有指定像素评价一定是原始分辨率或一定是 448 网格**；不能把任一口径说成课程明文强制。p.2 另要求比较时相同预处理、输入分辨率和评价代码，因此须诚实区分方法原生对照与同条件对照。对于计算预算不同的多视图方法，应披露所有裁块/视图和计算。

当前各方法按 448 网格、同一 GT 缩放及正常全零 mask、同一 streaming histogram 代码做类内评价；地图投影和原始模型几何各自不同，不能称输入相同。Image AUROC、Pixel AUROC、Pixel AP、AUPRO@0.30、固定 20 normal q95 工作点 Recall/FPR 和三 seed mean/std 已有。阈值为 NumPy linear q95、strict >；20 张只用于校准阈值。现有像素指标是 65,536 bins 近似，HiFusion 的范围由 calibration+test 分数范围确定，WinCLIP 范围由 test 地图分数范围确定；没有使用 GT 来选范围，但这是事后按分数决定的数值范围，应报告并补固定范围敏感性核查。WinCLIP 保存地图为 float16。

独立逐像素排序抽样：candle/capsules/cashew，K4/seed0；每类按文件名选首张正常和首张异常图，3 类×3 方法共 9 组，重建同一 448 地图，对 AUROC、AP、AUPRO 逐像素精确排序和 65,536 bins 比较，绝对误差最大值：

| 方法 | Pixel AUROC | Pixel AP | AUPRO@0.30 |
| --- | ---: | ---: | ---: |
| AnomalyDINO | 9.44e-7 | 2.78e-4 | 2.90e-6 |
| HiFusion 零 fit | 1.18e-7 | 1.72e-5 | 3.60e-7 |
| WinCLIP 适配 | 7.30e-7 | 8.54e-6 | 2.44e-6 |

这是 2 张图上的小样本 sanity check，不是整类 200 左右图的精确误差上界，也没有验证 float16 对比原始 float32 的影响。类别全量双 bins 先前检查的最大差为 AD 0.0003181、HiFusion 0.0003735、WinCLIP 0.00000540。完整抽样输入、精确值和差异见 [JSONL 回执](pixel_oracle_sample_20261117.jsonl) 和 [重跑脚本](audit_pixel_oracle_sample.py)。

## 3. 已实际复用的材料

无需新模型前向，重聚合 4 份现有方法结果，输出 [候选指标表](reused_metric_summary_20261117.csv)：2 个类别范围（课程六类和 VisA12）×4 个 K×6 个性能指标×4 方法，共 192 条。逐 seed 先按类等权平均，再求三个 seed 的样本标准差；包括 Recall/FPR。文件明确标为 provisional；D&C 为历史候选，不将不同几何的数字宣传成严格公平主表。已有结果来源、身份完整性与限定见 [上一轮复用审计](reuse_metric_audit_20261117.md)。

## 4. 待完成清单（不自动启动）

1. **官方资格补核，不直接假定全量重跑**：扩大 AnomalyDINO 作者入口与缓存结果对照到课程六类、K1/2/4/8 和多种 seed；先在正常校准图按预先设定阈值检查短边几何、mask、native grids、图像得分和 GPU/CPU 检索。若失败，根据失败原因定位受影响单元并按课程参考补算；保持现有结果不覆盖。当前检查不证明随机 PCA 在其他图必然稳定。
2. **核心方法输入对齐**：冻结 AD 官方短边 448 + patch 裁边的 Whole 视图和相同参考。审计 HiFusion 能否精确复用相关官方 Whole 特征/距离；不合格则需重新提取 Whole 并与保持原图局部裁块的分支组合、重新评分/评测。目标 VisA12×4K×3seed=144 单元；可跨配置复用合格特征，但不得只把现有方形结果改标签。校准集不参与 fit。实施前固定裁块、mask、尺度、readout 和额外视图披露。
3. **Template Difference**：同一参考、预处理和输入口径，目标 144 单元；先核查合法缓存，再补缺失分数与地图。课程六类优先。
4. **SubspaceAD**：作为原生方法对比，审计作者 K8 接口，K1/2/4×3seed×12类为 108 目标单元；若 K8 通过再补 36 扩展单元，否则明确不支持/待验证。原生 giant/672 与课程同输入对照分表，不冒称同算力。
5. **WinCLIP**：现有方形 240 结果保留；若用于论文原生复现或统一主表，先冻结短边/裁剪或适配后的精确处理以及 prompts 和权重，预计需要重新编码受影响的参考与测试图，最多 144 单元；可在 K/seed 间缓存合格的 query 编码。额外对比 float32/float16 地图导致的像素指标差异。
6. **评价核验/重评**：扩大预先指定的全类精确排序 oracle；固定并记录 score histogram 范围、mask 最近邻缩放、投影/平滑、8 连通区域及 AUPRO 0.30，验证全正常图纳入。先用已有网格/地图 CPU 重评；如果最终选择原尺寸，可从 AD native grids 重建其原尺寸地图，HiFusion/WinCLIP 目前保存的是各自的较低分辨率结果，插值到原尺寸只是新评价口径，并不能恢复丢失细节。不存在需要一概重推理的依据。
7. **效率与消融**：对最终保留方法，按同 GPU、batch、warmup、同步和包含解码/特征/检索/热图的明确边界测每图 wall-clock 与 peak GPU allocated/reserved。先用课程六类 K4/seed0 做受控基准，再按报告需求扩展；记录硬件和并发状态。补 Whole same-readout、HiCrop-only、LoFusion 的同参考同预算消融；能从合格缓存派生的只重评分，Lo 不可还原则补对应特征。
8. 选 5 个实际困难案例的 input / GT / heatmap，给出错误解释；阈值明确校准来源。历史测试已暴露，不称独立 confirmation。用户未恢复所有实验前，仅做明确授权的小范围核验与文档整理。

## 5. 外部来源

- [AnomalyDINO 作者检测代码](https://github.com/dammsi/AnomalyDINO/blob/main/src/detection.py)
- [Anomalib 2.1 WinCLIP 模型](https://github.com/open-edge-platform/anomalib/blob/v2.1.0/src/anomalib/models/image/winclip/torch_model.py)
- [WinCLIP 原论文及附录](https://arxiv.org/html/2303.14814)
- [SubspaceAD 作者 README](https://github.com/CLendering/SubspaceAD/blob/main/README.md)
