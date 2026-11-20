# Does Zooming In Help Without More Detail?
### Local Views in Few-Shot Anomaly Detection

中文工作题目：当放大没有带来更多细节，缺陷检测还会改善吗？

## 论文从一个可检验的问题出发

一张产品图缩小到编码器输入大小后，有些划痕只占少数几个 patch。从原图裁出局部再放大，同时改变了两件事：原始纹理有机会被保留，同一处缺陷也会占据更多 patch。要判断哪个变化值得付出额外计算，可以先把原图降到整图分辨率，再还原尺寸，取完全相同的裁块。如果这样仍然改善定位，那么使用原图分辨率并非取得这部分收益的必要条件。

结构上最直接的先例是 HiAD。它用低分辨率整图与高分辨率分块分别产生异常图，将分块结果拼回原图，再对两张图逐像素取最大值（式 2）。作者实现支持在两支使用 PatchCore，并已在高分辨率分支研究不同降采样率的特征融合、权重及纹理误报（图 7）。HiFusion 的四个重叠裁块、共享局部正常库与两张距离图等权融合属于具体实现选择。我们在相同少样本预算下完成了 D&C + PatchCore 的比较，最接近的 HiAD 仅取得 90/144 个 VisA 运行单元，缺完整宏平均。[HiAD 原论文](https://arxiv.org/pdf/2508.12931) · [作者实现配置](https://github.com/cnulab/HiAD/blob/main/tutorial/advanced.md) · [本地运行记录](../related_baselines_20261117/README.md)

D&C 比较过整图、共享模型切块、按位置建模以及重叠方式，报告过来自分辨率之外的收益。WinCLIP+ 用正常参考在多个窗口和 patch 尺度上匹配。本文的研究问题据此限定为，在固定窗口、查询与参考视图数、参考身份、检索器和读出时，先降到整图输入大小再还原的裁块保留多少定位增益，这个比例如何随检索器改变，以及固定干净阈值下报警是否可靠。这一设计可做定量比较，优先权仍待更广泛核查。[Divide and Conquer，方法与消融](https://openaccess.thecvf.com/content/CVPR2024W/VAND/papers/Rolih_Divide_and_Conquer_High-Resolution_Industrial_Anomaly_Detection_via_Memory_Efficient_CVPRW_2024_paper.pdf) · [WinCLIP，CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf)

## 从裁块收益到报警可靠性

**第一幅图展示一个反直觉的对照。** 用同一幅查询图、同一组正常参考和同一裁块框并排展示整图、先降采样再裁、直接从原图裁，三种方法的热图都投影回原图。图旁直接给十二类均值，避免用一张挑选的热图建立普遍性。另选一个高分辨率有明显额外收益的实例，与低细节已经足够的实例并置，记录对应类别和种子。

**第一项结果：裁块改善了什么？** 在无额外拟合的 VisA12 主版本中，K=4 时整图分支和 HiFusion 的 Pixel AP 分别为 41.78% 与 47.83%，十二类的三种子平均值都改善。课程必需六类中，与原生 AnomalyDINO 相比，图像 AUROC 从 96.51% 升至 97.21%，Pixel AP 从 46.87% 升至 53.90%；官方整图与本实现几何不同，因此用前一项同几何消融解释局部视图的增量。

**第二项结果：其中多少增益需要额外源图细节？** 下表来自 VisA12 的同一套 50 张正常图拟合协议。图像指标使用同读出的整图基线，像素指标使用同一张整图热图。K=4，三种子，单位为 %。

| 视图 | Image AUROC | Pixel AP |
|---|---:|---:|
| 仅整图 | 92.14 | 41.78 |
| 整图 + 先降采样再裁块 | 94.61 | 47.55 |
| 整图 + 原图裁块 | 94.90 | 48.10 |

以“低细节裁块相对整图的增量 / 原图裁块相对整图的增量”作描述，K=4 对应 89.3% 的图像 AUROC 增量、91.3% 的 Pixel AP 增量。四档 K 的 Pixel AP 增量比例分别为 93.7%、92.8%、91.3%、92.0%。这是宏平均差值之比，没有估计因果贡献率。原图细节带来的收益也随类别改变，K=4 的 HiFusion 相对 LoFusion 在 candle 的 Pixel AP 高 3.04 个百分点，在 capsules 反而低 1.25 个百分点。值得研究的后续问题是，能否预先判断哪些缺陷确实需要原始细节。[图像分支结果](../related_baselines_20261117/course_runtime/hifusion_image_results.json) · [像素分支结果](../related_baselines_20261117/course_runtime/hifusion_pixel_results.json)

### 第三项结果　换一个数据集和检索器，低细节裁块还能保留多少收益？

在 MVTec AD 全 15 类上，用同一组 K=4 参考、三个种子和 1,725 张测试图，分别在 DINOv2 检索器及 WideResNet-50-2 欧氏最近邻检索器上比较三种视图。每个检索器内，LoFusion 与 HiFusion 共享窗口、参考身份、视图数量、库容量和融合规则，均无额外正常图拟合。Whole 只编码一个视图，两种融合各用五个。下表中的比例是宏平均 Pixel AP 相对整图的增量之比。

| 检索器 | Whole | LoFusion | HiFusion | 低细节保留的增益 |
|---|---:|---:|---:|---:|
| DINOv2 | 49.22% | 53.22% | 53.48% | 94.0% |
| WideResNet-50-2 | 54.81% | 56.14% | 56.66% | 71.7% |

两种检索器都从低细节裁块中获得大部分平均定位增益，原图细节的额外价值因检索器而异。HiFusion 相对 LoFusion 的 Pixel AP 分别再提高 0.25 个百分点（配对 95% 区间 0.10–0.41）和 0.52 个百分点（0.41–0.66）。这组实验固定参考与校准图，区间反映测试图重采样；两个数据集都有开发暴露。[MVTec 协议与两套完整结果](../mvtec_crop_retrieval_20261118/README.md)

### 第四项结果　拍摄条件变化后，哪些裁块收益还能保留？

在六类 VisA 的 960 张原始测试图上，比较原图、亮度 ×0.7、亮度 ×1.3、平移 (+12, −8) 四种条件。先扰动输入，再从同一张图派生各视图；平移时同步变换标注。参考始终使用干净图像，各方法在干净正常图上确定的阈值保持固定。这里使用历史拟合版，K=4，种子 17/29/43，每类另用 50 张正常图拟合、50 张定阈值。各列为六类和三种子的等权均值（%），整图臂使用与融合相同的图像读出。72 个类别×种子×条件组合重复使用这 960 张图。

| 查询条件 | 整图 Pixel AP | LoFusion Pixel AP | HiFusion Pixel AP | 整图 FPR | LoFusion FPR | HiFusion FPR |
|---|---:|---:|---:|---:|---:|---:|
| 原图 | 48.59 | 53.63 | 54.07 | 4.93 | 5.52 | 4.65 |
| 亮度 ×0.7 | 48.77 | 53.68 | 54.05 | 4.59 | 5.30 | 4.81 |
| 亮度 ×1.3 | 46.23 | 51.35 | 51.76 | 7.41 | 11.56 | 10.93 |
| 平移 (+12, −8) | 48.81 | 52.70 | 52.99 | 6.00 | 16.33 | 18.06 |

四种条件下，低细节裁块都保留了大部分像素排序收益。HiFusion 对整图的 Pixel AP 在 72/72 个组合中提高；在固定阈值下，其误报却对变亮和平移尤其敏感。平移时，单独使用高细节裁块的 FPR 为 37.17%，加入整图降至 18.06%，同读出整图为 6.00%；三者召回分别为 90.28%、88.89%、81.56%。低细节裁块融合在平移下同样达到 16.33% FPR，说明仅用原始高频纹理无法解释新增误报。具体来自视野、边界、参考覆盖还是其他因素，仍需独立控制。历史联合验收标准只有 25/72 个组合通过。[逐配置图像结果](../../project/hifusion-next-diagnosis/research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation/results/image_metrics.csv) · [逐配置定位结果](../../project/hifusion-next-diagnosis/research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation/results/pixel_metrics.csv)

**误报能否靠校准解决？** 对相同的 HiFusion 分数与热图，用干净及平移的正常校准图重新定阈值，平移测试的 FPR 从 18.06% 降到 3.33%，召回也从 88.89% 降到 76.22%。该测试方向包含在校准变换中。这项配对实验解释了为什么论文同时报告像素排序、误报与召回。[正常位移增强校准](../../project/hifusion-next-diagnosis/research/outputs/shift_calibration_v1/README.md)

另有一项已完成的前景分数等权融合压力测试。在同一六类平移条件下，它把原 HiFusion 的 FPR 从 18.06% 降至 11.69%，召回从 88.89% 升至 90.67%。这是单独的图像评分变体和开发集结果，可作为补充讨论；该实验未提供新的像素定位指标。[评分与阈值定义](../../project/hifusion-next-diagnosis/research/outputs/hifusion_branch_audit_v1/continuous_foreground_evidence/robustness/report.py) · [逐类结果](../../project/hifusion-next-diagnosis/research/outputs/hifusion_branch_audit_v1/continuous_foreground_evidence/robustness/cells.csv)

## 讨论中保留的机制问题

HiFusion 与 LoFusion 的配对差值衡量在查询和参考两侧使用原图细节的联合效果。LoFusion 对 Whole 还同时改变了视野、目标占据的 patch 数、参考库覆盖和计算量。下一步可固定查询裁块，单独改变参考来自整图还是裁块，并匹配库容量与检索次数，以区分这些解释。

## 正文结构与课程要求

建议按七页 CVPR 双栏正文组织。第 1 页呈现问题和三视图对照；第 2 页整理相关工作，覆盖课程推荐的十篇论文并注明数据、权重与代码来源；第 3 页给出 HiFusion 管线和低细节对照；第 4 页报告指定六类的三方法逐类结果、四档 K 与三种子稳定性；第 5 页展开 VisA12 同读出消融、逐类差异及 MVTec 两种检索器的三臂结果；第 6 页用四条件鲁棒性表与五例输入、GT 和热图，展示定位增益及误报最明显的情形；第 7 页交代同机效率、校准误报、局限与后续问题。摘要末尾附公开仓库链接。模板差分和原生 AnomalyDINO 在方法与主表中都有明确位置。

1. **Part 1，模板差分。** 从同一组正常参考中选 RGB 描述最接近的模板，计算绝对残差，平滑后汇总图像分数。用正常糖果轮廓与模板错位的例子说明，残差既可能来自缺陷，也可能来自正常外观变化。
2. **Part 2，复现 AnomalyDINO。** 说明官方实现、冻结的 DINOv2 ViT-S/14、短边 448、agnostic 预处理及 patch 最近邻距离。沿用原生图像读出作为对照。报告官方组件的调用方式、参考图清单、加速搜索和抽样一致性核验。在困难样例上展示整图热图如何响应正常结构或漏掉局部异常。
3. **Part 3，只引入一个改进。** HiFusion 在整图外增加四个重叠的角部裁块，分别用相应的正常特征库匹配，再将局部热图映射回原图，重叠区取均值，与整图等权融合。图像分数取融合图最高 1% 像素的均值。这个版本无需额外正常图拟合尺度。正文同时保留 Part 2 原生对照和同几何、同读出的整图消融。前者衡量整套方案的表现，后者用来判断加入局部视图后改变了什么。[HiFusion 协议](../related_baselines_20261117/course_runtime/hifusion_matched_protocol.json) · [模板实现](../related_baselines_20261117/template_course_run.py)

## 摘要底稿

局部裁块能够把工业缺陷放大到更多特征 patch，同时保留整图缩放时丢失的纹理。这两种变化通常一同发生。我们用 HiFusion 固定查询与参考的裁块位置、编码器和融合规则，将先降采样再裁出的局部视图与直接从原图裁出的视图进行比较。在 VisA 十二类、每类四张正常参考图的拟合版消融中，整图、低细节融合和原图融合的 Pixel AP 分别为 41.78%、47.55% 和 48.10%。这说明即使原图丢失的纹理无法恢复，局部匹配仍保留了大部分平均定位增益。在 MVTec AD 十五类上，两种不额外拟合的检索器也观察到同一方向：低细节裁块分别保留了 DINOv2 和 WideResNet-50-2 相对整图定位增益的 94.0% 与 71.7%。另在课程指定六类上，无额外拟合的 HiFusion 相对原生 AnomalyDINO 将图像 AUROC 从 96.51% 提高到 97.21%，像素 AUROC 从 98.08% 提高到 98.76%。在六类四条件的鲁棒性实验中，拟合版 HiFusion 对整图的像素 AP 在全部 72 个类别、种子与条件组合中提高。固定干净图阈值时，平移条件下的正常图误报率仍从同读出整图的 6.00% 升至 18.06%，低细节融合也达到 16.33%。正式英文摘要末尾附公开仓库地址。

## 六类课程主结果

VisA 官方 1cls 划分，六类共 960 张测试原图。每类按文件名排序预留最前 20 张正常训练图，其图像分数第 95 百分位只用于 demo 的 OK/NG 阈值；参考图从剩余训练图抽取。三种方法共享 K=1/2/4/8、seed=0/1/2 的参考身份。Image AUROC 使用阈值前得分，Pixel AUROC 在每一类的全部测试图上计算，正常图 mask 全零。像素评测使用 448 网格与直方图近似，不对每张测试图分别归一化后计算 AUROC。每个 seed 内先对类别等权平均，再对三个 seed 报均值 ± 样本标准差。下表单位均为 %。[参考与校准清单](../related_baselines_20261117/course_manifest.json)

| K | 方法 | Image AUROC（主指标） | Pixel AUROC | Pixel AP（补充） |
|---:|---|---:|---:|---:|
| 1 | Template | 61.36 ± 0.58 | 77.74 ± 0.90 | 6.30 ± 0.95 |
| 1 | AnomalyDINO | 94.55 ± 0.90 | 97.67 ± 0.14 | 43.02 ± 1.84 |
| 1 | HiFusion | 96.21 ± 0.66 | 98.46 ± 0.10 | 49.82 ± 2.21 |
| 2 | Template | 62.78 ± 1.01 | 78.45 ± 0.89 | 9.26 ± 0.35 |
| 2 | AnomalyDINO | 96.20 ± 0.37 | 97.95 ± 0.04 | 46.19 ± 0.48 |
| 2 | HiFusion | 97.20 ± 0.10 | 98.66 ± 0.02 | 52.66 ± 0.70 |
| 4 | Template | 62.71 ± 1.91 | 78.63 ± 0.57 | 11.12 ± 0.58 |
| 4 | AnomalyDINO | 96.51 ± 0.16 | 98.08 ± 0.04 | 46.87 ± 0.60 |
| 4 | HiFusion | 97.21 ± 0.26 | 98.76 ± 0.04 | 53.90 ± 0.55 |
| 8 | Template | 64.38 ± 0.84 | 78.84 ± 0.39 | 12.90 ± 0.27 |
| 8 | AnomalyDINO | 96.97 ± 0.18 | 98.20 ± 0.01 | 47.91 ± 0.25 |
| 8 | HiFusion | 97.63 ± 0.02 | 98.84 ± 0.01 | 54.72 ± 0.37 |

四张参考时，HiFusion 相对 AnomalyDINO 的图像 AUROC 高 0.70 个百分点，Pixel AUROC 高 0.68 个百分点，Pixel AP 高 7.03 个百分点。逐类看，六类 Pixel AUROC 均提高；chewinggum 和 fryum 的图像 AUROC 分别下降 0.27 和 0.69 个百分点（按表中四舍五入值）。把这两类写进正文能说明定位改善和整图判别可以走向不同方向。原生 AnomalyDINO 保持长宽比，当前 HiFusion 整图采用 448 方形输入。参考、测试与评测口径对齐，**预处理几何仍与任务书的严格同输入比较有差距**。用共享方形整图特征的消融说明裁块贡献，并在正式报告中明确这项差距。[AnomalyDINO 图像](../related_baselines_20261117/course_runtime/anomalydino_native_image_results.json) · [AnomalyDINO 像素](../related_baselines_20261117/course_runtime/anomalydino_native_pixel_results.json) · [HiFusion 图像](../related_baselines_20261117/course_runtime/hifusion_matched_image_results.json) · [HiFusion 像素](../related_baselines_20261117/course_runtime/hifusion_matched_pixel_results.json) · [模板](../related_baselines_20261117/course_runtime/template_course_results.json)

### K=4 逐类展开

每格依次为图像 AUROC / 像素 AUROC，各自附三种子的样本标准差。其余 K 的逐类值可由同一组结果文件提取，在代码仓库随表提供。

| 产品 | Template | AnomalyDINO | HiFusion |
|---|---:|---:|---:|
| candle | 72.97 ± 7.13 / 79.74 ± 2.69 | 93.14 ± 1.72 / 98.32 ± 0.05 | 96.41 ± 1.02 / 98.58 ± 0.04 |
| capsules | 63.48 ± 6.31 / 77.87 ± 0.62 | 98.81 ± 0.51 / 95.44 ± 0.05 | 99.16 ± 0.39 / 98.04 ± 0.10 |
| cashew | 66.78 ± 7.33 / 76.23 ± 0.93 | 92.98 ± 0.75 / 99.24 ± 0.05 | 94.19 ± 1.87 / 99.55 ± 0.03 |
| chewinggum | 53.57 ± 2.33 / 57.29 ± 1.58 | 98.77 ± 0.30 / 99.53 ± 0.01 | 98.50 ± 0.30 / 99.60 ± 0.01 |
| fryum | 67.37 ± 4.72 / 84.56 ± 0.24 | 98.25 ± 0.37 / 96.82 ± 0.30 | 97.56 ± 0.74 / 97.38 ± 0.21 |
| pipe_fryum | 52.06 ± 3.58 / 96.10 ± 0.07 | 97.13 ± 0.57 / 99.15 ± 0.03 | 97.42 ± 0.22 / 99.38 ± 0.03 |

**五例图的素材。** 已有审图记录可定位四例：chewinggum 正常图 461 的模板轮廓误报（C01），candle 异常图 094 的低对比度区域被模板漏掉（C02），正常 chewinggum 342 的整图匹配热图出现内部热点（C06），cashew 异常图 075 的细小斑点被整图匹配漏掉（C14）。第五例用历史平移实验的 capsules 异常图 062：边界回退后整图仍判对，边缘缺陷区域却失去阈值以上的响应。图注写清前四例使用的历史模板或整图方法，以及第五例的操作与阈值；最终图版须装入五例真实输入、mask、对应方法的热图。[四例审图记录](../../project/hifusion-next-diagnosis/research/outputs/course_p1p2/failure_cases.json) · [边缘缺陷案例](../../project/hifusion-next-diagnosis/report/sections/04_experiments.tex)

## 成稿与提交前仍需落实的项目

- 现有编译稿的结论延续至第 10 页，参考文献从第 11 页开始。任务书要求 6–8 页正文；按上述版面删减历史路线、保留五例图后再编译核页。现稿作者栏仍待补齐两位组员的真实署名。
- 已有同机测量覆盖模板和 AnomalyDINO。当前本地结果目录尚缺 HiFusion 对应的单图端到端延迟与峰值显存，不能用多分支联合实验的总耗时换算。三种方法的表注明机器、输入几何、是否包含特征提取和测试时增强。[模板效率](../related_baselines_20261117/course_runtime/baseline_efficiency_template.json) · [AnomalyDINO 效率](../related_baselines_20261117/course_runtime/baseline_efficiency_ad.json)
- 课程要求公开代码，摘要末尾附仓库地址。核对时仓库仍为 private；公开前核对 README 的依赖、数据准备、权重、训练/评测命令和代表输出。另交 runnable 或录制 demo，展示输入、异常分数、OK/NG 和热图，视频及代表输出打包为 `anomaly_demo.zip`。在本次检查的项目与输出目录尚未核验到成品包。arXiv 为选做。[课程要求索引](../../project/hifusion-next-diagnosis/docs/COURSE_REQUIREMENTS.md)
- 严格同预处理的 Part 2 / Part 3 比较仍待落实。历史测试集已有开发暴露，阈值与参数的来源在方法节写明；各方法的正常图拟合预算分别交代。

## 扩展实验与机制解释

**VisA12 同骨干消融。** 从同一批整图特征出发，比对原始整图热图（WholeTop1）与增加局部分支后的热图。二者共享参考、种子、整图特征和 top-1% 读出。在 VisA12 四张参考图时，图像 AUROC 从 91.76% 升到 94.01%，Pixel AP 从 41.78% 升到 47.83%。按类别先平均三个参考种子，十二类的 Pixel AP 均提高，增幅从 cashew 的 4.17 到 macaroni2 的 7.74 个百分点。相对整图的 Pixel AP 平均增幅在 K=1、2、4、8 时依次为 6.30、6.19、6.05、5.87 个百分点，每档都是十二类同向。这个结果让读者判断总体均值是否由少数容易类别拉高。四档 K 重用测试图，类别方向计数是描述统计。[整图评分定义](../related_baselines_20261117/course_runtime/score_hifusion.py) · [整图及分支定位](../related_baselines_20261117/course_runtime/hifusion_pixel_results.json) · [融合定位](../related_baselines_20261117/course_runtime/hifusion_matched_pixel_results.json)

**扩展方法比较。** 下表为 VisA12，K=4。各列均为百分数，先对类别等权平均，再取三个参考种子的均值。方法共享正常参考和校准图身份，保留各自的预处理和计算量。

| 方法 | Image AUROC | Pixel AP | AUPRO@0.30 | Recall | 实测 FPR |
|---|---:|---:|---:|---:|---:|
| AnomalyDINO | 92.28 | 40.02 | 92.87 | 71.36 | 11.49 |
| SubspaceAD | 94.97 | 41.53 | 96.13 | 72.78 | 9.16 |
| HiFusion（无额外拟合） | 94.01 | 47.83 | 95.23 | 74.14 | 11.06 |

HiFusion 的 Pixel AP 在四档 K 上均高于这两个对照。四张参考时，SubspaceAD 的图像 AUROC 和 AUPRO 更高，说明“把缺陷像素排到热图前列”和“在一定误报范围内覆盖缺陷区域”会给出不同的方法排序。Recall 与 FPR 按各方法在 20 张正常图上确定的 q95 阈值成对阅读。[VisA 主比较与标准差](../../project/hifusion-next-diagnosis/report/sections/04_experiments.tex)

**高细节与低细节裁块。** 在 VisA12、K=4、另用 50 张正常图拟合尺度与读出的分支实验中，保持裁块位置和融合规则，分别使用先降采样再裁出的 LoFusion 和直接从原图裁出的 HiFusion。两者图像 AUROC 为 94.61% 和 94.90%，Pixel AP 为 47.55% 和 48.10%。同读出的整图分支只有 92.14% 图像 AUROC、41.78% Pixel AP。低细节裁块已取得大部分收益，直接使用原图细节带来了较小的额外增量。单独高细节裁块的 Pixel AP 还达到了 48.78%，高于融合的 48.10%，其图像 AUROC 则略低（94.79% 对 94.90%）。因而证据最支持“增加局部观察有助于定位”；尺度、上下文及参考覆盖各自解释多少仍是开放问题。这里的拟合版仅用于分支分析。[图像消融](../related_baselines_20261117/course_runtime/hifusion_image_results.json) · [定位消融](../related_baselines_20261117/course_runtime/hifusion_pixel_results.json)
