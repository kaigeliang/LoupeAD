# P2 课程约束（新版任务书摘记）

当前依据：用户2026-11-02提供的 `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`，5页；SHA256 `266206a8b2cc68842a11b4268faca8aa827e9a0f00dd6ff1861b9657be0db994`。本轮全文提取并视觉核对pp.3–4。PDF元数据显示2026-10-31生成；标题仍为Spring2027，不据此推断截止日期或LMS正式生效时间。

旧版6页的来源及差异见[原件核验](../research/outputs/course_source_audit.md)。旧实验协议、输入和结果保持冻结；文档要求变化不等于用户授权运行命令、启动实验或公开/提交成果。

## 新版要求与旧版的主要变化

| 项目 | 新版要求 | 对现有工作的影响 |
|---|---|---|
| 数据规模 | 六类必需；十二类可选；明确更大数据集不是高分必要条件（p.2） | 十二类结果保留为扩展，不继续为课程扩类 |
| Part1 | Template Difference必需；ECC/feature alignment可选；AE可选（p.3） | 既有AE/ECC可保留为补充，主表应突出模板对照 |
| Part2 | 官方AnomalyDINO、dinov2_vits14、448、agnostic；K1/2/4/8、seeds0/1/2（p.3） | 既有骨干/agnostic符合；旧seeds17/29/43不等同指定seeds |
| 参考身份 | 模板/官方方法/改进复用相同参考文件，先排除校准图（p.3） | 需另核完整身份矩阵；旧模板只做K4/seed17，不能声称已覆盖新版 |
| Demo校准 | 每类按文件排序前20张正常训练图，排除所有参考选择，image score第95百分位；只用于demo校准，不入memory bank/拟合（p.3） | 旧100-normal及P3 50/203协议不同，保留为研究设置；不能改标签伪装新版；百分位插值方式未指定 |
| AnomalyCLIP | 明确optional；如使用VisA评测checkpoint，披露源监督（pp.1/3） | 旧对照可保留，不是当前必做项 |
| Part3 | 选择ONE具体改进，与不变Part2方法比较；不涨主指标也可用受控实验/失败分析解释（p.2） | 不要求新SOTA，不能省略实现；额外robustness测试可选 |
| 图像指标 | Image AUROC为主，各类与六类等权均值；用阈值前原分数（p.4） | AP/FPR不再列为强制图像指标，研究仍可报告 |
| 像素指标 | Pixel AUROC包含所有测试图，正常图mask全零；类别内算再等权均值；AP/AUPRO可选，报告AUPRO用0.30（p.4） | 现有AP/PRO.05可作明确补充，但不能替代规定0.30 |
| 稳定性 | 各shot跨0/1/2的mean±std，方法间同参考（p.4） | 旧seed统计不能重命名；新版对齐未完成 |
| 效率 | 同设备平均每图推理时间、peak GPU memory；声明分辨率与是否含特征提取（p.4） | 不再单列强制memory-bank大小/拆分耗时，旧结果可保留 |
| 定性 | 5个代表性困难例，input/mask/heatmap；解释实际错误，不硬凑失败数（p.4） | 旧≥20材料足够选例，但报告正文当前4例图需调整选择 |
| arXiv | Optional（p.1） | 不再把arXiv当课程必交缺口；若选择上传，再注明ID |

## 不变的交付与约束

- 两人小组；少量正常参考，输出图像异常判断与像素定位。
- CVPR LaTeX正文6–8页、参考文献另计；abstract末尾public GitHub链接。
- Section4推荐阅读仍需覆盖；使用的数据、权重与代码须正确引用。
- 公开GitHub代码、依赖、数据准备、权重说明、训练/评测命令与代表结果；不向Canvas交裸代码。
- Runnable或录制demo必需：image score、OK/NG、heatmap；`anomaly_demo.zip`包含视频和代表输出。
- VisA官方1cls正常训练/test划分，全test图与mask评价；六类为candle、capsules、cashew、chewinggum、fryum、pipe_fryum。
- 只用训练/校准选择设置；test标签仅最终评价；算AUROC不能逐测试图单独缩放分数。
- Part1/2/3不可省略；A–F是备选方向不是清单。课程要求与CVPR新颖性独立判断。

## 当前符合性判断（2026-11-04 只读证据复核）

**范围纠正：项目总体保持VisA十二类＋经典MVTec AD十五类。六类只是任务书最低要求及原裁块证据覆盖，不能据此缩小用户已有项目范围。两个数据集P1/P2均有完成回执；裁块Part3尚未覆盖两数据集。MVTec AD 2是另一数据集，正式评价未完成。**

**研究内容已足够组织 Part1→Part2→一个 Part3；最新版协议和最终交付尚未完成。** 本轮选择现有“全图＋局部裁块融合”作为 Part3 主线建议，而非启动新方法。A直接核对任务书全文、p.4版面、保存的协议/结果/报告源码及GitHub可见性；属于自检，不冒称新增B独立审核。0新训练、模型推理、实验评分、GPU任务；没有重算性能或按test调参。

### 要求—完成材料—缺口

| 要求 | 已有可核验材料 | 当前缺口 / 判定 |
|---|---|---|
| Part1 模板差分 | 六类全test，ECC/不对齐双对照；另有AE扩展，[六类结果](../research/outputs/course_p1p2/REPORT_READY.md) | 主模板旧K4/seed17，未完成与新版所有指定参考对应的比较；AE不能替代模板 |
| Part2 官方AnomalyDINO | 官方实现来源固定，ViT-S/14、448、agnostic；K1/2/4/8×旧三seed，保存参考身份、图像/像素结果；common/native几何分开 | 旧17/29/43不是0/1/2；先排除新版20cal后重新固定参考身份，不能只改seed标签。common方形448不能冒称官方native预处理 |
| 六类、全部test及正常图 | 原六类960唯一test：600异常、360正常；正常图参与图像及像素评价。另有[十二类扩展](../research/outputs/course_p1p2_visa12_v1/README.md) | 数据/评价实现已具备。十二类并非当前缺口，不为课程再扩类；历史test已暴露，不能称新独立确认 |
| 必需指标及稳定性 | 保存各类Image/Pixel AUROC、旧seed mean/std；还有AP、AUPRO、FPR/Recall及定位错误 | 新版0/1/2×K1/2/4/8主表未齐；必须六类等权、正常mask全零。P3主表须显式包含Pixel AUROC；若报PRO，正文用0.30，旧0.05只能标作补充 |
| 校准与正常预算 | 旧P1/P2 100-normal校准；旧裁块50-fit＋50-threshold；近期两类试验有20cal | 不是同一协议。新版每类排序前20正常train只作q95 Demo校准，排除全部reference，不可再用于融合拟合/进bank；近期两类不补齐全六类 |
| Part3 一个实现及消融 | 裁块六类×三seed×四条件已完成；whole同读出、Hi/Lo crop、融合、正常误报和失败例齐全，见下节 | 已有充分研究内容；只做K4旧seeds且对照AD_P改变了读出，不能标为新版不变官方对照完成；不推翻旧NO_GO |
| 同设备速度/峰值显存 | P1/P2有A6000测时/峰值，新增六类另有isolated回执；裁块有forward/总时长/峰值记录 | 裁块累计卡分钟、总峰值不能直接替代三主方法同条件的每图延迟/峰值表；不能用AF的Amulti测时充当HiFusion测时 |
| CVPR 6–8页正文、相关工作、方法/实验/结论 | 现有[报告入口](../report/README.md)；当前26个tex/bib/sty/cls与failure-led-agenda中已构建版本逐字节相同。该PDF9页，p.8正文、p.9参考；正文引用Section4全部10篇推荐阅读及VisA | 属旧协议草稿，非最终提交。当前聚焦十二类和多条研究链，应围绕两个数据集＋一个P3组织，VisA原六类单列课程子集；尚未更新或编译报告。附录第12条SAM未在Section4推荐列表中，不把它误算为漏引必读 |
| 5个困难例input/mask/heatmap | 已有20例审图及大量正常/异常案例；正文当前4例 | 从既有材料选足5例并标正常误报、真实漏检/定位不足；无须为了凑失败再跑模型 |
| 公开代码与复现说明 | [复现说明](COURSE_REPRODUCTION.md)、依赖/数据/权重/命令、结果索引均存在；摘要已有仓库链接 | 2026-11-04 `gh repo view --json visibility,url`实查为PRIVATE，链接存在不等于公开要求完成；本轮未改权限 |
| Demo视频和anomaly_demo.zip | 已有分数、阈值、热图基础组件 | 当前跟踪文件和已检查的项目/Downloads入口未找到可核验Demo应用/打包回执；不能据此声称全机不存在。交付至少展示score、OK/NG、heatmap，并含视频和代表输出 |
| 两位真实组员及提交 | main.tex仅Kaige Liang，collaborator metadata pending | 补真实第二成员/贡献；A/B是工具不是组员。未核验Canvas/Overleaf线上提交，不宣称已交；arXiv可选 |

Part2 AnomalyDINO的数值来自我们运行官方实现得到的旧协议复现，不是照抄论文分数；这不意味着所有名为AD的后续实验臂都等于官方默认。新版固定参考/预处理对照与旧成果应分别报告。

### Part3唯一推荐：全图＋局部裁块融合的小缺陷收益与误报代价

**建议问题：局部放大是否在提高小缺陷定位/检出的同时，引入正常热点；收益有多少真正来自原图细节？** 对应任务书Direction A。保留冻结DINOv2与正常参考检索，用全图和四个局部裁块距离图归一化后等权融合。主方法沿用已实现的HiFusion；LoFusion、单独crop与whole同读出是消融，不把它们另包装成多个新方法。边界接管作为已有负结果解释，不继续修补或调参。

选择理由是证据完整度：有六类完整正常/异常test、三个seed、明确消融、像素定位与正常误报、跨条件失败及现成报告段落。不是因为它满足此前“每类每条件均不退化”的研究门槛，也不声称全球原创或鲁棒性问题已解决。

来源：[六类结果](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/README.md)、[冻结评价计划](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation_plan.json)、[保存的summary.json](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation/results/summary.json)。以下只读取已有聚合字段，均为百分数、类别/seed宏平均；960张唯一图，K4，seed17/29/43，每类另用50fit＋50threshold。

| clean指标 | AD_P旧读出 / whole图 | whole相同读出 | HiFusion |
|---|---:|---:|---:|
| Image AUROC | 96.025 | 96.243 | 97.572 |
| Recall | 79.611 | 80.833 | 86.833 |
| 正常图FPR | 5.407 | 4.926 | 4.648 |
| Pixel AUROC | 98.634 | 98.634 | 98.812 |
| Pixel AP | 48.593 | 48.593 | 54.066 |
| AUPRO@0.30 | 95.623 | 95.623 | 96.898 |

**以上AD_P不是官方未改动基线**：它在fresh whole特征/热图基础上，将native top10与rendered max分别用50正常fit标准化，再max融合；whole相同读出还换成rendered top1%。正文必须说明这一点。对whole相同读出，clean Recall增加6.00pp、Pixel AP增加5.47pp，FPR样本均值下降0.28pp；不能将均值差升级为已证实降低正常误报，已有clean FPR差区间跨零。

必须一起写出的反例：

- 位移时HiFusion FPR18.056%，对AD_P6.278%、whole同读出6.000%；不是稳定的鲁棒改进。四条件总体FPR5.972→9.611%，原联合门仅25/72通过，保留NO_GO_CURRENT_VERSION。
- 全四条件HiFusion/LoFusion Image AUROC均约97.04%，Recall87.389/87.667%；低细节对照解释了大部分检出收益。HiFusion Pixel AP53.215对LoFusion52.838，提供额外定位信号，但未证明图像检出增益主要来自更多高频细节。
- 正常图像素误报与异常背景热点也有代价；不能只展示异常图或只报AUROC。
- 所有test已有开发暴露；本轮从历史实验选择写作主线属于回顾性选择，不是新的预注册确认。test结果不再用于挑权重、阈值或类别。

### 为什么不选其他已有路线当主线

| 路线 | 已有价值 | 本次不选为主线的原因 |
|---|---|---|
| [Amulti双尺度](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) | 六类旧三seed，clean Recall79.167→85.278%、FP82→63；定位改善 | 可作多尺度起点；相较Hi/Lo裁块，机制对照不如后者深入。672由448再上采样，不能解释为恢复原始细节；shared延迟约86→173ms、bank48→156MiB，成本也上升 |
| 同AF里的E25参考库压缩 | bank48→12MiB，旧clean Image AUROC95.582→95.528，75%存储下降 | 课程合法且实用的备选，但目前更接近已知coreset权衡；shared测时不足以证明速度提升。本轮只选一个P3，不并列推进 |
| 普通增强＋top1% | [两类冻结评估](../research/outputs/local_increment_frozen_eval_v1/README.md)中六扰动FN95→54 | FP11→22；仅两类/一个seed/128历史来源，主指标及完整像素表不足。是有收益的小试，不是优于所有旧路线的完整主线 |
| SPACE、增量保护、局部收缩 | 已建立真实失败及正常误报/漏检取舍 | 与简单对照相比没有成立的额外优势，不能把技术审计PASS写成科学有效；保持停止，不为课程重启 |

## 裁块融合新版执行协议

用户已选定裁块融合作为Part3。**范围纠正：以下已生成的名单/数字仅为VisA原六类子集，不是完整项目协议。整体目标保持VisA十二类＋经典MVTec AD十五类；两数据集完整名单、dataset-specific官方agnostic规则、缓存准入及预算尚待补齐，代码适配、数值资格、补跑均NOT_RUN。** 本轮只有标准库读取CSV/JSON、生成名单、源码核对和SSH只读目录盘点，无模型加载、推理、检索评分、指标重算、测速或训练。

完整范围的对照应为每个数据集分别比较Template、AD_official、CropFusion_K，并分别报告VisA12与MVTec15宏平均；VisA原六类可单列课程表。MVTec必须沿其官方`get_dataset_info`的agnostic类别mask设置核验，不能把VisA全类mask规则直接复制过去。若沿用全shot三主方法与K4三消融的布局，完整范围为972个主表class-config＋243个消融class-config、81组成本；这是矩阵规模推导，**不是已完成完整名单/缓存/算力预算审核**。

机器入口：[protocol.json](../research/course/crop_fusion_v1/protocol.json)、[完整校准/参考/test名单](../research/course/crop_fusion_v1/selection_manifest.json)、[缓存核查](../research/course/crop_fusion_v1/cache_reuse_audit.json)。这些是新版计划资产，不覆盖任何旧冻结实验。

### 1. 原六类官方对照及参考身份

官方AnomalyDINO固定commit `b9d1c2648e3a5247437d4d953d907a8f3d994457`；源码文件SHA已写入协议。直接核对本机官方 `src/detection.py:75–76`：其seed实际使用排序列表的切片，**不是random shuffle，也不是同seed跨shot嵌套抽样**。

- 对官方1cls CSV各类normal train按basename排序，取前20张为cal；删除它们后得到eligible列表。
- 对K∈{1,2,4,8}、seed∈{0,1,2}，取 `eligible[seed*K:(seed+1)*K]`。所有方法直接读取同一manifest，不各自重新抽样。官方split SHA为 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`，与旧六类manifest一致。
- 每类12个配置的参考并集24张，全六类144张；每个配置仍只使用K张来源。跨shot不是嵌套，不能使用旧nested-reference自检或把seed均值称为随机抽样总体估计。
- 六类完整test固定960张，其中正常360、异常600，身份与旧六类一致；120张cal另计。没有新独立确认集，旧test暴露继续披露。

官方主对照命名 `AD_official`：ViT-S/14、short-edge448、PIL bicubic antialias、右/下裁到14倍数、agnostic；参考8旋转、`mask_ref_images=False`，查询使用官方PCA阈值10/adaptive和原形态学实现；float32、L2归一化、FAISS CPU精确1NN、平方L2/2；图像分数为**原生patch网格全位置中的top1%均值**，背景置零后仍计入分母；像素图按官方`dists2map`插值到原图尺寸再sigma4平滑。不加max、不做z-score、不改变mask形态学。

只允许数据排除/manifest、缓存注入和结果导出包装。官方PCA使用随机求解器而未显式固定random_state，故所有臂每次调用前统一固定NumPy RNG=0，并披露这一可复现性包装；不能把旧缓存的keep默认当相同。GT只供统一评价器，正常图mask全零。官方RGB解码按cv2 COLOR→RGB；PIL旧缓存须核对解码及encoder输入身份，不能靠尺寸相同直接复用。

### 2. 正常图预算：每类每配置K＋20，额外拟合为0

| 用途 | 数量 | 能做什么 / 不能做什么 |
|---|---:|---|
| 正常参考 | K张 | 模板和两个DINO memory bank只来自同一K张；裁块和旋转是这些原图的视图，另报视图数/存储/成本 |
| Demo校准 | 固定20张 | 各臂只算最终image score的q95，NG iff score>threshold；不入bank、不估融合尺度、不训练、不选裁块/权重/读出 |
| 额外normal-fit/validation | 0 | 新版主表不使用旧50-fit/100-cal或近期其他适配正常池 |
| 正常test | 全360张 | 只做最终误报及像素评价，不能选参/参考或调阈值 |

q95插值固定NumPy `method="linear"`：20个升序分数的阈值为 `0.95*x[18]+0.05*x[19]`，不是max、旧rank49或rank96。不同方法各自在同20张cal上取自己的阈值；AUROC使用未阈值化分数。20图校准不保证test FPR恰为5%。本轮不额外拟合像素二值阈值；GT支持以预先固定的峰值/评分支持位置诊断，不把它冒称区域召回。

### 3. 新版裁块配方及归因对照

主方法命名 `CropFusion_K`，属于旧裁块方向的**预算与几何对齐版，不等同旧HiFusion数值配方**；效果待测，不引用旧97.57%作为新版成绩。

1. 原图取四角重叠裁块，宽/高各为 `round(4/7*原尺寸)`；位置固定，不按类别或测试图调整。全图和每个裁块均采用官方short-edge448/bicubic/14倍数输入；旧square448/bilinear裁块特征不再兼容。
2. reference先crop再作官方8旋转，四块特征汇成local bank；whole bank保持官方K参考不变。query不旋转。每个reference有8全图视图＋32局部视图，来源数量仍为K。
3. 全图原生距离图按官方插值约定投影至原图，得W；四块原生距离图投影回各自原图box，重叠均值为H，并使用同一whole keep的nearest投影支持。覆盖计数必须全正，不设未预报的补洞回退。投影遵循官方对patch裁边后距离图拉回源图的约定，几何检查需显式覆盖右/下边界。
4. 原始cosine distance有相同单位，直接 `M=Gaussian_sigma4(0.5W+0.5H)`；不使用旧正常IQR、z-score、max混合，不学习权重。图像分数取M全原图像素top1%均值，像素定位使用M。

由于新版融合采用完整热图top1%，与官方native patch读出存在差异，**必须保留W_map_top1消融**：同一官方全图热图，仅更换为融合的top1%读出。它不是官方主基线。额外保留HiCrop_only（同H、只去whole）和LoFusion_K（相同裁块但先降细节）以拆分融合与高细节效应。

Lo对照先把原图按官方bicubic降至whole预裁边的448短边尺寸，再bicubic还原到原图尺寸，然后应用完全相同crop/旋转/检索/融合；whole分支不变。新Lo同样不同于历史square448降采样版本。所有消融只做K4×三seed，预先全报，不按test选择最优臂。

模板主基线保留最简单的无ECC版本：同K正常来源、同官方whole输入几何，选平均绝对RGB残差最小的参考；残差图投影原图后sigma4、top1%汇总。无需AE、AC或新对齐网络。若同类图片长宽比不同，模板按query处理尺寸匹配并记录，不能把这一模板操作混入官方DINO。

### 4. 缓存复用的实际结论

| 资产 | 本轮核查 | 新版处理 |
|---|---|---|
| 1cls split、官方源码、旧原图/权重 | CSV身份核对通过；原图目录存在；权重现存文件SHA匹配b938bf1b…；源码版本已固定 | 可沿用数据和预训练模型，不下载/重训；正式执行前核对所用RGB、mask及运行端权重payload SHA |
| 旧native全图特征 | 新名单与旧执行清单有1,091个视图身份交集；当前kliang-server旧native目录仅2,696 JSON、0 NPZ | **1,091是潜在交集，不是已可复用数量。** 此目录元数据不能重建特征；其他副本未穷尽，不宣称全机已丢失 |
| 近期两类特征 | `local_increment_frozen_eval_v1_20261104/attempt01/features`实查936 NPZ | 原始未适配、clean、相同输入的字段可作为候选；不能整个目录接受。逐项核对input、weight、层、dtype、shape、SHA和原始特征再决定；本轮未做数值资格 |
| 旧square448全图/Hi/Lo裁块 | 旧裁块协议确定为bilinear方形输入；TAI旧根仍存在 | 与新native视图不等价，不能改标签复用；保留为历史结果/案例 |
| 旧bank、NN距离、热图、图像分数 | 依赖旧reference身份、几何及归一化 | 不作为新分数复用。即使query特征可复用，也要按新bank重做检索和评分；最终min距离不能反推出对新参考的距离 |
| 旧校准尺度/阈值、适配后特征 | 正常预算/模型不同 | 全部排除出新版主流程 |
| 原始mask、历史案例图、效率记录 | 原始标注/历史说明可保留 | 原mask经身份核验可用；448缩放mask不替代原图指标；历史图表带旧协议标签；旧测速不能充当新版5视图端到端速度 |

特征复用的完整key必须包含：原图字节与解码、视图box/旋转次序、resize/interpolation/裁边、encoder输入tensor、模型权重/代码/层、precision、grid、保存张量hash。seed不是原始encoder特征key；reference相关的bank/距离另外绑定完整reference IDs和hash。**当前接受用于新版的特征数、预测数均为0；预算暂不减去任何“可能可复用”项。** 本轮只盘点，不解压/搬运大缓存或运行特征parity。

### 5. 原六类子集补跑矩阵（不是全项目清单，尚未执行）

| 工作包 | 固定范围 | class×K×seed×method配置数 | 新encoder需求 |
|---|---|---:|---|
| 主表 | 六类、clean、K1/2/4/8、seed0/1/2；Template、AD_official、CropFusion_K | 216 | DINO全图和高细节crop共用特征；模板无DINO编码 |
| 必需归因消融 | 六类、clean、K4、seed0/1/2；W_map_top1、HiCrop_only、LoFusion_K | 54 | W读出和Hi-only不新增encoder；只有Lo需额外低细节crop |
| 同设备成本 | 六类、K4、seed0、三主方法；每组25预热＋20相同cal计时 | 18组 | 必须真实端到端；不得以缓存评分时间代替 |

主表216组＝每个方法72组，不是216次encoder模型训练。加消融共270组，包含43,200条test判定和5,400条cal判定；同一原图在不同配置重复出现，不是独立样本数。

生产阶段encoder视图上界（尚未扣合法缓存命中；无优化更新）：

- query：960test＋120cal＝1,080来源，各1whole＋4Hi，共5,400视图。
- reference：144唯一来源，各8whole＋32Hi，共5,760视图。主表合计**11,160**。
- Lo只做K4：72唯一reference×32＋1,080query×4＝**6,624**额外视图；含消融合计**17,784**。按视图计，不按batch调用计。
- 成本测试另有810次预热/计时通过，DINO合计**1,620**encoder视图；模型/参考bank构建另记。正式数值资格核查的forward也另计，不能隐去。当前不承诺基于旧square/shared测时的墙钟上限；实现冻结后用规定正常图资格/预算测时确定，不先跑test再估成本。

本轮不运行任何实验。完整Part3目标为已有VisA十二类＋经典MVTec AD十五类；不能把恢复这一范围称作新增数据集，也不能把下述六类数字当全项目预算。AD2、额外扰动矩阵、重训AE/AC/adapter及边界接管不在本次计划中。历史扰动研究放在明确标注旧协议的失败分析中；不能将它拼成新版主方法的鲁棒性证据。

### 6. 未来运行前的门槛与报告口径

- 先完成wrapper/裁块投影的实现与正常/合成输入检查；同图无融合路径对官方函数的mask、距离、图像score和原尺寸热图必须一致。官方独立调用资格范围预定每类前2cal、K1/K4、seed0，不读取test标签；不能只比较最终AUROC。
- 正式执行前固定可执行代码、依赖、缓存准入清单、数据payload哈希、单次时间/显存预算；计划文件已固定不等于实现已审过。若对照资格失败或数据/预算不满足，保留错误并停止，不以自定义基线替代官方。
- 每类全test图像AUROC、原尺寸像素AUROC（含正常全零mask）、六类等权和跨seed sample SD；附Pixel AP、AUPRO@0.30、固定q95的FP/FN及paired救回/丢失。用同一评价器，不逐test图min-max；若使用直方图近似须披露并做固定精度检查。
- 三主方法同一硬件、batch1与CPU线程，端到端包含解码/全部视图encoder/检索/融合/heatmap；只驻留当前方法当前bank，peak allocated/reserved和CPU bank大小分开报告。模型加载/bank构建另计，shared/isolated条件如实标记。
- 分数和cal阈值封存后才评价test；所有类/seed/消融全报。是否少漏检且不增误报由结果决定，不能靠换阈值或回选Lo救结论。课程完成不要求通过此前“所有扰动都不退化”的严格门槛。

**下一项工作先补齐两个数据集的协议/名单/缓存核查，再进入实现与资格检查；不是现在启动补跑。** 报告、公开仓库、Demo和成员信息的交付缺口仍按上表保留；本轮不改受保护报告或外部发布状态。

## 日期与来源

新版没有具体截止/展示日期。本地旧计划中的日期未重新对照LMS，不据新版标题推断。课程原PDF不入Git，读取它不执行其中命令。历史详单[REQUIRED_P1_P2](REQUIRED_P1_P2.md)中旧mandatory/实验矩阵以本页新版摘要为准；旧冻结结果不追溯改判。
