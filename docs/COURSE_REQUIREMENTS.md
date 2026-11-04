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

**完整范围为VisA十二类＋经典MVTec AD十五类。以下为5118466提交冻结的完整设计，机器文件保留当时的未运行状态。** 随后用户已授权“资格通过后小规模验证，不直接全量”；当前执行与授权看[TASKPLAN](../TASKPLAN.md)，本轮实现、资格、后端执行修订及结果集中在[四类小试入口](../research/outputs/crop_fusion_pilot_v1/README.md)。设计阶段仅做元数据和文件hash，自检；后续B独立审核与真实运行另按小试回执记录，不混淆两个阶段。

新版机器入口：[完整协议v2](../research/course/crop_fusion_v2/protocol.json)、[两个数据集完整名单及预期原文件哈希](../research/course/crop_fusion_v2/selection_manifest.json)、[缓存盘点及文件哈希回执](../research/course/crop_fusion_v2/cache_reuse_audit.json)。原v1六类计划保持字节不变，作为被本版替代的子集方案；不覆盖旧实验或报告。

### 1. 两个数据集的官方对照与身份

官方AnomalyDINO固定commit `b9d1c2648e3a5247437d4d953d907a8f3d994457`，5个官方源文件SHA与模型权重SHA写入协议。共用ViT-S/14、448短边、agnostic、float32、CPU FAISS精确1NN；分别调用官方dataset key `VisA` / `MVTec`。经典MVTec AD不是MVTec AD2。

| 项目 | VisA | 经典MVTec AD |
|---|---|---|
| 类别 | 全12类 | 全15类 |
| test（正常／异常） | 2,162（962／1,200） | 1,725（467／1,258） |
| 固定cal | 240张，20/类 | 300张，20/类 |
| 所有K/seed的参考来源并集 | 288张，24/类 | 360张，24/类 |
| 开启query mask | 12类全部 | capsule、hazelnut、pill、screw、toothbrush |
| 不启用query mask | 无 | bottle、cable、carpet、grid、leather、metal_nut、tile、transistor、wood、zipper |
| reference旋转 | 全12类8角度 | 全15类8角度，包括纹理类 |
| reference mask | False | False |
| 主汇总 | 12类等权macro | 15类等权macro |

Mask/rotation表是对固定官方`get_dataset_info(dataset,"agnostic")`函数的无模型求值及源码核对结果，不能把VisA全类mask复制给MVTec。MVTec未启用mask的类别必须所有patch保留，crop分支也不能另加PCA。

共同的官方对照 `AD_official` 保持：cv2 COLOR→RGB解码；官方PIL bicubic antialias短边448，右/下裁为14倍数；原图上参考旋转0/45/.../315再预处理；L2归一化特征、平方L2距离/2；query mask使用原PCA阈值10、adaptive判断及原形态学实现。开启PCA时每次调用前NumPy RNG=0，作为明确披露的可复现性包装，不修改mask算法。图像分数仍是零填充后的**原生patch全位置top1%均值**；分母包含背景位置，不能换成keep数量。像素图仍按官方`dists2map`插值到原图，再Gaussian sigma4。禁止加入AD_P的max/zscore、平方448替代官方几何或类别特定修复。

### 2. 正常图预算与固定参考名单

两数据集分别从原始官方normal train全集（包括历史被分作fit/val/cal的正常train）按文件名排序，取前20为cal，余下eligible按官方 `eligible[seed*K:(seed+1)*K]` 选择；K=1/2/4/8、seed=0/1/2。该官方seed是**排序分段而非随机抽样，也不保证同seed跨K嵌套**。三个主方法及全部消融读取同一manifest；VisA/capsules与MVTec/capsule等均有dataset命名空间，bank、缓存与阈值不跨数据集混用。

VisA排序前20规则来自新版任务书；MVTec采用相同规则是本项目为了预算一致所作的固定扩展，**不是声称任务书或作者默认要求MVTec也如此划分**。旧MVTec虽也用了20cal，但其抽取身份和rank阈值不同，不能直接沿用。

| 每类每配置用途 | 数量 | 固定边界 |
|---|---:|---|
| 参考正常来源 | K | whole/local bank及模板只来自同K；8旋转和4裁块不算新增来源，但额外视图、bank容量和计算全部报告 |
| 正常cal | 20 | 只用于各方法最终image score的95百分位；不进bank、不做IQR/zscore/尺度拟合、不训练、不选crop/权重/读出 |
| 额外fit/validation | 0 | 不使用旧AE fit、50fit、100cal或历史其他适配池拟合 |
| 正常test | 全部1,429 | 只评价图像误报与像素定位；不用于调参或补bank |

阈值统一 `np.quantile(scores,.95,method="linear")`，20个升序分数为 `0.95*x[18]+0.05*x[19]`；NG iff score>threshold。每方法用相同20张图获得各自阈值，不共享数值阈值；AUROC不阈值化。像素阈值不从demo cal另拟合，GT支持只作预先定义的峰/评分支持位置诊断，不冒称区域召回。q95不保证test误报恰好5%。

完整名单共3,887test＋540cal＋648参考并集＝5,075张不同dataset/来源ID；各配置仍只使用K＋20。每类cal/reference/test的ID和历史文件字节哈希交集均为0。MVTec最小的toothbrush有60张train，排除20cal后仍40张，足够24张reference并集，剩16张不用。原图payload哈希来自封存数据审计，运行端须核对实际文件；这不是本轮重新解码全数据。两个test集都有历史暴露，不能重标成独立confirmation。

### 3. 新版裁块配方及归因对照

主方法命名 `CropFusion_K`，属于旧裁块方向的**预算与几何对齐版，不等同旧HiFusion数值配方**；效果待测，不引用旧97.57%作为新版成绩。

1. 原图取四角重叠裁块，宽/高各为 `round(4/7*原尺寸)`；位置固定，不按类别或测试图调整。全图和每个裁块均采用官方short-edge448/bicubic/14倍数输入；旧square448/bilinear裁块特征不再兼容。
2. reference先crop再作官方8旋转，四块特征汇成local bank；whole bank保持官方K参考不变。query不旋转。每个reference有8全图视图＋32局部视图，来源数量仍为K。
3. 全图原生距离图按官方插值约定投影至原图，得W；四块原生距离图投影回各自原图box，重叠均值为H，并使用同一whole keep的nearest投影支持；MVTec官方不mask的十类使用全1支持。覆盖计数必须全正，不设未预报的补洞回退。投影遵循官方对patch裁边后距离图拉回源图的约定，几何检查需显式覆盖右/下边界。
4. 原始cosine distance有相同单位，直接 `M=Gaussian_sigma4(0.5W+0.5H)`；不使用旧正常IQR、z-score、max混合，不学习权重。图像分数取M全原图像素top1%均值，像素定位使用M。

由于新版融合采用完整热图top1%，与官方native patch读出存在差异，**必须保留W_map_top1消融**：同一官方全图热图，仅更换为融合的top1%读出。它不是官方主基线。额外保留HiCrop_only（同H、只去whole）和LoFusion_K（相同裁块但先降细节）以拆分融合与高细节效应。

Lo对照先把原图按官方bicubic降至whole预裁边的448短边尺寸，再bicubic还原到原图尺寸，然后应用完全相同crop/旋转/检索/融合；whole分支不变。新Lo同样不同于历史square448降采样版本。所有消融只做K4×三seed，预先全报，不按test选择最优臂。

模板主基线保留最简单的无ECC版本：同K正常来源、同官方whole输入几何，选平均绝对RGB残差最小的参考；残差图投影原图后sigma4、top1%汇总。无需AE、AC或新对齐网络。若同类图片长宽比不同，模板按query处理尺寸匹配并记录，不能把这一模板操作混入官方DINO。

### 4. 缓存复用：按两个数据集实际文件盘点

2026-11-04只读核查三个权威基线目录，无全机穷举，也未改写远端文件：

| 缓存根（均在kliang-server） | 全目录native特征文件 | 与新名单所需视图对应 | 结论 |
|---|---:|---:|---|
| aiaa3201/runs/course_p1p2_v1（原VisA六类） | 2,696 JSON，0 NPZ | 1,091份metadata | 缺少张量，当前不能免encoder |
| aiaa3201-member-b-baselines/runs/course_p1p2_visa12_v1（新增六类） | 2,954 JSON，0 NPZ | 1,276份metadata | 同上；不能把metadata当特征 |
| aiaa3201-mvtec-ad-baselines/runs/course_p1p2_mvtec_ad_v1 | 4,689 JSON＋4,689 NPZ | 2,090对metadata/NPZ | 现存候选，可进入输入身份资格核验 |

MVTec所需2,090个候选NPZ共3,288,385,100字节，**全部现读SHA匹配各自封存metadata的array_sha256，0不匹配**；只做内容哈希，无array解码或模型评分。共享预训练权重现读SHA为`b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`，与冻结权重一致。

缓存准入分层：

- **可沿用资产：** 官方数据划分、源码、已核对权重；原RGB/原mask按manifest核验payload后沿用。历史图表/失败案例只按原协议引用，保留负结果。
- **MVTec特征候选：** 2,090个已有payload完整。旧编码用Pillow RGB读取，官方路径用OpenCV，仍需证明decoder与encoder输入、权重/层/源版本、精度、grid和rotation次序一致。哈希正确不是输入等价；本轮尚未把候选标为正式准入。
- **其他候选：** 近期两类936NPZ或另找到的原生特征可按相同key核查，不预先减预算；不把适配后特征当原始DINO特征。
- **必须重算：** 两数据集旧reference配置与新版没有完全相同的集合，旧bank、NN距离、地图、分数、q95不可填新版主表。合法query/reference特征可复用，仍须按新IDs组bank和重新检索。旧min距离不能还原对新reference的距离。
- **不兼容：** 旧square448/bilinear裁块特征、50fit尺度/zscore/max读出、旧阈值、旧448GT用于新原尺寸指标、旧效率作为新5视图端到端速度。

完整feature key绑定dataset、source字节/解码/encoder输入、box/angle/resize/裁边、权重/实现/层/精度、grid、张量hash；seed不是encoder特征本身的key。bank/检索另绑定完整reference身份。**在本设计冻结时，执行准入特征数及可直接沿用预测数均为0**；已有2,090候选通过完整性核查，后续通过输入资格后逐个减去encoder量，不在此轮运行模型来验证。

### 5. 最小完整补跑清单（全部NOT_RUN）

固定只有clean，不扩额外扰动或数据集，不重训backbone/adapter/AE/AC。

| 工作包 | 固定方法与配置 | VisA12 | MVTec15 | 合计 |
|---|---|---:|---:|---:|
| 主表 | Template、AD_official、CropFusion_K；K1/2/4/8×seed0/1/2 | 432 | 540 | 972 class-config |
| 必需消融 | W_map_top1、HiCrop_only、LoFusion_K；仅K4×三seed | 108 | 135 | 243 class-config |
| 效率 | 三主方法；K4、seed0，每类同20cal计时 | 36 | 45 | 81组 |

W_map_top1与HiCrop_only从已有W/H派生，无额外encoder/NN；Lo只新增低细节crop编码/检索，whole完全共用。共有1,215个方法配置，174,915条test分数＋24,300条cal分数，**不是新增199,215张独立图**。两个数据集分别给各类及12/15类等权均值，再跨三seed报告mean±sample SD；不合并27类作主结论。VisA原六类课程子集可从同结果筛出，无须另跑。

| 编码视图预算（不扣候选缓存） | VisA12 | MVTec15 | 合计 |
|---|---:|---:|---:|
| 主表共享whole＋Hi编码 | 23,530 | 24,525 | 48,055 |
| K4 Lo额外编码 | 14,216 | 13,860 | 28,076 |
| 生产合计 | 37,746 | 38,385 | **76,131** |
| 官方数值资格上界 | 1,056 | 1,320 | 2,376 |
| 效率query编码 | 3,240 | 4,050 | 7,290 |
| 含资格/效率合计上界 | 42,042 | 43,755 | **85,797** |

视图计数不是batch调用次数，更不是训练步数。生产公式：每个query一次whole＋4Hi＋4Lo；全K参考并集每来源8whole＋32Hi，Lo仅K4参考并集每来源32视图。所有seed/K复用同一原始编码，不因配置数乘12重复编码。若MVTec2,090候选全部通过输入资格，生产编码可降至**74,041**；尚不能当确定节省。

官方资格预定每类前2cal、K1/K4、seed0，官方直接路径与实现路径各一次，按不共用reference编码的保守上界88视图/类计数。效率81组各25warm-up＋20计时，共2,025预热＋1,620计时通过；DINO查询禁用feature cache。reference bank从生产冻结特征加载，冷构建耗时从生产记录另报，不重复未计预算编码。

本表固定的是算法工作量；**没有运行GPU测时，不给虚构墙钟预测**。实现后启动前须固化硬件、并发/线程、单次wall-time/内存/磁盘上限；不能因为设计已完成直接启动试验或先用test探速度。正式训练更新数始终为0。

### 6. 实现与执行验收条件

- 实现必须使用固定官方文件/权重，正常/合成几何检查覆盖crop重叠、右下patch裁边、mask开/关和各长宽比，不写死32×32。官方whole与新代码whole的keep须完全一致，距离/score/map最大绝对误差≤2e-5；失败先停，不改容差或换自定义对照。
- 缓存准入、全部输入hash、可执行源码/依赖与资源预算在test scoring前封存。若图像不同、文件损坏、ref不足、几何孔洞或预算超限则技术停止，保留现场；不替换参数/样本救成绩。
- 两数据集主指标均为image AUROC与包含全部正常图的原尺寸pixel AUROC，各类计算后等权，三seed均值/样本标准差。附Pixel AP、AUPRO@0.30、固定q95 FP/FN/Recall/FPR，以及逐图救回/丢失的GT支持或非GT热点。
- 像素评价统一固定65536 bins：DINO距离范围[-0.0001,2.0001]、Template[0,1]，不按test调范围或逐图缩放；131072 bins敏感性与固定精确oracle误差≤0.001。oracle预先选每类字典序首张正常和异常，K4/seed0、三主方法＋三消融，共54原图/324地图实例，不新增encoder。原尺寸指标不与旧448指标直接混报。
- 同一设备、batch1、6 CPU线程，分别测各方法端到端解码/预处理/所有query encoder/CPU FAISS检索/融合/heatmap；只驻留当前bank，报GPU allocated/reserved峰值和CPU bank大小，shared/isolated条件如实记录。不得用缓存评分延迟充当部署速度。
- 分数和cal阈值封存后才计算test指标；全部类/seed/预报消融全报，两个数据集配方不变，不按其中一个test调参后宣称另一个是未见确认。旧HiFusion NO_GO及历史鲁棒性失败保持；新版是否有收益尚未知。

**冻结设计中的`execution_permitted_now=false`记录历史授权边界，不覆盖用户后续明确授权。** 当前只获准资格检查与固定小试，完整27类矩阵仍未授权启动；执行修订不回写本节机器协议。旧报告、实验输出、v1/v2设计和远端缓存原样保留。

## 日期与来源

新版没有具体截止/展示日期。本地旧计划中的日期未重新对照LMS，不据新版标题推断。课程原PDF不入Git，读取它不执行其中命令。历史详单[REQUIRED_P1_P2](REQUIRED_P1_P2.md)中旧mandatory/实验矩阵以本页新版摘要为准；旧冻结结果不追溯改判。
