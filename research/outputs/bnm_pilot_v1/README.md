# BNM 两类严格参考预算小试

状态：COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED；当前BNM配方不晋级。实现冻结e0d1c6a，来源名单封存9dd1c55；实际结果见下方实测与回执。用户2026-11-02明确授权实现BNM，并和官方AnomalyDINO、双层独立平均、独立max、联合平均比较，正常图一起评价。

## 问题与固定范围

BNM在冻结DINOv2-S/14第6/12层配对正常token上计算 `min_j max(d6(q,j),d12(q,j))`。距离为单位特征平方L2/2。它检验共同正常解释是否优于独立匹配及可补偿的平均目标；不预先认定这种失配是实际漏检原因，不声称全领域首创。

| 方法 | 每个query token的距离 | 主要比较用途 |
|---|---|---|
| 官方AnomalyDINO | `min_j d12(q,j)` | 不变末层基线 |
| 双层独立平均 | `(min_j d6(q,j) + min_j d12(q,j))/2` | 双层信息本身 |
| 独立max | `max(min_j d6(q,j), min_j d12(q,j))` | 去掉共同token约束的BNM对照 |
| 联合平均 | `min_j (d6(q,j)+d12(q,j))/2` | 同token匹配但允许一层补偿另一层 |
| BNM | `min_j max(d6(q,j),d12(q,j))` | 同一个正常token在两层均须匹配 |

- capsules、cashew，两者均为课程六类；前者考察正常外观变化，后者接续中层补充线索。两类已用于历史开发，非独立确认。
- K4、seeds0/1/2；排除按序前20张正常train后，按官方源码连续切片选每seed4参考，不称随机抽样。
- 每类32正常test＋32异常test，按固定路径SHA排序选取；共128测试原图，40正常train仅最终image q95校准，无normal-fit。三参考组不增加独立测试样本数。
- 官方短边448、原生长宽比、右下裁到14倍数、8参考旋转、单query视图；五臂共用末层PCA mask。每图固定PCA RNG=0是明确的可复现性修订。
- 图像聚合沿用官方完整grid top1%，地图沿用官方原尺寸bilinear及sigma4平滑。20cal仅 `np.quantile(.95, method='linear')`、strict `>` 图像阈值，不保证样本外5%FPR。

冻结机器协议：[protocol.json](protocol.json)。最新五页课程PDF和历史实验预算差异见[课程要求](../../../docs/COURSE_REQUIREMENTS.md)；本轮不使用旧50-fit/100cal，也不扩大为全课程矩阵。

## 评价与解释

主指标Image AUROC；BNM对official为主要基线比较，对independent_max为机制比较，四对照全部保留。按class×label原图成组bootstrap2000次，绑定全部参考seed和方法，报告95%及四比较Bonferroni98.75%近似区间；条件于固定参考/校准/开发队列，不证明泛化。

同时报告所有正常/异常的native pixel AUROC/AP、图像FP/TP、正常像素尾部和区域命中得失。像素0.1%正常面积阈值使用query normals，严格标为诊断oracle，不能部署或据此调方案。原图区域按8连通，small为短边448等效面积≤196，hit为区域覆盖≥10%。保存新增与丢失身份，seed重复不冒充物理缺陷。

像素连续指标用固定131072-bin，65536及固定每类first1N1A精确排序检查数值敏感性。图像AUROC精确。主区间跨零记未确认；负点估计不等于证明无效。若BNM未超过简单对照，停止当前固定配方，不继续调层号/尺度/权重。

## 实现与复现

- [producer](../../../scripts/research/run_bnm.py)：准备/身份核验、360主前向＋4官方API检查、五臂穷举检索；完整504条官方detector缓存重放检查。GT像素只在预测封存后交给evaluator。
- [evaluator](../../../scripts/research/evaluate_bnm.py)：输入封存校验、正常阈值、原尺寸像素/区域、配对统计。
- [CPU评价回归](../../../scripts/research/test_evaluate_bnm.py)；producer `selftest`覆盖独立公式、分块、tie和代数关系。
- [独立匹配核验](../../../scripts/research/audit_bnm_matching.py)：完整bank配对和文件哈希，每条记录固定8个token用FP64距离重算，所有图像分数独立重算；不读GT或加载encoder。
- [独立指标核验](../../../scripts/research/audit_bnm_metrics.py)：复算q95、图像指标、正常/异常得失及2000次配对bootstrap；[定性图工具](../../../scripts/research/plot_bnm.py)仅在评价完成后选择四个事后诊断例，图例不作为总体收益证据。

服务器产物根：`/data/disk1/home/kgliang033/runs/bnm_pilot_v1_20261102`。代码与协议复制到独立run目录，既有冻结产物只读；原图、checkpoint、完整特征和地图不进入Git。CPU环境为既有aiaa3201-p1p2；完整原数据使用主项目visa_course/raw，不能用luna的局部raw符号链接。

```sh
python source/run_bnm.py selftest
python source/run_bnm.py prepare --protocol protocol.json --run .
python source/run_bnm.py infer --protocol protocol.json --run .
python source/evaluate_bnm.py --run-root . --protocol protocol.json --output evaluation
python source/audit_bnm_matching.py --run . --output audit_matching
python source/audit_bnm_metrics.py --run-root .
python source/plot_bnm.py --run-root .
```

资源：RTX A6000共享使用，400前向硬上限、GPU阶段30分钟/8GiB，CPU评价60分钟计划上限；无训练，不占卡守位。五臂共用检索的耗时不冒充单方法延迟，当前不作效率优势主张。启动、失败和最终资源实测另由运行回执记录。

## 实测结果与决定

**完成并独立核验；当前固定BNM配方不晋级。** BNM的Image AUROC为95.30%，低于四个对照；相对独立平均的下降在四比较校正后的区间内仍为负。相对官方或独立max的区间跨零，说明增益未确认，不能写成已证明两者等效。保留全部正负变化，不再沿本轮配方扫层号、权重或扩矩阵。

以下为两类等权macro，先每seed平均类别、再跨三个reference seed取均值；Image AUROC给出sample std（ddof=1），其余列为均值，单位%。

| 方法 | Image AUROC ↑ | Pixel AUROC ↑ | Pixel AP ↑ | 正常图FPR ↓ | 异常召回 ↑ |
|---|---:|---:|---:|---:|---:|
| 官方AnomalyDINO | 96.18 ± 0.71 | 96.09 | 46.84 | 2.08 | 73.44 |
| 双层独立平均 | 97.12 ± 0.42 | 95.87 | 47.46 | 7.81 | 83.85 |
| 独立max | 96.06 ± 0.57 | 95.10 | 43.99 | 6.25 | 77.08 |
| 联合平均 | 95.64 ± 0.40 | 95.56 | 43.83 | 6.77 | 82.29 |
| BNM | 95.30 ± 0.61 | 95.16 | 42.29 | 5.21 | 77.60 |

整图FPR/召回使用各方法各类各seed自己的cal20 q95阈值。正常/异常各64张不同原图，三个参考seed各评价一次，合计各192次判断。官方FP/FN为4/51，BNM为10/43，独立平均为15/31。BNM相对官方挽回14次漏检，同时新增6次漏检；减少2次误报，同时新增8次误报。

| BNM相对对照 | Image AUROC差，pp | 95%配对区间，pp | 四比较98.75%区间，pp |
|---|---:|---:|---:|
| 官方AnomalyDINO | -0.88 | [-2.78, +0.94] | [-3.36, +1.37] |
| 双层独立平均 | -1.82 | [-3.30, -0.50] | [-3.90, -0.32] |
| 独立max | -0.76 | [-2.18, +0.64] | [-2.61, +1.07] |
| 联合平均 | -0.34 | [-1.17, +0.42] | [-1.47, +0.60] |

BNM相对独立max的正常FPR差为−1.04pp（95%区间[−4.17,+2.08]），FNR差为−0.52pp（[−5.21,+4.17]）；共同token约束的实用收益未建立。相对独立平均，BNM的FNR增加6.25pp（[+2.08,+10.42]）。这些阈值指标区间是边际95%，不是四比较校正区间。

按类Image AUROC：

| 方法 | capsules | cashew |
|---|---:|---:|
| 官方AnomalyDINO | 98.21 ± 1.32 | 94.14 ± 1.82 |
| 双层独立平均 | 98.24 ± 0.96 | 96.00 ± 1.67 |
| 独立max | 96.58 ± 1.69 | 95.54 ± 1.33 |
| 联合平均 | 97.23 ± 1.68 | 94.04 ± 1.64 |
| BNM | 97.07 ± 0.59 | 93.52 ± 1.26 |

独立平均的Image AUROC和Pixel AP点估计最好，但正常FPR为7.81%，高于官方2.08%；本轮没有预注册独立平均相对官方的直接置信区间，不能据这张表宣称已确认的新方法收益。

完整[30组指标](evaluation/metrics.json)、[1920条逐图结果](evaluation/per_image.csv)、[配对bootstrap](evaluation/paired_bootstrap.json)、[汇总与全部命中得失](evaluation/summary.json)保留。置信区间条件于固定参考/校准和历史开发样本；这是128张原图的小试，不是独立确认或全六类课程主表。

## 机制与定位边界

独立FP64匹配抽查显示，BNM相对独立max的平均token距离增量，在capsules正常图/异常图为0.00921/0.00954，在cashew为0.00805/0.00850。正常图token同样频繁受到约束，尚无异常特异性证据。这是每条记录固定8个保留token的描述性检查：异常图的抽样token并不等于GT缺陷位置，未使用GT位置，也无该诊断的置信区间。

Pixel AP相对官方下降4.55pp，相对独立max下降1.70pp；Pixel AUROC相对独立max有+0.05pp的微小点提升，但不抵消Image AUROC与AP下降。固定query-normal 0.1%平均报警面积的oracle下，小区域命中BNM为110/162，官方109/162、独立平均122/162、独立max114/162、联合平均120/162；相对独立max新增5次、丢失9次。162是三个seed重复的区域观测，不是162个独立缺陷。该oracle阈值使用测试正常图，只是定位诊断，不可作为部署或Demo阈值。

162次small观测来自54个实际组件。叠加整图报警门控后，BNM的small联合命中78次，高于官方58次，但低于独立平均/独立max/联合平均的106/89/93次；相对官方是正变化，但像素命中本身仅净增1次，不能称为新增20次定位恢复。按类，cashew的Pixel AUROC相对官方有+0.13pp，AP相对独立平均有+0.05pp；与此同时，capsules的AP相对官方下降8.05pp。全部类别/seed明细保留，微小正差值不作独立有效性主张。

像素指标采用131072 bins。全30组相对65536 bins的最大变化为AUROC 0.01801pp、AP 0.00399pp；固定每类1正常＋1异常的精确排序子集最大误差为AUROC 0.0000122pp、AP 0.01157pp。两种bin数下，各类BNM相对四对照的像素指标差值方向均一致。见[数值检查](evaluation/numeric_checks.json)；这属于经验敏感性检查，不是全数据严格误差界。

[四例诊断图](visuals/galleries.png)按seed0、每类每标签最大的绝对BNM−官方校准margin变化事后选择；[选择记录](visuals/selection.json)保留身份、分数、阈值和文件哈希。它们不代表总体频率，也不用于调方法。五臂在同一行共用原始热图色域，显示缩放不进入评价。

- cashew正常405.JPG：官方及三个简单对照均判OK，BNM分数0.20534超过其cal20阈值0.20218，产生新增FP。
- cashew异常063.JPG：五臂均判OK；BNM虽提高局部响应，仍未通过整图报警阈值。微小GT在缩图中很小，定量评价始终使用原尺寸。
- capsules正常483.JPG：五臂均判OK，BNM整体更亮并不表示错误已被修复；异常084.JPG则五臂均判NG。

## 核验、资源与产物

[收尾回执](closeout.json)绑定已复制的轻量产物和服务器保留日志哈希，记录范围、审核与清理边界。

- 360份feature、6个bank、504份prediction及192个reference block配对核验通过；独立FP64全bank复算4032个token，五臂最大误差6.993e−7，BNM索引全部一致；2520个图像分数复算误差0。见[匹配核验](audit_matching/compactreceipt.json)。
- 官方detector完整504条缓存重放：grid与image score误差均0；四次官方feature API检查误差均0。见[parity](parity.json)及[预测封存](prediction_seal.json)。
- 独立统计审核6873项通过，最大差1.49e−16，包括cal20阈值、图像AUROC/AP、FP/FN、macro、得失和2000次配对bootstrap；该脚本不重算像素指标。见[统计核验](audit_metrics/receipt.json)。这是独立脚本/agent复核，不是人工科学验收。
- [GPU阶段回执](execution.json)：364次前向、0训练更新，1531.36秒（含CPU检索和官方重放），峰值CUDA allocated 628636160 bytes（约0.59GiB）；特征主调用累计6.27秒，不含额外API检查，不能当完整推理时延。[CPU评价](evaluation/receipt.json)376.01秒；匹配审核162.22秒与评价部分并行。共享A6000，五臂共算，无单方法效率优势结论。
- 原始特征、bank、prediction NPZ及执行日志保留在上述服务器run根。Git仅保存轻量manifest/回执/指标和诊断图；[逐图成本](costs.json)与[预测manifest](predictions/manifest.json)可定位原始证据。临时恢复工具从未执行，已删除；主实验未失败或重跑，也无新参数试验。统计审核首次因解释器路径拼写错误未执行，修正后通过，原错误保留在服务器audit_metrics.log。

## 用户追问后的事后诊断：官方来源与排序损失

本节是原实验结束后，按用户要求解释低分的保存产物分析。没有新encoder前向、训练、超参数选择或队列替换；原冻结协议/预测/评价/收尾回执保持原字节。后续诊断有独立回执，不把事后分析升级为独立确认。

### 96.18%的来源

96.18%是我们使用官方AnomalyDINO实现，在本轮两类/K4/三参考组/128测试原图上的Image AUROC；不是论文引用值，也不是全VisA或全课程矩阵的复现成绩。

官方checkout来源为`dammsi/AnomalyDINO`，固定commit `b9d1c2648e3a5247437d4d953d907a8f3d994457`；使用的9个官方文件与协议SHA一致。DINOv2固定checkout为`7764ea0f912e53c92e82eb78a2a1631e92725fc8`，实际权重SHA `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`。本地主repo checkout干净，服务器使用相同SHA的复制资产，后者没有`.git`。

实际编码360次（192个参考旋转视图＋128测试＋40cal），另有4次原官方feature API调用，末层特征误差均0；4次检查恰为每类cal的000/001.JPG。504条官方detector重放包括384条test与120条cal，地图和图像分数误差均0；重放复用了缓存特征，没有把全部图像独立重编码第二遍。来源证据见[冻结代码](../../../scripts/research/run_bnm.py)、[parity](parity.json)、[执行回执](execution.json)和[独立图像指标核验](audit_metrics/receipt.json)。

相对原默认CLI，本轮明确限定两类子集/K4/3组参考，排除前20cal后再按官方连续切片选reference，固定每图PCA RNG=0，并使用CPU精确FAISS。它们属于本轮受控设置；没有验证完整CPU/GPU FAISS运行数值一致。cal20 q95只影响报警指标，不进入Image AUROC。原尺寸bilinear＋sigma4是官方地图处理本身；自写像素指标的直方图近似也不进入Image AUROC。

### 分数没有降低，排序变差了

[保存分数诊断](analysis_scores/summary.json)逐类/seed枚举全部32正常×32异常的排序对，三项对照合计保存18432条记录；[回执](analysis_scores/receipt.json)绑定全部输入/输出，脚本和算术已独立交叉复核。每项比较有6144个重复参考seed下的排序对，无ties；这些不是6144次独立试验。

| 固定消融链条 | 修正排序对 | 损坏排序对 | 净变化 | Image AUROC差，pp |
|---|---:|---:|---:|---:|
| 官方→独立max | 107 | 114 | −7 | −0.114 |
| 独立max→BNM | 77 | 124 | −47 | −0.765 |
| 官方→BNM | 92 | 146 | −54 | −0.879 |

这是指定链条的算术分解，不把47/54解释为共同token约束的因果贡献比例。类别情况也不同：

| 类别 | 官方 | 独立max | BNM | 对本轮点估计的解释 |
|---|---:|---:|---:|---|
| capsules | 98.210 | 96.582 | 97.070 | 加入中层max先损失50对；共同token约束追回15对；净损35对 |
| cashew | 94.141 | 95.540 | 93.522 | 中层max先改善43对；共同token约束损失62对；净损19对 |

所有保存的BNM query/cal图像分数均不低于官方。capsules正常/异常图的平均增量为+0.07342/+0.05189；cashew为+0.02819/+0.02262。正常图平均抬升更多，但平均值本身不决定AUROC，直接证据是具体排序反转。

例如cashew seed0的异常061.JPG与正常405.JPG：

| 方法 | 异常061分数 | 正常405分数 | 两图排序 |
|---|---:|---:|---|
| 官方 | 0.161469 | 0.147167 | 正确，异常更高 |
| BNM | 0.185170 | 0.205340 | 反转，正常更高 |

该对在三个seed均由正确变为错误。这是按反转结果事后选择的算术例，不代表总体频率或物理成因。跨seed主要正常来源包括capsules303、cashew344/405；异常来源包括capsules065和cashew069。正常侧与异常侧是同一AUROC差异的两种完整分解，不能相加；逐图身份和贡献见[跨seed来源贡献](analysis_scores/source_rank_across_seeds.csv)。

### 阈值变化是另一件事

capsules的平均cal20阈值从0.150655升至0.222138：正常margin平均+0.00193、异常−0.01959；FP从4到8，TP仍85（挽回5次、丢失5次）。cashew阈值从0.193356升至0.207422：正常margin+0.01412、异常+0.00856；FP从0到2，TP从56到64（挽回9次、丢失1次）。均为每类96次重复seed判断。见[逐图分数/阈值/margin](analysis_scores/source_score_shifts.csv)。

因此cashew召回改善与AUROC下降可以同时发生；不能通过更换q95阈值解释或修复AUROC。BNM相对官方下降0.879pp仍是开发小试点估计，既有95%区间[−2.783,+0.944]pp跨零，不宣称稳定显著劣于官方。此次分析定位了当前数值差异的来源，没有证实唯一视觉/因果失败机制。

### 全量地图：两类的空间表现不同

[地图诊断](analysis_maps/summary.json)读取全部128原图×3参考组的封存预测，共384条；原尺寸地图沿用冻结evaluator。GT按面积投影到最终评分网格，计算image top1%格的GT平均覆盖；这不是ViT感受野或精确的原尺寸top像素覆盖。前景诊断区域为同一PCA keep网格nearest放大，GT外前景不是人工标注的正常物体分割。

| 异常图上的描述性指标 | 官方 | 独立max | BNM |
|---|---:|---:|---:|
| capsules：top1%格的GT面积覆盖均值 | 26.64% | 23.98% | 23.48% |
| capsules：GT均分−GT外前景均分 | 0.13592 | 0.11525 | 0.13024 |
| cashew：top1%格的GT面积覆盖均值 | 18.98% | 19.32% | 19.32% |
| cashew：GT均分−GT外前景均分 | 0.12690 | 0.12586 | 0.13182 |

capsules加入中层max时，GT平均增分0.02294，GT外前景平均增分0.04361，降低局部对比；共同token约束又部分恢复对比，但最终top1%格GT覆盖仍低于官方，与Pixel AP下降方向一致。这里是相同图内固定区域的均值差，不用区域总质量或面积大小解释优劣。

cashew的共同token约束几乎不改变top1%格GT覆盖，并提高图内GT/非GT均值对比。因此不能把其Image AUROC下降归结为整体空间支持转离缺陷；更直接的证据是正常图的共同约束增分，以及新增的跨图错误排序。图内对比与跨图可分性是不同性质。

BNM top1%格中由中层距离主导的比例，capsules正常/异常图为72.43%/47.22%，cashew为48.13%/30.42%。这只表示所选参考token处中层距离较大，不能单凭它证明中层噪声、尺度失配或层质量较差。全部top1%格均属于keep区域，无跨cutoff ties；分数重建与各步增量的代数分解通过。原尺寸绝对对比仍受分数尺度影响，以上是事后描述，不新增显著性或因果主张。

capsules正常图上95.58%的保留网格满足中层最近距离大于末层最近距离，因此独立max的正常响应大多由中层决定。当前实现只做向量L2归一化，没有拟合两层距离分布；单位向量并不保证不同层的正常距离具有相同分布。这是值得检验的解释线索，尚未通过层间尺度干预证实，不能据此声称校准后就会恢复收益。

复算入口：[分数诊断脚本](../../../scripts/research/diagnose_bnm_scores.py)、[地图诊断脚本](../../../scripts/research/diagnose_bnm_maps.py)；[地图回执](analysis_maps/receipt.json)保留输入/输出哈希与CPU耗时，原[closeout](closeout.json)只绑定本次追问之前的实验交付。

```sh
python scripts/research/diagnose_bnm_scores.py --run-root research/outputs/bnm_pilot_v1
python source/diagnose_bnm_maps.py --run-root . --output analysis_maps
```

两条命令均要求输出目录尚不存在；如需复算，使用相同输入身份的新run根或新的输出路径，不覆盖既有产物。地图命令需在有原始prediction NPZ和GT的服务器run根执行。诊断不加载encoder、不构造新评分臂，不改旧输出。地图输出与原分数、全部分区增量及汇总已独立交叉复算，最大汇总误差1.11e−16。
