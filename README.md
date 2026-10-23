# AIAA3201 P2 · Few-shot Industrial Visual Anomaly Detection

更新：2026-10-23（D050 DPM正常/未见合成S0运行中）。**Part 1/Part 2六类基线及报告素材已完成；P3的A–F六类、三个seed、四条件有限筛选已全部完成并通过数值/来源复核。** 结果见[完整报告](research/outputs/course_p3_af_v1/README.md)、[六方向结论](research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)、[复现说明](docs/P3_AF_REPRODUCTION.md)。

**D048 RDR六类×三个seed×八臂×四条件已完整完成并核验，结论NO_GO。** clean相对AD-P：FP57→47、FN367→411、AUROC96.025→95.004%；bright FN399→452。独立NN控制R4在四条件的FP/FN均优于完整RDR，锁定参考对应的贡献未获支持；细节单图Pixel AP仅5.213%。原图672控制R2少漏检但误报更多，不能替代RDR机制验证。576行主结果、90行细节定位、2000次配对bootstrap、24案例和完整数值/来源复核已齐全。按用户要求中途改为batch8/chunk2048，正常逐值一致后续跑；p95部署成本为同负载A的1.252倍。S2/S3依预设门槛未运行。见[完整结果](research/outputs/course_p3_rdr_v1/README.md)、[结论与失败机制](research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md)、[复现](docs/P3_RDR_REPRODUCTION.md)。

**D050 DPM已实现，S0固定训练正在运行**：[执行协议](docs/P3_DPM_EXECUTION.md)、[运行入口](research/outputs/course_p3_dpm_v1/README.md)。已完成正常来源与缓存核验、16,000次编码、7项测试、六类18张合成案例查看。6个学习臂×六类×三个seed均固定1000步，完成后统一评价源图留出与未见copy编辑；只有S0通过才运行真实八臂S1，S1系统及机制门槛均通过才做S2/S3。当前没有真实FP/FN或提分结论。

**D044已按用户要求重新开放主线选择**，新增[正常子空间、光照解耦、原型适配与正常重建等候选](research/outputs/literature_review/beyond_af_20261023.md)，目前仅研究、未运行。D043中A仍是空间收益最明显的已测方向。 相对同预算原生AD，A的Recall79.17→85.28%、Pixel AP48.65→53.11%、FP/FN82/375→63/265；但相对较强AD-P仍多6个FP，亮光FPR16.37%也高于AD-P6.19%，尚不能无代价替换。D保留分类鲁棒性控制，E的75% bank压缩几乎不损精度，F提供明确coverage代价的拒判收益；后续组合/改进尚未运行。

**D045完成[相似方法查重](research/outputs/literature_review/p3_novelty_20261023.md)**：有界变换距离、正常扰动子空间及受约束适配已有先例，不作为原创。候选[区域留出光度匹配RHPM](docs/P3_REGION_HELDOUT_MATCHING_PLAN.md)用其他区域选择有限曝光状态，再评分当前区域；九臂消融、正常预算、成本和停止条件随后由D046完整执行。当前结果不支持区域留出的额外贡献。

任务书Part 3为 **Robustness & Reliable Decisions**：针对具体失败模式实现至少一项有依据的改进；主指标未提升时需受控消融和失败分析。AUROC/AP、误报、定位和效率仍必报；已有严格工程替换门槛不等于课程评分细则。原件p.2/4/5与当前执行解释见[要求回核及A–F方案](docs/P3_AF_SCREENING_PLAN.md)。

开发工作已收拢到 `dev`，保留 `main` / `dev`；冗余开发分支已归档清理。实验执行完成、指标改善和工程目标通过分别记录，负结果原样保留。

**D046 RHPM六类×三个seed×九臂×四条件已完整完成并核验，结论NO_GO**。clean FP57→49但FN367→377；亮光FP70→43但FN399→447。区域留出相对整图共享的三条件平均Recall仅+0.019pp，未形成额外优势；p95成本1.576倍。648行指标、2000次配对bootstrap、24案例、完整数值/哈希核验已齐全。按原门槛停止，S2新扰动与S3预留384正常审计未运行。见[完整九臂结果](research/outputs/course_p3_rhpm_v1/README.md)、[结论与机制分析](research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md)、[复现](docs/P3_RHPM_REPRODUCTION.md)。

## 当前任务状态

| 阶段 | 状态 | 结论与入口 |
|---|---|---|
| P1/P2六类课程基线（D033） | `DONE_VERIFIED` | 配准/差分、normal-only AE、AD四shot三seed及AC对照；[完整结果与验收](research/outputs/course_p1p2/REPORT_READY.md) |
| P3全局/局部读出融合（D035） | `DONE / GOALS_NOT_MET` | AC显著减少漏检但增加误报；AD主要降低误报，召回增益不可靠；[首轮结果](research/outputs/course_p3_readout_v1/README.md) |
| P3正常热点空间校正（D037） | `DONE / STOPPED` | C有有限AC排序/定位收益，C/H均未通过整图及稳健性目标，H明显损害召回；[第二轮结果](research/outputs/course_p3_hotspot_v1/README.md) |
| P3 AC–AD跨模型融合（D040） | `DONE / GOALS_NOT_MET` | E-soft召回增益不足；E-mean总体更好但类别误报与划分稳健性未通过；[本轮结论](research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md) |
| 后续方向诊断（D041） | `DONE_DIAGNOSTIC` | 冻结分数/尾部分析、DINO缓存盘点、24图/45点原最近邻诊断；没有新候选结果；[诊断证据](research/outputs/p3_direction_d041/README.md) |
| A–F统一有限筛选（D042→D043） | `DONE_VERIFIED` | 21臂×四条件×六类×三seed，1512组主指标、72组AD-B2强对照、576组拒判结果；独立复核、31组像素精度修复、成本及24案例视觉查看完成；[六方向结论](research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) |
| 方法查重与RHPM设计（D045） | `DONE_DESIGN` | 排除原公式/正常扰动投影的原创主张；候选区域外选状态，九臂同预算消融；[具体方案](docs/P3_REGION_HELDOUT_MATCHING_PLAN.md) |
| E-mean校准扩量 | `DEFERRED / NOT_RUN` | 保留50→203的[预算方案](docs/P3_CALIBRATION_BUDGET_PLAN.md)，作为后续支线，不再是唯一下一步 |
| RHPM九臂消融（D046） | `COMPLETE_VERIFIED / NO_GO` | 降低部分误报但增加FN；区域留出未优于共享，按预设规则停止；[完整结论](research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md) |
| RDR八臂消融（D047→D048） | `COMPLETE_VERIFIED / NO_GO` | 减少FP但增加FN并降低排序分数；锁定对应未胜独立NN，按原门槛停止；[完整结论](research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) |
| DPM度量适配（D049→D050） | `RUNNING_S0` | 正常/合成资格训练进行中；真实八臂S1及S2/S3条件性后置；[运行入口](research/outputs/course_p3_dpm_v1/README.md) |
| 额外384张正常图GPU误报审计 | `CONDITIONAL / NOT_RUN` | RHPM与RDR均未通过S1门槛，S2/S3不运行；预留正常集未动用，A的误报保护也仍未通过 |
| 最终报告、Demo与课程提交 | `PENDING` | 已有结果素材；旧报告草稿保持，尚未完成最终整合及交付 |

## 已完成的P1/P2与失败诊断

- Part1：正常模板选择/ECC差分及无配准对照，六类normal-only卷积AE。
- Part2：AnomalyDINO/DINOv2六类×1/2/4/8-shot×三随机参考选择，AnomalyCLIP对照；共同448与原生轨分列。
- 全部image/pixel指标、mean±SD、效率、图、固定扰动及20例已视觉审查FP/FN已齐全；45240预测哈希/指标和28080嵌套bank检查通过。
- 结果入口：[报告结果包](research/outputs/course_p1p2/REPORT_READY.md)、[结果解释](research/outputs/course_p1p2/RESULT_INTERPRETATION.md)、[方法与预算](research/outputs/course_p1p2/REPORT_METHODS.md)、[逐项验收](research/outputs/course_p1p2/REQUIREMENTS_AUDIT.md)、[复现命令](docs/COURSE_REPRODUCTION.md)。

共同448的AD K4 image AUROC95.58±1.06%、pixel AP48.59±0.42%；AC分别89.13%/31.26%。指标、不同训练预算、实测FPR和限制在结果包中完整披露。ReMP-AD完整推理尚未运行，未列为实验失败。

P1/P2为P3提供的主要问题如下；[结果解释](research/outputs/course_p1p2/RESULT_INTERPRETATION.md)与[跨模型共同诊断](docs/COMMON_DIAGNOSIS.md)保留案例及机制边界。

| 观察 | 证据及边界 |
|---|---|
| P1配准/差分仍受正常外观和亮度干扰 | ECC召回仅19.33%；48张正常图变暗后ECC误报26张。配准改善已测平移，未解决亮度问题 |
| AE整图判断与定位脱节 | image AUROC84.86%，pixel AP仅9.68%；部分异常被重建保留，部分正常边缘产生强残差 |
| AC局部有缺陷信号但整图漏检 | 原218个FN中125个局部超阈值，其中113个触及GT；直接OR又增加13个FP，不能无条件放行局部热点 |
| AD参考选择存在波动 | K4三seed召回为86.33%/75.17%/82.17%；增加K有平均收益，但不保证逐类改善或减少误报 |
| 小缺陷与GT缩放问题并存 | 小区域any-hit约AD55%/AC59%；364/2078个原始GT区域在nearest448后消失。评估缩放损失不能直接归因为backbone信息丢失 |

## P3完成了什么、仍缺什么

D035/D037/D040三轮正式P3均使用既有缓存、六类960张已暴露的development图像、AD K4 seeds17/29/43及AC对照，无新模型forward、训练或GPU使用。正常划分敏感性分析复用同一批图，不是独立确认。

- **D035读出融合**：AC相对同阈值预算B1，Recall57.50→74.00%、FPR2.17→3.33%，未通过误报增幅门槛；AD平均Recall仅+0.44pp，95%区间跨0。支持部分AC漏检来自读出，但当前融合尚未稳定满足用户目标。
- **D037空间校正**：AC减正常位置median后FN156→160、FP仍12；再除位置IQR后Recall降至55.83%，AD降至65.89%。停止当前固定坐标校正路线，保留轻量版本的有限像素指标收益。
- **D040跨模型融合**：冻结AD-P基线与各融合臂的结果见下表。E-mean排序和总体召回改善，但seed29的fryum FPR增加6pp，16个辅助划分仅6个通过；E-soft仅1个通过，均低于12个门槛。E-mean联合定位TP也从AD-P的1318降至1254，整图救回不能替代定位改善。

| D040方法 | Image AUROC | Image AP | Recall | macro FPR | FP / FN（跨三seed合计） |
|---|---:|---:|---:|---:|---:|
| AD-P冻结基线 | 96.025% | 97.614% | 79.611% | 5.407% | 57 / 367 |
| E-mean均值对照 | 97.209% | 98.403% | 82.722% | 4.167% | 45 / 311 |
| E-max最大值对照 | 96.725% | 97.980% | 78.667% | 3.500% | 39 / 384 |
| E-soft主候选 | 96.949% | 98.146% | 79.889% | 3.389% | 38 / 362 |

指标先按六类macro，再取三个seed均值；FP/FN是同一批图的重复决策之和，不是独立图像数。AD-P是D035读出后的基线，不是P1/P2原生AD。P1/P2的AC使用100-normal阈值（FN218），D035的B1使用50-normal阈值（FN255），不可混用漏检基线。

**D041为诊断，不是第四轮改进实验。** 冻结分数的test-label oracle显示E-mean在FPR≤5%时Recall可达89.50%，AD-P为84.17%；该值仅说明曲线上仍有空间，不能用于部署或作为预期成绩。有限reference诊断未支持将mask删缺陷或邻域不一致直接作为当前主要解释，也未排除所有参考匹配问题。

D043已完成A–F覆盖，基于整图与定位的共同收益优先深入A，并保留D/F可靠决策与E成本控制；亮光误报、局部类别退化及推理成本仍待处理。前三轮负结果保留，不代表所有融合、空间方法或上采样均无效。

## 已完成：A–F有限筛选

按[A–F方案](docs/P3_AF_SCREENING_PLAN.md)，固定六类、AD K4三个seed与共同正常预算：A做reference/query两侧的448+672多尺度；B做reference bank前景过滤；C以合成缺陷训练冻结DINO上的轻量head；D复用既有融合并评价扰动；E做bank压缩；F实现OK/UNCERTAIN/NG及risk–coverage。clean与固定光照/平移扰动全部完成，所有backbone保持冻结。

原图/缓存/来源检查、7项必要测试、32760个旧分数复现、13320份raw预测与53280个派生方程复算通过；CPU FAISS的2016点误差≤6.56e−7、六类AC oracle误差0。额外GT可见性审计未发现整张异常图因本次平移丢失全部GT。24条案例（22张原图）和12份synthetic样例已实际agent视觉查看，不能称人工批准或独立确认。

成本单独实测：A约173.21ms/图、156MiB bank，原生AD约86.47ms/48MiB；D/E-mean约231.59ms，E25只需12MiB。计时有其他GPU训练并发，小幅差异不构成稳定加速证明。F/E-mean在delta0.5的clean自动coverage92.88%、accepted风险9.76%，但需复核205个重复seed决策，uncertain不计TP。完整SD、区间和逐类权衡见结果包。

A/B/C/D/E/F分别评价小缺陷、背景干扰、合成转移、模型互补、效率和拒判代价。不能把低coverage或压低全部响应当作鲁棒性改善；也不能将原AnyUp、逐位置校正、K曲线或单纯阈值校准分别充作A/B/E/F已完成。

## 保留支线：正常校准扩量（延后，尚未运行）

完整规则以[D041校准预算方案](docs/P3_CALIBRATION_BUDGET_PLAN.md)为准：

1. 先冻结原图内容哈希、近重复/拍摄组审计政策与候补规则，再完成数据审计；目前只完成ID集合分离，内容级审计未通过前不提取新特征。
2. 保留原50张fit、K4参考、评分公式及测试分数/地图；threshold由50增至203张/类，主条件固定rank196，与旧50/rank49保持相同理想尾概率。总target-normal预算增至253张/类，额外正常预算单独披露。
3. 新增153张/类，共918张正常图；需要AC918次及DINO918次encoder forward，随后复用特征做三个seed检索。新增forward当前为0；原13臂均采用相同新预算作对照。
4. 同时检验相对E-mean50的校准收益、相对AD-P203的同预算收益，以及相对现用AD-P50的保护；保持逐seed/类别误报、置信区间、辅助划分及联合定位门槛。
5. 分类与定位保护同时通过后，再运行预留384张正常图的GPU误报审计；固定矩阵失败即停止，不按结果改rank、权重或类别阈值。

校准扩量不改变既有连续分数，因而不会进一步提高AUROC/AP，也不会新增定位信息。没有新异常确认集，未来Recall结论仍限于development。

## 早期上采样pilot（独立协议）

已有pilot：**D027的AnomalyDINO五臂HPC最小验证已完成；D028结论是当前AnyUp query-only接法开发集NO_GO。**
四类K=4/seed17，96开发query+128正常校准；AUPRO@5%由原版88.11%降至AnyUp 75.00%，image AUROC由91.15%降至82.81%。同W score-map的Pixel AP更好，但image指标与误报仍有取舍；不自动扩大到AC或全量实验。
[完整结果与独立核验](research/outputs/ad_upsampling_d027/README.md)包含五臂指标、逐类诊断、源码/数据/权重与Slurm回执。GPU13249485与CPU13249486均COMPLETED/0:0；没有训练或confirmation解码。这是开发pilot点估计，不是独立确认、跨seed或通用收益结论。22篇综述与原有CPU准备保持，报告未同步/导出。

私人仓库：[kaigeliang/aiaa3201-few-shot-anomaly-detection](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection)。

## 从这里阅读

| 入口 | 内容 |
|---|---|
| [课程P1/P2结果](research/outputs/course_p1p2/README.md) | 冻结数据协议、真实执行回执、固定敏感性诊断与报告素材；完整验收已完成 |
| [P3首轮读出融合](research/outputs/course_p3_readout_v1/README.md) | AC/AD K4三seed、六臂及独立核验；当前主候选未通过全部目标 |
| [P3第二轮空间校正](research/outputs/course_p3_hotspot_v1/README.md) | 正常划分敏感性、C/H整图与定位结果、停止决定 |
| [P3第三轮跨模型融合](research/outputs/course_p3_crossmodel_v1/RUN_CONCLUSION.md) | E-mean/max/soft、类别与seed保护、定位退化及GPU审计未触发原因 |
| [D041方向诊断](research/outputs/p3_direction_d041/README.md) | 固定曲线/尾部分析、缓存盘点及有限原最近邻溯源；无新候选 |
| [A–F冻结筛选设计](docs/P3_AF_SCREENING_PLAN.md) | D042设计快照；原NOT_RUN为授权前历史，D043已完成执行 |
| [A–F完整结果](research/outputs/course_p3_af_v1/README.md) | D043六类三seed clean/扰动、定位/拒判/成本全部完成，含独立核验与固定案例 |
| [A–F方向结论](research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) | A优先深入但尚不能替换AD-P；B/C/D/E/F的收益与代价分别判断 |
| [A–F复现与核验](docs/P3_AF_REPRODUCTION.md) | 环境、固定阶段、隔离重跑及已有产物保护；不覆盖旧冻结结果 |
| [保留的校准预算方案](docs/P3_CALIBRATION_BUDGET_PLAN.md) | 固定E-mean、50→203 threshold、额外normal预算；DEFERRED/NOT_RUN |
| [统一文献综述](research/outputs/literature_review/README.md) | 基础概念、十篇基础阅读卡与整体脉络 |
| [十二篇扩展分析](research/outputs/literature_review/extended_review.md) | 补充模型、失败证据、跨路线比较、通用插件已有重叠 |
| [主备方向与最小诊断](research/outputs/literature_review/direction_selection.md) | 选择理由、近邻区别、信息预算、强简单控制和停止条件；AD首个pilot已运行 |
| [CPU准备交接](research/outputs/spatial_cpu_prep/README.md) | 阶段缓存、七个固定控制、几何/指标/校准接口与合成检查 |
| [PR-Net重叠边界](research/outputs/literature_review/prnet_overlap.md) | 公开预览确认的重叠；本地未找到全文，按用户指示跳过精读 |
| [证据台账](research/outputs/literature_review/evidence_ledger.csv) | 主张类型、原文位置、适用范围与核验状态 |
| [来源与阅读范围](research/outputs/literature_review/source_manifest.json) | 作者、版本、首次公开时间、PDF SHA256、实际阅读页码 |
| [当前计划与任务沿革](TASKPLAN.md) | D042的A–F筛选，以及P1/P2与各轮P3执行记录 |
| [课程要求](docs/COURSE_REQUIREMENTS.md) | VisA、三个 Part、shot/seeds、指标与最终交付 |
| [当前决策](docs/DECISIONS.md) | 本次范围调整与保留规则 |

## 仓库结构

- `research/outputs/course_p1p2/`：课程P1/P2正式基线与报告素材；`research/course/`和`scripts/course/`为冻结协议与执行/评估代码。
- `research/outputs/course_p3_readout_v1/`、`course_p3_hotspot_v1/`、`course_p3_crossmodel_v1/`：三轮P3冻结代码来源、结果、案例、成本及核验回执。
- `research/outputs/p3_direction_d041/`：后续诊断与校准扩量设计证据，尚无新候选评分结果。
- `research/outputs/course_p3_af_v1/`：D043六方向完整表、条件区间、风险/成本图、24案例和全部来源/数值/视觉回执；raw grids/features/heads保留服务器runs目录。
- `research/outputs/literature_review/`：文献研究产物。
- `research/archive/20261021-before-course-review/`：旧决策、模型扩展、ReMP 检索与原计划，可恢复；不是当前执行入口。
- `research/outputs/p1_cpu_prep/`、`three_model_cpu_prep/`：已有准备回执，保留原路径以保证代码和哈希有效。
- `research/p1/`、`research/diagnostics/`、`scripts/p1/`、`scripts/diagnostics/`、`tests/`：已有准备与诊断代码，AD首个pilot已完成真实推理。
- `report/`、`research/outputs/writing_20261020/`：已有报告草稿及来源记录，保留原样；实验章节仍待完成。
- 本地 `data/`、`weights/`、`third_party/`、`papers_downloaded/`、`cache/`、`.venv/`：忽略提交的资产，未清除。

## 验证

```bash
python3 scripts/research/validate_course_review.py
python3 scripts/validate_research_audit.py  # 只校验已归档的旧审查资料
python3 scripts/diagnostics/preflight.py --preflight  # 只校验已有准备，不运行模型
```

P1/P2、三轮缓存P3及D043 A–F有限筛选均已完成；进一步A改进/组合尚未运行。上面的命令仅核验既有资料/接口，P3各轮复现与独立核验入口见对应结果目录。课程benchmark包含旧开发及旧reserved样本；身份记录和旧回执不变，不宣称独立Part3确认。
没有向 Overleaf 同步本轮文件，没有导出本地报告 PDF，没有提交 Canvas/arXiv。
历史建库脚本仅供追溯，现有仓库无需再次执行。禁止提交论文全文、课程 PDF、数据、权重和秘密。
