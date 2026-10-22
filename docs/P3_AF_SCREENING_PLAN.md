# D042：回核课程目标，按A–F筛选鲁棒性与可靠决策方向

2026-10-22。用户要求A–F都尝试后再比较效果，并重新核对课程要求。本轮完成原件回核和筛选设计；**新增A–F实验尚未执行，未产生新候选结果，未运行GPU或训练。** 当前不再预定D为最终主线，也不将D041校准扩量作为唯一下一步。

## 1. 原件要求：如何判断Part 3的价值

来源为本地任务书 `AIAA3201_Project2_Few_Shot_Industrial_Visual_Anomaly_Detection_Spring2027.pdf`，SHA256 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`。本轮全文提取，并实际查看第2、4、5页渲染；不将课程启发写成论文机制证据。原PDF不提交Git。

| 原件位置 | 要求 | 本项目执行解释 |
|---|---|---|
| p.1 Overview | 系统应在illumination、viewpoint、background或product category变化时保持可靠 | 需要在固定模型/阈值下评价干扰敏感性、跨类别表现，不能只看clean AUROC |
| p.4 §5.3 | Part 3标题为“Robustness & Reliable Decisions”；识别具体失败并实现至少一项有依据的改进 | 改进可以针对小缺陷、误报、稳定性、效率或可靠决策；须有对应实证，不能只增加模块 |
| p.2 Completeness | 三个Part必做；主指标未提高时，要求受控消融和失败案例 | 不涨主指标不自动等于Part 3未完成；运行失败或无分析也不等于完成 |
| p.4 A–F | 六个建议方向；课程最低要求并非六项全做 | A–F全部有限尝试是本轮用户选择的研究范围，不伪称任务书强制 |
| p.5 §6.2 | image AUROC/AP/FPR、pixel AUROC/AP/AUPRO、shot/seed稳定性、效率与至少20个分类FP/FN | 鲁棒性、压缩或拒判收益不能替代这些必报指标；测试标签不能选部署阈值 |
| p.2 Dataset Scope | 高分项目建议全部12类，并研究跨对象域鲁棒性 | 目前仅完成六类；12类与跨域评价仍是后续覆盖缺口，不能由六类宏均值代替 |

D035–D040的Recall、AUROC增幅、逐类/seed保护和划分通过数是当时预设的**工程替换门槛**，不是任务书评分细则。原失败结论保持，不降低旧门槛或事后改名为成功。新的筛选逐方向报告目标收益与代价：仅某项鲁棒性/效率改善时只作相应有限结论；要推荐替换现有检测器，仍保留用户“控制误报、减少漏检”的目标。

此前优先D有直接动机：AC漏检中存在局部GT响应，且已有缓存能低成本验证。但计算方便和一个宿主的证据不足以将研究长期收窄到D；三轮读出/空间校正/融合也不等于A–F均已完成。

## 2. 共同比较框架

- 第一阶段覆盖六类 `candle/capsules/cashew/chewinggum/fryum/pipe_fryum`，AD K4 reference seeds17/29/43分别评价，不合并成12-reference ensemble。AC沿用冻结checkpoint。所有backbone冻结；只有C训练新轻量head。
- 各方向首先对原生AD同预算基线 `AD_B1` 比较，并保留 `AD_B2/AD_P/AC_P/E_mean` 作为相应强控制。不得只选择一个退化对照。方法改变地图时，原生整图top1%读出、平滑和评价定义保持可比较。
- 仍使用已有100个target-normal IDs，沿用D035主划分50 fit/50 threshold；阈值rank49、严格 `>`。所有改变评分的臂各自重新使用同一threshold IDs校准，不能沿用另一评分的数值阈值。相同normal预算不等于没有统计拟合。
- 不混入D041额外918正常图；其50→203实验保留为后续F/校准预算支线，单独报告253 normals/类的预算差异。先覆盖六个方向，避免继续仅扩D。
- 当前960张图已经暴露，是development，不重新切分包装为盲测。所有臂定义、数据ID、synthetic生成、扰动、训练停止和指标先写入新版本执行协议，再导出分数，最后统一评价；旧代码/结果/报告不覆写。
- 每方向只运行下表的固定小矩阵，不因测试结果增加参数、换类别模型或寻找最优阈值。若出现源码/数值错误，只能有记录地修复并重跑受影响阶段，不把实现错误当科学负结果。

## 3. A–F最小矩阵

以下均为待实现设计，不声称已由文献证明有效。执行时冻结精确代码和全部随机种子；如数据或接口前置不满足，记录具体阻塞，不能跳过后宣称六方向完成。

| 方向与问题 | 固定主候选 | 必要控制 | 主要看什么 | 当前状态 |
|---|---|---|---|---|
| A Multi-Scale Features：细划痕是否受粗网格限制 | DINO 448+672两个尺度，reference与query两侧都提取，各自检索后对齐地图、按正常fit尺度等权融合 | 原448；单独672；原448地图的同分辨率插值控制。统一物理平滑尺度，额外算力/显存单列 | 原始GT小区域命中/覆盖、pixel AP/AUPRO@.05、正常FP及clean/扰动代价 | `PLANNED_NOT_RUN`；旧AnyUp query-only不能代替本实验 |
| B Background Suppression：背景bank patch是否导致不稳检索 | 将原AD的normal-only PCA mask应用于每个reference旋转视图，过滤bank背景；query保持原mask | 原bank；PCA前景向外膨胀1 token再过滤的保守控制。PCA阈值沿用10，不据GT调mask | FP、normal扰动flip、保留bank比例、小缺陷GT/mask覆盖及FN损失 | `PLANNED_NOT_RUN`；旧逐位置median/IQR校正不是本方法 |
| C Synthetic Defects：轻量head是否能学到可迁移缺陷线索 | 仅用每seed的K4正常reference制作CutPaste和细条scar两个家族，各训练同结构patch MLP，冻结DINO | 原AD；两个家族分别报告；一个固定打乱synthetic标签的head控制训练/参数本身的贡献。通过50-fit标准化后与AD等权组合，另报head单独结果 | real缺陷召回/定位、正常FP、跨家族转移、三seed方差与新增训练成本 | `PLANNED_NOT_RUN`；不使用真实异常训练或选checkpoint |
| D Prompt & Feature Fusion：两专家能否互补且抗干扰 | 固定复用D040的E-mean、E-max、E-soft公式和参数，不重新寻找权重 | 同一AC、AD单专家；保留原clean结果与旧主候选失败判定 | 固定clean阈值下光照/平移敏感性、逐类/seed FP/FN、联合定位与双backbone成本 | clean `DONE_D040`；统一鲁棒性 `PLANNED_NOT_RUN` |
| E Memory & Efficiency：能否减bank并保留有效检索 | 每类每seed从同一K4旋转bank中做50% k-center coreset，维持原特征/距离定义 | 完整bank；固定随机50% bank；25% k-center作为预定压缩强度控制，不扩K/normal池 | bank字节/数量、选择成本、检索及端到端时间/峰值显存、clean与扰动精度损失 | `PLANNED_NOT_RUN`；旧K曲线只算基线分析 |
| F Selective Prediction：能否将不可靠自动决策交给复核 | 在固定AD分数上构造OK/UNCERTAIN/NG；中心为normal-only阈值tau，区间tau±delta×正常fit-IQR，delta固定0/0.25/0.5/1 | delta=0原自动判断；同样固定规则在E-mean上作控制，不按类别或测试结果选择delta | risk–coverage、自动OK漏检、自动NG误报、正常/异常各自拒判率、复核负担 | `PLANNED_NOT_RUN`；原分数校准不能算已做完整拒判 |

C的执行边界：每seed按固定reference ID顺序3张用于head训练、1张用于synthetic validation，全部四张仍是原AD reference；明确只有四个原始来源，合成变体不算独立图片。MLP固定384→64→1（ReLU），Adam lr=1e−3、最多200更新、batch128；每20更新评价一次固定synthetic validation，按最小validation BCE选checkpoint，训练seed20261022。变体数、贴片大小/位置分布、可见性/背景规则、label shuffle及RGB/特征缓存须在forward前补成执行协议，不参考真实测试缺陷来选生成器。两家族结果全部保留。训练数据不得偷偷扩到2261张AE normal池。

F的tau来自同一50 threshold normals，IQR只用50 fit normals；尺度退化必须停止该class/arm，不能epsilon放大。FPR目标沿用normal-only校准，实测不保证恰好5%。风险曲线使用测试标签评价，但不据其挑部署delta。UNCERTAIN不能算TP；同时报告FN_OK/N_anomaly、FP_NG/N_normal、accepted error/accepted count、整体/分组coverage和uncertain数量。拒绝全部图的零风险不构成收益；80%/90% coverage作为展示参照线，只展示预定delta可达到的点，不通过测试标签反求部署阈值。

## 4. 鲁棒性评价：固定clean阈值，保留检测能力

### Clean主矩阵

六类全960图、全部三个reference seeds，image与pixel指标分列；normal FPR/FP、anomaly Recall/FN、worst-class、seed SD及paired变化必须齐全。像素主表保留448可比轨，同时按原始GT component做分组与覆盖，不能忽略448消失的364个原始区域。A另报672计算/存储成本，不把不同像素网格的分数直接混算。

### 固定合成扰动矩阵

全部方法共享同一组图像和变换，normal与anomaly都评价，防止仅靠压低分数赢得低误报。首轮固定：clean、brightness×0.7、brightness×1.3、448坐标平移(+12,−8)。不做扰动后再校准；变换作用于原448 RGB，再进入各方法的尺度处理，integer shift使用同一reflect101规则，GT按同方向平移且填0。被裁切的GT像素/组件单列，不能把不可见缺陷计成模型恢复。映射、图像与GT对齐必须先用几何检查验证。

主要报告：相对clean的FP/FN增加、clean正确→错误flip、score/阈值margin变化、AUROC/AP与像素指标退化、逐类最差退化。平移只是已测位置变化，不称真实viewpoint泛化；亮度乘法不称自然光照域泛化。

这轮覆盖光照和平移，**没有直接完成自然背景变化、真实视角变化或未见产品域评价**。B的背景过滤、D的模型融合都不能凭方法名称替代这些实验。若增加背景扰动，必须另行预定不使用GT选区域的生成规则、泄漏/可见性审计与匹配控制，不按结果追加有利的扰动。

### 类别与成本

全局固定规则，逐类/seed报告，不挑类别赢家。六类间的差异是已有类别表现，不能称未见类别泛化。完成六方向有限矩阵后，再根据性能—鲁棒性—成本结果决定深入方向及12类评价；其余六类须先补基线、normal预算和数据审计，不能直接把新类当已经完成的独立确认。

## 5. 评价结论与停止规则

不以一个AUROC数值给六类方向统一打成败，也不以某一个FPR下降宣布改进：

- A：检验小缺陷定位是否改善，并披露新增FP、FN及双尺度代价。
- B：检验正常扰动误报是否更稳定，并核对真实异常响应/定位是否被删。
- C：检验synthetic到real的转移是否超过原AD及打乱标签控制；合成validation成绩本身不算real收益。
- D：保留原clean排序收益和未过工程门槛的事实，检验同一冻结规则在扰动下如何变化。
- E：用准确率—内存—延迟Pareto比较；50%压缩后性能持平可构成效率收益，但不能称召回提升。计入coreset构建成本和临时峰值。
- F：用风险—覆盖率—人工复核负担比较；相同coverage下风险更低才支持可靠决策收益，少自动处理图片本身不算检测增强。

统一表同时披露clean、扰动、worst-class、seed SD、normal预算、训练数据/更新、GPU和存储成本。测试侧配对bootstrap共享图像索引，seed不当独立图像扩样；所有不确定性条件于已冻结参数及已暴露开发集。出现收益、代价、负结果或数值阻塞均明确记录。方向性有限收益与推荐替换当前系统是不同结论。

每方向完成固定矩阵即停止；先完成A–F覆盖，再选择深入主线，不追加某个方向的无上限搜索。新输出使用 `research/outputs/course_p3_af_v1/` 与独立运行目录，当前尚未创建结果包。旧D027、D035、D037、D040及D041原件保持。

## 6. 执行顺序与当前进度

| 步骤 | 工作 | 当前状态 |
|---|---|---|
| R0 | 原件全文、SHA与p.2/4/5实际视觉回核；区分课程目标和工程门槛 | `DONE` |
| R1 | A–F方向、共同对照、鲁棒性评价与预算边界 | `DONE_DESIGN`；本文件 |
| R2 | 各臂精确协议、数据/缓存/geometry审计、CPU实现与必要数值检查 | `NOT_RUN` |
| R3 | 优先用缓存完成E/F，以及B参考背景过滤；不以这些方向的效果作为A/C的前置 | `NOT_RUN` |
| R4 | A双尺度及C synthetic head；共享DINO提取与所有方向固定扰动推理 | `NOT_RUN` |
| R5 | A–F同条件完整指标、案例与成本；比较后决定深入方向 | `NOT_RUN` |

下一步从R2开始。GPU使用和C的轻量head属于本轮A–F的实际计算需求，执行前按实时设备占用安排；不涉及foundation重训练、下载更多模型或自动发布/课程提交。本文为设计与状态记录，没有以现成pilot或旧融合分数填充未跑方向的结果。
