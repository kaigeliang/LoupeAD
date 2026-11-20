# SPACE重实现与残差一致性小试

2026-11-04，AB-009。**COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**。SPACE论文重实现、四臂短程小试及独立数值审计完成；RTC未达到减少误报且不增加漏检的目标，58/144门失败。SPACE论文标准性能尚未复现。A实现执行与AI审图，B独立审查关键实现、协议和数值。

**后续决策：USER_STOPPED。** 用户2026-11-04明确放弃SPACE路线；取消下文此前拟议的统一RGB基线对照、EfficientAD机制补测及SPACE续训。已有实现、实验、负结果和回执原样保留；下文NOT_RUN方案仅为历史记录，不是执行队列。当前回到[AnomalyDINO鲁棒性诊断](../acquisition_state_v1/baseline_diagnosis.md)。

## AnomalyDINO基线鲁棒性复核（后续CPU分析）

用户明确先对比AnomalyDINO，EfficientAD/无SPACE改动的机制对照随后考虑。本次A直接对齐两轮已封存预测，0模型/训练/原图或GT解码；不是新实验，也未委派新的B审查。上一轮四臂都含SPACE，确实未回答“SPACE比课程基线是否更鲁棒”，应先补这一层资格判断。以下是既有两套输入协议的**同来源描述性审计**，不是严格相同扰动输入的性能排名。

[机器汇总](baseline_comparison/summary.json)与[全部896个源×条件配对](baseline_comparison/paired.csv)已保存；128来源（64正常/64异常）、40张cal和8张seed0参考的原文件SHA对齐，共享父cohort哈希一致。AnomalyDINO使用AB-008的official臂，未拿四旋转或共享状态候选充当官方基线。旧预测/阈值/评价不变。

| 检查 | AnomalyDINO官方受控复现 | 当前SPACE重实现 |
|---|---:|---:|
| clean FP / FN（各64来源） | 1 / 19 | 24 / 27 |
| 六扰动总FP / FN（各384判断） | 11 / 95 | 215 / 121 |
| 相对各自clean新增FP / FN | 9 / 8 | 85 / 11 |
| 六扰动修正原FP / 恢复原FN | 4 / 27 | 14 / 52 |
| 至少一次新增误报的正常源 | 8 | 23 |
| 至少一次新增漏检的异常源 | 5 | 7 |
| 任一条件出错的正常源 / 异常源 | 9 / 24 | 47 / 34 |

新增错误按同源clean正确→扰动后错误统计；各自clean正确池不同，AnomalyDINO为63正常/45异常，SPACE为40正常/37异常，所以新增次数不单独当公平风险率比较。SPACE在部分扰动下FN下降，并不自动是鲁棒：同条件正常FP大涨，更多图被报异常也能让FN下降。原始异常分数跨方法量纲不同，不直接比其数值大小，也不强设同一数值阈值。

再固定两者clean均正确的交集：**39正常+30异常来源**，六扰动共234正常/180异常判断。该集合只作事后诊断，不重新标成独立确认，不替代完整128图评价。

| 条件 | AnomalyDINO新增FP / FN | SPACE新增FP / FN |
|---|---:|---:|
| dim | 0 / 0 | 4 / 1 |
| bright | 0 / 0 | 13 / 0 |
| +12° | 0 / 3 | 13 / 3 |
| −12° | 1 / 2 | 17 / 0 |
| blur | 2 / 1 | 13 / 0 |
| combined | 0 / 2 | 19 / 0 |
| 合计 | 3 / 8 | 79 / 4 |

因此现有缓存没有支持SPACE整体鲁棒性增强。共同原图成功子集有少4次FN的局部取舍，但增加76次FP，不能只突出漏检收益；SPACE原图的基础误报也明显偏高。该结论只约束当前重实现和历史小试，不证明论文SPACE无效，不把工程审核PASS当作标准性能复现PASS。

### 当前无法作严格归因的设定差异

1. AnomalyDINO保持长宽比、短边448并按patch裁边；SPACE为256×256双线性resize。模型各自保留默认预处理本身可接受，问题是本轮在两种不同网格上**分别施加扰动**。同为sigma1，代表的相对图像尺度不同；方形拉伸前后旋转也不等价，不能以相同角度/参数名认定相同拍摄变化。
2. DINO扰动在float32 prepared RGB上计算；SPACE gamma先round为uint8，blur/rotation也在uint8上计算。数值精度和插值顺序进一步不同。尚未量化这些差异能解释多少错误，不把它们直接认定为低分根因。
3. SPACE有K4目标训练、额外8张正常地图归一化和10k短程训练；AnomalyDINO固定特征检索，不进行同类目标训练。两者使用同40 cal及同8参考身份，但模型、正常数据用途和图像汇总不同，不能由该比较隔离SCL/FE/FM机制贡献。

后续严格比较的执行原则已明确，但**尚未运行**：以同一批原始RGB为来源，先在共同图像坐标生成并保存一次扰动，再分别调用原AnomalyDINO与SPACE预处理；共享源、参考、cal和扰动像素，保留各自原读出与clean校准规则，检查clean输入/分数回归，禁止按扰动测试调阈值。先评现有SPACE权重对AnomalyDINO的clean、总错误、新增错误及共同clean成功集；需要重训基线时另行固定正常训练/收敛资格，不把扩训后的结果回写当前10k负结果。EfficientAD/去SPACE改动的机制对照在该实际基线资格之后，当前RTC固定版本继续停止。

复核命令：`python3 scripts/space_rtc/compare_baseline.py --repo . --out <new-directory>`。程序核验两个预测封存、原图身份及完整配对；与DINO旧896行评价逐值核对，与SPACE旧分类别指标核对，并检查每组clean×条件数＋新增−恢复＝总错误。它不导入模型、解码图片或重新计算GT。本段与新增baseline_comparison文件属于原bb5576b完成回执之后的补充；原a_closeout.json及其历史README哈希原样保留。

## 本轮结果与决定

以下单元格为 **误报FP / 漏检FN**；clean各64正常、64异常，六扰动各384次正常/异常判断，来源仍各64张，不能把重复条件当独立样本。每类每臂阈值只由20张clean正常cal固定。

| 方法 | clean FP/FN | 六扰动 FP/FN | 任一条件误报的正常源/64 | 任一条件漏检的异常源/64 |
|---|---:|---:|---:|---:|
| SPACE论文重实现 | 24 / 27 | 215 / 121 | 47 | 34 |
| 相同增强一致性 | 15 / 26 | 163 / 122 | 39 | 33 |
| 普通同视图增强蒸馏（相同门控） | 23 / 25 | 241 / 81 | 64 | 33 |
| RTC残差一致性 | 16 / 28 | 161 / 141 | 41 | 33 |

相对SPACE，RTC六扰动少54次FP，却多20次FN；相对同增强仅少2次FP，却多19次FN，clean还多1次FP、2次FN。因此停止此固定配方，不扫参、不重调阈值或挑选有利条件，也不自动扩大实验。

![每条件误报与漏检](evaluation/fp_fn_conditions.png)

| 条件 | SPACE | 同增强 | 同门控增强蒸馏 | RTC |
|---|---:|---:|---:|---:|
| dim | 25 / 25 | 21 / 22 | 23 / 23 | 19 / 24 |
| bright | 38 / 23 | 24 / 21 | 34 / 17 | 25 / 23 |
| +12° | 30 / 21 | 19 / 27 | 25 / 20 | 17 / 27 |
| −12° | 41 / 18 | 30 / 22 | 34 / 21 | 32 / 27 |
| blur | 38 / 23 | 32 / 18 | 64 / 0 | 32 / 24 |
| combined | 43 / 11 | 37 / 12 | 61 / 0 | 36 / 16 |

aug_kd在blur下64张正常图全部报警，零FN不能当作缺陷辨别成功。分支对照同样没有建立RTC优势：仅结构支的六扰动FP/FN为SPACE141/146、same_aug131/116、aug_kd92/177、RTC103/164。该分支表是冻结辅助评价，不用于另选新方法。

源级分层配对bootstrap（2000次，六条件随同一源整体抽样）下，RTC对same_aug的FPR差−0.52pp，95%区间[−3.12,+1.82]pp；FNR差+4.95pp，区间[+1.56,+8.59]pp。区间仅条件于本次训练seed与cal，不覆盖训练/参考选择不确定性。[全部分类别指标、144门与区间](evaluation/summary.json)。

## 机制、缺陷支持与正常热点

残差变化确有减小：正常图dim/bright/blur的平均residual-delta MSE，同增强为0.04626/0.05296/0.82094，RTC为0.03521/0.04208/0.35674；异常图blur也从0.86601降到0.38207。这表明“残差稳定”会同时作用于正常和异常，尚未建立对缺陷证据的选择性保护；不是对每个错误的完整因果分解。

六扰动相对same_aug，RTC消除12次正常FP、另增10次FP；救回6次报警、另增25次FN，其中19次丢失了对照原有的GT内超阈值证据。全部七条件对same_aug的8次救回仅1次GT支持、7次无GT支持；对SPACE为21救回/15GT支持/6无GT支持，对aug_kd为6/4/2。[全部变化及GT峰值](evaluation/changes.json)保留每项比较，GT支持仅表示固定256栅格标注内超过各臂阈值，不代表完整定位质量。

A实际查看13页、51显示行（去重复44个对照×源×条件变化案例），包括全部15次NO_GT救回比较及16行正常图变化示例；不是对全3584张预测逐图目视。完整无GT集合涉及9张异常来源、11种源×条件。目视峰值分成6次产品非GT表面、3次产品近GT、6次产品轮廓混合；没有确认纯外背景峰的救回，但不能据此排除背景贡献或把这些救回当作真实缺陷恢复。

| 无GT支持来源 | 条件与对照 | A目视热点 |
|---|---|---|
| capsules/006 | +12°；SPACE、aug_kd | 另一颗胶囊表面 |
| capsules/028 | clean；SPACE、same_aug | 另一颗胶囊表面 |
| capsules/012 | clean、dim；same_aug | clean靠近GT，dim在另一颗胶囊 |
| cashew/089 | bright；SPACE | 左下产品轮廓混合 |
| cashew/061 | dim：SPACE、aug_kd；bright：SPACE、same_aug | dim靠近微小GT但GT内未过阈值；bright在内凹轮廓 |
| cashew/018 | combined；SPACE | 左上轮廓，未由标注缺损处支撑 |
| cashew/063 | +12°；same_aug | 右上表面，远离微小GT |
| cashew/085 | bright；same_aug | 下方轮廓，未由裂纹GT支撑 |
| cashew/092 | combined；same_aug | 左上轮廓，远离长条GT |

[AI审图回执与逐例页码](evaluation/visual_review.json)；[无GT救回图册起点](evaluation/visuals/cases_01.png)；[同增强对照的真实GT响应丢失示例](evaluation/visuals_same_aug/cases_03.png)；[正常图新增/消除误报示例](evaluation/visuals_same_aug/cases_04.png)。各图册选择清单保存于对应目录selection.json，渲染状态与后来的AI目视回执分开；未冒称人工标注或B视觉复核。

A封存后几何检查发现：448个异常源×条件无空GT；正常FP最大值落在旋转新增无效填充区域的次数为SPACE1、same_aug1、aug_kd7、RTC1。其余峰有效不等于感受野不接触边界，不能把全部误报归因于旋转填充。[几何诊断](evaluation/visibility_diagnostic.json)不改变冻结判定。

## 基线资格与结论边界

这轮基线本身尚不足以支持“改善成熟SPACE”的结论。SPACE重实现clean在capsules误报20/32、cashew漏检24/32；辅助描述的clean image AUROC分别0.7676/0.6270，远未建立标准性能复现。K4、10k步、未确认的EMA/FE语义、校准正常尾部代表性及论文协议差异均待进一步区分；本轮不能断言某一项就是低分原因。cal上的q95也不保证query或扰动后的5%误报率。

因此已完成的是**可核查实现与受控短程试验**，未完成的是**论文标准协议性能复现**。RTC固定配方在本试验失败；这既不证明SPACE论文方法无效，也不否定所有残差一致性变体。若继续此研究，优先补齐基线实现/训练/校准资格，而非据当前少FP就扩大RTC；当前没有启动该后续工作。

## 核验、成本与归档

- A14项CPU检查、32步真实GPU smoke通过；B预审361项独立CPU检查通过。真实结果审计92044检查、469768635数值通过：3584预测、160cal地图、64normalization地图、3902输入文件末尾重hash，独立复算144门及NO_GO。[B回执](audit/receipt.json)及[训练历史核验](audit/training_review.json)。
- B未导入producer实现，独立FP64地图最大差1.4169e−7；保存分数与严格报警逐值一致。训练历史依赖冻结源码、日志、optimizer终点及fork首步一致，未逐步重训；drift只核保存标量代数，不冒称重算未保存的特征。
- A6000单卡，50k实际优化步（80k独立臂等价），训练5974.24秒；正式pipeline6356.98秒，其中预测阶段325.98秒包含加载/校准/缓存I/O，非纯模型延迟。峰值allocated约1.11GiB。所有臂部署路径相同，没有测得独立推理加速结论。32步smoke另外列于[gpu_smoke_receipts.json](gpu_smoke_receipts.json)。
- [pipeline完成回执](pipeline_status.json)、[执行合同](contract.json)、[预测封存](prediction_seal.json)、[全部逐图预测无损gzip](predictions.json.gz)、[成本与辅助AUROC](evaluation/presentation_receipt.json)、[校准与GPU释放快照](closure.json)均保留。解压predictions的SHA必须等于seal中predictions.json；大权重与原始地图保持远端原路径。
- A技术验收完成，科学NO_GO；不合并dev/main、不改课程报告。仅任务分支research/space-rtc及[draft PR49](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/49)，仍依赖PR48。

## 复现资格

这是 **SPACE论文重实现的短程few-shot适配**，不是作者代码复现或论文98.5% VisA分数复现。有界搜索尚未找到可核验作者实现。结构、loss、5000步预热和评分依据[SPACE arXiv v1](https://arxiv.org/html/2411.05822v1) §§3.1–3.3、4.2、Appendix A、Algorithm A；基础PDN/AE与教师权重来自明确标注unofficial的[EfficientAD](https://github.com/nelson1425/EfficientAD/tree/fcab5146f84ae17597044ad5ddf1656ccf805401)，Apache-2.0。

出版版核对：已取得WACV主文和补充PDF，目视核验主文pp3–4 Figure3/Eq1–18及补充p1 Algorithm A/训练细节，未发现影响本次冻结实现的实质差异；弱项下标矛盾与学生EMA语义缺口仍存在。SHA及范围见[核对回执](publication_check.json)，不声称全文逐字一致。

上游[预训练脚本](https://github.com/nelson1425/EfficientAD/blob/fcab5146f84ae17597044ad5ddf1656ccf805401/pretraining.py)配置Wide-ResNet101-2的ImageNet1K_V1权重及ImageNet训练集。我们仅复用公开PDN教师，没有重训教师或独立核验其原始预训练数据；“normal-only”仅指本轮目标数据训练。

原始论文训练70k（MVTec AD）、120k（LOCO），VisA步数未明确；本轮10k且每类只用4张训练图，不能与作者标准训练数值直接比较。课程Part2 AnomalyDINO基线仍独立保留。

## 冻结实现选择

- PDN-M教师和学生均384通道、56²输出；RGB直接resize256²，ImageNet输入mean/std。教师统计只来自K4。
- FE在第三方AE的encoder末端kernel8瓶颈由64改256，decoder首层输入相应改256，输出仍384。该层解释基于基础代码，不是作者确认的完整层表。FM三层384→384、3×3、padding1，前两层ReLU，最后residual加输入。FE会收到FM误差梯度，student不接收逻辑支路梯度。
- criterion为逐C×H×W EMA .999。首步用全位置KD、随后使用上一时刻criterion，末尾更新。weak loss按正文Eq5的D_ow，区别于Algorithm A第24行D_os；空选集返回有梯度路径的零。所有选择性损失（含FM的top1%误差）均取选中元素均值：这是依据Algorithm A与上游hard mining作的分母解释，正文期望记号本身未唯一规定FM分母。该选择从冻结源码起即如此，没有因结果调整。
- 学生权重EMA论文语义不全：本实现online学生训练，shadow=.999用于FM输入及最终两支评分；不把权重EMA与criterion EMA混淆。这项属于IMPLEMENTATION_CHOICE。
- 所有臂用相同弱平移±3px、H/V独立50%翻转再RandAugment N4/M10、逻辑支ColorJitter(.2,.2,.2)。原SPACE不额外逆变换特征。Adam lr1e-4固定、学生decay1e-5、FE/FM1e-6，batch1，FP32；学习率/调度是披露的补充选择。
- structural/logical各用独立正常验证图地图q90/q99.5线性归一化，继承EfficientAD的0.1倍率；不裁剪负值，等权融合、pad4再双线性到256²、max评分。各臂20正常cal线性q95、严格>报警，跨条件固定。

## 四臂与样本

| 臂 | 原SPACE目标 | 额外同一正常拍摄视图目标 |
|---|---|---|
| space | 保留 | 无 |
| same_aug | 保留 | 学生匹配stopgrad(S_clean) |
| aug_kd | 保留 | 学生匹配T_aug，普通同视图蒸馏 |
| rtc | 保留 | 学生匹配stopgrad(S_clean)+T_aug−T_clean |

后三臂相同额外门控政策 `(T_clean−S_aug)^2 < criterion`、系数1、5000步后启用；实际mask随模型变化，不宣称mask值完全相同。aug_kd是**同门控普通蒸馏对照**，没有同时测无门控KD；结论仅针对这个受控比较。前三种额外目标不改变原SCL、逻辑结构或推理路径。新增视图按global_step%3循环gamma1.10/.90/blur sigma.65（5000步首个是blur），未加旋转训练或额外几何对齐；旋转作为泛化检查。

两类capsules/cashew、seed0。每类4张正常用于权重/teacher统计/criterion训练；8张独立历史正常reference（旧seed1/2）仅拟合地图分位数；20张clean正常仅定报警阈值；32正常+32异常query。四种用途互斥，全部来源身份/字节hash冻结。这是 **K4训练+8地图归一化+20阈值校准**，不是总计只看4张正常图。128 query全部已有历史暴露，不是独立确认。

测试七条件：clean、gamma1.18、gamma.85、±12°、sigma1 blur、gamma1.18→blur1→+12°。在SPACE resize256后施加，不与之前DINO448扰动结果混为同一输入协议。所有正常图及所有条件完整配对。GT只在预测/阈值封存后用于定位/救回归类，不选模型。

## 预算、门槛和停止

每类每臂总10k步，5000共同预热checkpoint含optimizer/criterion/shadow；实际50k训练步，等价80k独立执行步。固定末步、没有中途test选优。smoke最多32步，不作为正式训练。总上限6 GPU小时/24GiB，出现非有限值、输入隔离、公式/回读失败停止；不得自动扩参数或更换增强。

主要判据：RTC相对每个对照，六扰动汇总FP严格减少、FN不增加；clean FP/FN不增加；各类别×条件FP/FN不增加（总144门）；另外逐源worst-case和新增错误不得被汇总隐藏。输出每类/每条件、结构支/总图、源级配对bootstrap。若只胜原SPACE而不胜同增强/KD，不支持残差目标增益；降低FP却增加FN，固定配方NO_GO。源数量小、单seed、训练预算短，任何正向发现只算开发小试证据。

预测封存后列出所有救回/新FN/新FP/消除FP。救回以GT内是否有超阈值证据及max是否落GT区分；无GT支持不称真实缺陷救回。空间背景与正常产品表面的区分需图像复核，不把所有GT外自动叫背景。

## 复现入口与资产

代码：`scripts/space_rtc/{model,run,check}.py`。远端根 `/data/disk1/home/kgliang033/runs/space_rtc_v1_20261104`，预检与正式attempt分目录，冻结运行代码不可就地改。教师sha256 `a66e1513cbc252e7907531ef4536155e338a48e8edf3a5e6a66498f661414b9c`，common.py sha256 `0c40d52b7999cfca890ad42dc8171ed538f37c7e1d0f4b669db834ee5232fee8`。所有训练权重、原图和大地图缓存只在远端保留，不进入Git。

正式attempt01已完成，启动时supervisor PID1718847现已退出；冻结源码a5b3525、contract9051c021未改变。原SPACE阅读文档作为历史设计保留，本页是这轮执行/结果唯一入口。

正式运行完整manifest已归档到[manifest.json](manifest.json)，与[contract](contract.json)哈希一致。B结果审计器另存`scripts/space_rtc/audit.py`，不参与训练；A已复核，合成210检查通过，真实结果审核已PASS（见上方审计回执）。源级训练历史只能由冻结代码、日志、共同warmup与optimizer步数支持，不冒称独立逐步重训。

以下是服务器上未来重放同一冻结版本的命令示例，本轮未重复执行。输出目录必须是新目录，旧checkpoint和证据不得覆盖。需要同一合法数据副本、已固定的教师资产和环境；不会借用任何query图训练。

```bash
set -e
SPACE_SOURCE=/data/disk1/home/kgliang033/runs/space_rtc_v1_20261104/attempt01
SPACE_REPLAY=/data/disk1/home/kgliang033/runs/space_rtc_v1_replay
SPACE_PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
mkdir "$SPACE_REPLAY"
cp -R "$SPACE_SOURCE/source" "$SPACE_REPLAY/source"
"$SPACE_PY" "$SPACE_REPLAY/source/run.py" prepare --out "$SPACE_REPLAY" \
  --assets /data/disk1/home/kgliang033/runs/space_rtc_v1_20261104/assets/pinned \
  --data /data/disk1/home/kgliang033/projects/aiaa3201/data/visa_course/raw \
  --cohort /data/disk1/home/kgliang033/runs/bnm_pilot_v1_20261102/cohort.json
cp "$SPACE_SOURCE/protocol.json" "$SPACE_SOURCE/contract.json" "$SPACE_REPLAY/"
CUDA_VISIBLE_DEVICES=0 "$SPACE_PY" "$SPACE_REPLAY/source/launch.py" --out "$SPACE_REPLAY"
```

原始父cohort必须保持，重建manifest若不等于冻结哈希，launcher会拒绝。原卡忙碌时按仓库共享GPU规则重新检查，不把上述卡号当独占预留。独立审计与报告图均为封存后的CPU步骤，不改变训练或阈值。后处理入口为scripts/space_rtc/{audit,report,visibility,visualize}.py；visualize可用--control same_aug输出独立的补充图册，新输出目录不得覆盖原图册。
