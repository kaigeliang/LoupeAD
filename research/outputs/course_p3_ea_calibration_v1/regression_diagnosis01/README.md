# EA203 退化归因：亮度漂移与正常高分尾部

本轮为独立的CPU诊断，保留[已封存EA203实验](../README.md)全部原字节及结论，不生成新候选或改阈值。15,462项融合分解与逐图计数检查通过，见[回执](receipt.json)。以下为 OUR_EXPERIMENT / VERIFIED 描述结果；后续修正有效性仍 UNKNOWN。

## candle：阈值下降与亮度漂移叠加

203-normal阈值相对50-normal在三个seed下降0.2554、0.4479、0.2336（对应fit IQR的0.304、0.541、0.230倍）。新增153张正常图仅1、1、2张超过旧阈值；与旧50各1张超阈值相比，新样本的尾部比例更低，解释了固定尾概率下阈值下降，而不是代码改变了rank规则。[阈值明细](threshold_shift.csv)完整保留六类。

同一批已用于开发的测试正常图，在bright_130下E_mean平均增加0.7176，其中AC贡献0.4111、AD贡献0.3064；shift增加0.2281，dim下降0.1805。两位专家都响应亮度，所以简单屏蔽单个专家尚无依据。[逐图分数漂移](paired_score_drift.csv)是配对干预描述，不用于拟合。

新增32次bright FP涉及24张不同原图（seed判断重复计数）；其中29次对应的clean图在EA203下仍正常。这32次分数变化中AC/AD平均贡献分别0.4539/0.4282。提高candle阈值虽能减少FP，也会影响同一分数区间内的异常；本轮没有用测试标签寻找最优阈值。

## fryum：新增正常样本的高分尾部提高阈值

三个seed阈值上升0.6186、0.7242、0.3700（fit IQR的0.553、0.717、0.401倍）。新增153张正常图分别18、16、13张超过旧阈值，而旧50各只有1张。203-normal每seed最高8项共24项，其中21项来自新增图，23项AC对融合分数贡献大于AD；涉及11张不同原图。高尾并非单一阈值图或单个seed造成。[正常尾部](normal_tail.csv)列出图像ID、组别、rank与专家贡献。

阈值提高使clean减少9次FP同时新增13次FN，bright减少11次FP同时新增17次FN。fryum正常图bright平均分数变化为−0.0449，其中AC−0.2650、AD+0.2201，不能用candle式“整体亮度抬分”解释。需要核对AC对正常外观的高响应，不应直接调低阈值恢复召回。

## capsules保护与不确定性

capsules三seed阈值均下降，四条件没有新增FP，新增TP分别14、17、15、14。其收益、candle新增误报、fryum减少误报/增加漏检均可由固定score跨越新旧阈值解释；[逐图翻转](decision_flips.csv)与已封存paired_images计数逐项一致。

对原50和新增153组分别有放回重采样、保持嵌套结构的2000次bootstrap中，candle/fryum/capsules各seed阈值差95%区间均跨0。观测阈值移动是真实的，但不能将其方向推广为稳定总体规律；区间条件于当前样本，未覆盖采集组或开发选择。

## 正常原图亮度核验

CPU读取1,518张fit/threshold正常原图，逐文件素材SHA一致，不读取测试图或mask。[统计回执](photometry_receipt.json)及[分组相关性](normal_photometry_summary.csv)保留所有六类结果。203-normal中，candle的平均亮度与E_mean Spearman为0.056/−0.115/−0.052，fryum为−0.074/−0.132/−0.108；高亮裁剪比例的相关性也弱，不能据此拟合有效的亮度减偏置。跨图亮度相关性弱并不否定同图增亮干预的显著分数漂移，二者回答不同问题。

## 下一步的可行方向

优先检验 **normal-only nuisance correction（正常数据干扰校正）**，而不是统一抬阈值或按类别回退。candle要减少亮度对正常分数的影响；fryum要识别AC正常外观高分是否能由可观测图像属性解释。若正常数据不支持稳定关系，就不把两种退化硬塞进同一个亮度校正。

[下一轮正常响应探针](next_normal_probe.json)目前 PROPOSED_NOT_RUN：固定六类原fit50，复用clean，补算dim/bright的配对分数，共600变换图、1200 encoder forward；同一DINO编码复用三seed。它只诊断/拟合正常响应，不能单凭探针证明保住召回。后续若有修正，先冻结规则，再用203-normal原rank196重校准，并同时对照EA50/EA203/AD50/AD203，完整复核四条件、capsules、全部类别及定位联合指标。

现有训练正常分数仅有clean，开发测试正常图的变换分数不能挪作normal-only拟合数据。本轮未启动GPU、未排队、未改变既有模型、分数、阈值或测试预测；没有新方案效果结论。

复现：运行 scripts/ea_calibration/diagnose_regressions.py；normal_photometry.py仅在服务器读取正常原图并校验素材哈希；analyze_photometry.py计算正常图属性相关性。原产物存在时脚本拒绝覆盖。
