# 冻结局部增量模型：真实检测补评

状态COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE，冻结7fdd4d5；B独立实数复核PASS。用户明确授权在[原代理门停止](../local_increment_v1/README.md)后，用已冻结模型评价真实正常/异常图，不重新训练或调参。旧PROXY_COLLAPSE_STOP及原回执保持原字节；本轮为独立命名的诊断性推理，不把旧门改判PASS。

## 真实检测结果

**未达到减少漏检且不增加正常误报的目标；主候选还弱于同读出的普通增强。** 这是真实正常/异常图的检测结果，不是代理能量比推断。保持预设主候选protected_max，未事后换成较好的top1%。全部64张正常query与64张异常query完成七条件评价；“全部正常”指本轮冻结cohort，不是VisA全部正常测试图。

以下均为FP/FN次数，越低越好。clean分母各64，六扰动合计分母各384；同源多条件有相关性。源worst为七条件至少一次出错的来源数，分母各64。

| 预设臂 | clean FP/FN | 六扰动 FP/FN | 相对自身clean新增FP/FN | 源worst FP/FN |
|---|---:|---:|---:|---:|
| official | 1/19 | 11/95 | 9/8 | 9/24 |
| raw_max | 7/14 | 46/89 | 19/22 | 18/25 |
| raw_two_layer | 1/16 | 17/87 | 15/15 | 12/23 |
| rotation_map_mean | 3/15 | 17/86 | 5/8 | 6/20 |
| rotation_score_mean | 3/15 | 15/99 | 3/16 | 5/24 |
| ordinary_top | 2/9 | 22/54 | 12/9 | 11/13 |
| ordinary_max | 4/10 | 36/64 | 18/13 | 18/16 |
| protected_top | 1/8 | 24/54 | 19/19 | 12/17 |
| protected_max | 5/13 | 36/82 | 17/17 | 17/22 |
| shuffled_top | 1/12 | 8/77 | 4/22 | 3/21 |
| shuffled_max | 5/21 | 27/132 | 13/26 | 13/33 |
| synthetic_top | 3/7 | 31/38 | 21/6 | 17/10 |
| synthetic_max | 7/9 | 58/56 | 25/10 | 24/14 |

主候选相对官方净少13次漏检、却多25次误报；对ordinary_max同为36次误报、多18次漏检；对raw_two_layer少5次漏检、多19次误报。主候选clean也由官方1FP升至5FP。所有七条件的正常源worst由官方9/64升至17/64。

次要protected_top相对官方有较大的漏检下降（95→54），但误报11→24；同读出ordinary_top同样54FN且只有22FP。clean上的1/8比官方1/19好，但不能覆盖扰动代价，也不能据此把次要输出改成主候选。

错配增量对照shuffled_top的六扰动8FP/77FN也比官方11/95低，这一探索性阳性保留在全表；它反而提示不能把适配收益专属于正确配对的增量保护机制。该臂不是预设主候选，未据此重选模型或宣称独立确认。

### 不是只看净差

| 六扰动，候选相对对照 | 救回FN | 新增FN | 新增FP | 消除FP | GT支持救回/损失 | 非GT救回 |
|---|---:|---:|---:|---:|---:|---:|
| protected_top vs ordinary_top | 12 | 12 | 11 | 9 | 12/12 | 0 |
| protected_max vs official | 37 | 24 | 33 | 8 | 31/24 | 6 |
| protected_max vs raw_two_layer | 30 | 25 | 28 | 9 | 26/25 | 4 |
| protected_max vs ordinary_max | 7 | 25 | 12 | 12 | 7/23 | 0 |

protected_max对official的24次新增FN，原报警均有GT格支持；对ordinary_max新增25FN中23有原GT支持。对ordinary_max虽消除12次误报，也新增12次，不能把相同FP总数写成“没有新增误报”。

源分层配对bootstrap2000次：protected_max减official的FP差95%区间[6,46]、FN差[-39,11.025]；对ordinary_max分别[-12,11]、[0,38]。这是小规模已曝光来源的描述性区间，不证明一般化或等效性。全部96项预设对照子门中38项失败，原正式判定NO_GO_FIXED_RECIPE。

### 鲁棒性与类别拆分

在两方法clean共同正确的58正常+42异常来源上，protected_max对official的六扰动错误为17FP/7FN对8FP/8FN；即使控制原图检测难度，仍以更多正常误报换来很小漏检差。与ordinary_max共同正确的58正常+49异常来源上是17FP/15FN对17FP/8FN。详见[描述性缓存分析](analysis/descriptive_analysis.json)，仅后验解释，不用于改阈值或选模型。

| 六扰动 | capsules FP/FN | cashew FP/FN |
|---|---:|---:|
| official | 8/34 | 3/61 |
| ordinary_max | 20/11 | 16/53 |
| raw_two_layer | 8/33 | 9/54 |
| protected_max | 10/18 | 26/64 |
| ordinary_top | 14/17 | 8/37 |
| protected_top | 6/28 | 18/26 |

protected_max相对ordinary_max在两类都增加漏检（capsules +7、cashew +11）；误报则capsules −10、cashew +10，汇总后正好抵消。top1%的类别效果也相反：capsules保护臂比普通增强多11FN，cashew少11FN，不是稳定跨类收益。

### 非GT救回与正常热点

主候选对官方的六扰动37次救回中31有GT格支持、6无；含clean共8个唯一非GT案例，全部由A进行AI目视复核：

- cashew/064 clean、dim、bright：超阈值格170–172位于左侧图像边界背景；其中dim/bright构成六扰动中的2次背景热点救回。blur的格741位于物体右侧轮廓附近，单列非GT，不称背景。
- cashew/070 clean、dim、bright、rotate_minus：单个超阈值格位于物体上、邻近但未与投影GT格相交。单列非GT，不判为真实缺陷定位成功，也不称背景。
- 已看正常例包括capsules/159、286、303、402及cashew/013、023、389、400、405；可见物体边缘和内部的正常响应仍能越过阈值，并非全由旋转无效边界造成。

[完整变化图册](execution/attempt01/visuals/index.html)覆盖主候选对官方/普通max/双层的141个唯一变化案例、47页；[AI审图回执](analysis/visual_review.json)明确实际看过10页30例，其中13正常、全部8非GT救回、6新增漏检、3GT支持救回。其余案例有完整数值和渲染，但没有冒称逐张目视检查。热图是网格支持，输入重绘仅示意，不能据此声称像素定位或因果验证。

### 验收与证据

完成772新encoder forward、0优化更新；生产seal耗时824.44秒，GPU子进程828.30秒，评价40.90秒，总流程869.20秒；峰值allocated 780.01MiB。共享A6000，计时包含13臂/检索/缓存I/O，不是单候选独占速度。旧训练396 forward/230.91秒另计，原停止回执不变。完成后本任务GPU已释放；残留uvicorn属于另一用户，未操作。

[全逐图CSV](execution/attempt01/evaluation/per_image.csv.gz)、[完整summary/配对区间](execution/attempt01/evaluation/summary.json)、[预测seal](execution/attempt01/prediction_seal.json)、[8权重加载回执](execution/attempt01/checkpoint_receipt.json)均保留。[B独立审计](audit/receipt.json)PASS：504313项检查、556525506数值、4496输入末尾重hash；936个PCA mask、12168个分数、26阈值、11648逐图行、96门及配对区间全部复算，固定448token×6表示全库FP64距离最大误差1.016e−6。没有重新编码或训练，距离为固定抽样、分数/决策为全量；GT沿用原封存网格。A为作者并完成归档/30例AI审图，B为独立数值复核，均不是人工验收。[转存校验](transfer_receipt.json)确认本地执行小文件与远端字节一致。

科学决定：停止这个冻结配方，不重训、不调阈值、不把46.42%能量比低于预定50%下限的旧资格失败事后改为通过。此次真实检测给出了更直接的否定证据：**在本轮预设鲁棒性目标下，增量保护没有优于普通增强，也未消除正常热点代价。** 这不证明所有局部保护方法无效；当前两类/seed0/已曝光开发来源不足以作独立确认或全球原创声明。

## 范围及固定对照

capsules/cashew、K4/seed0、原128历史query（64正常、64异常）×7条件，加每类20张clean正常cal；全部源与原BNM/AB008一致，没有按本轮分数筛图。7条件为clean、gamma1.18/.85、±12°、blurσ1及gamma1.18→blur1→+12°。这是已暴露开发数据上的同源配对诊断，不是独立确认或真实重拍。

8个末步checkpoint由原training.json、原training_seal和独立审计确认；本轮[协议](protocol.json)逐个固定SHA，读取前后核验。适配器eval并关闭参数梯度；新推理入口不含优化器、训练更新或代理生成。rank8、600历史更新、损失权重、层、参考bank、448输入、mask和读出规则均不改变。

主要候选继续为protected_max；protected_top固定次要输出，不依据结果重新选择主候选。13个预设输出全部保留：

- 官方AnomalyDINO受控复现（旧封存官方臂精确重放）、原特征max、简单双层、四旋转map_mean/score_mean。
- ordinary/protected/shuffled/synthetic四个既有适配器各自的top1%与max读出。

普通增强和候选使用相同架构/训练预算/正常来源；对照到同一读出才能判断增量保护的额外作用。rawdual严格沿旧sqrt(deep×mid)最大值、normal-max20补检OR官方报警，clean168分数与两类阈值逐值校验。官方列不是论文表格分数。

阈值仍由同20张clean cal按既定q95计算后跨条件固定；这是原先规定的正常校准，不是测试后调阈值。rawdual维持max20工作点。四旋转、原官方等已有预测只在身份和SHA完全一致时复用；新观测同一次forward提mid/deep，各臂共享原raw特征计算的观测图PCA keep。

## 评价目标与报告边界

评价程序沿原冻结数学：所有正常图、异常图、条件和臂都纳入；预测与阈值SEALED_PRE_GT后才读取已封存GT格缓存。报告：

1. clean及各扰动FP/FN；六扰动合计分母各384次正常/异常判断，并同时报64个正常/异常来源的worst-case，不能把重复条件当独立样本。
2. 相对各自clean新增错误及固定官方clean正确集受损；成对区分救回FN、新增FN、新增FP、消除FP，不只看净差。
3. 救回中的GT格支持、非GT位置、边界参与与无法评价GT；非GT不自动叫背景，格子相交不等于像素定位或因果支持。可视化复核范围如实记录。
4. 主候选对官方、同读出普通增强、简单双层及其余强对照；AUROC/完整ROC只作辅助，不用测试曲线挑部署阈值。

主门保持原定义：clean FP/FN不增，六扰动FP不增且FN下降、正常源worst-case不恶化、GT支持救回多于GT支持丢失；对强对照逐一检验，部分指标改善不概括为全面鲁棒收益。源图分层配对bootstrap2000次，历史暴露限制保留。即使本轮诊断阳性，旧代理门失败仍保留。

## 预算、预审及复现

新增4cal编码器资格+768扰动query=772图像forward，上限800 /1500秒GPU生产流程 /24GiB allocated；0优化更新。旧396 forward及230.91秒单列，合计仍在原3000/1800预算内。使用相同共享A6000及既有Python环境，不挤占或终止他人进程，不声称独占速度测试。

原core、原训练run/evaluate、原协议/失败/权重保持不变。新[推理入口](../../../scripts/local_increment/frozen_run.py)的整个预测和阈值段与原run逐字相同；新[评价入口](../../../scripts/local_increment/frozen_evaluate.py)的统计段与原evaluate逐字相同，仅来源契约接受用户明确授权的旧停止checkpoint。新增[B独立审核](pre_review.json)后冻结源码及contract再运行。

远端隔离根为`/data/disk1/home/kgliang033/runs/local_increment_frozen_eval_v1_20261104`，旧训练根为`/data/disk1/home/kgliang033/runs/local_increment_v1_20261104`。新根的source包含frozen_run/frozen_evaluate/frozen_launch与原core/acquisition_state依赖；执行frozen_launch.py --root新根，单次锁及外层timeout保护，不自动重试科学运行。正常数值/身份资格失败保留日志；本轮不能再因旧代理门失败阻止已获授权的真实检测。

CPU静态核验已完成：[预检](cpu_preflight.json)记录原科学算式完全一致、AST无训练调用、旧冻结字节不变。正式预测前fresh4cal与原mid/deep/raw误差≤2e−5；所有936观测须mask一致、原深层距离对原map≤2e−5，全部checkpoint输入前后hash相等。新的checkpoint receipt与qualification纳入预测seal，原training_seal状态始终保留PROXY_COLLAPSE_STOP。

本轮真实推理已完成；详细结果、历史失败及限制见上文。
