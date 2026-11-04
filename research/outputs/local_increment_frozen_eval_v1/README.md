# 冻结局部增量模型：真实检测补评

状态COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE，冻结7fdd4d5；B独立实数复核PASS。用户明确授权在[原代理门停止](../local_increment_v1/README.md)后，用已冻结模型评价真实正常/异常图，不重新训练或调参。旧PROXY_COLLAPSE_STOP及原回执保持原字节；本轮为独立命名的诊断性推理，不把旧门改判PASS。

## 303/272的正常参考覆盖与校准定位：只读缓存分析

**不是参考不足与校准问题二选一：原K4库存在相对局部覆盖缺口，校准图中已有更接近的正常局部；适配后目标分数比校准尾部收缩得少，才是跨过原定q95的直接数值环节。** 未发现q95实现错误，也没有证据把两次clean误报解释成整体统计校准失效。该结论只定位已曝光案例，未证明补参考即可无损消除误报。

本次A直接分析已有缓存，未派B；旧B PASS不覆盖本次分析。固定303/272七条件中两臂原top1%并集，共218个条件-token，比较原K4×8旋转bank与原20张clean cal的PCA保留格。因为旧缓存没有NN索引，用原冻结ordinary矩阵对缓存特征作NumPy FP64代数重放；没有图像encoder forward、训练、GPU或新GT解码。并检查全部64正常来源的448条已有观察及40条cal分数。权重、bank、mask、阈值和旧检测结果不变；cal只用于相似性查询，未加入bank，test只用于诊断，没有调参。

### 正常局部确实在校准图里，但原K4相对覆盖较弱

下面始终使用同一组ordinary评分格比较两个特征空间，因此不是换格产生的假改善。距离为原定义的归一化特征距离；比例小于1只表示cal最近邻更近，不等于语义完全一致。

| clean目标 | 评分格 | cal比原参考更近：适配前→后 | 最近cal/最近ref距离中位数：适配前→后 |
|---|---:|---:|---:|
| capsules303 | 15 | 13/15 → 13/15 | 0.725 → 0.719 |
| cashew272 | 10 | 10/10 → 10/10 | 0.689 → 0.668 |

六扰动中303为62/90→60/90，272为60/60→60/60。因此尤其272的相对覆盖缺口在原特征中就存在，并非适配后才丢失正常外观。capsules原参考为023/025/028/029，cashew为024/025/026/027；两类原参考分别49152/34816格，cal为15422/6170格。参考池4来源×8旋转且全格、cal池20来源仅clean且保留格，池的构成不等价，不能将该比较冒称同预算扩库效果或正常语义覆盖率。

A查看了固定clean top3的全部6行及其24个NN上下文（[303](reference_coverage_analysis/visuals/capsules.jpg)、[272](reference_coverage_analysis/visuals/cashew.jpg)），不是全218格逐一目视检查。红框是14像素格，周围上下文为示意；DINO token感受范围并不局限于红框。

- **303定位细化**：此前粗热图描述为“胶囊/轮廓附近高峰”，放大后top1格124实际落在胶囊旁的背景暗点，top2格1116才在胶囊表面。top1最接近cal005的胶囊间背景，适配后query到cal距离0.09091、小于到原ref的0.12445；但图中并没有完全相同的暗点，不能称精确覆盖。top2在cal007中有更近的胶囊表面局部。旧缓存与审图原记录保持，当前补充更精确定位。
- **272**：前三格主要是正常腰果内部表面/凹陷纹理，cal016/017中能看到相似外观。top1格633适配后到cal017距离0.04124、到原ref为0.07623；适配前相应距离0.09699与0.18561。并非所有正常数据都缺这类局部。

### 越线来自非均匀收缩，q95没有算错

| clean目标 | 图像分数保留比例 | 本类q95保留比例 | score/q95：适配前→后 | 低于目标分数的cal数量 |
|---|---:|---:|---:|---:|
| capsules303 | 38.75% | 35.66% | 0.9583 → 1.0414 | 18/20 → 19/20 |
| cashew272 | 40.17% | 36.39% | 0.9070 → 1.0012 | 18/20 → 19/20 |

图像绝对分数都下降，但相对阈值分别上移8.67%和10.38%。原协议每臂各自使用同20cal的linear q95，20张时为0.95×第19小分数＋0.05×最大分数；按旧cal逐项重算与封存阈值一致。控制尾部的两张图身份也没有变：capsules为005/001，cashew为019/017。不存在统一缩放即可解释的越线，也不是误换尾部图或人为调低阈值。

两目标收缩比例仍落在本类cal收缩范围内（capsules 33.28%–41.73%，cashew 32.87%–41.27%），不是所有正常图都表现异常。适配后的clean总FP为2/64，不能凭这两个例子声称整体5%目标失准。更具体的限制是：图像级20cal分位数不会逐一表达每种正常局部的允许变化；特征相近的cal patch存在，也不代表它对自身图像分数有同等贡献。

对原两臂top格并集精确分解归一化分数增量，303前两格贡献净增量的81.7%，272前两格只占25.6%。这支持303较集中、272更分散的差异，不能由此拟合一个统一“去尖峰”规则。分解使用旧地图值，所有格贡献之和与原score/q95差一致。

### 结论边界与下一步

保留ordinary_top已有检出收益。当前优先问题应表述为**适配如何改变正常外观相对于正常尾部的距离，而原少量参考又对这些外观覆盖较弱**；不是简单提高全局阈值，也不是已经证明扩大bank有效。覆盖与校准的因果贡献尚未通过独立干预分离。

若后续获准研究，应只用正常训练/参考来源建立覆盖与距离尺度方案，并另留独立cal；不根据303/272挑参考、挑门限或把其最近cal直接塞进bank。仍须同时检验此前41次救回与全部正常代价。此次没有实现该方法、输出扩库检测成绩或运行新实验。

[机器摘要](reference_coverage_analysis/summary.json)、[218格NN和每来源距离](reference_coverage_analysis/token_matches.json)、[448正常观察](reference_coverage_analysis/normal_image_calibration.json)、[40校准分数](reference_coverage_analysis/calibration_images.json)、[分解与5758项A自检](reference_coverage_analysis/interpretation.json)、[AI审图范围](reference_coverage_analysis/visual_review.json)、[CPU回执](reference_coverage_analysis/receipt.json)。202项绑定输入末尾重hash，选定格到原全bank距离最大重放误差6.86e-7，CPU24.26秒；本地核对7项输出hash及源码hash。日志仅收拢至本分析目录，旧冻结文件与旧负结果保留。

复算入口：`scripts/local_increment/analyze_reference_coverage.py --root <原冻结运行根> --output <新的分析目录> --render`。仅缓存数值诊断；复算目录必须不存在，避免覆盖。

## 普通增强top1%的新增误报：只读缓存分析

**普通增强的检出收益应当保留；此前NO_GO针对增量保护配方，不等于普通增强没有价值。** 本次按用户要求只读已有936观测缓存（896query＋40cal），0模型forward、0训练、0GPU、0新像素GT解码；原权重、分数、阈值与旧结果不改。A直接实现和自检，未委派B，不沿用上一轮B PASS冒称本分析已独立审核。已有RGB只用于重绘正常图，不重新编码。

六扰动ordinary_top相对官方**救回41次、无新增FN**，全部救回有GT网格支持；对应15张异常来源，两类分别17/24次救回。35/41在clean就已相对官方检出改善，故这是基础检出改善在扰动下的延续，不全是新增抗扰动收益。GT格相交不等于因果定位证明。正常代价为新增12FP、消除1FP，总FP11→22。

### 新增误报集中位置

12次新增FP仅来自5张正常图，9次（75%）集中于303和272；这两张在ordinary clean上也已误报。其余3次才是clean正确、扰动后新增。以下计数仅六扰动，clean另有303/272两次新增FP。

| 来源（Normal） | 新增FP次数/条件 | 缓存与AI审图定位 |
|---|---|---|
| capsules/303 | 5：dim、bright、+12°、blur、combined | 胶囊/轮廓附近少数高峰，top1–2相对本臂阈值更突出；仅combined去不完整格后撤销，另外4次仍误报 |
| cashew/272 | 4：bright、+12°、blur、combined | 物体内部一片正常表面响应；评分格全部有效、非图像最外圈，去图像边界无效 |
| capsules/525 | 1：+12° | 有效物体/内部热点与边界混合；去边界后仍误报，不能只归因于边界 |
| capsules/594 | 1：combined | 图像底部边界贡献；去不完整格或最外圈可撤销 |
| cashew/309 | 1：blur | 物体轮廓/内部正常响应，全部评分格有效；仅比阈值高0.50% |

新增FP的条件分布：dim1、bright2、+12°3、blur3、combined3、−12°0。8/12没有任何不完整视野评分格；剩余4次中只有2次去除后真的不再报警。按来源统计，七条件至少一次FP的正常图由官方9张变为ordinary11张；新增来源只有cashew272/309，其他三张在某个条件下官方本来也会误报。不能把12次误报叫12张新正常图。

绝对特征距离并没有简单变大：例如303 clean的image score从0.14672降至0.05686，但对应正常阈值从0.15310降至0.05460，于是score/tau由0.9583升至1.0414；272从0.16498降至0.06627，同时阈值0.18189→0.06619，比值0.9070→1.0012。**是相对于适配后正常校准尾部的响应偏高**；本轮两臂使用同一个PCA keep，跨臂新增错误不能归咎于两套mask不同。此归一化解释不是新的因果干预结论。

### 三项缓存反事实：同时检查漏检代价

以下只对现有地图作诊断，未重新推理、拟合或扫阈值。去格后仍用原top-k数量和原q95；max20只取原20张正常cal最大值，未看测试FP选数字。几何有效域来自已知合成变换，不能直接假设真实未知重拍也可取得。

| 六扰动反事实 | FP | FN | 原41次救回仍保留 | 新损失ordinary原TP |
|---|---:|---:|---:|---:|
| 原ordinary_top | 22 | 54 | 41 | 0 |
| 将不完整视野格置零 | 16 | 59 | 40 | 5 |
| 将图像最外一圈网格置零 | 16 | 59 | 39 | 5 |
| 阈值改为同20cal最大值 | 2 | 153 | 5 | 99 |

两项边界诊断恰好去掉相同6FP，其中只有2个是ordinary相对官方新引入的，另外4个两方法本来都误报；两项丢失的异常并不相同，不能因总数一样当成等价。去不完整视野导致的5个新增FN均仍保有有效GT支持，重新选择的top-k也仍有GT格：并非删除了全部缺陷，而是去掉辅助高分格后图像均值低于阈值。这与此前官方读出依赖其他高分格的诊断一致。

全局抬阈值尤其不支持：capsules/cashew的q95→max20分别为0.05460→0.07161、0.06619→0.07407，clean也由2FP/9FN退为0FP/28FN。不能为了清掉这5张正常图采用该工作点。

新增FP高于阈值0.50%–9.48%；41次救回中19次落在同一区间，另2次余量更小。峰值/前1%均值的中位数也几乎重合（FP1.710、救回1.724），分布高度重叠。因此“低余量直接拒绝”“尖峰必为假”“成片必为真”均缺乏安全性依据；没有按这些测试标签拟合新门限。

### 下一步范围判断

保留冻结ordinary_top作为有实际收益的强对照，停止把它与失败的protected配方一起否定。当前证据**还没有找到不损失检出、又可把误报压回官方水平的规则**。

值得继续解决的是两类具体问题：已知几何无效区域给全图均值提供虚假支撑；以及303/272这类相对正常校准尾部偏高的正常外观。后者占主要新增代价，优先核对正常参考/校准是否覆盖这类局部外观、适配前后其尾部分数如何变化。现有图像分数和热点形状不足以直接设计可靠门控；下一阶段应先取得normal-only覆盖证据，再决定是否需要新的局部评分。不能把这5张test正常图加进bank/拟合/选择门限，也不重复此前已经失败的全局位置扣除、margin筛选或统一压热点并宣称新方法。

未来若设计补检审核，应分开记录旧官方命中、41次新增检出、12次新增误报三组的变化，并防止用GT挑抑制位置。当前只完成定位与反事实诊断，没有启动该方法、重训、扩类或独立样本实验。

[完整缓存摘要](ordinary_cache_analysis/summary.json)、[896逐图贡献与反事实](ordinary_cache_analysis/rows.json)、[来源/余量拆分](ordinary_cache_analysis/interpretation.json)、[全部正常报警图册](ordinary_cache_analysis/visuals/index.html)。A已看完9页26条正常报警观察（覆盖两方法任一报警的全部正常案例，含14条clean/shift新增FP）；[AI审图范围](ordinary_cache_analysis/visual_review.json)不冒称人工标注。[CPU回执](ordinary_cache_analysis/receipt.json)复算两臂全部936分数误差0、输入末尾重hash；本地另有6354项决策/单调性/汇总自检。初次缓存脚本仅JSON网格整数序列化失败，转换元数据类型后完成，原日志与恢复说明留在此目录；没有模型重跑。

复现入口：`scripts/local_increment/analyze_ordinary_cache.py --root <原冻结运行根> --output <新的分析目录> --render`，只读原输入；不覆盖已有输出。输出图像仅作示意，PCA mask不是语义前景，GT为原封存粗网格。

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
