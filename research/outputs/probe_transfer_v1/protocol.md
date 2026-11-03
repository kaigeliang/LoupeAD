# 局部探针跨算子预测：冻结科学合同

本轮授权：2026-10-28，先协议、对照、停止条件冻结和独立复核，再运行累计不超过4000次前向的小规模验证。研究价值与baseline替换分开。旧probe/budget与其他历史STOP完全保留。

## 问题和边界

OUR_HYPOTHESIS：在正常图片上，line/chroma探针的模型响应，能否在廉价原图和编辑统计之外，改善固定ridge对未参与拟合的局部重排算子响应的预测？这是预测增益筛查，不等于条件互信息证明、因果机制或检测改进。shift与flip均是纹理重排，不能称覆盖任意编辑族。

这是一轮development screening：四类曾被用于开发，96张来源图未参加旧probe32，且与全部旧reference按ID、文件字节及解码RGB排除重叠；采集批次/近重复组未知，不能冒充独立确认。参考、拟合、筛查和parity来源单独披露。全部输入normal-only；拟合目标是合成干预响应，不使用真实异常或GT。

## 身份和划分

机器配置见protocol.json；输入manifest来自固定的course_p1p2 manifest。先取所有reference（全部seed/K）及旧probe32的ID/bytes/decoded RGB排除集合。每类normal train按SHA256(selection_salt+'|'+image)排序，跳过重复后依次取8 fit+16 screen，四类共96。同一来源所有位置、编辑、强度同属一个角色。K4/seed17参考库每图8旋转，共16来源/128次编码；每类另取2 calibration正常图做历史分数parity，共8次编码。这8张图不拟合、不评价研究效应。

input manifest、protocol、实现、依赖源码在运行前独立审核和SHA封存；运行采用提交后的固定源码快照，输入重新验哈希。

## 干预与测量

DINOv2 ViT-S/14，冻结官方权重，float32、TF32关闭；原生RGB编辑后相同PIL BILINEAR 448预处理，32×32 patch grid。参考库cosine 1NN，原始距离clamp>=0。每次PCA前numpy seed重置0，固定原图PCA keep mask（threshold10），对所有派生图沿用，不因编辑重新分割。masked grid经OpenCV默认线性上采样448、Gaussian sigma4；image score沿用top1% grid mean。

锚点：原图keep先3×3 erosion，四象限各选离象限中心最近的有效patch；全图边界至少1patch，距离并列按row/col。每个ROI28×28 canonical pixels，native边界按比例round ties-to-even。无可用位置保持invalid，不以响应另选点。

探针：line/chroma各幅度8、16（native RGB值）；line长14宽2 canonical，偶数anchor水平/奇数垂直；chroma sigma3.5、半径7，颜色方向roll([1,-.5,-.5],anchor%3)。符号取SHA256(image+'|'+anchor)首byte奇偶。挑战：沿偶数anchor水平/奇数垂直轴，shift为native ROI长度四分之一的circular roll，flip沿同轴反射；两者均用逐轴sin²窗衰减，再以0.5/1.0混合。native编辑rint/clip至uint8再统一resize。精确公式以冻结core为准。

响应是固定ROI内map_edit-map_clean的signed mean，**不除以局部编辑能量**。保留raw32grid、原mask、编辑图SHA、原始signed delta、实际RGB RMS、改变像素占比及clipping。共享clean项是混淆，简单对照明确包括clean ROI mean/max/std及全图分数/旧阈值margin；旧阈值仅作为固定输入常量，未调参。

每来源clean+identity sham+4位置×(4probe+4challenge)=34编码，96×34+128+8=3400。无效位置也按相同矩阵编码但不进入统计；不替换无效图。complete图要求4位置有效且全部8编辑canonical RMS>1e-6；不足每类6 fit/12 screen则停止为INCONCLUSIVE_SUPPORT。此支持要求用于完整配对及图内打乱，不能解释为无机制。报告全部支持/排除数量。

## 三个预测器与信息边界

每类、每训练算子独立拟合fixed ridge；shift-fit→flip-screen、flip-fit→shift-screen。拟合仅用该类8 fit来源的一个挑战算子，评价仅用16 screen来源的另一个算子；汇总两方向并非双向分别成立。

simple的27输入列（顺序见core CONTROL_COLUMNS）：clean ROI mean/max/std、image margin、local margin、clean image score、gray mean/std、y/x平均绝对梯度、RGB mean/std、row/col、keep fraction；四probe实际像素RMS；challenge nominal strength、实际RMS、changed fraction、clipping。

probe在simple后加四个探针signed responses；shuffle同样加四维响应，但每图全部位置使用一个固定非零循环置换：1+int(SHA256(salt+'|shuffle|'+image)前8hex,16)%3。只移动完整probe向量，controls、challenge目标和强度不动；fit和screen均打乱。此为单一确定性空间负对照，不是随机化检验。

simple与probe同模型家族/惩罚但维度不同，不能说容量完全相同；shuffle与probe维数匹配。所有已知编辑统计都在编码之前可获得；禁止把challenge模型响应放入预测特征。probe的四次编码成本单独披露，不能与零额外编码的simple称同预算部署性能。

每个fold只用fit X做mean/std；std<1e-12改为1。截距不惩罚；优化mean squared loss+0.1||beta||²，无调参/模型选择。y及四个probe响应除以该类完整fit来源全部32个原图ROI mean map值的IQR（q75-q25），作为类内常数单位转换；IQR<=1e-6停止INCONCLUSIVE_TARGET_SCALE，不看screen改尺度。禁止位置共享随机分母。

## 统计、判定与停止

唯一主效应：MAE(simple)-MAE(probe)。每来源先平均4位置×2强度×2留出算子方向，类内来源等权、四类等权。95% percentile bootstrap10000次，固定seed20261028；每类screen来源分层重采样，同图所有位置/强度/方向/预测器绑定。独立评价单位最多64张源图，不是1024行。区间条件于固定fit、reference和四个选定类，不涵盖重拟合或新类别不确定性。

- 工程parity失败、sham grid max difference>1e-6、非finite、身份不符、资源/时间/forward上限：STOP_ENGINEERING，不继续统计晋级。
- complete支持或fit-only尺度不足：INCONCLUSIVE_SUPPORT/TARGET_SCALE，禁止追加数据救结果。
- 主效应95%CI下界>0：PREDICTIVE_INCREMENT_SUPPORTED，仅支持固定ridge在本设计内的跨算子预测改善。
- CI上界<=0：NOT_SUPPORTED_CURRENT_DESIGN。
- 其余：INCONCLUSIVE，不等于无效。

各类、方向、raw/normalized MAE、相对改善、目标动态范围全部报告。shuffle-probe的配对CI为次要位置特异性证据；无优势时不声称位置机制，不能用次指标取代主终点。无需所有类/方向同正、不设AUC/Recall/AUPRO并联保护门、不设任意+1pp门槛。很小的预测改善也不自动值得大规模扩展。

baseline replacement=NOT_ASSESSED：本轮不评价真实异常召回/FPR/定位，不改baseline，不以能替换baseline作为研究价值门槛。课程P3解释与改进实验素材可以积累，但本筛查单独不能替代课程完整检测评估；CVPR可行性仍需新颖性、独立泛化和实际用途证据。

累计4000次image-forward硬上限，调用前持久化记账，失败/重复/参考/parity均计入。计划3400，600余量仅工程恢复上限，本实现不自动重试。独占文件锁拒绝重复启动；模型初始化完成后的推理矩阵及收尾墙时上限1800秒，初始化/身份校验耗时另计。任意失败保留日志和累计计数；本轮结束后不自动Stage B、不扩类/强度/seed、不重新筛选或调lambda。若需要工程恢复，必须先复核新恢复合同并将旧消耗计入同一4000账本。
