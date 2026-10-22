# D043：用户授权执行六类三seed的A–F有限筛选

2026-10-22。用户明确要求按D042方案开始A–F，允许GPU，先完成六类三个seed，比较鲁棒性、误报漏检和成本，全部完成后再决定深入方向。

执行定义来自[P3_AF_SCREENING_PLAN](P3_AF_SCREENING_PLAN.md)；精确机器协议为新输出目录 `research/outputs/course_p3_af_v1/execution_protocol.json`。不改旧课程/P3冻结源码和结果，不使用D041的918个新增正常图。保留D035的50 fit/50 threshold IDs与原K4、八旋转、seeds17/29/43。

本轮细化：

- A：固定448 canonical RGB后放大到672，reference/query两侧都重新提特征；因此研究较密patch网格，不宣称恢复448预处理已丢的原始RGB细节。448原网格插值到48×48为控制，672单尺度为控制，二尺度native distance按各自50-fit原生top1%统计标准化、等权融合。所有派生图统一resize到448后sigma4，不将此数值等同于先672平滑再缩图。
- B：沿用官方PCA threshold10与seed0，不修改其实现；将query已有的mask计算用于每张正常reference旋转视图，过滤bank。额外二维3×3膨胀为保守控制，query mask保持原版。
- C：每K4按字典序3张train/1张synthetic validation；每家族每source8变体，validation仅前4。CutPaste复制块28–84像素；scar长42–112、宽3–8，方向固定随机；同图donor、contrast1.1和±32偏置，前景覆盖≥80%、可见MAE≥8，32次预定尝试失败则报错。patch占比≥10%为positive、0为negative，其余不训练；不使用真实GT。MLP384→64→1，Adam1e−3，200更新，batch128正负各64，每20更新synthetic-val BCE选checkpoint；独立打乱cutpaste train/val标签为控制。两个家族交叉synthetic验证另报，真实迁移仅在后续development评价。
- D：精确复用D040 primary的expert和alignment参数，E-mean/max/soft固定。对应地图仍为AD，不把图像分数收益写成定位收益。
- E：原K4全旋转bank精确float32 cosine k-center，从固定hash起点迭代，50%与25%为嵌套前缀；随机50%使用固定hash种子。单列选择计算和临时显存，不使用降维或额外normal。
- F：delta=0/.25/.5/1，normal-only tau与fit-IQR；OK/NG/UNCERTAIN分别计数，拒判不算TP。风险/coverage与固定阈值的FP/FN共同报告，不从测试曲线上挑delta。

clean主矩阵和dim0.7/bright1.3/shift(+12,−8)全960图共同评价；normal校准仅clean。图像变换在448 RGB使用round/clip或reflect101；GT只在评价进程按对应位移、constant0变换，原始被裁切组件另计。新预测进程不解码任何真实GT。

设备前置：单A6000，目前另有任务占用约10GiB；不终止其他进程。启动需≥14GB空闲，当前进程PyTorch allocator上限24%（约11.8GiB），CPU4线程、进程nice10。并发状态记录；共享GPU计时不冒称独占结果。新目录保存feature、bank indices、head、raw grids及source SHA，旧数据只读。

执行阶段：freeze → audit → banks → synth → score-ad → score-ac → finalize。先冻结全部分数/正常阈值及receipt，再在独立CPU进程评价真实标签和GT。评价/计时程序另绑定其源码哈希；矩阵完成即停，不追加搜索。

本文件记录授权和固定选择，不是执行完成或效果证明。实时状态以新目录的stage日志、progress和完成回执为准。
