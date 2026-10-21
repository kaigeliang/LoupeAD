> **2026-10-21 最新执行计划**：用户已将目标明确为通用改进插件，先对 AnomalyDINO、AnomalyCLIP、ReMP-AD 做共同数据上的逐阶段诊断。旧主方向/备选顺序作为历史保留；现行计划、资产状态与权重阻塞见 [三模型 CPU 准备](three_model_cpu_prep/README.md)。当前只准备，不运行真实 encoder 或 GPU，不训练；共享机制/插件有效性仍未验证。

# 研究决策 · 2026-10-20

**当前推荐是先做一个有区分力的诊断，不批准新算法。主方向C1：AnomalyDINO参考旋转的异常语义风险；备选C2：小缺陷local证据到image决策的丢失阶段。C3参考覆盖/利用暂缓。**

## 为什么这样选

AnomalyDINO的作者补充材料已经在VisA类别消融中报告rotation不总是有利，并用MVTec transistor例子展示姿态异常被参考旋转吸收（AD04）。代码默认VisA agnostic仍旋转所有类别（ADC01/ADC04）。它给出明确、便宜、可推翻的起点，课程也要求研究具体失败模式。需要确认的是同图近邻来源和正常姿态变化的代价，不是再把“关闭旋转”包装成新算法。若no-rotation已足够，接受简单方案或负结果，停止创新主张（H01）。

备选C2的依据是AC的VisA image/pixel结果差异（AC03）和独立global score路线（ACC01）；AD已有top1%（AD06），ReMP使用global/map融合（RMC03/04）。这支持逐模型stage audit，尚不证明共享失败机制。小缺陷有map response而image FN必须在同一图上验证，category指标不能代替（H02）。

A问题也已审查：AD02证明reference依赖，RM01说明ReMP已有CTB/GPR，RW01/RW09说明coreset/purification高度重叠。没有证据证明VisA normal bank被污染；增大K带来的coverage不能被冒充同预算利用改进（H03）。因此C3暂缓而非预设memory refinement。

## 三模型结论边界

|模型|有证据的剩余问题/结果|没有被证明的部分|
|---|---|---|
|AnomalyDINO|参考seed变异、特定逻辑异常、增强破坏异常语义（AD02–04）|VisA逐样本因果、其他模型同机制|
|AnomalyCLIP|辅助域依赖和分类/定位不同表现（AC02–03）；有限同义词替换较稳（AC04）|通用prompt fragility、小缺陷必因Gaussian、全模型training-free|
|ReMP-AD|CTB1shot非全指标提升、lambda tradeoff（RM03–04）|Intro噪声批评不是自身残留诊断；CC面积门槛有结构依据但实测伤害未知（RMC02）|

**不推荐通用模块。** 参考增强需要reference-feature与来源接口；AC没有这个目标reference增强路径。三者image route也不同。可接入、可迁移、共享机制三个门槛未满足；同FP/FN不是共因证据。

## 最近邻重叠与排除

SPDL已经做DINO graph + CLIP-gated memory residual（RW06），并明确有small-defect dilution和boundary leakage（RW07）；不把这组模块视为我们的新贡献。TokenCLIP的token-wise prompt/OT也已占据细粒度text alignment方向（RW03–04）。普通PCA mask、reference rotations、top1%、bilinear/sigma4、多层融合都在核心实现或基础文献中（ADC01–06/ACC01–04/RM01/RW01）。

最多三个候选详见candidate_directions，实验只计划P1/P2/P3；不开发Demo、不下载全量数据、不执行模型训练或全量复现。

## 先执行什么才足以决定方法

未来受限推理阶段先固定权重/数据manifest，跑P1 official agnostic vs no-rotation和容量控制，检查坏match的变换来源；simple baseline解释完即no-go。P1被否证则考虑P2同图global/local-stage audit。不得为了保留一个名字继续叠模块。

## 未解决与阻塞

1. VisA数据、reference/校准/开发/确认IDs尚未实际冻结；所有pilot结果为PLANNED。使用过开发标签必须披露，不会把该组再称独立确认。
2. DINOv2/CLIP实际backbone权重与上游版本、运行环境、硬件预算尚未固定。AC随仓prompt checkpoint已哈希，但训练历史仅由作者配置支持，未独立重训核验；ReMP config要求projection checkpoint未随仓找到，不能自动训练补齐。
3. 正常目标总预算必须包含reference、selection、calibration和adaptation以及研究开发normal。仅K=1无法用独立目标normal可靠估计5%FPR阈值；协议明确另列K+32 calibration轨，不能仍称严格K-shot。
4. AC v8/v12方法说明差异已核对；OpenReview camera-ready取件仍403，无法确认与v8字节一致。ReMP确切首次公开时间待核验。
5. SPDL官方新框架代码未找到、normal-memory原始图数/选择预算未充分说明；近期另有calibration线索未读全文，本轮不作全面novelty清白保证。
6. 原课程PDF已核验（course_source_audit），仍标Spring2027且无明确截止日；需实际课程通知确认，不能自设排期。

本轮完成的是可追溯的研究选择与实验设计，没有任何OUR_EXPERIMENT结果或SOTA声称。
