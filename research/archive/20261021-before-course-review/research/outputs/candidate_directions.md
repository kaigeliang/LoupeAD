> **2026-10-21 最新执行计划**：用户已将目标明确为通用改进插件，先对 AnomalyDINO、AnomalyCLIP、ReMP-AD 做共同数据上的逐阶段诊断。旧主方向/备选顺序作为历史保留；现行计划、资产状态与权重阻塞见 [三模型 CPU 准备](three_model_cpu_prep/README.md)。当前只准备，不运行真实 encoder 或 GPU，不训练；共享机制/插件有效性仍未验证。

# 候选方向卡与排序

全部是 **PILOT_PLANNED**，不是已验证方法，最多三个。优先级基于证据强度/课程可执行性/重叠风险，不依据预计涨点。各卡按HYPOTHESIS_CARD字段展开。

## C1 / PRIMARY：AnomalyDINO 的reference增强何时抹去异常语义？

- 机制/证据：旋转的normal patch成为姿态异常近邻，AD04、ADC01–04；H01尚未验证。VisA PCB/macaroni1有消融，具体坏reference-match仍需追踪。
- 替代解释：bank扩大导致distance下降、reference覆盖变化、边界warp、mask错删、representation不敏感均能产生相似现象；不能看AUROC提高就归因语义。
- 适用模型：先仅AnomalyDINO；AC无reference rotation、ReMP默认路径也未用该增强，不能直接迁移。
- 最近邻：AnomalyDINO informed setting、rotation ablation本身；PatchCore避免不保证label-preserving的增强；PS+FP是query对抗shift，目标不同（RW01/RW08）。
- 最小干预与可能差异：先仅开关**已有**reference rotation并记录原始/增强match来源与分数差；只有简单no-rotation不足，且normal-only预算能预先判别有害增强时，才讨论query/patch条件保留原始距离的最小评分干预。当前没有新算法被批准。可能的缺口是可操作的增强安全判别，尚未证明存在。
- 接口：reference patch来源(original image/angle/xy)、query/native features、pre-mask distances；不能score-only包装；不额外backbone。
- 数据：冻结DINOv2；target reference1/4作为pilot，后续1/2/4/8；每类12正常+12异常开发query披露，confirm不重调；normal calibration+32单列；不读额外normal pool选最好reference。
- 基线：official agnostic；official informed/no-rotation；角度0单视图；相同8份原始patch重复（size-only）；8-view bank按同预算随机/coreset压缩。图像unique K与patch budget分别一致，selection开销计入。
- 最小实验：P1。观测变换来源、d0−daug、native缺陷响应、整图FNR/FPR、reference-seed变异；区分normal姿态变化是否受伤。
- 可证伪：harm不在rotation生成近邻的patch；mask/边界/容量控制已解释；信号在未增强feature上已缺失；normal-only指标不能预测害处。
- 停止：no-rotation已达到候选效果；只靠类别异常标签选择角度；无法在confirmation保持收益；损害正常旋转不变性。允许落成“明确限制与已有setting选择”的课程结果，不继续包装创新。
- 资源/成本：future frozen feature inference，缓存8个reference角度；训练0，无额外query forward（提取和静态bank评分分开）；硬件未知不报小时数。
- 排序理由：AD04给直接VisA证据，可用最小消融推翻，课程Part3可解释；novelty风险高，所以主方向是诊断而非方法承诺。

## C2 / BACKUP：小缺陷有local证据时，整图决策是否丢失它？

- 机制/证据：AC03 category gap+ACC01独立global head；AD06已有top1% baseline；ReMP混合global/map（RMC03–04）。H02是同图因果待检验，不能用category指标差证明。
- 模型边界：先AnomalyCLIP，AnomalyDINO为对照；ReMP仅可选静态接口规划，须取得checkpoint。不能把AC的global routing错配推广成AD的Gaussian影响image score。
- 最近邻：PatchCore supp located-but-missed（RW02）、AnomalyDINO tail aggregation（AD06）、SPDL graph refinement（RW06）。后处理传播已有且有RW07副作用。
- 最小干预：冻结features与checkpoint，比较official global vs native-map max vs top1% vs固定0.5 global/local融合；normal-only尺度标准化须另报预算。关闭sigma4为像素对照。若simple聚合足够就不再造adaptive fusion模块。
- 接口：native-grid anomaly probability、global probability、upsampled/smoothed map；不必额外reference或训练，但任何target normal阈值都改变完整zero-shot口径。
- 数据：与C1同开发/确认IDs，先capsules/pcb1等预选全部query，不先只选FN；C=32 normal calibration是独立轨；0目标异常参数训练，开发mask只定位失败阶段。
- 实验/指标：P2，按small-component bins比较stage响应保留率、within-image anomaly-v-normal rank、imageFNR@normal-calibrated threshold、AP/AUPRO与FP；不存在“图更平滑即更好”。
- 反证：native local响应本来不可分；simple max带来同等FP；只有调测试标签权重才涨点；差异由改分辨率解释。
- 停止：冻结simple max/top1%已足够或无tiny样本，不做新融合；不同模型响应损失阶段不同则收缩为AC单模型。
- 成本：每query一次现有CLIP前向，额外map导出/重算；raw特征大时计磁盘，GPU时间未知。无新增训练。
- 排序：course直接相关，但同图证据弱于C1，且novelty拥挤，故备选。

## C3 / DEFER：参考缺失覆盖与错误利用能否被同预算对照区分？

- 机制/证据：AD02 seed变异，ReMP已用ICTR处理relevance（RM01/03）；H03。没有证据证明课程normal bank被污染，RW09不能直接移植。
- 模型：reference-based AD优先，ReMP需完整supervision对账；AC strictzero-shot不适用。
- 最近邻/重叠：PatchCore coreset（RW01）、ReMP CTB/GPR（RM01）、contamination trim（RW09）；因此不能只提出memory refinement。
- 干预/接口：只用已消费K图比较全patch、same-size random、coreset、nearest-template；另以嵌套增加K的曲线测coverage。需要bank features和query NN来源。nearest-template若对query自适应仍来自同K，不得读整个train pool。
- 数据预算：P3先K4，3seed；追加K8是另一个预算，不称同4shot；开发normal/anomaly披露；任何reference-pool expansion计完整已看normal数。
- 观测：固定query在换reference后的distance轨迹、覆盖半径、matched reference份额、normal FP与已准确异常被吸收的数量；不把多个模型同FP当共因。
- 反证/停止：单纯增加K/换seed已解释全部；K内所有参考都缺normal mode，reweight无从恢复；压缩删除罕见正常；候选不超出coreset/ICTR。若只有oracle按异常mask挑bank有效立即停止。
- 成本：no extra backbone/gradient，额外bank评分与coreset选择；fixedpatch budget、peak memory和构建成本同报。
- 排序：证据只支持reference dependence，覆盖vs利用未区分，现有工作多；在P1不能解释失败时才启用P3。

## 本轮排除

不批准CAR-AD或其他先命名模块；不以DINO图传播+gated residual作为新方向（RW06）；不做任意多尺度/TTA/masking叠加（AD05/07、ADC04、RW08）；不将目标异常监督calibration、LOCO规则系统或unverified-data purification伪装成course normal-only few-shot。候选都未宣称SOTA、跨模型迁移或共享机制。
