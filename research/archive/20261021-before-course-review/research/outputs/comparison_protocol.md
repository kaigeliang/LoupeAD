> **2026-10-21 最新执行计划**：用户已将目标明确为通用改进插件，先对 AnomalyDINO、AnomalyCLIP、ReMP-AD 做共同数据上的逐阶段诊断。旧主方向/备选顺序作为历史保留；现行计划、资产状态与权重阻塞见 [三模型 CPU 准备](three_model_cpu_prep/README.md)。当前只准备，不运行真实 encoder 或 GPU，不训练；共享机制/插件有效性仍未验证。

# 公平比较与数据预算协议

状态 **PLANNED / 未执行**。原任务书SHA和逐页核对见course_source_audit.md。模型实际训练和评估数据尚未准备；没有采样manifest、没有已运行指标。以下不是官方复现结果。

## 1. 两套设置分开报告

|轨道|AnomalyDINO|AnomalyCLIP|ReMP-AD|
|---|---|---|---|
|Official setting|固定commit，S/14，小边448/672、保比例裁整数grid；agnostic与论文informed分列；sorted连续K块|固定checkpoint+top-layer24、518square、15epoch辅助训练来源；v12与2024说明差异披露|ViT-L14-336，518square，4层，ICTR/VLPF参数原样；有放回reference sampling及cohort min-max如实记录|
|Controlled comparison|共同RGB输入与几何，square518作为首个共同尺寸；reference manifest统一，不换backbone|同几何、同评估；保持官方global head与map路线|同几何、同reference list/unique K；同评估；cohort-dependent归一化单列，独立normal校准为替代轨|

共同尺寸518能被14整除，37×37 grid。DINO official小边448对应不同实际长边token数，不称“448 vs518等算力”。保持官方标准化值，记录不同之处。为了公平控制而改变输入形状属于controlled variant，不能将其下降结果写成官方baseline。任何第二分辨率先报告额外特征提取/显存，不偷偷只提高新方法分辨率。证据AD01/AD07、ADC05、ACC03、RMC03。

AnomalyCLIP官方image head在ACC01与论文v12中一致；不能把map max替换后仍写official AC。ReMP test category min-max属于transductive score use，RMC04；不默认删除再声称复现。

## 2. 数据与监督账本

VisA官方`split_csv/1cls.csv`将来作为唯一来源；不重新随机train/test。原件“pipe fryum”映射`pipe_fryum`，其余11键见官方loaders：candle/capsules/cashew/chewinggum/fryum/macaroni1/macaroni2/pcb1/pcb2/pcb3/pcb4/pipe_fryum（ADC01、ReMP data/visa.py7–17）。本轮未下载VisA，实际文件和CSV哈希仍待核。

|模型/环节|外部预训练|AD辅助监督|目标normal预算|目标anomaly预算|
|---|---|---|---|---|
|AnomalyDINO official|DINOv2大规模自监督数据，实际权重待固定|0|K reference，所有增强从该K派生|0|
|AnomalyCLIP VisA official|CLIP图文预训练|MVTec test partition图像标签+pixel masks，prompt learner；确切样本数随checkpoint lineage补齐|scoring0；目标normal用于阈值则另报|scoring/tuning0|
|ReMP-AD VisA official|CLIP图文预训练|MVTec test partition masks，linear projections，3epochs；训练样本数待manifest|K reference，记unique K|0|
|开发诊断（本组）|不额外训练|不更换辅助数据|见下一节，正常query如用于参数设计也计数|最多每开发类12 anomalous queries及其mask，仅诊断；永不回到reference或阈值|

冻结backbone不消除辅助异常监督。任何看过的target正常候选pool（即使最后未选）、正常开发query、校准图、选择/适配图都记入consumed_normal_ids的并集。记R/C/S/A/D五列及去重总数；只报告memory内K不能冒充全部目标数据预算。

## 3. 严格few-shot与部署阈值的可辨识边界

- **Track K-ranking**：reference仅1/2/4/8，pool只按预注册seed uniform选K并读取这K特征，augmentation不增加原图数。研究开发另用了正常/异常query，必须在研究级信息使用表中披露；独立confirmation阶段冻结算法参数，不能再访问开发图。该轨主要报告AUROC/AP/AUPRO。K=1且没有额外目标normal时无法从独立目标normal估计5% FPR阈值，不填造operating-point结果。
- **Track deployment calibration**（本协议设计选项，尚未运行）：每类预留C=32张训练normal，排除于reference与开发query，所有方法共享；B_total=K+32（如另有selection/adaptation则继续相加），必须标成“K reference +32 calibration”，总预算分别33/34/36/40，不能仍叫严格K-shot。normal校准样本数量不是异常标签调出的超参。
- **Zero-shot比较**：AC无target数据scoring独立报；若使用上述target normals定阈值，该完整系统不再称strict target-data-free zero-shot。可另用已披露的辅助normal确定一个冻结阈值检验transfer，不能保证目标FPR。
- 不用reference自匹配距离（常为0）来估计test normal阈值。LOO bank在K-1上得到的分布不等于K-bank，K=1根本无LOO；不能拿LOO声称无条件FPR保证。

部署阈值：对C个held-out正常图的image scores取有穷样本split-conformal上分位数，目标alpha=0.05；排序索引`ceil((C+1)*(1-alpha))`，若索引>C则threshold=+inf并披露退化。C=32时索引32，不插值凑5%；不同模型都独立以同规则校准。不在测试标签上选global/map融合权重或阈值。异常真值只在冻结评分后算TPR/FNR/AP。正常校准样本依赖、distribution shift和小C会破坏理想保证，报告实际FPR与置信区间。
像素阈值另以每张正常图最大pixel score构同类分位数，控制normal image至少一个pixel报警的风险；不是声称控制每像素FPR。AUPRO独立积分至FPR0.3并在端点插值归一化，禁止复用ReMP当前截断曲线重新min-max的实现而不说明差异。

## 4. 开发与独立确认的隔离

PLANNED开发类：pcb1、macaroni1、capsules、cashew（既含论文rotation风险也含对照；选择依据AD02/AD04，非本项目测试成绩）。每类正常/异常各至多12张query，共至多96张；从official test候选先按SHA256(`P2-development-v1|relative_path`)排序预选，不先看结果；不足12则用全部并报告不足，不补挑容易样本。
这些图及标签属于**有标签开发研究**；即使没有梯度训练也不再是独立确认集。冻结IDs/hash后，最终test剩余图为within-category确认；其他8类为cross-category确认，二者分开报。开发图从最终confirmation指标中永久排除，paper official全test对照另列，不混入确认结论。
开发normal query全部计入研究级正常consumption；C=32的独立normal校准不与开发/参考重叠。若某开发类用了12张normal query，研究开发阶段已消费的目标normal总数为K+32+12（未含其他pool/适配）；最终冻结模型的evaluation-time预算K+32与该研究总账并列，不隐去开发信息。开发异常mask只用于stage attribution、connected component面积统计、失败分类；不能选择operating threshold。候选选择允许使用开发指标，但冻结后不能用确认结果回调。

## 5. Reference randomness与统计单位

Controlled seeds=17,29,43，每类由预注册seed置换正常train候选，前8个构nested1/2/4/8；不查看未选normal特征。C校准图先以独立hash保留，均不入reference。论文连续block轨与课程随机轨各报，不能将ADC02的seed字段直接当随机抽样。ReMP controlled用无放回list替代RMC05，改动需明示。
统计以图像/类别和paired reference seed为单位，不把数百万像素当独立样本；mean±sample std至少三seed，报告逐类变化，paired image bootstrap用于区间且说明小样本/三seed不足。所有failed和negative runs保留；不可只报告有利seed。

## 6. 固定日志和评价

逐run记录代码commit、DINO/CLIP backbone与prompt/projection checkpoint SHA、auxiliary source、目标consumed IDs、geometry/crop坐标、patch网格、dtype、seed、mask/rotation/branch weights、sigma和image aggregation、评估版本、所有额外forward、硬件/软件。
输出image AUROC/AP及正常校准阈值处FPR/FNR；pixel AUROC/AP/AUPRO；tiny组按**resize后的GT connected component面积≤14×14像素**预定义，并同时记录每cell占用、原尺度面积，不用观察效果后改bin。按固定阈值整理FP/FN，最终至少20例（类别数不足时如实报告）；原图、GT、native、upsample、postprocess和threshold mask同图展示，图间用固定色阶。
效率分别计reference构建/selection、特征、检索、后处理、峰值GPU显存与bank字节数；同步计时、warmup、batch1、中位数/分位数；feature cache冷/热分开，cache不用于隐藏额外编码成本。
没有结果表填示例数值。硬件和实际运行预算未确认；本轮不启动这些实验。
