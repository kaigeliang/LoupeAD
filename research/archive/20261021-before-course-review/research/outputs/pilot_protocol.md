> **2026-10-21 最新执行计划**：用户已将目标明确为通用改进插件，先对 AnomalyDINO、AnomalyCLIP、ReMP-AD 做共同数据上的逐阶段诊断。旧主方向/备选顺序作为历史保留；现行计划、资产状态与权重阻塞见 [三模型 CPU 准备](three_model_cpu_prep/README.md)。当前只准备，不运行真实 encoder 或 GPU，不训练；共享机制/插件有效性仍未验证。

# 三个最小pilot规格

状态全部 **PLANNED**，本轮没有实现或执行。所有划分、预算、阈值、统计和output schema继承comparison_protocol；不再增加第四个pilot。只有未来明确启动受限推理时才执行，当前不给出伪结果。

## P1 / 第一优先：增强的异常语义与容量效应分离（H01）

**问题**：AnomalyDINO agnostic的错误能否具体归因于“reference旋转生成了危险近邻”，而非一般覆盖不足？依据AD04/ADC01–04。

**数据与运行范围**：开发类pcb1/macaroni1/capsules/cashew（实际键`macaroni1`），每类最多12 normal+12 anomaly query，query IDs预先hash冻结；K∈{1,4}、3reference seeds（17/29/43）；S/14小边448 official geometry首跑，只需一个backbone。C=32阈值轨与K-ranking轨分开。固定query、weights和mask路径；这些有标签开发图永不计入独立确认。

**对照**：A0 official agnostic八角度；A1同K无旋转（official informed/masking_only VisA）；A2原patch重复8份（bank size控制，理论1NN应不变；只作为数值sanity）；A3八角度bank压到A1相同patch数，分别random及greedy coreset；记录selection成本。若A1已足够，不做adaptive scoring。原始patch必须保留来源，压缩中是否保留原始patch单列。

**观测与导出**：每query pre-mask patch distance d0/daug、match reference/image/angle/xy、mask、native-grid与整图top1%，post map；对开发GT component记录面积/每cell重叠。计算delta=d0−daug，坏变换来源命中比例（仅分析用GT）；正常query的同样delta用作反证。不能只列“改善样例”。不重复归一化每张热图来制造视觉提升。

**主要判据**：paired seed mean的image AP/AUROC与tiny/component localization/AP，normal-only threshold FPR/FNR（扩展预算轨）；报告全部类和normal损害。任何涨点只是候选进入下一阶段的必要条件，机制归因还要求坏match来源与对照支持。

**反证和停止**：A0/A1差异被mask/warp边界/容量控制解释；缺陷在d0也无信号；简单A1达到全部潜在候选效果；normal-only指标不能区分合法姿态变化和异常姿态。满足任一则不提出新算法，写负结果与退出建议。不得借GT选类别专属角度后声称label-free selector。

**资源上限**：至多96unique query；每设置只重算bank/search，query特征复用且cost日志披露；1/4shot×3seed×4类，8view reference；0optimizer updates。运行前检查hardware/weight SHA/显存再设wallclock；当前未知不虚构GPU秒数。不排队训练。

## P2 / 备选：raw→map→image的信号生存审查（H02）

**问题**：小缺陷FN究竟在feature/scoring、空间后处理还是image route产生？AC03只能给线索，ACC01/ADC03/RMC03给不同接口。

**范围**：沿用P1的预注册96unique query，先AnomalyCLIP正确MVTec-trained checkpoint；AD缓存作为对照。若没有合法checkpoint或tiny组件样本，不扩大数据集，标BLOCKED或降低方向优先级。ReMP当前仅协议，不自动训练来补checkpoint。

**控制序列**：固定weights/reference/geometry，导出native score→bilinear无滤波→sigma4 map；保持官方image score。同时offline比较native max、native top1%、post-map max、固定0.5 global/local fusion（分数尺度只用独立正常校准）；一次只换一个阶段。第二分辨率作为独立消融，不能与后处理一起改变。AD image route不经过sigma，所以若image score随sigma变，先排查实现问题。

**观测**：每GT connected component在各阶段的最大响应及对邻域正常背景的rank/margin、pixel AP/AUPRO、component recall@normal-only threshold、image/FPR/FNR；保存统一色阶的stage panels。tiny定义在comparison_protocol预注册。global FN而local response存在要逐同图确认，不能用两个category AUROC之差代替。

**机制边界**：若native已有rank分离而post丢失，支持postprocess阶段问题；若native各类score都无差，不足以区分feature缺失和scoring错误，需要后续冻结feature的另一简单score control，不能越过证据称feature一定失败。只凭map有高响应也不等于图像级异常判别充分。

**停止**：max/top1%/关闭平滑/等成本分辨率已解释全部收益，则只保留简单baseline；FP同幅增加、native无信号或无tiny支持则停止该创新。不同模型损失阶段不同则不做共享模块。SPDL重叠与副作用必须保留（RW06–07）。

**成本**：既有CLIP前向一次/query，导出local/global；offline聚合不额外编码。feature缓存磁盘单列。训练0，GPU资源未知，当前未执行。

## P3 / 暂缓：coverage versus utilization（H03）

**触发**：P1显示reference作用明显但增强不是主要解释，且同K重复seed确实产生不同normal误报；否则不运行。

**范围与对照**：AnomalyDINO，P1相同query，K4/8和3seed；同K分别全bank、same-size random compression、coreset、nearest-template。控制unique图数、读取过的normal pool、reference增强、patch容量、分辨率。增加K只做单独budget曲线。

**观测**：固定query误差随reference替换的轨迹、nearest距离分布、source coverage、bank压缩删除的normal mode、异常被“吸收”与normal FP恢复数量；按unique query做paired分析。

**判定**：换成包含缺失normal mode的reference才改善，支持coverage线索；同一K全bank已有可用邻居而受控score改变能改善且不牺牲稀有normal，才支持utilization方向。用GT定位reference好坏只可作为oracle上界，不可转成可部署selection证据。两类解释可仍不可区分。

**反证/停止**：常规random/coreset/nearest-template已足够，或者需要偷看更大normal池/最终异常标签才有效；不做“memory purification”新主张。ReMP ICTR高度相邻，不重新发明（RM01、RW01、RW09）。

**成本**：复用frozen features，无训练；额外coreset构建/search与bank size报告。硬件预算确认后才运行。

## 未来pilot必须产出的记录

`config.json`、`consumed_data_manifest.json`、`weights_manifest.json`、`environment.json`、`stage_scores`、统一色阶panels、完整结果与失败日志、decision(go/no-go)。本轮这些文件均不存在，不以模板或空结果假装已运行。
