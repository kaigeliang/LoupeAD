# 当前状态与待办

2026-11-03：简单双层补检互斥余集验证COMPLETE_VERIFIED / PASS_BINARY_COUNTS_ONLY。182历史已暴露图（136异常/46正常）×3参考、原K4/阈值不变；官方FN102/FP7→补检FN94/FP7，8次救回涉及6图，全部cashew。7次/5图有GT格支持；044/s0为背景峰/边界混合格且无GT支持，单列。186forward、1309秒；33,397独立检查与8/8变化图AI目视完成；审计面积容差实现问题已修正，首轮失败完整保留、科学输出不改。独立`research/two-layer-disjoint-validation` / [PR #42](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/42)依赖#41，已推送未合并；[唯一入口](research/outputs/two_layer_disjoint_v1/README.md)。保留简单候选/对照，不称未见confirmation或原创方法已成立，本轮不追加调参。

2026-11-03：用户授权针对局部缺陷/正常热点问题做新方法小试。独立`research/closed-peak-rescue` / [PR #41](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/41)依赖#40、已推送未合并，C2PR双层闭合峰＋normal-max20补检，原官方报警与像素图保留；128历史开发图×3参考、cal20，零新forward/NN。冻结6dc8895；实际C2PR FN43/FP7对官方51/4，新增3正常FP，NO_GO_FIXED_RECIPE。原始双层简单对照FN42/FP4，但3次救回由非GT背景峰支持；仅development线索。121,403项独立检查通过、数值差0；[唯一入口](research/outputs/closed_peak_rescue_v1/README.md)。

2026-11-03：已有失败逐图分析COMPLETE_VERIFIED：128 query（64正常/64异常）×3参考＋40cal正常＋24参考原图；官方51次FN对应22张、4次FP对应2张。56,199项独立检查通过，AI目视覆盖完整，零新encoder/训练/NN。问题锁定局部缺陷与正常热点混淆及报警读出，尚无新方法有效性主张。独立`research/per-image-failure-audit`继承#39；结果commit `ff82835`，先前两次HTTP408后本轮已补推并核对远端`a79584e`；[PR #40](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/40)依赖#39、未合并；[唯一结果入口](research/outputs/per_image_failure_v1/README.md)。

2026-11-03：渐进判定小试COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE。冻结728124e，32历史开发图、两类seed0，候选19/32早退、与官方零判定差异（FP0/FN3）；但检索48.28ms对完整GPU3.04ms、upper-only24.49ms。8图端到端投影118.67对78.74ms（0.6635×，非实测），两速度门失败。26新forward，独立6,609检查通过，GPU释放，停止固定配方。独立`research/progressive-decision` / [PR #39](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/39)依赖#38、未合并；入口：[结果与复现](research/outputs/progressive_decision_v1/README.md)。

2026-11-03：固定正常上下文正式FP64修正重跑COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE。冻结e8aef34，2,068forward、504预测及两项独立审计通过，六组joint差0。候选AUROC72.12%、PixelAP2.86%、FP31/FN103，对official96.18%/46.84%/FP4/FN51；四保护线全失败。共享延迟621对170ms，耗时约为官方3.65倍。停止本配方，原失败/诊断保留，正常图完整评价。唯一入口：[修正及结果](research/outputs/normal_context_v1/README.md)。

2026-11-03：固定正常上下文数值定位COMPLETE_VERIFIED。冻结1cb8fb7，同capsules/013.JPG、seed1；原失败raw差0.000214099884精确重现，最早分歧在第1层FP32 SDPA（1.03712e−5），之前input/norm1/Q及重复/trace/历史canonical均逐值一致。仅attention FP64的final两序差0，整block FP64差3.29514e−13；84文件/877张量及31,661独立检查PASS。新增10完整forward+1prepare，保守总1067/2200，GPU释放；零GT/NN/检测评价。原ENGINEERING_INCOMPLETE及容差保持，不自动恢复五臂；后续修正需新冻结和一致重编码。独立`research/normal-context` / [PR #38](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/38)；唯一入口：[实际检查、数值定位与复现](research/outputs/normal_context_v1/README.md)。

2026-11-02：Δ-Memory设置九臂小试COMPLETE_VERIFIED / SMALL_POINT_GAIN_UNCONFIRMED。冻结558276f，仍在`research/delta-memory` / [PR #37](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/37)（依赖#36，未合并）。严格K参考方差平衡+晚融合AUROC96.3216%，原版96.2728%，仅+0.0488pp；正常FP同为4/192，FN47→46（救3、丢2）。五项99%区间均跨零；同设定Q96.3379%、双层平均96.8913%，原始双层平均97.1191%。28,944预测/21,148指标检查PASS，216像素敏感度检查无flag；CPU-only751秒、零新encoder。旧版96份受保护文件保持，结束本轮固定矩阵，不追加测试驱动调参。唯一入口：[设置小试结果与复现](research/outputs/delta_memory_settings_v1/README.md)。

2026-11-02：Δ-Memory五臂小试COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED，固定配方不晋级。独立分支`research/delta-memory`，[PR #37](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/37)依赖#36、未合并；科学冻结`870421a`。Δ融合Image AUROC96.27%，官方96.18%，独立平均97.12%，Q对照96.13%；四个调整后区间均跨零。正常FP同官方4/192，FN51→47；对独立平均少11FP但多16FN。零新encoder/训练，4032token匹配和7325统计检查通过；纯Δ对照1项像素AP数值flag保留披露。唯一入口：[结果、边界与复现](research/outputs/delta_memory_pilot_v1/README.md)。不扫参、不扩矩阵，旧BNM停止结论保持。

2026-11-02：BNM及四强对照小试已完成并独立核验，COMPLETE_VERIFIED / NO_GAIN_ESTABLISHED；当前固定配方不晋级。独立分支 `research/bnm-pilot`，[PR #36](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/36)待集成；冻结实现e0d1c6a、来源名单9dd1c55。两类K4、三组参考、128测试原图＋40正常demo校准；364前向、504官方重放零误差，匹配/指标独立核验PASS，GPU已释放。BNM Image AUROC95.30%，官方96.18%，独立平均97.12%；正常图已纳入评价，保留全部得失。唯一入口：[BNM小试](research/outputs/bnm_pilot_v1/README.md)。不调参、不扩矩阵；旧停止实验不重启。

用户追问后的来源核验与事后诊断已完成：官方96.18%确为本轮受控实现结果，非论文总表。零新增encoder；全排序对和384条保存地图显示capsules主要损于中层max，cashew主要损于共同token约束造成的跨图排序；空间诊断不支持把cashew统一解释为“转离缺陷”。新脚本/回执接入同一[BNM入口](research/outputs/bnm_pilot_v1/README.md#用户追问后的事后诊断官方来源与排序损失)，原停止结论及封存产物保持。

文档更新：2026-10-27。本轮按用户修订的共享效率标准完成MVTec补测与基线收尾；原独占方案/NOT_RUN和全部历史负结果保留。DINOv3对照仍未运行；课程/论文提交及人工验收另计。分工见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

研究评价维护（2026-10-25）：用户要求将研究价值、机制证据与baseline替换分开，标准已整理至[研究路线§7](docs/RESEARCH_SCOPE.md#7-继续收窄与停止条件)。当前ContextNormal保持原协议与原停止条件；新增框架不追溯改判、不追加实验。该文档变更只定义评价框架，不授权新实验；结果状态以对应回执和下表为准。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| kliang-server 旧产物清理 / 本线程 | COMPLETE：原 CV 清理 208,923 文件 / 282.07 GiB；后续 AIAA4220 与 When to Step In 清理 101,697 文件 / 62.59 GiB；保留记录及归档核验通过 | [PR #24](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/24)清理记录归档；[原 CV 回执](research/archive/20261026-server-cleanup/receipt.json)、[另两项目回执](research/archive/20261026-server-cleanup/other_projects.json)。两轮记录均保存在服务器与 Mac；2026-10-26 最终可用空间快照 361.46 GiB（非当前测量）。旧权重/数组已退役，重算需重新取得或生成，历史结论不变 |
| DINOv2/DINOv3真实小缺陷对照 / 本线程 | PARTIAL / V3_BLOCKED：V2对照完成；本线程已确认原申请被拒，未取得已授权V3权重，V3未运行 | [唯一入口](research/outputs/backbone_real_defects_v1/README.md)；[PR #23](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/23)仅归档V2对照和冻结准备代码。2026-10-27服务器811份V2产物哈希核验通过，无V3目录/回执。本轮未重新查询HF申请；无V2/V3配对指标或V3收益结论，合并不触发后续实验 |
| 局部信息路径 / 本任务 | COMPLETE / ENGINEERING_PASS / LATE2_NO_GO；[PR #22](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/22)负结果归档；本轮保存向量复算通过，非人工科学验收 | [唯一入口](research/outputs/locality_intervention_v1/README.md)：392次前向已完成、GPU已释放；远处稳定性0/4组通过、局部合成保留10/10组通过；第二公式复算通过，停止当前候选，不扩参/训练 |
| ContextNormal局部机制 / 本任务 | COMPLETE / NO_ADDED_VALUE_ESTABLISHED；[PR #21](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/21)诊断归档；本轮CPU复算通过，非独立人工验收 | [机制检查](research/outputs/context_normal_mechanism_v1/README.md)：8正常+8异常完成，Context/Center局部AUROC 0.859/0.969；仅1异常具干净GT外环；不晋级、不扩实验 |
| 正常结构与缺陷上下文 / 本线程，独立agent复核 | EVALUATED_POST_SEAL / NO_GO：三新臂输出均等于HF，0误报减少、0新增漏检；独立结果验收通过 | [研究路线§5.2.6](docs/RESEARCH_SCOPE.md#526-新候选用正常对应区域验证报警)：实际检索336个query条件/19942cells；6699原报警仅815满足几何条件，407 FP中仅48可处理且全部candle；没有任何报警满足全部witness支持。当前v1收尾；不调阈值、不扩矩阵，后续仅另立有依据的新方案 |
| 经典 MVTec AD P1/P2 / 收尾 | 数值与模型视觉验收完成：435组/58,725预测、21像素oracle、30例覆盖15类；共享效率已完成并审核通过：195组/4,680次计时/7,890forward，20.05分钟；修订后的基线收尾完成，原独占NOT_RUN保留 | [唯一入口](research/outputs/course_p1p2_mvtec_ad_v1/README.md)；[PR #25](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/25)已合入dev。[修订收尾回执](research/outputs/course_p1p2_mvtec_ad_v1/closeout/receipt_shared.json)；[PR #27](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/27)。仅kliang-server完成195组×8图×3遍；score/map误差0、mask差异0。原独占方案/回执与模型结果保持；人工验收和提交另计 |
| 十二类 P1/P2 / 本线程补充交付 | BASELINE_CLOSEOUT_VERIFIED：348 class-config；52,258预测、32,436嵌套检查、42组oracle、20例模型视觉复核及isolated效率通过 | [执行入口](research/outputs/course_p1p2_visa12_v1/README.md)：补充QA已完成：78个class-config/624图isolated efficiency，分数差0；旧六类数值复用PASS，历史字节连续性仍UNKNOWN |
| B2 moving crop / 本线程 | COMPLETE / NO_GO：`ab25873`，12,554次forward、778.33秒、峰值2.51GiB；168项评价及684项独立图像/阈值复算通过，GPU已释放 | [研究入口](research/outputs/p3_crop_boundary_v1/README.md)：chewinggum/K4/3seed/4condition；七臂，最多12,740forward/1小时。v1 coverage NO_GO保留，v2只在clean-reference范围准入；按冻结联合门槛不晋级；不扫参、不扩矩阵，收益和召回/定位代价见结果 |
| P3逐图归因与参考来源 / 本线程 | COMPLETE：零forward/GPU；744项复算、1126份历史哈希、696次1NN parity通过 | [诊断入口](research/outputs/p3_crop_boundary_v1/README.md)：moving新增漏检非裁掉；定位诊断净下降89.2%来自OOB whole-only子集。R暂缓；后续单一回退对照见下行 |
| Moving→Static单一回退 / 本线程 | COMPLETE / MECHANISM_ONLY_NO_GO：回退local PRO5 +7.55pp，但相对MovingHi净增1次FN和1次FP；零forward/GPU | [结果入口](research/outputs/p3_crop_boundary_v1/README.md)：独立复算通过；停止候选，交付负结果与共享校准影响给论文审阅；不扫参、不扩类 |
| 正常子空间方向 / 本线程 | COMPLETE：PCA_NN有AUROC/FPR/PixelAP收益，但AUPRO保护失败；PCA99也未晋级 | [执行入口](research/outputs/course_p3_subspace_v1/README.md)：14040分数、900图像/组件与360原始重建审核通过；本版本不扩展，零新GPU/encoder |
| EA_split校准与后续读出研究 / 本线程 | CLOSEOUT_COMPLETE / EXPERIMENTS_PAUSED_BY_USER：已有收益、失败原因及适用边界已整理；保留EA50/EA203对照，未晋级后续修正 | [收尾与对照交接](research/outputs/course_p3_ea_closeout_v1/README.md)：暂不运行/排队新实验；历史待办不再生效；另一个方向按封存对照契约复用 |
| 十二类 P3 / A，B 复核 | 共同协议和数据审计已合入；来源/近重复组资格、候选和执行条件未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：接入[数据审计](research/course/visa12_v1/README.md)，完成候选及消融取舍；R/L/BNET 不因文档合入获得运行授权，BNET 仍为 DISCUSSION_ONLY / NOT_RUN |
| 课程到 CVPR 可行性 / A统筹，后续B复核 | COMPLETE_VERIFIED：原12臂21600行/216校准组；同特征6头129600行/1296校准组，独立CPU审核PASS。两项解释检查有结果，研究GO未建立 | [研究路线§5.2.3](docs/RESEARCH_SCOPE.md#523-同特征强简单对照与两个研究关口)。新增[64图局部诊断§5.2.5](docs/RESEARCH_SCOPE.md#525-局部高响应与已命中小缺陷保护)已完成并独立核验，pixel-supported同样NO_GO；[真实错误桥接§5.2.4](docs/RESEARCH_SCOPE.md#524-排序与真实错误及小缺陷保护)已完成：同库Hi/Lo存在双向错误变化；top-only五门槛全失败。异常/shift仅为旧development回放，无独立确认；不自动扩参。冻结source2ba857a及独立服务器run根`/data/disk1/home/kgliang033/runs/cvpr_feature_method_controls_normal_v1_20261024`保留；历史PID见启动回执，不据旧PID操作。不自动扩参或重跑 |
| MVTec AD 2 / B，A 复核 | PREPARATION_PLANNED | 按[接入清单](docs/TEAM_WORKFLOW.md#4-mvtec-ad-2接入准备)完成来源、manifest、loader 和正常图 CPU 检查；正式评价和官方提交未运行 |
| 课程论文初稿 / 既有写作任务 | 独立 `aiaa3201-paper-draft` 已有8页正文+1页参考文献编译初稿及未提交修改 | 本线程保留该副本；本次补充QA与研究结果通过PR交接给写作，不冒充已整合或正式提交 |
| Demo / 外部提交 / A+B | PENDING | 本地论文写作之外，Demo、Overleaf 同步及 Canvas/arXiv 提交另行安排；交付要求见[课程要求](docs/COURSE_REQUIREMENTS.md) |

原六类已用于开发；新增类中的 pcb1/macaroni1 有历史 pilot，不能将新增六类整体称为未见 holdout。基线旧流水线已结束；保护冻结源码/输出，不争用服务器资源，不重启 RHPM/RDR/DPM 等已停止版本。

既有写作任务及其自动跟进独立维护，本线程未修改自动化。基线矩阵及本次补充QA已完成；后续写作整合应引用本次结果并保留旧计时、模型视觉审阅与人工验收的区别。

## 分支与交接

2026-10-27 资源规则维护：按用户要求，AGENTS 已明确共享服务器默认积极利用可用算力、允许普通实验同卡并发并在预算内提高并行度；不因其他 PID 存在就阻塞普通任务。MVTec 独占效率仍需满足冻结测量条件，本次仅修改规则，未运行新实验。

2026-10-27 批量集成：按用户授权处理 PR #18–#24；#19、#20、#18、#21、#22、#23 已通过各自最新 GitHub CPU 检查并合入 dev，#24 交付最后的状态协调与清理记录。[合并前核验回执](research/archive/pr18_24_merge_review.json)记录复算、文件完整性与限制；最终合并及 CI 状态以各 PR 为准。279 份冻结代码/证据保持原字节，仅修正磁盘相关测试夹具并增加低磁盘拒绝测试；未运行 GPU、新模型前向或修改报告/Overleaf。工程合入不等于新增人工科学验收。

2026-10-25 集成：按用户授权审查并合入 [PR #17](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/17)（`223c1bc`）。收尾规则及5个冗余入口/一次性脚本清理已生效；与最新dev合并后的资料、链接、依赖及Git恢复检查通过，原有测试和实验文件不变。删除原文见[恢复记录](research/archive/20261025-repository-hygiene/recovery.json)；此为代码/资料审查，不是新增实验或人工科学验收。

2026-10-25 集成：PR #16已转为Ready并合入dev（`d3f51da`，审阅head `bd0e099`）。11项合成测试、分析器/审核器自检及保存结果独立复核通过（504 cells、57,600配对、36,000排序记录）；交付哈希一致，无合并冲突。GitHub未配置CI检查。HF top-only五项保护门槛全部失败，保留NO_GO及开发集证据边界；原maps/GT及bootstrap未独立重建。main、MVTec冻结源码/产物、既有基线和EA50/EA203保持；未启动实验或操作服务器流水线。

2026-10-25 集成：PR #15已作为准备/执行基础设施合入dev（`fa0df93`），不是完整基准验收；PR #14冲突按最新dev状态协调后已合入（`1087446`）。审阅与保护检查见[回执](research/archive/pr14_15_merge_review.json)。

2026-10-24 集成：PR #9→#10→#11→#12→#13已按依赖顺序合入dev；该轮#14独立保留，main不变。审阅依据及检查限制见[机器回执](research/archive/pr9_13_merge_review.json)。

历史核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `research/locality-intervention` | 局部信息路径完整实验与负结果；[PR #22](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/22)已合入 dev；运行及数值核验完成，固定末2层候选NO_GO；团队科学验收待完成 |
| `main` | 稳定里程碑 `e46d168`；本轮不合入、不修改 |
| `ci/cpu-checks` | [PR #19](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/19) 已合入 dev：轻量 CPU CI及后续ContextNormal测试已配置；最新GitHub检查通过，详情见PR Checks，不操作服务器或启动实验 |
| `dev` | A串行集成；保留已验收十二类基线、EA50/EA203与全部负结果；合入基础设施不等于新实验验收 |
| `exp/mvtec-ad-p1p2` | [PR #15](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/15) 已合入；保留运行冻结commit，后续结果另行验收；不以合并触发实验 |
| `research/course-to-cvpr-roadmap` | [PR #14](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/14) 已合入dev；正常图诊断完成，不宣称检测收益或CVPR研究GO |
| `research/rank-error-bridge` | 前轮[PR #16](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/16)已合入dev；本轮[PR #18](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/18) 已合入 dev：64图诊断负结果已核验，追加ContextNormal正常CPU接口及全量preflight PASS、跨主机对齐与完整fit预算；完整正常fit已完成独立验收，正常encoder parity误差0、完整测试H与四臂预测评价完成、真实效果为零变化NO_GO，原有独立结果验收记录保留，本轮仅工程审查归档 |

PR #9–#13及旧基线/裁块/文档任务的十个历史分支已于2026-10-24归档删除；冻结提交保留于远端 `archive/2026-10-24/<原分支名>` tags，可据tag重建分支。含未跟踪产物/缓存的本地目录保留，不能据旧分支表删除目录。
本次文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付；已对照 #6/#8 消解状态冲突，保留论文写作授权与最新研究结论。审核通过 66 项 CPU 测试、1,280 项 compact 独立核算、369 份冻结证据及 25 份交付文件哈希检查；未重跑 GPU。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

2026-10-26：按用户要求撤回本轮部件代理实验、人工标注页及对应脚本/测试/文档，停止继续开发。此前ContextNormal、基线、课程报告保持。已提交内容可由Git提交 `5ea3b94`（初版 `1ea7d6d`）恢复；本轮未跟踪缓存移至本机回收站 `~/.Trash/aiaa3201-semantic-qualification-withdrawn-20261026-130647-3da51f`，核对73份非环境文件哈希一致；仅停止本轮页面服务PID3081。

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。
