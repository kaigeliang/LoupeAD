# 当前状态与待办

文档更新：2026-10-29。多尺度区域10臂完整CPU预测/评价完成：115200测试分数、720指标单元，0GPU。REGION误报407→352、FN908→908，但新增67次含小缺陷漏检、丢失19次旧small组件命中；机制和操作点门均NO_GO。代码/seal独立agent复核通过，完整结果的同作者一致性审核通过，独立数值结果复核未完成。直连恢复和旧镜像失败均保留；追加封存分数归因：59/67次新small-FN有独立单尺度报警；固定REGION排序保住全部原small报警至少需513 FP，不能靠单调阈值调节实现原目标。新增15次实际局部命中损失的CPU诊断完成（12原图/19组件）：盲选峰值blob均与small相交；624项比较、208项汇总复核通过。位置/分支贡献仅有条件性线索，三次无匹配正常对照，尚无已验证排序改善；原NO_GO不改判。REGION版本停止；RGB上下文/中心配对CPU资格检查已完成并NO_GO：11737个blob、5臂，0GPU。旧15次有互补线索，但未优于FULL_RESID与原HF峰值，capsules对照稀疏；33样本数值和37480项比较复核通过，未建立新报警器。RGB弱区间辅助HF六臂完整CPU评价亦已完成NO_GO：FP407→393、FN908→920，49次新small FN/15次组件hit损失；强区间保护成立但弱小缺陷仍受伤，69,120分数第二公式复核通过，版本停止，零GPU。分工见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

当前追加：局部配准正常见证六臂完整CPU资格检查已完成 `NO_GO_REGISTERED_NORMAL_WITNESS`：FP407→343，但FN908→1129，新增128次small图像FN（37原图）/丢失151次small组件hit；原15次损失2次。57600项决策与有界480残差/24次穷举配准复核通过。0GPU，原HF阈值不变；停止该版本、不调阈值或扩大训练。唯一说明仍为研究路线§5.2.7。

当前探索：**坐标修复后的完整向量六臂重测已完成，仍为NO_GO。** 旧yx/xy错误使11473/11520条查询位置错误，旧结论继续失效、原字节保留；新结果单独来自正确位置。用户授权的4923视图补编码完成（626.40秒、正常parity maxabs4.87e-6），71参考库复用，GPU已释放。11520对CPU匹配及36次完整库距离审核通过；55次固定拟合全部收敛，864指标单元/6048第二公式检查和588配对汇总复核通过。LOCO small AUC：RAW_HF95.9346%、SCALAR95.8522%、DIRECTION90.8228%，方向−标量−5.0294pp，95%CI[−6.3000,−3.8284]pp，四门均失败。相同192 FP的oracle诊断点，DIRECTION新增776/挽救127次small FN，small FN617→1266；不构成部署改进。GROUP5方向也未优于标量，不能推出backbone没有信息。修正CPU定位诊断仍有效：原670次small FN中234次真正峰值在小GT；固定正blob K3/K5未增加这组漏检覆盖。此版本停止，不自动扫参或新增GPU。后续保存预测CPU分解已完成：同一fold内配对方向差距4.9208pp（原pooled4.6039pp），SCALAR仅0.0361pp；fold概率混合不是主解释。GT外子组承载60.41%的方向差距，小GT内仍差4.7196pp；这不是监督错配的因果占比。小GT内oracle新增242/挽救54次small FN；训练异常点26.70%–32.55%在GT外，是否构成错误局部监督尚未识别。31104指标行、23328二公式/12096分区重构/5652汇总检查通过，旧输入哈希不变，零新拟合/预测/GPU。唯一说明仍为研究路线§5.2.7；固定query参考敏感性CPU诊断随后完成：11520向量×3原K4库=34560匹配，原库11520条精确复现、108完整库直接审核、1437重复位置一致及1276汇总检查通过。严格距离+HF匹配91对，真small更稳定比例：距离波动49.45%、方向60.44%，capsules方向相反；小GT内方向敏感性与相对跨类排序损失平均Spearman仅+0.133（58/72有效单元），未建立主要成因或新报警规则。末尾JSON序列化故障保留原日志，已由独立公式审核器从保存数组恢复有效回执；未重跑生产匹配。全程零训练/encoder/GPU；不晋级统一稳定性撤警，用户已授权局部监督/类别读出CPU受控拟合；5标签条件×4读出×11既定划分=220次CPU拟合及审核已完成，全部收敛；逐划分同样本/同权重、11划分目标GT隔离检查通过，历史两对照预测误差0。保持386维与标签不变的BLOCK使LOCO small AUC90.7733→95.7594%，同类/跨类差距4.9208→1.2167pp，主要支持块尺度/有效正则化解释；POINT_GT重标降至86.1626%，虽优于等正例数量sham，未修复图像报警。BLOCK仍约等于SCALAR95.8067%；PCA16为96.1766%但新增116次small FN、丢失38次原组件命中，诊断完成、不晋级方法。保存模型460800预测复算、86400第二公式指标和8400汇总检查通过；全部旧NO_GO保留，0 encoder/GPU，不自动扩拟合。

当前追加已完成：固定标量×投影选择2×2 CPU资格实验44次拟合全部收敛，NO_GO_FIXED_ANCHORED_READOUT。沿用960原图、11划分及逐划分同样本/权重；主候选ANCHOR_PCA16跨类small AUC96.1308%，相对SCALAR+0.3241pp但95%条件CI[−0.3431,+1.0327]pp，新增109次small FN（48原图）并丢失32次组件命中；逐类和保护门未过。锚定相对联合PCA变化近零，PCA优于本次固定随机投影但未建立净保护收益；停止本线性头、不扫参，不按次比较换赢家。115200模型预测复算、21600第二公式指标和2100汇总检查通过，0 encoder/GPU。唯一解释和复现入口仍为研究路线§5.2.7。

当前事后重评及 BOX14 逐例 CPU 诊断完成（2026-10-29）：BOX14 相对 HF 总 FP−92/FN−11，新增65／挽救82次 small（原已检出损失1.92%，44原图）。65次中52次原报警仅由 TOP2007 触发；7次真正丢失既有 small 局部命中、共8组件，均属于另外13次峰值过门而区域不过门的样本。candle 16次中15次 TOP2007-only；bright有11/19次 BOX14 从clean报警变为漏检，shift有12/22次clean两者均漏、仅HF在shift新增报警，22次原生GT像素均未减少。11520坐标/框核验、18正常秩、210混淆数及29历史文件哈希核查通过；0新预测/拟合/bootstrap/GPU。有限损失方案已固定：净收益、gross small损失上界3%、逐类/条件护栏；新cohort身份待定，验证NOT_RUN。当前candle FNR+2.75pp、bright+4.67pp仍超拟议护栏，未晋级为鲁棒替代。EA50/EA203仍保留课程系统优先级；原NO_GO不改判，不重启旧路线。唯一说明/证据/复现入口见研究路线§5.2.7。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| 多尺度区域检验 / 本线程 | COMPLETE_CPU / NO_GO；115200分数，零GPU；代码/seal独立复核通过，结果一致性审核通过 | [唯一入口：研究路线§5.2.7](docs/RESEARCH_SCOPE.md#527-多尺度区域检验资格协议与-cpu-准备)。FP少55，但67次新small FN/19次组件命中损失；未优于全部简单对照。15次真实局部命中损失诊断已完成：候选仍在，简单峰值/环带/W-H一致性不足，RGB配对5臂资格检查已完成NO_GO：旧难例有互补线索，但遮挡未优于完整块残差；另行辅助融合六臂已完整评价NO_GO：FP少14但FN多12，新small FN49次；不混淆前一阶段的无报警资格检查。旧版本停止；配准正常见证六臂亦完成NO_GO：误报少64、漏检多221；保护失败，版本停止 |
| 正常结构与缺陷上下文 / 本线程，独立agent复核 | EVALUATED_POST_SEAL / NO_GO：三新臂输出均等于HF，0误报减少、0新增漏检；独立结果验收通过 | [研究路线§5.2.6](docs/RESEARCH_SCOPE.md#526-新候选用正常对应区域验证报警)：实际检索336个query条件/19942cells；6699原报警仅815满足几何条件，407 FP中仅48可处理且全部candle；没有任何报警满足全部witness支持。当前v1收尾；不调阈值、不扩矩阵，后续仅另立有依据的新方案 |
| 经典 MVTec AD P1/P2 / 本线程，独立 agent 复核 | 已记录 PIPELINE_RUNNING：数据双审核与CPU preflight通过；固定009a6ea，历史启动PID940064；本次合并未重新查询运行态，结果尚未验收 | [唯一入口](research/outputs/course_p1p2_mvtec_ad_v1/README.md)：15 类、435 class-config、58,725 预测；20 calibration +10 AE validation/类；数据/权重/协议审核后运行，优先于 P3 扩展 |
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

2026-10-25 集成：按用户授权审查并合入 [PR #17](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/17)（`223c1bc`）。收尾规则及5个冗余入口/一次性脚本清理已生效；与最新dev合并后的资料、链接、依赖及Git恢复检查通过，原有测试和实验文件不变。删除原文见[恢复记录](research/archive/20261025-repository-hygiene/recovery.json)；此为代码/资料审查，不是新增实验或人工科学验收。

2026-10-25 集成：PR #16已转为Ready并合入dev（`d3f51da`，审阅head `bd0e099`）。11项合成测试、分析器/审核器自检及保存结果独立复核通过（504 cells、57,600配对、36,000排序记录）；交付哈希一致，无合并冲突。GitHub未配置CI检查。HF top-only五项保护门槛全部失败，保留NO_GO及开发集证据边界；原maps/GT及bootstrap未独立重建。main、MVTec冻结源码/产物、既有基线和EA50/EA203保持；未启动实验或操作服务器流水线。

2026-10-25 集成：PR #15已作为准备/执行基础设施合入dev（`fa0df93`），不是完整基准验收；PR #14冲突按最新dev状态协调后已合入（`1087446`）。审阅与保护检查见[回执](research/archive/pr14_15_merge_review.json)。

2026-10-24 集成：PR #9→#10→#11→#12→#13已按依赖顺序合入dev；该轮#14独立保留，main不变。审阅依据及检查限制见[机器回执](research/archive/pr9_13_merge_review.json)。

历史核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `main` | 稳定里程碑 `e46d168`；本轮不合入、不修改 |
| `research/multiscale-region-qualification` | 本轮10臂协议/预检`154c47b`、完整CPU执行源码`96efa6a`；未合并dev、未改旧PR #18，TAI直连恢复后完整评价NO_GO；失败证据保留，结果交付尚未合并dev |
| `dev` | A串行集成；保留已验收十二类基线、EA50/EA203与全部负结果；合入基础设施不等于新实验验收 |
| `exp/mvtec-ad-p1p2` | [PR #15](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/15) 已合入；保留运行冻结commit，后续结果另行验收；不以合并触发实验 |
| `research/course-to-cvpr-roadmap` | [PR #14](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/14) 已合入dev；正常图诊断完成，不宣称检测收益或CVPR研究GO |
| `research/rank-error-bridge` | 前轮[PR #16](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/16)已合入dev；本轮[Draft PR #18](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/18) → dev：64图诊断负结果已核验，追加ContextNormal正常CPU接口及全量preflight PASS、跨主机对齐与完整fit预算；完整正常fit已完成独立验收，正常encoder parity误差0、完整测试H与四臂预测评价完成、真实效果为零变化NO_GO，独立结果验收通过，不自动合并 |

PR #9–#13及旧基线/裁块/文档任务的十个历史分支已于2026-10-24归档删除；冻结提交保留于远端 `archive/2026-10-24/<原分支名>` tags，可据tag重建分支。含未跟踪产物/缓存的本地目录保留，不能据旧分支表删除目录。
本次文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付；已对照 #6/#8 消解状态冲突，保留论文写作授权与最新研究结论。审核通过 66 项 CPU 测试、1,280 项 compact 独立核算、369 份冻结证据及 25 份交付文件哈希检查；未重跑 GPU。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

2026-10-26：按用户要求撤回本轮部件代理实验、人工标注页及对应脚本/测试/文档，停止继续开发。此前ContextNormal、基线、课程报告保持。已提交内容可由Git提交 `5ea3b94`（初版 `1ea7d6d`）恢复；本轮未跟踪缓存移至本机回收站 `~/.Trash/aiaa3201-semantic-qualification-withdrawn-20261026-130647-3da51f`，核对73份非环境文件哈希一致；仅停止本轮页面服务PID3081。

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。
