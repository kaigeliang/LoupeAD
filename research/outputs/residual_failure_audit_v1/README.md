# 强基线的残余错误诊断

本轮从已完成局部融合的冻结结果出发，检查剩余错误属于局部命中/整图决策脱节、reference不稳定，还是现有臂的共同盲区。主基线为简单平均，global covariance为敏感性对照。这里只做CPU诊断，零新前向；不改旧方法、阈值或结论，不把复核队列中的错误当作已经修正。

执行范围、固定25%复核配额、margin与随机强对照、数据边界和停止条件见[协议](protocol.json)。结果与复现均在此入口；当前状态见[TASKPLAN](../../../TASKPLAN.md)。四类96来源均为已曝光development，3seed不构成独立重复。

## 相邻工作与新颖性边界

2026-10-28检索，只将实际阅读范围当作证据：

- **AUTHOR_LIMITATION / VERIFIED（论文相应段落）**：[AnomalyDINO v2](https://arxiv.org/html/2405.14529v2)，§4.2（并引用C.2）与Appendix B.2已讨论top-1%聚合与reference未覆盖正常模式的问题。因此“换聚合”或“reference有影响”本身不是新贡献。
- **AUTHOR_RESULT / VERIFIED（摘要与§1；未独立复现）**：[Towards Adversarial Robustness and Uncertainty Quantification in DINOv2-based Few-Shot Anomaly Detection v1](https://arxiv.org/html/2510.13643v1)已研究AnomalyDINO的对抗脆弱性及Platt scaling不确定性。不能把“加置信度”当作空白；其监督/校准预算与本任务的normal-only约束需要单独核查后才可直接比较。
- **AUTHOR_RESULT / VERIFIED（仅官方摘要；未全文审读/复现）**：[ProCon v1](https://arxiv.org/abs/2607.04894v1)使用soft normal projection、扰动memory及跨层共识。单纯增加reference ensemble或一致性不足以主张新颖。
- **AUTHOR_RESULT / VERIFIED（仅官方摘要；未全文审读/复现）**：[SPARC v1](https://arxiv.org/abs/2608.18585v1)研究少量verified-normal图的空间子空间shift校正，明确无工程shift的基准收益较小且混合；不将其shift结果借作当前clean数据的预期收益。
- **AUTHOR_RESULT / VERIFIED（仅官方摘要；未全文审读/复现）**：[Leave-One-Out-, Bootstrap- and Cross-Conformal Anomaly Detectors v4](https://arxiv.org/abs/2402.16388v4)已有低数据量下重采样校准研究；本轮删除一张正常图仅作敏感性诊断，既不是复现该论文，也不提供conformal保证。

检索用于排除重复命名，不是完整系统综述。**OUR_HYPOTHESIS / UNVERIFIED**：值得研究的机会必须具体到当前失败模式、可用观测和公平成本，且在固定强对照之外有可复现增量；本轮诊断不自动赋予任何方向CVPR资格。

## 已完成的CPU探索

**OUR_EXPERIMENT / VERIFIED（compact范围）：** 协议/工具经独立预审后冻结于`6796a4a`，运行0.169秒，零encoder/GPU/新拟合；源3456决策和144指标组全部重放一致，7项输入哈希保持不变。完整[结果](run/summary.json)、[逐源](run/sources.json)、[逐组](run/strata.json)、[执行回执](run/receipt.json)。本次是描述性诊断，没有置信区间、显著性或新方法效果声明。

简单平均在96图×3seed的288次判断中有26 FN、19 FP，涉及20张不同源图；11张在三seed均错误（6异常、5正常），9张随reference变化。global_cov有27 FN、19 FP，结构接近。12臂×3seed共同错误只有4张源图：cashew Anomaly/056、066，macaroni1 Anomaly/012及Normal/0688。这只是有限候选菜单的共同错误，不等于理论不可恢复，也不是骨干无信息证据。

### 小缺陷：先查定位证据，再谈报警读出

78个不同小GT组件在3seed重复为234次组件判断：156次达到既定像素阈值下≥10%覆盖，144次同时触发图像报警。因此未联合命中的90次分解为：**78次地图未命中 + 12次地图命中但图像未报警**。仅改图像报警、保持地图与像素阈值不变时，最多能填补这12次差距；这是标签辅助的分解，不是可实现收益。

26次图像漏检中，13次没有符合small定义的GT组件，9次有small但均未命中，4次至少命中一小组件。不能把4/26当成全部GT的可见性。当前记录没有逐组件ID，不能推断跨seed命中并集。未达固定像素阈值也不等于没有有效特征，可能涉及空间排序、mask、平滑或正常阈值。

### 25%复核配额：简单margin仍然最强

每类24图中选6图，每seed独立比较；共72次被选判断。下表均为重复seed事件，随机为精确期望，非实际分数化的样本。

| 复核排序 | 捕获FN | 捕获FP | 捕获全部错误 | 未选集错误率 |
|---|---:|---:|---:|---:|
| 单seed距阈值最近 | 17 | 9 | 26/45 = 57.78% | 8.80% |
| 三seed平均归一化margin | 17 | 10 | 27/45 = 60.00% | 8.33% |
| 三reference标准化分数std | 0 | 9 | 9/45 = 20.00% | 16.67% |
| 三reference判定分歧 | 11 | 4 | 15/45 = 33.33% | 13.89% |
| 正常特征centroid距离 | 5 | 4 | 9/45 = 20.00% | 16.67% |
| 随机期望 | 6.5 | 4.75 | 11.25/45 = 25.00% | 15.63% |

global_cov下顺序一致：单seed margin捕获27/46，三seed margin28/46，std9/46，判定分歧16/46，centroid9/46。10%实际2/24=8.33%、50%仅作描述，全部432配置保存于[逐图选择](run/routes.json)，不从次预算挑获胜结果。表中的“捕获”指列入复核，不是已修正；未选集风险下降以25%样本退出自动处理为代价。没有人工复核或自动二次模型，不能称检测Recall提高。

三reference信号需要每类11/12/12/12张不同reference（合计47），不是免费K4；虽然可共享query编码，额外bank检索和存储仍存在。centroid继承每类16张fit正常图的拟合成本。原批异常比例50%，这些数值不能外推工业发生率，也没有在线risk保证。普通不确定性代理没有优于同信息量的margin，不优先开发新router。

### 校准敏感性

对每类16张cal逐个留一，同一被删源绑定3seed；simple mean共192组，只有5组出现图像决策改变。跨删除方案累计5次FN救回、2次新增FP；global_cov为4组改变、5次救回和1次新增FP。它们不能合成一个同时兑现的系统收益，也不是“删最极端样本就更好”；全部[留一记录](run/calibration_loo.json)与[同源三seed分组](run/calibration_loo_sources.json)保留。原16cal基线不变，无挑选删除样本或重定阈值。

## 收窄后的下一步：局部证据损失检查

**OUR_HYPOTHESIS / UNVERIFIED：局部证据是否在空间后处理或像素操作点上丢失。** 当前未发现值得立即投入GPU的新模块，下一步只建议做便宜的机制排除检查；它不是新方法收益或CVPR创新声明。

理由是地图未命中占当前小组件缺口的大部分，而reference不确定性未胜margin；这支持先检查定位证据链，不能直接推断某个环节有错。独立复核进一步找回同批旧mask审计：48异常图只有3图的部分GT网格被遮住，0图全部GT网格被遮住，cashew/macaroni1均无此情况。因此已有证据不支持“mask解释大多数漏检”；下一检查的新信息仅是原尺寸small-component迁移、Gaussian影响及正常热点代价。旧网格占用不等于原尺寸组件覆盖，但不能忽略这个反证。producer明确保存了未mask的四视图distance grids和原keep，故下一步有CPU可检验路径；开始前仍需在远端重新核验数组与原图GT几何。

建议固定mask on/off × sigma0/4的2×2诊断、继续使用四视图简单平均，所有臂同原尺寸插值。分开报告：①原阈值不动的干预响应，用于追踪信息损失；②各臂只用同16正常cal重估像素阈值，并报告正常FP面积、组件命中、PixelAP/AUPRO，用于检查正常热点代价。raw无mask与无平滑是强简单对照；非负地图去mask后，同阈值响应、命中与正常FP面积天然不减，不能只靠救回证明净收益。sigma可能降低峰值但扩大覆盖，需同时报peak与组件覆盖，而非将10%hit改变直接称信息恢复。定位机制检查先固定baseline image gate；若另比较完整系统，则mask变化后的图像读出与正常图像阈值也须同步重新计算，而sigma不改变原grid image score。GT只用于封存后评价，不能据GT选保留区域/宽度/平滑量。先定位损失发生在哪里，只有出现可用差异才考虑正常图可计算的缺陷保留规则。

如果解除mask/平滑只增加正常热点，或机会完全被raw强对照解释，就停止设计复杂保留模块；如果得到稳定、具有正常FP代价说明的局部增量，再冻结一个候选及跨来源验证。没有统一1pp研究门槛，是否替换baseline另判。**原诊断到上述CPU诊断和独立复核结束；后续另行授权的2×2结果见下方四组验证节，不自动开GPU。**

旧六类crop已经有原生Hi/低细节Lo对照，不能重新把“更清晰”当未经测试的解释；旧[按需复检PR29](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/29)也已包含margin及阈值归因。因此本轮不重启crop、scan读出、跨层/参考一致性或旧复检router。新探索仍服务P3的具体失败分析；论文潜力取决于后续机制和迁移证据，当前未建立。

## 复现

```bash
python3 scripts/research/diagnose_residual_errors.py \
  --protocol research/outputs/residual_failure_audit_v1/protocol.json \
  --output /absolute/path/to/fresh-output
```

只读已冻结compact产物；输入哈希不符、输出目录已存在或原结果不一致时停止。正常fit/cal/query角色互斥、源RGB哈希和原评分seal均核验；不重新解码RGB/GT或重建旧pixel直方图。独立审核不导入producer，以标准库排序分位数、statistics.stdev、最大值重数/次序统计量及pairwise AUROC/tied AP复算。全部432路由、384留一、128同源留一组、24分组和192来源记录通过，21,700项比较最大差7.11e−15。见[独立回执](independent_audit.json)和[审核器](../../../scripts/research/audit_residual_errors.py)。这不重新解码GT几何，也不是独立科学确认。

历史排除依据的源路径和哈希见[上下文来源](context_sources.json)。本轮临时stdout副本及独立审核导入产生的任务字节码已清理；冻结源产物与新结果完整保留。

## mask×平滑四组验证

用户授权后单独冻结[协议](postprocess/protocol.json)，对照仅mask on/off × sigma0/4。原残余错误诊断及其停止范围保持；本节承接新一轮机制验证。四臂都采用简单均值，共用正常校准身份、原尺寸几何与旧参考集。主joint固定原图像门控，完整系统重校准另列；状态只看TASKPLAN。原mask覆盖反证保留，不预设某个环节导致大部分漏检。

冻结源码/协议提交`b20c181`。远端独立目录：`/data/disk1/home/kgliang033/runs/postprocess_factorial_v1_20261029`；旧缓存根只读。preflight01初步核对缓存，预审补强seal来源绑定后，preflight02核验最终版本；两次均不解码GT、不调用encoder。四组地图的正常校准在prepare封存后才进入GT评价。

**OUR_EXPERIMENT / VERIFIED：这四组开发集诊断支持保留mask+σ4。** 取消mask或平滑未带来重新校准后的小组件新增命中，Pixel AP/AUPRO也下降。结果不支持“mask/平滑压掉了大部分剩余小缺陷”这一解释；它不证明backbone缺乏信号，也不排除其他尚未测试的机制。无新候选进入扩展，不追加平滑参数搜索或GPU运行。

四类、三个reference seeds、96张历史开发query（48正常、48异常）；78个不同small组件产生234次重复判断，不能当作234个独立组件。每臂使用同16张/类正常cal重新校准像素阈值后：

| 后处理 | Pixel AP (%) | AUPRO@0.05 (%) | Pixel AUROC (%) | 小组件命中/234 | 正常图FP像素面积均值 (%) |
|---|---:|---:|---:|---:|---:|
| mask+σ4，原baseline | 33.5915 | 88.8269 | 94.5903 | 156 | 0.032406 |
| mask+σ0 | 33.0679 | 88.6102 | 94.1829 | 154 | 0.034279 |
| raw+σ4 | 31.9644 | 84.4697 | 97.5633 | 84 | 0.052014 |
| raw+σ0 | 31.5299 | 84.2857 | 97.4315 | 85 | 0.052851 |

像素指标按class/seed macro，FP面积先逐正常图求比例再macro，不是image FPR。组件列为pooled计数，与summary中的class/seed macro命中率不同。去mask的Pixel AUROC确有提高（raw+σ4为+2.9730pp），必须保留这个指标分歧；AP、低FPR区域覆盖和组件判断未同向改善，不能称所有指标都变差，也不能仅凭AUROC宣布定位改善。

分层结果也保留一个尚未解释的线索：capsules的raw+σ4 Pixel AP从30.7001%升至37.9226%（+7.2225pp），同时正常重校准后小组件命中41→0、正常FP面积降至0。总体下降不能抹掉此类别的排序改善；这提示排序与正常阈值的适配可能脱节，但本轮没有识别其因果来源，也没有证明能在相同误报代价下兑现收益。该项是开发集事后观察，不据此挑选类别、调阈值或追加实验；若以后重新立项，必须独立冻结正常数据可估计的规则与强对照。

配对检查覆盖全部组件，保留新增和丢失两端：

| 相对baseline | 旧像素阈值：新增/丢失命中 | 本臂正常重校准：新增/丢失命中 | 重校准后固定image gate联合命中/234 |
|---|---:|---:|---:|
| mask+σ0 | 2 / 0 | 0 / 2 | 144 |
| raw+σ4 | 0 / 0 | 0 / 72 | 83 |
| raw+σ0 | 2 / 0 | 0 / 71 | 84 |

原baseline固定门控联合命中144/234。去平滑的旧阈值+2次收益在正常重校准后消失；这两个操作点不能混为稳定增益。raw+σ4沿用旧阈值时正常FP面积为0.220929%，约baseline的6.82倍，且无新增小组件命中。非负地图去mask后同阈值响应天然不减，正常热点增加本身只是代价；本轮停止建议还依据实际组件损失及AP/AUPRO下降，不设统一1pp研究门槛。

完整系统是单独的次级结果：同步重校准raw图像分数后，image recall从81.9444%降至35.4167%，image FPR从13.1944%降至7.6389%；288次图像判断中FN从26增至93，FP从19降至11。raw两臂的完整系统联合命中均为79/234，不能拿它替代上表固定image gate的定位结论。σ不改变图像分数。

**研究收益与替换判断分开：** 这是一项有解释价值的受控消融，收窄了剩余缺陷的可能机制，并展示AUROC与AP/低FPR定位质量的分歧；没有建立可替换简单均值baseline的新方法收益，也不足以支持CVPR方法贡献。数据已用于开发，四臂仅是有限诊断，不称独立confirmation。课程P3仍需结合已实现改进、受控消融和失败分析叙述；不能把本轮完成等同于整份课程交付完成。

证据及复现：

- [最终preflight](postprocess/preflight02.json)核验224个缓存数组、271张RGB和48份GT字节；prepare封存前不解码GT。[prepare seal](postprocess/prepare01/seal.json)绑定协议/源码、1920个分数及48个阈值。
- [生产回执](postprocess/evaluate01/receipt.json)、[summary](postprocess/evaluate01/summary.json)、[逐组件配对差值](postprocess/paired_contrasts.json)保存全部正负迁移；[组件身份](postprocess/evaluate01/component_identity.json)保留原8-connected ID、bbox和面积。原baseline的12组指标精确回放；两档histogram与exact子集检查均未触发冻结的数值不确定标记。AP降幅0.524/1.627/2.062pp分别大于对应经验数值敏感性0.000996/0.000772/0.000813pp；这些是经验数值检查，不是统计置信区间或严格误差上界。
- [独立复算](postprocess/audit01.json)及[日志](postprocess/audit01.log)PASS：重新构建48组histogram、2304条观测、1872条组件记录、96组指标和8组汇总，82944项字段比较最大差异5.56e−16。复算使用独立控制流/指标积分，但共享torch/scipy渲染库；exact子集排序仅绑定哈希和检查一致性，未独立重排，不声称完全独立库复现。
- [producer](../../../scripts/research/run_postprocess_factorial.py)和[auditor](../../../scripts/research/audit_postprocess_factorial.py)提供CLI；完整缓存、histogram NPZ与原图留在上述远端目录，Git保存紧凑JSON与来源绑定。[启动记录](postprocess/launch.json)记录环境和运行根。prepare/evaluate/audit用时约37/255/176秒，CPU各2线程，合计约7.8分钟阶段运行时间；不是效率benchmark，未包含传输和preflight。新encoder forwards=0，GPU=0。

- [最终材料复核](postprocess/final_review.json)另行核对全部逐组件配对差值、class/arm汇总、103个本地产物哈希与文档边界；不把材料复核重复计为新的原图实验。

## capsules排序与校准验证

本轮由用户另行授权，先核验旧设置，再固定小规模验证；不修改上述四臂的冻结结论。[旧校准审核](calibration/diagnosis.json)确认六组阈值均正确等于16个per-image q999的最大值。raw三个seed最大值都来自`Normal/292.JPG`（0.300556/0.409580/0.285752），第二大均来自`565.JPG`；raw中位q999仅约0.125–0.131。**这是极端正常尾部敏感与风险目标差别，尚非实现bug或误标证明；保留全部正常图，不删除极值来源。**

[新协议](calibration/protocol.json)固定capsules、原16张正常cal及24张query、三个reference seeds、原尺寸σ4与原图像门控。2×2为mask/raw × 原max-q999/新等图平均FP面积校准；新目标α=0.001，即校准图平均0.1%像素误报。新规则同样用于mask强对照，选择满足目标的最小非负float32阈值，strict `>`，并核验前一float32阈值不可行；每图等权，避免不同图尺寸加权。96次正常校准LOO只诊断稳定性，不选图/调参。先封存全部阈值再评价query。

主对比raw-new vs mask-new，并报告mask-new vs mask-old，区分raw排序收益与普通校准放宽。**同校准预算不等于同实际误报。** 保存每张正常query的FP面积、均值、最大值，以及组件新增/丢失、全部GT像素召回与区域覆盖。另固定两个机制诊断点：每seed masked-old和masked-new的实测正常query误报面积，求raw达到不高于该代价的阈值，披露离散阶跃与slack。这两个阈值使用query正常图，属于transductive机制oracle，不是可部署候选，不能反过来用于候选选择。

小组件仅15个、来自5张异常源图，三个seed产生45次重复判断。条件bootstrap按12张正常源图或5张含small的源图整体重采样，保留同源全部seed/组件；它不覆盖校准样本不确定性，不能把像素或重复seed当独立样本。AP/AUPRO不会因只改阈值而改变，继续引用上一轮绑定的排序结果。

研究结论允许“正常校准可兑现的增量”“仅oracle显示空间”“成本交换”或“当前固定规则未兑现”，不用统一1pp门槛。baseline替换始终另判：这个事后选择的单类别开发探索不足以支持替换，无论点估计多好。一次矩阵及独立审核后停止，不扫α/σ、不删正常异常值、不扩GPU/encoder。完整状态只维护TASKPLAN；[阈值数值自检](calibration/threshold_selftest.json)使用不等尺寸、重复分数的合成数组，不接触实验标签。

[运行前独立复核](calibration/pre_review.json)已通过并绑定协议、producer、旧校准审核与合成自检；该回执仅代表运行前审查，完成后的独立复算见下方；不能把预审通过当作方法有效。

**OUR_EXPERIMENT / VERIFIED：校准规则解释了部分命中归零，但这轮没有兑现raw的小组件同代价优势。** 协议与producer冻结于`3b7e57c`，完成后独立原生复算PASS。以下为三个seed汇总；像素召回先对12张异常图等权平均，正常FP先逐图等权平均；45次组件判断仅对应15个组件/5张源图。

| 封存候选（仅16张正常cal定阈值） | 正常query FP面积均值 (%) | 小组件命中 /45 | 固定image gate联合命中 /45 | GT像素召回 (%) |
|---|---:|---:|---:|---:|
| mask，原max-q999 | 0.024017 | 41 | 30 | 78.6102 |
| mask，新mean-FP | 0.128470 | 44 | 32 | 83.4709 |
| raw，原max-q999 | 0 | 0 | 0 | 9.2916 |
| raw，新mean-FP | 0.003185 | 14 | 14 | 40.2837 |

新校准把raw命中从0恢复到14，但其实际FP远低于同规则mask，因此上述表不能证明同等误报优劣。mask自身简单放宽校准即可新增3次命中，同时正常FP面积上升约5.35倍；不能把这3次算作raw排序贡献。raw-new相对mask-new为0新增/30丢失，相对mask-old为0新增/27丢失。[源图条件bootstrap](calibration/evaluate01/paired.json)保留这些差值及不确定性，不将之解释为独立确认或全新样本性能保证。

只匹配**同批正常query的平均FP面积**后，两个预定机制诊断点如下；query-normal oracle是通过本批正常图构造的比较，不能直接部署，也不保证单张图最大FP相等：

| 预定误报anchor | 双方平均FP面积 (%) | mask → raw小组件命中 /45 | mask → raw GT像素召回 (%) | mask → raw单图FP面积最大值 (%) |
|---|---:|---:|---:|---:|
| masked-old工作点 | 0.024017 | 41 → 28 | 78.6102 → 68.6155 | 0.102800 → 0.194133 |
| masked-new工作点 | 0.128470 | 44 → 41 | 83.4709 → 86.2587 | 0.305267 → 0.637667 |

低anchor小组件0新增/13丢失；高anchor0新增/3丢失。高anchor的GT像素召回**增加2.7878pp**必须保留：三个seed均正，但12张异常源图中2张改善、8张下降、2张不变；`078.JPG`平均增加73.0767pp、`049.JPG`增加17.9621pp，均为非small区域，收益集中。与此同时all-region等组件平均覆盖从89.8497%降至86.0160%，固定image gate小组件联合命中32→30，正常单图FP最大值约翻倍。因此“平均误报相等的GT像素覆盖机会”成立于该机制oracle的这个工作点，**更稳健的组件定位收益与正常图可部署校准收益尚未成立**；不能把正信号归零，也不能包装成整体替换优势。

原生正常图重算进一步定位校准问题：在raw-new的每个seed中，`292.JPG`和`565.JPG`两张图共同消耗全部平均FP预算，其余14张图贡献为0；删除任何来源只作为LOO诊断，未改候选。raw的LOO阈值最低约0.151–0.157，而全样本为0.192/0.247/0.219；留出正常图的最大FP面积达4.3583%。它揭示少量正常尾部对校准的强影响；不能据此断言这两张图是错误数据，也不能把同cal α视作样本外误报控制。原规则不是算错，新规则确实改变了风险目标，但均值目标仍未解决尾部代表性和不同定位指标偏好的问题。

mask-new的小组件指标已达44/45，剩余上限仅1次重复事件；不能把超过这个接近饱和的对照当成所有研究价值的门槛。非small的覆盖正信号属于另一目标，但当前还伴随small回退与更高单图误报尾部，未形成Pareto改进。

本轮判断：保留原baseline；研究收益是验证了“校准敏感性＋较高误报工作点的非small覆盖机会”，未建立raw的可部署净增益，不支持继续只靠全局阈值放宽救小组件，不再追加α搜索或删图重试。研究价值不以替换baseline为前提；仅oracle有正信号也不等于CVPR新方法成立。此单类别事后开发诊断可纳入P3的受控消融与失败分析，不能代表全类效果或整个报告已完成。

复现与审计：

- [启动记录](calibration/launch.json)与[prepare seal](calibration/prepare01/seal.json)绑定原始40个缓存/RGB、96个q999精确回放及12个封存阈值；prepare中GT解码和query地图均为0。[生产回执](calibration/evaluate01/receipt.json)核对144条旧观测完全一致，保留[汇总结果](calibration/evaluate01/summary.json)、[逐图结果](calibration/evaluate01/observations.json)与[逐组件结果](calibration/evaluate01/components.json)、[正常LOO](calibration/prepare01/loo.json)、[oracle阈值及离散可行证书](calibration/evaluate01/oracle_thresholds.json)。
- [独立原生审计](calibration/audit01.json)、[日志](calibration/audit01.log)和[合成自检](calibration/audit_selftest.json)PASS：独立重建原尺寸maps、8-connected组件、正常FP和全部汇总/配对，108份最小阈值可行性及前驱不可行证书通过；16,635项字段比较最大差2.22e−16。审计不导入producer，但共享torch/scipy渲染库；不能称独立插值库复现。
- [来源/seed分解](calibration/interpretation.json)仅从封存输出推导，保存全部正负源图差值和校准预算集中度，不另做实验。图像级分数/决策始终固定；改变阈值没有改变AP/AUPRO。
- [producer](../../../scripts/research/run_capsules_calibration.py)及[auditor](../../../scripts/research/audit_capsules_calibration.py)均提供CLI。远端根`/data/disk1/home/kgliang033/runs/capsules_calibration_v1_20261029`，旧缓存只读；prepare/evaluate/audit约20/22/48秒，CPU各2线程、0新forward/0GPU，未含传输/资料核验，不是效率benchmark。一次矩阵已结束，无追加参数选择。
- [最终材料复核](calibration/final_review.json)另行核对来源分解、全部正负结果及文档结论，区分“本批平均误报匹配”“单图误报尾部”和“样本外可部署收益”。

## 下一候选：区域条件的正常尺度

**选择区域差异，正常校准稳定性作为约束和诊断。以下为原设计，后续用户已授权本轮实施，进度只看TASKPLAN。** 依据是上轮已匹配实测平均误报后，raw仍出现非small覆盖改善、小组件回退和更高单图FP尾部；继续调一个全局阈值不能改变跨区域排序。这支持测试能改变跨区域相对权重的极简规则。但`049/078`上的收益尚不能证明原keep划分恰好解释该差异，区域机制本身仍是`OUR_HYPOTHESIS / UNVERIFIED`。

候选是**两个区域、一个有效相对尺度比**：用原keep最近邻投影到原尺寸，把像素分为“保留区/抑制区”，不将它们称作GT前景/背景。对16张normal-fit图，每个区域先算各图的区内分数CDF，再图间等权求固定q99尺度。记原未mask、σ4地图为R，区域尺度为q0/q1，全图尺度为qG，则`S(x)=R(x)×qG/q[Z(x)]`。它保持区内尾部排序，只改变两区相对强弱；qG是共同正比例因子，单独全局缩放只做数值parity检查。区域支持少于8张fit图或尺度不合法时，整个候选回退raw并标记机制未充分测试，不现场换分位数/分区。

[详细设计](regional/design.json)固定capsules原16fit＋16cal＋24query、三个K4参考seed，0新encoder/0GPU。样本已历史暴露，不能称独立确认。正常fit估尺度，另外16cal以平均FP面积α=0.001定最终阈值；全部参数/阈值在query评价前封存。八个系统如下，不扫参数、不从多个候选中挑赢家：

| 系统 | 要排除的替代解释 |
|---|---|
| 原mask＋16cal；raw＋16cal | 是否超过已知强简单对照 |
| 固定0.5软mask＋16cal | 是否只是把硬mask放松一点就能得到同样收益 |
| 两区q99尺度：16fit＋16cal | 唯一自适应候选 |
| 错位分区的同一尺度规则：16fit＋16cal | 收益是否依赖区域位置，而不只是任意分两组 |
| 原mask／raw／固定0.5软mask，各＋32cal | 相同总正常图预算，是否简单多校准就已足够 |

soft/region/sham都在同一张已σ4平滑的原尺寸R上乘系数，不再平滑；原mask对照保留原grid-mask-before-render几何，不能偷换baseline。sham将已投影的二值分区沿H/W各循环平移半幅，精确保留每图两区面积；这是结构错位对照，可能残留相关性，不是独立随机化。32cal对照使用同16fit∪16cal，披露与候选的总预算相同、数据用途不同。`292/565`等正常来源全部保留，历史mask-maxq999仅作为原工作点锚点。

评价先看Pixel AP/AUPRO@0.05的区域排序证据，再看正常图定阈值后的逐图GT召回及实际FP均值/最大值，所有对照完整报告。非small覆盖机会为主线，小组件命中、联合报警和回退继续披露，不能因44/45接近饱和而设“必须再提高”门槛。同cal α不能冒充同实测代价；另保留前轮两个预定query-normal平均FP锚点作为机制oracle，并报告各臂单图FP尾部，oracle不回流到候选选择。

正常稳定性只做两项固定检查：16次fit留一只看尺度比变化，不在query上挑变体；候选/mask16/raw16的16次cal留一只看阈值和留出正常图FP。结果按源图聚类，保留全部12张异常图的增减及逐源影响，尤其检查正信号是否仍完全由`078`主导；不得删除该图后重新选模型。正常图仅12张、small仅5张源图，区间与跨seed一致性均作不确定性说明。GT召回/覆盖的区间按异常源图计算；Pixel AP/AUPRO报告全query值与数值敏感性，不对它们套用仅异常源图的bootstrap。

**研究判断：** 若正确分区相对raw和固定软mask显示额外排序/覆盖增量、并有区别于sham的证据，即使尚未全面超过baseline或存在可解释代价，也值得保留机制假设。区间宽、收益集中或sham分不开，记机制不确定；若软mask/sham已解释全部收益，则不归功于区域自适应，停止本固定配方。没有统一1pp门槛，也不以零small回退作为一切研究价值的前提。

**替换判断：** 单独比较normal-only候选与mask16、同总预算mask32/raw32/soft32的实际收益、平均/尾部误报、小组件回退、来源稳定性和计算成本。此轮即使正向，也只支持进入另行冻结的新来源/跨类验证，不直接替换全局baseline。原设计要求先缓存复核、实现与源码预审再运行，CPU生产上限30分钟、独立审计20分钟，无新forward。

区域正常建模本身已有先例：[PaDiM](https://arxiv.org/html/2011.08785v1#S3.SS2)按空间位置建正常分布，因此这两个尺度不能单独当作CVPR创新。这里的研究问题是能否说明并改善硬抑制与原始响应之间的区域权衡；只有可泛化机制和对强对照的新增证据才支撑后续发展。此次仅核对该原文III.B–C及IV.A的正常建模/指标定义，未做完整文献综述。

[设计独立复核](regional/design_review.json)只确认方案边界与强对照，不等于源码预审或实验完成；实现时须核验float64乘法后一次float32转换、ties和阈值阶跃，避免把有限精度偏差归为方法增益。

本轮执行沿用原设计，独立运行根`/data/disk1/home/kgliang033/runs/regional_normal_scale_v1_20261029`。[缓存预检](regional/preflight01.json)核验56数组、67不同RGB（含11个不同参考来源）、fit/cal/query哈希互斥及12份GT字节，96项正常原尺寸q999精确回放通过；未解码GT或生成query地图。执行协议和源码另行绑定，不回写旧设计/旧实验。

[执行协议](regional/protocol.json)绑定[producer](../../../scripts/research/run_regional_normal_scale.py)及原设计；[运行前独立复核](regional/pre_review.json)与[合成数值检查](regional/selftest.json)单独记录。所有八系统、两档oracle及正常LOO在看新结果前固定，原实验与负结果保持。

### 八系统执行结果

协议/producer冻结于`da98f9f`；生产完成，独立原生审计进程exit 0并返回`AUDIT_PASS`，完整审计回执已取回核验。56张非参考来源、三个K4参考seed；query为历史开发12正常＋12异常。下面像素指标按seed均值，GT召回先对12张异常图等权再取seed均值，FP逐正常图等权；45次small判断是15组件×3seed，来自5张源图。

| 正常图定阈值的系统 | Pixel AP (%) | AUPRO@.05 (%) | GT像素召回 (%) | 正常FP面积均值 (%) | small命中 /45 |
|---|---:|---:|---:|---:|---:|
| mask16 | 30.7001 | 91.5575 | 83.4709 | 0.128470 | 44 |
| raw16 | 37.9226 | 93.4864 | 40.2837 | 0.003185 | 14 |
| soft_half16 | 33.1629 | 92.9307 | 83.3401 | 0.066691 | 42 |
| region2_16 | 38.9498 | 94.7530 | 64.2034 | 0.005502 | 28 |
| shifted_region2_16 | 37.8865 | 93.5028 | 40.4912 | 0.003204 | 14 |
| mask32 | 30.7001 | 91.5575 | 83.9481 | 0.165728 | 44 |
| raw32 | 37.9226 | 93.4864 | 35.7392 | 0.001569 | 10 |
| soft_half32 | 33.1629 | 92.9307 | 83.8075 | 0.081374 | 42 |

区域校正的Pixel AP比固定0.5软mask高5.7869pp、比raw高1.0272pp、比错位分区高1.0632pp，三个seed均为正（同源重复参考，不是三个独立数据集）；对应经验数值敏感性约0.001669/0.001380/0.001372pp，不是统计置信区间；AUPRO@.05也分别提高1.8223/1.2667/1.2502pp。32cal不会改变对应原始地图的AP/AUPRO，本表完整保留同预算对照。阈值无关的排序增量与正常校准后实际覆盖分开判断：region2的实际FP数值上更低，同时GT召回/small命中也低于soft16/soft32；不能把这一工作点直接称作同代价覆盖优势。

| query正常图匹配的机制工作点 | 共同平均FP面积约 (%) | region2 GT召回 (%) | soft GT召回 (%) | region2/soft small命中 | region2/soft单图FP最大值 (%) |
|---|---:|---:|---:|---:|---:|
| oracle_old | 0.024017 | 77.2831 | 78.2872 | 36 / 38 | 0.204133 / 0.143200 |
| oracle_mean | 0.128469 | 89.2001 | 85.1160 | 43 / 44 | 0.629133 / 0.407733 |

soft16/soft32地图相同，故两个oracle处相同；这些阈值用同批query正常图求得，只有诊断作用，不能导出为部署阈值，也不保证最大单图误报相同。离散slack见原始证书。高工作点region2相对soft的GT覆盖+4.0840pp伴随1次small丢失、无新增small命中、较高单图FP尾部；低工作点GT覆盖反而−1.0041pp，small少2次。

高工作点的+4.0840pp集中：12张异常源图仅`078.JPG`改善（图级+57.3285pp）、5张下降、6张相同；去掉该最大正贡献来源的描述性leave-one-source-out均值为−0.7564pp。此敏感性分析没有用于删图选模型，所有源图都保留。相对raw/错位区域的高工作点覆盖改善则涉及8张源图、1张下降、3张相同；这支持继续区分“区域加权确有作用”和“是否胜过更合适的固定软mask”。

拟合出的抑制区相对保留区权重为0.8219/0.7934/0.8297，错位分区为1.0016/1.0040/1.0130，均未回退。当前只冻结过固定0.5软mask，**尚未证明正常图估权优于所有固定常量软mask（例如接近0.8的常量）**。不在本轮追加参数以补这个证据缺口。正常cal留一后region2的最大留出FP面积为3.5961%，因此校准尾部稳定性仍未解决。

**研究判断：** 本固定方案取得对已冻结强对照的排序增量，保留为正向开发机制证据；不因尚未替换baseline而归零。**替换判断：** 尚未成立，normal-only工作点仍有覆盖/误报交换，高oracle覆盖收益集中且有尾部与small代价，未知常量软mask对照和新来源泛化尚待独立验证。本轮到一次固定八系统与审计结束，不自动扫权重、扩大类别或新增GPU。

执行证据：[制备封存](regional/prepare01/seal.json)、[生产回执](regional/evaluate01/receipt.json)、[完整汇总](regional/evaluate01/summary.json)、[逐源配对与条件区间](regional/evaluate01/paired.json)、[数值检查](regional/evaluate01/numeric.json)、[全局缩放parity](regional/evaluate01/global_scaling.json)。24组指标无数值不确定标记，常数2缩放的排序/预测/FP差异均为0；这排除了把全局换尺度当作区域收益。prepare/evaluate约143/179秒、合计322秒，0新forward/0GPU；不是独占效率benchmark。

[结果解释复核](regional/interpretation.json)绑定完整保存结果，列出每seed、每对照、每源的正负变化以及正常fit/cal稳定性；不生成新模型参数或删图选择。

[独立审计运行及传输记录](regional/audit_transfer.json)保存进程exit 0与最后`AUDIT_PASS`输出：92,769项字段比较、162份q99证书、216份最小可行阈值证书、56缓存、24组原生直方图、逐图与组件记录各1,728条及144项旧baseline parity通过，最大数值差4.44e−16。[审计合成自检](regional/audit_selftest.json)通过32个不等尺寸/重复分数用例和组件/直方图用例。[auditor](../../../scripts/research/audit_regional_normal_scale.py)不导入producer运算，但共享torch/scipy渲染原语；独立重建全query直方图，producer的四图exact-subset排序仅绑定与一致性检查，未独立重复。当时捕获日志时间约202秒，下方补齐记录给出精确耗时；0新forward/0GPU。

**交付补齐：** 用户恢复服务器登录后，[完整审计回执](regional/audit01.json)与[日志](regional/audit01.log)已取回，远端/本地哈希一致；[取回核验](regional/audit_retrieval.json)确认92,769项结果与此前捕获输出一致，精确耗时205.514秒，并核验20份审计绑定材料。[旧最终材料复核](regional/final_review.json)及传输失败记录保留`b38d64c`时的原字节，历史PENDING不覆盖此次补齐；没有重跑实验。

### 固定0.8与新来源验证

用户授权检验自适应估权是否超过固定0.8软mask；[新来源身份](regional_fresh/cohort.json)已按固定salt排序封存，[执行协议](regional_fresh/protocol.json)绑定[新producer](../../../scripts/research/run_adaptive_softmask_validation.py)与[合成自检](regional_fresh/selftest.json)，[运行前独立复核](regional_fresh/pre_review.json)绑定最终字节后才运行。旧源码、协议、结果不回写。本轮是对新来源的固定规则验证，不从新结果中再挑权重。

从官方train来源的course calibration池选16fit＋16cal，从官方test选24正常＋24异常；按ID、文件哈希与已记录decoded RGB哈希排除旧探针、confirmation、融合及区域系列的146来源，三seed共享80张图。沿用旧K4参考库（11个不同参考来源），另列预算。完整capsules测试集曾用于P1/P2，故这里只称**new-to-series**，不称全项目未见或独立采集确认；采集组/近重复组未知。正式preflight已复验文件字节、尺寸，并统一重算canonical RGB哈希排除新旧/角色重复；协议规定任何不一致停止，不能根据结果换图。

[初始资产检查](regional_fresh/asset_inventory.json)发现旧展开目录已缺失；随后从已有且整包哈希一致的VisA归档仅[恢复固定250文件](regional_fresh/asset_recovery.json)（226份新旧RGB＋24份新GT字节，约55MB），全部文件哈希匹配，未读取GT像素。实际运行使用新run目录，随后正式preflight已完成canonical身份、几何和旧哨兵缓存核验，见下方回执。

| 冻结系统 | 新正常图用途与问题 |
|---|---|
| region2_16 | 16fit估区域q99尺度＋16cal；唯一新拟合候选 |
| soft08_16 | 固定0.8＋同16cal；唯一主排序对比 |
| soft08_32 | 固定0.8＋全部32cal；同总正常预算强对照 |
| soft05_32、raw32、mask32 | 既有简单地图＋全部32cal；完整收益与代价参照 |
| shifted_region2_16 | 相同16fit＋16cal、错位分区；位置机制对照 |
| frozen_region_16 | 直接使用旧每seed两区因子＋新16cal；检验重新估权是否优于旧权重迁移 |

固定0.8来自旧开发观察，明确计入开发选择；frozen prior计入其旧fit成本。保留原原尺寸几何、σ4、q99、支持不足回退、float精度与normal-only α=.001最小阈值规则。八系统共享新缓存和固定旧image gate，不将像素改进写成图像分类改进。

唯一主指标为`region2_16 − soft08_16`的三seed均值Pixel AP；AUPRO@.05为预定支持指标。AP配对bootstrap在24正常/24异常来源内分层抽样2000次，所有seed/臂共用同一抽样；8192-bin近似配合131072-bin全样本及前64次同抽样数值核查。区间条件于固定fit/cal/reference，三seed不当成独立来源。点增益但区间跨0仍保留为研究线索，数值敏感性接近增益时记不确定；不设统一1pp门槛。只有同时区别于旧权重迁移，才将收益进一步归因于重新估权。

实际工作点报告正常FP均值/最大值、GT召回、逐源增减及小组件得失；另固定两个query-normal平均FP上限0.00025/0.001作机制oracle，公开离散slack与额外24张正常query的信息成本，不用于部署或主判定。正常fit/cal留一只查尺度和阈值稳定性，不评估query变体、不删正常尾部样本。

研究增量与baseline替换分别判断；本单类历史development验证不能直接支持全局替换。新80图四视图需320前向，11参考×8旋转需88，另两张旧正常哨兵×4核对旧缓存，总上限416；GPU最多600秒/8GiB，CPU prepare/evaluate/audit分别900/1800/1800秒、各2线程。协议/源码/身份封存并独立复核后仅跑一次矩阵；不追加q/α/权重搜索或新类别。


#### 新来源执行结果

协议/producer冻结于`b07993b`，一次80来源×8系统×3seed生产已完成，独立原生复算PASS。此轮仍是历史development中的new-to-series验证。下表为seed均值；GT召回先对24异常图等权，FP逐24正常图等权。共43个GT组件，其中27个small来自13张源图，81次small判断是同27组件的三seed重复。

| 系统 | Pixel AP (%) | AUPRO@.05 (%) | GT像素召回 (%) | 正常FP均值 (%) | 正常单图FP最大值 (%) | small命中 /81 |
|---|---:|---:|---:|---:|---:|---:|
| region2_16 | 30.2604 | 80.2827 | 74.8820 | 0.030135 | 0.307267 | 46 |
| soft08_16 | 32.6734 | 82.0007 | 78.9700 | 0.029406 | 0.275533 | 52 |
| soft08_32 | 32.6734 | 82.0007 | 77.7791 | 0.023383 | 0.224600 | 49 |
| soft05_32 | 38.6214 | 85.1804 | 86.3045 | 0.062201 | 0.249333 | 62 |
| raw32 | 26.3873 | 76.4590 | 63.4109 | 0.011982 | 0.197000 | 36 |
| mask32 | 38.1384 | 87.0543 | 85.6917 | 0.066444 | 0.257800 | 64 |
| shifted_region2_16 | 26.3747 | 76.9754 | 67.2377 | 0.025295 | 0.368933 | 37 |
| frozen_region_16 | 32.2143 | 81.7459 | 77.9302 | 0.028301 | 0.272800 | 51 |

冻结主AP对比与关键旧权重对比如下，单位均为百分点。点值使用131072-bin，条件区间使用2000次来源分层配对的8192-bin近似；E是全样本差分误差与前64次同抽样差分误差的最大值，属于经验数值敏感性，非严格误差界或全新测试确认。

| 自适应相对对照 | AP差值 (pp) | 条件95%区间 (pp) | 经验E (pp) | 48个逐来源LOO差值范围 (pp) |
|---|---:|---:|---:|---:|
| 固定0.8（主比较） | −2.4130 | [−5.3509, −1.1808] | 0.00440 | [−3.3008, −2.0275] |
| 旧权重迁移 | −1.9538 | [−4.4920, −0.9754] | 0.00478 | [−2.6526, −1.6139] |

两项差值在三个seed均为负，全部逐来源LOO仍负，24个臂×seed指标组无数值不确定标记。固定0.8的16/32cal地图与排序逐项相同；增加校准预算只改变阈值。当前主结论不依赖1pp或baseline替换门槛：**重新估权的额外收益未成立，在该冻结新来源比较中反而落后。** 三个seed共享来源，区间还条件于单次fit/cal/reference划分；不外推为所有区域方法均无效。

正常图校准后，自适应相对同16cal的0.8软mask，GT召回−4.0880pp，24异常来源中19下降、5不变、0提高，小组件0新增/6丢失，FP均值与峰值也更高。相对同32正常总预算的0.8对照，GT召回−2.8971pp、small净少3次，FP均值0.030135%高于0.023383%，单图最大值0.307267%高于0.224600%。这批观察未形成实际代价优势。

| 预定query-normal平均FP上限 (%) | 自适应/0.8 GT召回 (%) | GT差值 (pp) | 自适应/0.8 small命中 | 自适应/0.8单图FP最大值 (%) |
|---|---:|---:|---:|---:|
| 0.025 | 76.6264 / 79.4909 | −2.8645 | 48 / 51 | 0.216733 / 0.194533 |
| 0.100 | 85.6579 / 87.1135 | −1.4557 | 61 / 62 | 0.521667 / 0.449467 |

两档oracle均保持负向覆盖差；低档0新增/3丢失small，高档0新增/1丢失。各系统实际均值与上限的微小离散差、前驱阈值证书保存在输出中。这些oracle额外使用24张query正常图，不是部署收益或样本外误报保证；也没有用于挽救或改换主指标。

区域结构的正信号仍保留：自适应AP相对raw/错位区域分别+3.8732/+3.8858pp，说明当前区域加权比这两个对照更好；固定0.8及固定0.5已能获得更大的排序增量，不能把前述差值归为自适应估权的独有价值。新fit得到相对权重0.8779/0.8864/0.8837，无真实或sham回退；该正常q99规则所选的更弱抑制没有改善本批异常排序。

固定0.5在本批AP最高，比硬mask高0.4830pp，但AUPRO@.05低1.8738pp，native small少2次；不从这张表挑一个指标就宣布替换。旧12异常来源与新24来源的对照强弱变化属于不同cohort的异质性，不能写成同一数据前后排名被改变。

[保存结果解释](regional_fresh/interpretation.json)另保留事后描述性的组成检查：旧12异常图的抑制区GT比例图间均值为8.875%，其中`078.JPG`达81.27%；新24图该均值为3.011%，没有任何图超过50%。这说明两批数据的缺陷区域构成不同，不能独立证明对照强弱变化的因果机制，也未用于筛图或主判定。新fit留一的相对权重范围0.8588–0.9205；候选cal的前三正常来源占各seed FP预算65.60%–95.40%，最大留出单图FP为0.7938%。这些稳定性读数不改变固定正常均值目标，也没有触发删图重试。

**研究判断：** 当前固定q99重新估权配方没有超过已冻结强对照，按预定停止条件结束；保留区域抑制作用、强简单对照和跨来源失效分析的研究/报告价值。**替换判断：** 不替换原baseline；本轮也未证明固定0.5或0.8能在更广范围统一替换硬mask。没有追加权重、q、α、子集或类别搜索。

执行证据：[启动记录](regional_fresh/launch.json)、[正式预检](regional_fresh/preflight01/receipt.json)、[缓存重建](regional_fresh/rebuild01/receipt.json)、[逐次前向账本](regional_fresh/rebuild01/forward_ledger.jsonl)、[正常参数封存](regional_fresh/prepare01/seal.json)、[生产回执](regional_fresh/evaluate01/receipt.json)、[完整汇总](regional_fresh/evaluate01/summary.json)、[AP配对及数值核查](regional_fresh/evaluate01/ap_bootstrap.json)、[逐源/逐组件配对](regional_fresh/evaluate01/paired.json)。226RGB canonical核验通过；实际416前向、约101.216秒、GPU峰值约1.429GiB（shared），两张旧正常哨兵地图/keep/几何完全一致；prepare/evaluate约167.436/277.472秒，生产总计546.124秒，GPU阶段已结束。CPU步骤没有新增前向。

[独立原生审计](regional_fresh/audit01.json)与[日志](regional_fresh/audit01.log)已取回并核验：183,636项字段比较通过，最大差7.11e−15；复验226RGB身份、核验80缓存，并独立重建162份q99/264份阈值证书、48fitLOO/192calLOO、24组全query直方图及18组逐源直方图、3,456条观测/3,096条组件记录、21配对、两组2000次粗分辨率/64次细分辨率AP抽样和全部48源LOO。审计约380.625秒、CPU2线程、0forward/GPU。[独立auditor](../../../scripts/research/audit_adaptive_softmask_validation.py)共享torch/scipy渲染原语，但拟合证书、SAUF组件、指标积分与bootstrap另行实现；producer的四图exact排序未独立重复，只绑定结果并核查字段/有限值/标记。[启动及版本记录](regional_fresh/audit_launch.json)保留三次合成审核版本，最终使用audit03_source；未重跑生产矩阵。[最终材料复核](regional_fresh/final_review.json)核对结果解释、来源差异、停止决定及三入口。

### 深层对应与中层细节核验

用户授权在cashew/pcb1开展一次小规模验证，累计新增前向不超过1000。**OUR_HYPOTHESIS / UNVERIFIED：** 末层选出的正常参考patch可能掩盖局部细节差异，中层在同一对应处的残差可能提供独立层最近邻未利用的定位信息。已有残余诊断中，两类分别有21/32次small地图未命中（同源三seed重复）；这是开发类别选择依据，不证明末层丢失了信息。

来源及身份见[cohort](crosslayer/cohort.json)、[元数据审核](crosslayer/source_audit.json)、[旧缓存检查](crosslayer/asset_inventory.json)。每类16正常fit、16正常cal、24正常query、24异常query；排除本系列184旧来源，复用24个不同的旧K4参考，三个seed共享160个新来源。完整类别已用于P1/P2，故new-to-series仍为历史development，采集/近重复组未知。新GT只在正常参数封存后用于评价，不按GT挑层、选参考或调权重。

[执行协议](crosslayer/protocol.json)、[producer](../../../scripts/research/run_crosslayer_matching.py)、[原生evaluator](../../../scripts/research/evaluate_crosslayer_matching.py)已冻结并通过[独立预审](crosslayer/pre_review.json)，[运行依赖与CPU自测](crosslayer/runtime_pre_review.json)通过；[344张实际RGB身份](crosslayer/raw_identity_audit.json)与[归档恢复](crosslayer/asset_recovery.json)回执保留。正式preflight通过后才执行。保持原冻结DINOv2 ViT-S/14、448短边、4查询旋转和8参考旋转；一次前向用官方接口提取block6/12并应用相同模型LayerNorm，再各层L2单位化。层对应保持同一来源、旋转、token顺序。末层原接口及旧地图哨兵用于parity，不改变encoder权重。

正常尺度只定义距离单位：每个fit来源先对四视图、全部grid的独立最近邻距离取均值，再对16来源取中位数，得到共享的sD/sM；所有双层方法使用同尺度。底层匹配dot、范数与argmin用FP64计算，避免最小距离近似相同却选择不同参考、导致跨层残差大跳；最终融合grid一次cast为FP32。单层同样除其正尺度，只改变单位而非理论排序。

| 系统 | 冻结定义 |
|---|---|
| deep_hard / deep_soft05 / deep_soft08 | 原末层1NN、四视图平均；原grid硬mask或native平滑后固定0.5/0.8软mask |
| mid_hard | 中层独立1NN，使用相同末层keep |
| independent_mean | 两层分别找各自1NN，再对归一距离等权平均 |
| concat | 对同一个参考j最小化0.5×(dD/sD+dM/sM)，即加权拼接空间联合1NN |
| deep_to_mid | 唯一候选：末层选jD，用dD(jD)与dM(jD)等权评分 |
| mid_to_deep | 中层选jM，反向核验末层残差 |
| shuffled | 固定无自映射的循环置换破坏middle与deep参考对应；不改变bank大小 |

除两软mask外都沿用末层grid keep、相同原尺寸bilinear和Gaussian σ4。像素阈值均用同16正常cal，选择平均FP面积≤0.001的最小非负float32阈值、strict >。共同image gate是同16cal的deep_hard top1%分数最大值，只用于联合命中诊断，不宣称完整图像检测增益或5%样本外保证。两个query-normal oracle仅检验匹配平均误报后的覆盖，额外正常query信息成本明示。

两个并列主对比为deep_to_mid减independent_mean、减concat的Pixel AP；分别算各类/seed后等权macro。2000次类内24N/24A来源分层bootstrap绑定全部seed/臂，区间条件于固定fit/cal/reference；主张同时胜两强对照须两项都支持，其他单项正信号如实保留。131072-bin主指标、65536-bin及固定每类2N2A exact核查、8192-bin bootstrap前64次细分辨率差分共同报告数值敏感性。来源LOO、逐类/seed、正常FP尾部、全部组件新增/丢失均保留。

**研究判定与替换判定分开。** 主比较正向但区间跨零记为不确定；仅多层平均有效则保留中层信息的实用价值，不认定对应机制有增量。没有统一1pp、所有指标同时提高或零small回退的研究门槛。若相对强简单对照无增量、只有更高误报才多命中、或数值/来源资格不足，结束本固定配方，不追加层数、权重或来源搜索。两类开发小试不直接替换baseline；替换需要另行冻结的迁移与误报/定位/成本验证。

[ProCon](https://arxiv.org/html/2607.04894v1)已覆盖多层残差及单层/拼接对照，[CostFilter-AD](https://proceedings.mlr.press/v267/zhang25e.html)已研究跨层匹配噪声。因此多层本身不是新颖性；非对称对应能否超过这些简单控制仍是待证问题，不预先声称CVPR贡献。

计划24参考×8＋160来源×4＋4哨兵×4＋4原接口parity＝852前向；run根唯一encoder启动锁、每次前向前持久化记账，硬上限1000，余量不用于扩矩阵。GPU阶段含检索最多1800秒/12GiB，CPU prepare/evaluate/audit分别1200/3600/3600秒、2线程。独立审核采用确定性每图/视图/seed八个token的全bank FP64重算，加全量缓存身份、地图/阈值/GT指标复算，不冒称重新编码或所有token全bank独立匹配。当前状态以TASKPLAN为准。九臂共享计算中的matching耗时属于本轮整套验证，不能作为单个candidate的实测推理时间或加速证据；候选单独实现的成本需另行测量。


**本轮结果（独立原生复算PASS）。** 冻结提交`cf73f3d`，实际852次新前向；[完整评价](crosslayer/evaluation/receipt.json)已结束。两类与三个参考seed等权平均，Pixel AP单位为百分比；区间为固定fit/cal/reference条件下的来源分层95%区间。

| 主比较 | AP差值（pp） | 95%条件区间（pp） | 数值敏感性（pp） |
|---|---:|---:|---:|
| deep_to_mid − independent_mean | −0.0047 | [−5.2033, +1.4093] | 0.00195 |
| deep_to_mid − concat | −0.1305 | [−3.8088, +0.3189] | 0.00147 |

两条主比较均未建立正增量；不是因统一1pp或baseline替换门槛淘汰。候选在cashew较deep_hard的AP也仅+0.0381pp，不能把较mean/concat的点估计优势写成全面超越深层baseline。cashew的AP点估计较mean/concat为+0.6933/+0.9718pp，两区间均跨零；pcb1为−0.7027/−1.2327pp，其中对concat的条件区间为[−5.3868,−0.5144]pp。三个seed对mean的macro AP差值为−0.3115/+0.0791/+0.2183pp，对concat为−0.4625/−0.2609/+0.3320pp。来源LOO对mean有53正/43负，对concat为96负。删除cashew Anomaly/099这一来源时，macro差值对mean/concat变为−3.0233/−2.3889pp，提示来源影响。事后组成核查显示该图单个非small大组件占本批cashew总GT像素87.6506%，解释了类内pooled AP与来源等权召回/小组件读数可能不同；这不是机制因果证明，也不构成删除该图或重选cohort的理由；不得把CI跨零写成已证明AP劣化或证明所有跨层方案无效。[主差值与逐来源LOO](crosslayer/evaluation/ap_bootstrap.json)、[逐类seed指标](crosslayer/evaluation/metrics.json)与[数值检查](crosslayer/evaluation/numeric.json)保留，54组无数值不确定flag。

| 系统 | Pixel AP (%) | AUPRO@.05 (%) | 正常FP均值 (%) | GT像素召回 (%) | small命中 / 177 | 联合命中 / 177 |
|---|---:|---:|---:|---:|---:|---:|
| deep_hard | 69.2608 | 83.8166 | 0.10892 | 65.4821 | 85 | 65 |
| deep_soft05 | 68.9880 | 82.9101 | 0.11267 | 65.0212 | 84 | 64 |
| deep_soft08 | 67.9309 | 80.8198 | 0.09784 | 57.6595 | 67 | 57 |
| mid_hard | 56.0287 | 79.5519 | 0.26573 | 63.6800 | 116 | 72 |
| independent_mean | 69.1482 | 86.9333 | 0.12018 | 73.8712 | 120 | 79 |
| concat | 69.2739 | 85.3069 | 0.11957 | 69.9000 | 102 | 64 |
| deep_to_mid | 69.1435 | 81.1701 | 0.10835 | 59.6384 | 84 | 52 |
| mid_to_deep | 64.1915 | 78.5991 | 0.12624 | 57.3132 | 80 | 55 |
| shuffled | 54.0834 | 66.0935 | 0.11716 | 52.6373 | 59 | 48 |

本批48异常来源有102个组件，其中59个small来自21张异常图（cashew20区域/12来源、pcb1 39区域/9来源）；乘3seed形成177个small事件，**不是177个独立缺陷**。native阈值下，候选较mean新增3、丢失39，较concat新增4、丢失22；GT像素召回差值为−14.2327pp（条件区间[−18.7545,−9.3275]）及−10.2616pp（[−13.1861,−7.4373]）。候选正常FP略低，不能据此把召回损失归因于更严格阈值而忽略代价。正常cal LOO的heldout FP均值，候选在cashew/pcb1为0.11178/0.10283%，mean为0.11105/0.10482%，concat为0.11251/0.10408%；未见候选独有的校准失稳，详见[cal LOO](crosslayer/prepared/cal_loo.json)。

同等平均误报诊断也未救回候选：在0.025%正常FP面积时，候选/mean/concat的small命中为53/73/61，GT召回39.2964/53.3077/47.6261%；在0.1%时为81/113/98，GT召回59.0118/71.6407/67.7630%。这些阈值使用额外24正常query/类，属于oracle诊断，不能部署。候选对mean在两档仍分别净少20/32个small事件。完整正常FP最大值、每来源变化、区域覆盖及新增/丢失ID见[summary](crosslayer/evaluation/summary.json)与[paired](crosslayer/evaluation/paired.json)。

**保留的研究线索。** 本批结果显示中层信息的补充价值：简单平均较deep_hard的AP仅−0.1126pp，但AUPRO@.05 +3.1168pp，native small命中85→120；平均正常FP从0.10892%升至0.12018%，须同时披露。0.1%同误报oracle下87→113，GT召回64.5652→71.6407%，两类均有small增量（cashew23→39、pcb1 64→74）。因此有用信号不是仅由误报增加解释，但此对比为本批描述性线索，并未预注册为主统计假设，也不是新的独立确认。mid_hard虽有116次small命中，AP明显更低且FP更高，显示中层不能直接替代末层。打乱对应明显变差仅说明保持原层间配对比打乱配对好，不能替代对mean/concat的机制增量检验。

**研究与采用分开。** 当前固定非对称配方记为`NO_ADDITIONAL_VALUE_ESTABLISHED`：不继续层数/权重/阈值搜索。保留跨层互补和简单平均的操作点收益作为报告P3消融材料，后续若另立研究，mean必须成为强对照。两类都属于已暴露development，近重复/采集组独立性未知；不宣称CVPR方法贡献或替换baseline。本轮soft0.8只有16cal，不等同此前32cal部署版本，不能把胜过本轮soft0.8写成胜过此前32cal部署对照。

实际GPU阶段1594.566秒，其中encoder 12.233秒、共享九臂matching 422.475秒，其余包括预处理、写盘与压缩；峰值1.060GiB。CPU正常prepare152.157秒、评价659.008秒，合计production2405.731秒；[启动](crosslayer/launch.json)、[852条前向账](crosslayer/rebuild/forward_ledger.jsonl)、[重建](crosslayer/rebuild/receipt.json)、[normal seal](crosslayer/prepared/seal.json)、[GPU释放](crosslayer/gpu_closeout.json)均保留。原数组和直方图留在协议run_root，不进入Git。


[独立原生审核](crosslayer/independent_audit01.json)完成523,089项比较，最大数值误差3.531×10⁻¹⁴，耗时1244.465秒、0新前向/GPU；绑定860份输入。覆盖344 RGB身份、160缓存、6对层bank/尺度、15,360个预定token全bank NN、864张cal/2592张query地图、8262个组件事件、54组指标、81汇总/72配对及2000/64 coarse/fine bootstrap。全缓存2,304,000个匹配记录（含view/seed重复）的最近/次近gap均为正，最小deep gap 2.252×10⁻⁹；旧FP32比较另记录2处index差异。本轮采用冻结FP64匹配，预定15,360个token的独立复算未见index差异；不宣称那2个FP32分歧点均在抽查子集中。审核共享torch/scipy渲染核，不重跑encoder或所有token全库匹配，也未重复producer的exact subset排序，证据边界保持。[机器判定](crosslayer/assessment.json)与[独立材料复核](crosslayer/final_review.json)分别记录科学结论和交付核验。实际删除本任务一次性恢复脚本临时目录；远端恢复源、冻结产物和原负结果保持。
