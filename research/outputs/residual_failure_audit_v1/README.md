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

如果解除mask/平滑只增加正常热点，或机会完全被raw强对照解释，就停止设计复杂保留模块；如果得到稳定、具有正常FP代价说明的局部增量，再冻结一个候选及跨来源验证。没有统一1pp研究门槛，是否替换baseline另判。**本轮到上述CPU诊断和独立复核结束，下一2×2尚未运行，不自动开GPU。**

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
