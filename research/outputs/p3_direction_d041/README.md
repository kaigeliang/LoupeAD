# D041 提升方向诊断与下一轮设计

**诊断已完成；校准扩量实验尚未运行。** 新计划见 [P3_CALIBRATION_BUDGET_PLAN.md](../../../docs/P3_CALIBRATION_BUDGET_PLAN.md)。本轮未产生新的部署分数/阈值，未使用GPU，未改变D035/D037/D039/D040结果。

建议优先固定E-mean，检验增加正常threshold数据能否将已有排序收益转成稳定召回。E-mean当前Recall82.722%，测试标签oracle Recall@FPR≤5%为89.500%，AD-P同口径84.167%；oracle不是部署成绩或预期目标。增加校准量不改变原分数，因此AUROC/AP不会再提高。

| 证据 | 产物 | 限定 |
|---|---|---|
| 原冻结曲线与类别变化 | [p3_direction_metrics.json](p3_direction_metrics.json) | 46800旧臂分数/决策核对；11934个ROC点与sklearn一致；不使用oracle阈值部署 |
| 50-fit尾部范围 | [tail_resolution.json](tail_resolution.json) | 支持范围计数，不是CDF候选结果；饱和不自动意味着AUROC下降 |
| 完整特征盘点 | [p3_reference_cache_inventory.json](p3_reference_cache_inventory.json) | 5392 NPZ＋5392metadata当前SHA；原metadata缺历史feature/image SHA |
| 24图/45点CPU原NN诊断 | [p3_reference_feasibility.json](p3_reference_feasibility.json)、[逐点结果](p3_reference_bounded_diagnostic.json) | seed17限定抽样；未证明上下文错配或mask遗漏机制；不是新候选 |
| 四个主来源 | [文献记录](p3_direction_sources.json)、[PDF哈希](p3_direction_source_hashes.json) | 原文方法/理论章节；不称全部附录/图表已审读；未提交PDF |
| 同有效误报水平的扩量方案 | [normal_budget_plan.json](normal_budget_plan.json) | 新918 normal IDs已确定；未提取；50fit＋203threshold，rank196；总target-normal预算253/类 |
| 独立方案审查 | [p3_calibration_203_review.json](p3_calibration_203_review.json)、[静态集合审查](p3_calibration_manifest_feasibility.json) | 集合分离已查，原图内容/近重复/拍摄组审计仍属forward前置项 |

D040 E-mean救回160个FN但仅18个有原AD地图GT命中，丢失104个TP却有82个带原AD定位命中，必须单列定位保护。参考匹配诊断中TN也有明显邻域差异，暂不直接构造context加分。

本轮新的153张/类只是预定normal清单。每类64张validation全部保留，其在AC/AD流程中未用，不代表项目历史未用：原P1 AE使用过train/validation。新主条件203/rank196保持8/204=2/51，与旧50/rank49相同；nominal alpha=.05对应rank194，单列次级控制。更大的正常集仍不保证实测FPR不升。正常图审计须等完整新门槛通过，当前不启动GPU。

本地描述性复现：

```sh
python3 scripts/course/analyze_p3_d041_directions.py --root "$PWD" --output /tmp/p3_direction_metrics_reproduced.json
python3 scripts/course/diagnose_p3_tail_resolution.py
python3 scripts/course/plan_p3_calibration_budget.py
```

后两个命令只重建本目录的新诊断/ID计划，不触碰旧结果。原NN复现说明见 [p3_reference_reproduction.json](p3_reference_reproduction.json)；当时使用的精确脚本逐字节归档在 `reproduction_scripts/`，原说明保留其 `/tmp` 路径和执行现场。`p3_reference_inventory.py`及`p3_reference_diagnostic.py`需要服务器现有特征/原图，均为CPU读取，后者带预选manifest；不要将归档脚本误当新候选或GPU runner。

完整文件哈希与保护核验见 [completion_receipt.json](completion_receipt.json)。这些是已暴露development数据上的研究诊断，不是新benchmark、提交结果或独立验证。
