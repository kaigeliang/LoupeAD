当前执行入口：[三模型共同诊断 CPU 准备](three_model_cpu_prep/README.md)。目标为通用改进插件，尚无共享机制或算法效果实证；GPU 推理等待新命令。ReMP-AD task 权重仍 BLOCKED，其余准备状态逐项见回执。

# Research outputs

本轮研究入口：[RESEARCH_DECISION.md](RESEARCH_DECISION.md)。主诊断C1、备选C2，尚无算法或实验结果。

- 三篇核心阅读卡：[papers/](papers/)。
- 48条证据与11行机制比较：[evidence_ledger.csv](evidence_ledger.csv)、[failure_matrix.csv](failure_matrix.csv)。
- 固定源码审查：[code_audit.md](code_audit.md)、[code_manifest.json](code_manifest.json)。
- 六篇相邻工作：[related_work_overlap.md](related_work_overlap.md)、[search_log.md](search_log.md)。
- [候选方向](candidate_directions.md)、[最小pilot](pilot_protocol.md)、[公平协议](comparison_protocol.md)。
- [源文件哈希](source_manifest.json)、[版本差分说明](version_comparison.md)、[原课程核验](course_source_audit.md)、[旧说法处置](claims_disposition.md)。

所有pilot为PLANNED；VERIFIED是来源支持，不代表独立复现。PDF、第三方源码、checkpoint、数据不随研究产出提交。

## 已有独立写作产物

`writing_20261020/` 包含 Introduction / Related Work 初稿所需的定向原文核对、
来源 SHA256 和证据索引；不等于完整逐模型阅读、局限审查或官方代码审查已完成。
目前没有实验结果。
接手任务按 `../../docs/CODEX_START.md` 写入产物。
所有主张通过 `evidence_ledger.csv` 的证据 ID 追溯；空白结果不得用模拟数字补齐。

P1下一阶段准备：[p1_cpu_prep/README.md](p1_cpu_prep/README.md)，CPU检查完成，GPU推理等待新用户命令；无检测结果。

ReMP权重扩展检索：[作者主页/Hugging Face/补充材料](remp_weight_search_20261021/README.md)；有界公开检索仍未找到官方投影，IIL站点502，保持权重阻塞，不自行训练。

扩模型建议：[9候选 / 5核心模型筛选](model_screening_20261021/README.md)。新增优先APRIL-GAN、PatchCore-K、SubspaceAD；其余4模型带访问/监督/接口条件。静态筛选不等于已完成CPU准备或推理。
