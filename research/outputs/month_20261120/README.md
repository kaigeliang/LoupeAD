# 少样本工业缺陷检测研究归档 · 2026-10-21 至 2026-11-20

如果要看本月的核心对照，先读[全 shot 的检索实验](hicrop_budget_allshots_20261120/README.md)。在相同参考图和 DINOv2 特征下，把最近邻距离换成正常子空间残差后，四窗口相对 Whole-840 的 Pixel AP 在两个数据集、四个 shot 的八组比较中下降 2.29–3.21 个百分点，各自的类别配对 95% 区间均低于零。

| 阶段 | 从哪里读起 |
|---|---|
| 10 月下旬至 11 月上旬的基线、负结果及复核 | [24 个既有远端分支及固定提交](branch_history.tsv)；[重检审查](reinspection_review/)；[预算排序](budget_ranking_review/REVIEW.md)；[MVTec 早期记录](mvtec_closeout_20261026_v1/) |
| 课程中期 | [进展演示](midterm_checkpoint_20261115/deliverables/VisA_Midterm_Progress.pptx)、[讲稿](midterm_checkpoint_20261115/deliverables/Speaking_Script_Midterm_Progress.md)及较早的 Canvas 检查点 |
| 复现对照 | [参考集与指标核对](related_baselines_20261117/README.md)、[FoundAD / GATE-AD / DictAS](strong_baselines_20261118/README.md)、[MVTec AD 协议](mvtec_course_20261118/README.md) |
| HiFusion 与查询、参考视图交叉配对 | [DINOv2 四格](hifusion_query_reference_factorial_20261118/README.md)、[WideResNet](hifusion_wrn_visa_factorial_20261118/README.md)、[混合库和缺陷面积分层](hifusion_union_area_20261119/README.md) |
| HiCrop 的边界与成本 | [骨干和前景支持](hicrop_cross_encoder_20261119/RESULTS.md)、[逐图路由](hicrop_query_router_20261119/README.md)、[同机计时](hicrop_paired_timing_20261119/README.md) |
| Whole-840 对照 | [四样本协议与结果](hicrop_budget_study_20261120/RESULTS.md)、[全 shot 的配对区间](hicrop_budget_allshots_20261120/paired_effects.csv)、[跨 shot 直接比较](hicrop_budget_allshots_20261120/paired_vs_k4.csv)、[核验回执](hicrop_budget_allshots_20261120/receipt.json) |
| 11 月 20 日后续全局、局部实验 | [实验报告及逐类结果](hicrop_global_local_20261120/RESULTS.md)。其中包含不同模型与评估设置，各表按报告中的口径解读。 |
| 论文 | 当前主稿在 [docs/hifusion-paper-current 分支](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/docs/hifusion-paper-current/report/hifusion)。旧 11 月 20 日 03:01 论文从当前树移除，可从 Git 提交 `e9c116d0` 的原路径恢复。 |

## 核验与重建

保留各实验原目录名以支持相邻目录之间的依赖。全 shot 表可在本目录下用 Python 3.11+ 与 NumPy 运行 `python3 hicrop_budget_allshots_20261120/summarize.py` 重算。脚本会重写该目录中的汇总表。主论文的源码和编译方式以论文分支为准。原始训练和特征提取还需要各实验协议指定的数据集、模型及服务器上的原始网格。

[目录覆盖](coverage.tsv)说明工作区各输出目录的归档范围。[文件校验清单](SHA256SUMS)记录归档文件的内容摘要。[外置产物清单](external_artifacts.tsv)标识部分早期距离网格和演示视频。大体积模型、原始数据、服务运行环境及中间缓存保留在各自原存储。数据集和第三方实现沿用原许可，报告中引用的论文图与演示图保持作者版。

[工作区补充](working_snapshots/)保存此前未提交的实验材料。`changes-from-c97a0fe4.patch` 是针对 [11 月 18 日研究提交](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/commit/c97a0fe43da95cd2774476855140d96ca14d0c17) 的早期课程稿修订，可在该版本检出后用 `git apply` 恢复。当前论文以论文分支为准。

`SHA256SUMS` 是归档时的历史清单，保留原字节；其中旧论文目录的条目对应已移出当前树的文件，可从上述 Git 提交恢复后校验。
