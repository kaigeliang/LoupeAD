# Reference Influence Audit v1

用户授权：2026-11-09「继续完成 audit，验证流程后运行 LOO 并报告结果」。范围是 [Notion 冻结计划](https://app.notion.com/p/4137f2177a27812c9180d7c9972bbaa0)：四类历史开发集、K4 seed0、每来源8旋转、80 calibration / 379 test；不训练、不做新 encoder/GPU 前向、不加入辅助数据或独立确认集。预测及阈值封存后评价 GT。Source 是参考文件，不代表独立物理采集；硬 minimum 的 influence 等于带 source 标签的 best–second margin。

状态：RUNNING，尚无结果。初步[缓存核查](cache_qualification.md)完成；CPU source/full、直接 K3 LOO 与固定阈值单调性合成检查通过，像素 AP/AUROC/AUPRO tie-group 算法与 sklearn 合成对照通过。真实运行在 kliang-server `runs/reference_influence_audit_v1_20261109/attempt02`；原缓存与历史结果均只读。脚本分别负责[评分封存](../../../scripts/reference_influence/run.py)、[图像评价](../../../scripts/reference_influence/evaluate.py)、[像素评价](../../../scripts/reference_influence/pixel.py)。完整来源顺序为参考路径、角度、token index；top-1%格在分数并列时采用排序后的高索引确定成员。独立审查发现 attempt01 在阈值封存前开始 test 评分，已停止并保留，不纳入结果。attempt02 先封存全部80cal和阈值，再进入 test；绑定输入、源码哈希并增加 LOO 重复性检查。像素大同分组采用有界分块并通过210万元素对照。最终技术及科学结果待完成。
