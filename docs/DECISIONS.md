# 决策记录

## 2026-10-20 · D001：选择课程 P2

已决定研究 few-shot industrial visual anomaly detection；核心数据为 VisA。
优先满足课程三部分和评估要求，目标拓展至全部 12 类。

## 2026-10-20 · D002：单仓库覆盖开发与最终交付

拟使用 `kaigeliang/aiaa3201-few-shot-anomaly-detection`。
初始化包准备完成，远程创建尚未执行。开发先 Private，最终公开前另行审查。
计划 main/dev/research 分支与最终 tag/Release，不创建第二个“最终库”。

## 2026-10-20 · D003：暂停预设通用模块

用户指出研究顺序应为逐模型阅读与失败诊断，再选择问题与方法。
因此 CAR-AD、consistency-aware refinement、background suppression + calibration、
multi-scale + memory refinement 均降为未验证线索。
没有任何一个被选为已批准的 Part 3 方法。

## 2026-10-20 · D004：限定首轮研究任务

核心论文：AnomalyDINO、AnomalyCLIP、ReMP-AD。
扩展论文只为核对重叠与剩余问题，不意味着全部纳入大规模复现。
参考覆盖/参考利用与小缺陷信号丢失阶段，是可推翻的诊断问题，不是最终路线。
允许结果只适用于检索类模型，甚至只改进 AnomalyDINO。

## 2026-10-20 · D005：初始证据状态

初始注册表仅核对部分论文元数据/官方入口；不宣称完成方法、失败图和代码审查。
前期聊天中涉及背景、提示敏感性、TTA、SPDL/TokenCLIP 等说法均需独立追溯证据。
ReMP-AD 正文/补充材料的核验是首轮重点，不从摘要填补缺失结论。

## 尚未决定

具体算法、创新名称、最终第三对照模型、额外训练/校准数据预算、硬件、deadline、
许可证，以及是否具备跨模型通用性。后续改变须附证据和理由。
