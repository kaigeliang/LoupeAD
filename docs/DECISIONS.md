# 决策记录

## 2026-10-20 · D001：选择课程 P2

已决定研究 few-shot industrial visual anomaly detection；核心数据为 VisA。
优先满足课程三部分和评估要求，目标拓展至全部 12 类。

## 2026-10-20 · D002：单仓库覆盖开发与最终交付

拟使用 `kaigeliang/aiaa3201-few-shot-anomaly-detection`。
远程仓库已创建（见 D006）。开发先 Private，最终公开前另行审查。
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

## 2026-10-22 · D006：先做必做部分，扩展后定

用户决定：先完成课程要求的 Part 1、统一评估和 Part 2 基线，再根据基线失败分析选 Part 3。

- Phase 1：配准/差分 + conv autoencoder；统一 VisA 评估；AnomalyDINO + DINOv2
  6 类 × 1/2/4/8-shot × 3 次抽样；AnomalyCLIP zero-shot 对照。
- Phase 2 主候选：小缺陷诊断（patch 分辨率 vs 打分/聚合阶段；多尺度匹配 + 聚合改动；
  面积分组 recall/PRO；参考图翻倍的公平对照；计算成本）。备选：参考数量固定的 normal-only 参考选择。
- 约 11/11 设 Gate P3 依据基线数字定方向。取消原 TASKPLAN 的 Gate A/B 选题前证据闸门；
  D003/D004 中“不预设通用模块”的原则保留，文献阅读改为服务于诊断与 Related Work。
- 状态更新：远程仓库已建（R01 DONE）；截止 2026-12-11 23:59；进度展示 11/18、11/25；
  算力已通过 TA 申请在线额度，待批复；当前仅 CPU，先做 smoke run。
- 目前没有任何实验结果。

## 尚未决定

Part 3 最终方向（Gate P3）、具体算法与命名、额外训练/校准数据预算、GPU 型号与额度、
许可证，以及是否具备跨模型通用性。后续改变须附证据和理由。
