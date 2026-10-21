# 前期讨论留下的待核验说法

以下均为检索与审查任务，不是本仓库已经独立确认的研究结论。
逐条到原论文/补充材料/代码核验，在输出 ledger 中标为 VERIFIED / CONTRADICTED / BLOCKED。

| ID | 待核验说法或问题 | 首要证据位置线索 | 防止误读 |
|---|---|---|---|
| V01 | AnomalyDINO 已有 PCA masking 和旋转增强 | 正文、补充材料、官方默认配置 | 已有组件不是我们的新贡献；有实现不等于每个配置默认启用 |
| V02 | AnomalyDINO 的参考不足导致部分正常变化误报 | Appendix B 线索 | 核对原数据集；不能推广为 VisA 已证实 |
| V03 | 局部匹配可能漏掉组合关系异常 | AnomalyDINO semantic anomalies 线索 | 核对是否确为本方法剩余局限，以及 VisA 支持度 |
| V04 | 某些增强会破坏异常定义 | 原增强消融、类别失败例 | 不默认旋转/翻转 label-preserving |
| V05 | AnomalyCLIP 对所试提示近义词替换相对稳定 | prompt-template ablation 线索 | 稳定范围不是全部提示设置；也不再默认 prompt sensitivity 是主瓶颈 |
| V06 | AnomalyCLIP 在辅助数据上学习提示 | 方法、训练与 checkpoint 来源 | target zero-shot 不等于无训练/无异常监督 |
| V07 | ReMP-AD 的 ICTR/VLPF 已处理某些参考/融合问题 | 正文、补充材料、代码，不能仅摘要 | 区分动机与剩余局限；核对整个学习预算 |
| V08 | TokenCLIP 指出此前 token/text 对齐问题，并有其自身失败分析 | 原文与附录，版本待固定 | 后作诊断不冒充 AnomalyCLIP 作者自述 |
| V09 | SPDL 已有 DINO 引导 CLIP anomaly-map refinement | 作者论文及其实现（如可得） | 已有传播机制非新想法；核对参考数据与 zero-shot 定义 |
| V10 | 图传播可能跨越缺陷边界、削弱局部证据 | SPDL limitations/失败图线索 | 不推广为所有模型已经证实的同类错误 |
| V11 | 有 AnomalyDINO robustness/calibration 工作使用带标签校准 | arXiv:2510.13643 线索，先核验身份与版本 | adversarial 不等于自然 domain shift；不能照搬不合课程的数据协议 |
| V12 | LogSAD 已研究局部匹配与组合约束 | arXiv:2503.18325 线索 | 核对任务、数据和剩余问题；不直接照搬为 VisA 创新 |

## 需要主动寻找的反证

普通关闭后处理、简单平均 TTA、固定分辨率、常规 reference selection 是否已足够？
参考“噪声”是否其实是罕见正常模式？更平滑的图是否只是掩盖漏检？
跨模型的相似 FP/FN 是否由不同原因产生？观察到的收益是否来自额外数据、分辨率或推理次数？
