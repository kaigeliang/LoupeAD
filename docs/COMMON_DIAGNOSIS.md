# 跨模型共同诊断（D029）

D030更新（2026-10-22）：当前先完成课程必做Part 1/2，本页共同接口服务于基线失败分析与后续选题。ReMP仍缺权重，不作为课程必做前置；旧单pilot执行授权边界为历史，当前任务顺序以TASKPLAN和REQUIRED_P1_P2.md为准。

更新：2026-10-21。用户澄清：“我们现在不是做全部模型的共同诊断吗”。整体目标仍是跨模型共同诊断；D026 的“先做 AnomalyDINO”只限定首个 pilot，不能改写整体研究范围。D028 的负结果只针对当前 AD AnyUp query-only 接法，不是整体诊断的 NO_GO。

## 模型范围与实际进展

已有共同接口覆盖以下三模型；文献综述的22篇不是22个待运行检测器。历史五核心候选方案中的 APRIL-GAN、PatchCore-K、SubspaceAD 仍需单列资产和接入状态，不能据归档筛选表宣称它们已经准备或完成诊断，也不因本次纠正而静默恢复旧实验参数。

| 模型 | 原生诊断状态 | 特有检查 |
|---|---|---|
| AnomalyDINO | D027已完成四类K4/seed17的原生阶段导出及五臂pilot；多seed/完整共同比较未完成 | reference/rotation匹配来源、PCA mask前后、native分数与top1%读出 |
| AnomalyCLIP | 原生真实推理NOT_RUN；本地backbone和官方prompt文件存在，历史CPU严格加载通过；CUDA输出仍待核验 | 独立global head与local map分歧、DPAM、多阶段空间处理；实际518输入/[24] |
| ReMP-AD | 完整推理BLOCKED；本次核对约定任务权重路径仍不存在；不表示已重新搜索所有公开渠道 | 训练后投影、CTB/GPR、reference/region/fusion贡献、cohort归一化依赖 |

准备依据为原样保留的[三模型CPU交接](../research/outputs/three_model_cpu_prep/README.md)和`research/diagnostics/config.json`；它们是历史准备记录，配置中的旧旋转实验不自动成为当前运行计划。AD实际结果见[D027回执](../research/outputs/ad_upsampling_d027/README.md)。ReMP缺权重时保留BLOCKED，不补训或用随机投影替代，也不阻塞其他可运行模型的诊断。

## 共同诊断的下一步

1. 对可运行模型取得原生输出，沿用同一四类、96开发query和128独立正常校准ID；保留各自官方几何、评分路径与监督预算。诊断AC原生失败不以AD上采样成功为前提。
2. 按同一sample ID和原图缺陷component，比较覆盖、native/local证据、mask/空间处理、融合及真实image readout各阶段。GT只在评分导出后用于评估。没有对应阶段则记N/A，不伪造统一计算图。
3. 先区分模型特有失败与跨模型候选失败；shared FN本身不证明共享机制。至少两个模型在同样本/component和可比阶段有证据，再用针对性受控干预检验因果解释，之后才能选择通用改进。
4. AD五臂负结果作为该模型的一项干预证据保留；当前不把同一AnyUp接法复制到其他模型，也不把M3的单项定位收益升级为通用结论。AC原生诊断与AC插件迁移是两项不同任务。

本次只纠正研究范围和任务依赖，没有启动新GPU作业。完整课程E0、训练、confirmation及既有其他作业的边界不变；不把本轮范围问答写成这些操作的执行回执。
