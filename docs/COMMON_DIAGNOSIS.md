# 跨模型共同诊断（D029）

D037更新：正常热点校正H和减背景C的固定缓存实验已完成，见[本轮结果](../research/outputs/course_p3_hotspot_v1/README.md)。AC P/C/H Recall74.00/73.33/55.83%，AD K4三seed平均79.61/77.28/65.89%；均不支持共同漏检改善。C仅有AC I-AUROC、Pixel AP和低FPR AUPRO的小收益，伴随小缺陷命中下降及AD区域覆盖损失。H的局部极小尺度放大与正常阈值升高是失败线索；不把某些类别或整图阈值救回当定位恢复。原始图/分数及9行分桶失败证据保留，精度修复完成不等于方法通过。以下为历史框架，不自动重启试验。

D035更新：AC与AD K4三seed的P3读出干预已完成，见[首轮结果](../research/outputs/course_p3_readout_v1/README.md)。AC提高Recall但未达误报增幅门槛，AD主要降低FPR，尚无可靠Recall增益；共同漏检改善/通用收益尚未获支持。下文D034和D029为历史，当前不是P3全部NOT_RUN。

D034更新（2026-10-22）：P1/P2完整六类结果已经验收。现阶段按[P3设计](P3_IMPROVEMENT_PLAN.md)对AC/AD及P1比较原生image decision与local map，不再以旧四类96图作为全部诊断范围。CSV交叉统计显示AC部分FN有缺陷区域局部响应，同时存在正常图局部误报；主候选为正常校准的global/local读出，机制和收益仍UNVERIFIED。P3候选尚未运行，旧结果/数据暴露身份保持。

D030更新（2026-10-22）：当前先完成课程必做Part 1/2，本页共同接口服务于基线失败分析与后续选题。ReMP仍缺权重，不作为课程必做前置；旧单pilot执行授权边界为历史，当前任务顺序以TASKPLAN和REQUIRED_P1_P2.md为准。

更新：2026-10-21。用户澄清：“我们现在不是做全部模型的共同诊断吗”。整体目标仍是跨模型共同诊断；D026 的“先做 AnomalyDINO”只限定首个 pilot，不能改写整体研究范围。D028 的负结果只针对当前 AD AnyUp query-only 接法，不是整体诊断的 NO_GO。

## 模型范围与实际进展

已有共同接口覆盖以下三模型；文献综述的22篇不是22个待运行检测器。历史五核心候选方案中的 APRIL-GAN、PatchCore-K、SubspaceAD 仍需单列资产和接入状态，不能据归档筛选表宣称它们已经准备或完成诊断，也不因本次纠正而静默恢复旧实验参数。

| 模型 | 原生诊断状态 | 特有检查 |
|---|---|---|
| AnomalyDINO | D033六类common/native、K1/2/4/8×seeds17/29/43完整基线；D027四类五臂结果另存；P3干预NOT_RUN | native score与final map读出；现有course native已过PCA mask，不冒充pre-mask全阶段缓存 |
| AnomalyCLIP | D033六类common448/native518完整真实推理、global/local与原生评分核对；P3干预NOT_RUN | 独立global head与local map分歧；正式设置layer24/DPAM20 |
| ReMP-AD | 完整推理BLOCKED；本次核对约定任务权重路径仍不存在；不表示已重新搜索所有公开渠道 | 训练后投影、CTB/GPR、reference/region/fusion贡献、cohort归一化依赖 |

准备依据为原样保留的[三模型CPU交接](../research/outputs/three_model_cpu_prep/README.md)和`research/diagnostics/config.json`；它们是历史准备记录，配置中的旧旋转实验不自动成为当前运行计划。AD实际结果见[D027回执](../research/outputs/ad_upsampling_d027/README.md)。ReMP缺权重时保留BLOCKED，不补训或用随机投影替代，也不阻塞其他可运行模型的诊断。

## D034共同诊断与干预顺序

当前范围是六类course benchmark的同图同component统计→AC/AD固定读出干预→P1及其他K/seed冻结规则迁移，详见P3方案。P1/P2结果已暴露，不能作为P3独立确认。以下D029顺序为历史，不自动重新启动旧四类作业。

## D029历史诊断顺序

1. 对可运行模型取得原生输出，沿用同一四类、96开发query和128独立正常校准ID；保留各自官方几何、评分路径与监督预算。诊断AC原生失败不以AD上采样成功为前提。
2. 按同一sample ID和原图缺陷component，比较覆盖、native/local证据、mask/空间处理、融合及真实image readout各阶段。GT只在评分导出后用于评估。没有对应阶段则记N/A，不伪造统一计算图。
3. 先区分模型特有失败与跨模型候选失败；shared FN本身不证明共享机制。至少两个模型在同样本/component和可比阶段有证据，再用针对性受控干预检验因果解释，之后才能选择通用改进。
4. AD五臂负结果作为该模型的一项干预证据保留；当前不把同一AnyUp接法复制到其他模型，也不把M3的单项定位收益升级为通用结论。AC原生诊断与AC插件迁移是两项不同任务。

本次只纠正研究范围和任务依赖，没有启动新GPU作业。完整课程E0、训练、confirmation及既有其他作业的边界不变；不把本轮范围问答写成这些操作的执行回执。
