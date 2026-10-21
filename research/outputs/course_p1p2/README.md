# Course Part 1 / Part 2 execution

状态：ALL_MODELS_SCORED_METRICS_RUNNING（2026-10-22 03:13）。模板/no-alignment、AE六类训练/预测、AD全部shot/seed双轨、AC双轨评分已完成。正式CPU指标仍在计算；效率、图、至少20例视觉审查和报告结果包待验收，整个目标尚未完成。

- 完整目标：六类VisA，经典配准/差分与normal-only卷积AE，AD四shot×三seed，AC对照，完整图像/像素指标、成本、图和至少20个分类审查FP/FN。
- 冻结协议：`research/course/protocol.json`；本目录`manifest.json`是官方1cls split和固定正常数据分区/参考ID。
- 官方测试960张；AE正常训练2261张；每类64正常验证、100正常校准。AE预算与AD的K参考分列；AC原生ranking无目标参考，阈值轨额外使用100正常图。
- 主比较：四方法统一448square RGB帧，各backbone保留各自normalization；模板固定K4/seed17，另有关闭配准消融。AD原版短边448与AC原版518单列，不混称等输入/算力。
- AD采用官方预训练S/14与agnostic八角度reference、PCA masking、native top1% image readout；参考抽样替换为课程随机抽样，实际数值须与官方FAISS路径核查。
- AC沿用官方test.sh的518/[24]/DPAM20与MVTec-trained prompt checkpoint，global image head保持独立；common448每个轨道新进程/新加载，避免官方动态位置嵌入原地插值跨轨污染。
- AE固定结构/150最大epoch/30最少epoch/normal验证MSE早停patience20，无异常监督；选best正常val checkpoint。采用MSE reconstruction map、Gaussian sigma4、map top1% image score。
- Image AUROC/AP精确；pixel histogram65536 bins并与131072 bins核对，不标为exact。AUPRO积分到FPR.05与.30，8-connected等区域权重，说明448 mask分辨率造成的小组件变化。
- 本次课程评估包含先前pilot已用过标签的样本；manifest保留prior_role，不把整套benchmark当独立确认集。
- 原始map/cache/checkpoint不入Git；代码、冻结metadata、汇总、配置/日志摘要与精选图按里程碑推送。整个目标尚未完成。

执行入口：

```bash
# 已部署官方源码/权重/数据archive并核验后，在服务器项目目录运行
bash scripts/course/run_pipeline.sh
```

pipeline和单阶段均可恢复：协议/ID不改变，已完成的原子导出记录可复用，AE保存正常val checkpoint与optimizer/RNG。检查实际tmux/PID、progress与完成回执，不能只依据lock文件判断运行状态。

配准诊断元数据：若ecc_failure不为None，实际使用identity fallback；warp字段记录尝试的ECC变换，不应把该失败变换当作实际应用的变换。
