# SubspaceAD 与 HiFusion 同参考对照（运行中）

用户授权在 VisA12 比较作者 SubspaceAD 与已有 HiFusion。状态：**运行中，不是完整实验或独立确认**。执行身份和配置见 [protocol.json](protocol.json)；控制器逐类别、逐 seed 保存结果，失败停止。服务器目录 `runs/subspacead_comparison_20261114`，RTX A6000 共享运行。

作者代码 [SubspaceAD](https://github.com/CLendering/SubspaceAD)，commit `ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7`。基于原版，用 [补丁](matched_main.patch) 保存逐图原始分数、以数值等价的数组累计替代逐像素 Python 标量列表，并附加 Pixel AP；模型、拟合和作者评价公式未有意修改。通过只包含对应参考图的目录适配 12 类、seed 17/29/43 的 HiFusion K4 参考。2,162 测试图、144 参考位置与 1,200 异常掩码经 SHA256 或二值一致性检查，均通过。测试集此前用于开发，不能叫独立确认。

权重 `facebook/dinov2-with-registers-giant` 的 SHA256 已核验；作者设定 672、七个中间层取均值、每张参考 30 个旋转增强、PCA 方差 99%。HiFusion 是 ViT-S/14、448 全图及原图裁块，预算、几何、校准、读出不同。同参考测试控制了身份，不代表同模型或计算预算。像素评价分别在 672 和 448 上计算，不是完全同协议对比。

## 已完成：candle / seed 17

200 张测试图、100 正常 / 100 异常，同 4 张参考。SubspaceAD 的 I-AUROC **94.36%**，HiFusion **96.54%**。测试正常图按第五和第六高分中点选出各方法的 5 FP 工作点，SubspaceAD 检出 **61/100**，HiFusion **80/100**；此点使用测试正常图，仅作诊断。此前曾临时使用第六高分作阈值，产生 72/83 的数字，现已更正，AUROC 未受影响。[SubspaceAD 逐图分数](subspace_candle_seed17.csv)。

作者 SubspaceAD 在 672 网格上 Pixel AP 22.96%、Pixel AUROC 99.43%、AUPRO@0.30 98.23%；HiFusion 的 448 地图依次为 35.49%、98.61%、97.58%。分辨率、投影、后处理和具体统计实现不同，像素数字只作协议差异明确的观察。

## 已完成：capsules / seed 17

160 张测试图、60 正常 / 100 异常，同 4 张参考。SubspaceAD / HiFusion 图像 AUROC 为 **97.35% / 99.55%**；按测试正常图 5 FP 中点规则，TP 为 **86 / 99**。完整逐图身份验证见 [对照回执](partial_comparison.json)，[SubspaceAD 分数](subspace_capsules_seed17.csv)。此工作点不代表正常校准后结果。

## 已完成：cashew / seed 17

150 张测试图、50 正常 / 100 异常，同 4 张参考。SubspaceAD / HiFusion 图像 AUROC 为 **98.64% / 94.80%**；按测试正常图 5 FP 中点规则，TP 为 **94 / 83**。这是 HiFusion 低于 SubspaceAD 的反例，不能省略。[逐图分数](subspace_cashew_seed17.csv)及[对照回执](partial_comparison.json)。原运行中断原因未知，第二次在独立输出目录完整完成。

## 已完成：chewinggum / seed 17

150 张测试图、50 正常 / 100 异常。SubspaceAD / HiFusion 图像 AUROC 为 **99.22% / 98.58%**；按测试正常图 5 FP 中点规则，TP 为 **100 / 96**。[逐图分数](subspace_chewinggum_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：fryum / seed 17

150 张测试图、50 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **97.04% / 98.38%**；按测试正常图 5 FP 中点规则，TP 为 **94 / 97**。[逐图分数](subspace_fryum_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：macaroni1 / seed 17

200 张测试图、100 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **94.33% / 92.44%**；按测试正常图 5 FP 中点规则，TP 为 **65 / 72**。排序优势和该工作点检出优势方向不同。[逐图分数](subspace_macaroni1_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：macaroni2 / seed 17

200 张测试图、100 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **80.27% / 86.35%**；按测试正常图 5 FP 中点规则，TP 为 **16 / 49**。[逐图分数](subspace_macaroni2_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：pcb1 / seed 17

200 张测试图、100 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **94.33% / 94.32%**；按测试正常图 5 FP 中点规则，TP 为 **63 / 78**。[逐图分数](subspace_pcb1_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：pcb2 / seed 17

200 张测试图、100 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **91.51% / 90.38%**；按测试正常图 5 FP 中点规则，TP 为 **47 / 66**。[逐图分数](subspace_pcb2_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：pcb3 / seed 17

201 张测试图、101 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **89.14% / 91.17%**；按测试正常图 5 FP 中点规则，TP 为 **48 / 65**。[逐图分数](subspace_pcb3_seed17.csv)及[对照回执](partial_comparison.json)。

## 已完成：pcb4 / seed 17

201 张测试图、101 正常 / 100 异常。同参考下 SubspaceAD / HiFusion 图像 AUROC 为 **97.86% / 97.97%**；按测试正常图 5 FP 中点规则，TP 为 **92 / 87**。[逐图分数](subspace_pcb4_seed17.csv)及[对照回执](partial_comparison.json)。

## seed 17：VisA12 图像级结果

12 类共 2,162 张测试图，按类别等权的 SubspaceAD / HiFusion AUROC 为 **94.3525% / 95.0332%**。每类以测试正常图第五、第六高分中点固定 5 FP，全部 12 类无边界并列，SubspaceAD / HiFusion 分别检出 **864 / 972** 张异常图（1,200 张异常）。这是测试集工作点诊断，不是正常校准部署结果；同一批图在不同 seed 间重复使用。逐类结果、分母和阈值见[对照回执](partial_comparison.json)。pipe_fryum 的完整评价已完成；seed 29 已启动、seed 43 排队。用户要求不再监控；服务器 tmux 会话 `subspacead_compare_20261115`，控制器日志 `controller_resume.log`，失败会停止。

仅自检，尚未独立复核。后续应验算各单元标签、样本数、逐类指标与阈值 tie；逐 seed 汇总仅在所有 12 类完成后生成，不用局部类别作为全量结果。
