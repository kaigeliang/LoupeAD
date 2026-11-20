# Flownomaly 的参考抽样与原始分辨率指标

使用 Flownomaly 公开版本 683a54d09303598f82d39c617e094ad7131edd80 的 generate_supports 从完整正常训练清单中重建 K 张参考的有序身份，与 HiCrop 独立公开参考实验逐类逐 seed 对齐。比较的范围由身份精确相同的组决定。分别列出三个 seed 齐全的统计与只有部分 seed 的结果。

图像使用各方法自己的最终分数。HiCrop 的 448 像素最终热图按作者相同的 torch 双线性、align_corners=False 规则恢复至每张 RGB 的实际分辨率。每张原始掩码的非零像素构成前景，正常图为空掩码。对每一组完整的同类测试图查找实际分数上下界，调用原版 Flownomaly image_metrics 和 PixelMetrics，沿用原始 ADEval 1.1.0、200 档以及 AUPRO 的 30% 误报上限。Flownomaly 的噪声恢复、token 高斯滤波和图像读出属于它的模型，HiCrop 使用自己已封存的定位与判别输出。该评估器的图像 AUPR 按它的 PR 曲线积分，与其他表格采用的 average precision 单独报告。
