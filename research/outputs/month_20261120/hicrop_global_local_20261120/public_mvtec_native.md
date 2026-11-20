# MVTec 的原版 VerdictAD 复核

在封存的 MVTec 135 组公开参考预测上，运行与 VisA 复核相同的 VerdictAD evaluate.py 和 SubspaceAD 的 300 阈值、八连通、误报率上限 0.30 的 compute_aupro。把 HiCrop 的视觉定位图从 448 双线性变换到 672 并按作者格式存为 float16，再将原始 MVTec 掩码最近邻变换到 672。按照参考清单逐图核验两种图像判断、32 个窗口、视觉热图及标签。最终分别记录纯视觉、仅图像判断及带窗口的完整插件结果，同时对封存的图像分数独立重算精确图像 AUROC 和 AP。外部对照为同一组 seed 上作者日志公布的四个检测器及对应插件版。
