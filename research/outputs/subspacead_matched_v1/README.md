# SubspaceAD 与 HiFusion：VisA12 同参考对照

**已完成 12 类 × 3 个 seed，图像分数完成逐图身份和算术自检。** HiFusion 三 seed 的类别宏平均 Image AUROC 为 95.052%，SubspaceAD 为 94.803%；每类在测试正常图上固定 5 FP 时，HiFusion 平均检出 975.3/1200 张异常，SubspaceAD 为 896.3/1200。AUROC 差距小且类别异质；5 FP 使用测试正常图选阈值，只是工作点诊断，不是可部署误报率或独立确认。

| 方法 | Image AUROC，三 seed 均值±样本标准差 | 5 FP / 类的三 seed 总 TP | 平均召回 |
|---|---:|---:|---:|
| SubspaceAD | 94.803% ± 0.455 pp | 864 / 924 / 901 | 74.69% |
| HiFusion | 95.052% ± 0.220 pp | 972 / 969 / 985 | 81.28% |

按 seed 17/29/43，SubspaceAD 宏 AUROC 94.3525/94.7936/95.2619%，HiFusion 95.0332/94.8423/95.2809%。seed 重复使用同一批测试图，标准差描述参考与增强随机性，非独立测试集置信区间。AUROC 在 36 个类别×seed 单元 HiFusion 19 胜、SubspaceAD 17 胜，无平局。

固定每类 5 FP 的配对异常决策中，Hi-only / Subspace-only 检出数分别为 seed17 **167 / 59**、seed29 **113 / 68**、seed43 **154 / 70**。因此净增分别为 108/45/84，但 SubspaceAD 的独有检出不能忽略。每种方法阈值分别取同批测试正常图第五、第六高分的中点，36 个单元无边界并列。VisA12 每 seed 962 正常图、1200 异常图；12 类各 5 FP 汇总为 60/962=6.24%，类间正常数不同。

| 类别 | SubspaceAD / HiFusion Image AUROC（%） | SubspaceAD / HiFusion TP（三 seed 均值，5 FP） |
|---|---:|---:|
| candle | 93.97 / 95.34 | 63.33 / 75.00 |
| capsules | 96.95 / 99.41 | 84.67 / 98.67 |
| cashew | 98.63 / 94.17 | 94.00 / 83.67 |
| chewinggum | 99.23 / 98.64 | 99.33 / 96.33 |
| fryum | 97.87 / 98.39 | 94.00 / 97.00 |
| macaroni1 | 93.78 / 92.25 | 61.33 / 71.67 |
| macaroni2 | 85.97 / 87.57 | 37.33 / 51.00 |
| pcb1 | 94.63 / 94.77 | 70.33 / 77.33 |
| pcb2 | 91.77 / 89.71 | 54.67 / 69.00 |
| pcb3 | 89.98 / 92.46 | 51.67 / 66.00 |
| pcb4 | 98.15 / 98.43 | 91.67 / 90.00 |
| pipe_fryum | 96.72 / 99.49 | 94.00 / 99.67 |

像素结果仅作不同协议下的参考：SubspaceAD / HiFusion 的 Pixel AUROC 为 **98.47% / 98.59%**，Pixel AP **40.95% / 47.68%**，AUPRO@0.30 **95.94% / 95.23%**。SubspaceAD 在 672 网格按作者实现评价，HiFusion 在 448 网格按项目实现评价；投影、插值、平滑和 AUPRO 实现不同，不能把这些差异解释为同一像素评测协议下的严格排名。SubspaceAD Pixel AUROC 与 AUPRO 取作者四位小数 CSV，Pixel AP 提取自日志；像素排序未独立重算。

## 协议与限制

用户授权将作者 [SubspaceAD](https://github.com/CLendering/SubspaceAD) 与已有 HiFusion 对比。作者代码 commit `ef56d5c8ab2f1feb7dda1c93b25cc3f73f0960d7`；权重 `facebook/dinov2-with-registers-giant` 的 SHA256 为 `c03832d44691e99b62ae28c4dfa2f134853a3614b3756c94f525109cce5a5051`。SubspaceAD 用 672、七个中间层均值、每参考 30 个旋转增强和 PCA 99% 方差；HiFusion 用 ViT-S/14、448 全图和四个高细节裁块、8 个参考旋转及额外每类 50 fit + 50 threshold 正常图。正常数据、主干和计算预算不同，不是等资源比较；SubspaceAD 作者默认随机选参考，本次通过目录适配强制使用 HiFusion 的同一四张参考。

两种方法每个 seed 在完全相同的 VisA12 clean 测试图上比较。2,162 测试图、144 个参考位置及 1,200 异常掩码身份已核验。测试集有开发暴露，不是独立确认；图像主指标使用原始分数。只要双方分别使用测试正常图选阈值，固定 5 FP 结果就不代表各自用正常校准后能稳定获得相同误报率。seed17 的临时中间报告曾把第六高分本身当作阈值，错误报告 candle 72/83 TP；现在统一按原协议第五/第六高分中点，正确为 61/80，不影响 AUROC。

作者代码的 [适配补丁](matched_main.patch) 保存逐图原始分数，用数组累计替代 Python 逐像素标量列表并额外记录 Pixel AP；模型、PCA 与评分算法未有意改变。GPU 为共享 RTX A6000；资源和方法不同，本轮没有严格等设备、隔离的端到端效率对比。

## 证据与复核

[完整逐类配对结果](comparison_complete.json)、[SubspaceAD 像素表与日志哈希](subspace_pixel_summary.json)、[自检回执](complete_audit.json)、[协议](protocol.json)。`completed/seed_<seed>/<class>/` 保存 36 个已完成单元的原始逐图分数和作者输出汇总 CSV。逐个核对图像 ID、标签、类别及 seed，逐单元重算 AUROC 并与作者四位小数结果相符；5 FP 阈值和检出数按已保存分数重算。用 `python3 research/outputs/subspacead_matched_v1/audit_complete.py` 可重做身份、AUROC 和工作点算术检查。该审计是同一执行方的算术自检，没有独立重跑 encoder、PCA 或全像素排序；不能称独立复现。cashew/seed17 原运行中断原因未知，保留原日志，独立目录重试完成；控制器记录全部 34 个续跑单元成功，前两个单元各自完成。
