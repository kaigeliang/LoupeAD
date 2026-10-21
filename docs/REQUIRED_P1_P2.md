# Part 1 / Part 2 必做清单

2026-10-22回核课程PDF pp.2–5，SHA256 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`。任务书允许有论证的替代roadmap，但三个Part均不可省略；当前采用原推荐路线。

## Part 1：Classical Normality Modeling（p.3 §5.1）

| 方法 | 必须完成的流程 | 报告分析 |
|---|---|---|
| 图像配准与手工差分 | 从正常参考中选择最近模板；ECC、特征homography或有理由的其他配准；RGB/灰度、SSIM、梯度或纹理差分产生anomaly map；必要平滑/形态学；正常训练/验证图定阈值 | 配准是否改善结果；纹理缺陷、结构缺陷、光照/姿态/背景误报；失败与耗时 |
| Convolutional autoencoder | 仅用正常图训练紧凑AE；用pixel、SSIM或perceptual reconstruction error产生anomaly map；输出image score与正常数据校准的OK/NG | 与模板差分比较；重建是否抹去异常或把正常变化判成异常；披露正常训练量、结构、损失、训练设置与checkpoint |

这些差分/损失是可选择的实现，不要求全部堆叠。AE训练正常图预算与Part 2的K-shot reference预算分别披露；不能把大量正常图训练的AE称作同预算few-shot。具体正常数据预算、划分和超参数先写入新协议，不借用最终测试标签。

## Part 2：Foundation Features & Prompt Learning（p.4 §5.2）

- **Required Reproduction：AnomalyDINO + 官方预训练DINOv2。** 正常reference的patch features建memory bank，query按nearest normal neighbor打分；输出image score及pixel map。
- 共同六类上完成**1/2/4/8-shot，每档至少3次随机reference selection**，报告mean ± std、shot曲线及各类结果。六类×四shot×三seed=72个类别/shot/seed配置，不要求重复编码72遍；合法缓存冻结特征但分别记录抽样及成本。计划继续用17/29/43，须冻结新的六类K1/2/4/8 manifest，不能改写旧清单。
- **Zero-Shot Alternative：AnomalyCLIP。** 原件以Alternative列出；当前远端计划与本组实施纳入该对照，先核对官方demo/单样本路径。披露辅助训练来源和target-data-free原生轨；如另用目标正常图定阈值，校准轨不得仍称严格target-data-free。
- 同样本、同指标比较视觉few-shot检索与文本引导zero-shot。公平控制应统一划分/预处理/分辨率；保留原版推荐设置时单列native轨并披露差异，不能混成同条件结论。需要的新几何配置视为新baseline，不改旧pilot。
- 分析frozen features的定位能力、小缺陷与粗patch网格/打分/后处理/聚合的失败；不预先宣布失败原因。ReMP不属于本Part强制复现项，缺任务权重不阻塞必做部分。

## 共同验收（p.5 §6）

| 项目 | 验收 |
|---|---|
| 数据 | VisA共同六类：candle、capsules、cashew、chewinggum、fryum、pipe_fryum（原件写pipe fryum）；12类为后续扩展 |
| Image-level | AUROC、AP、只按正常训练/验证定阈值后的FPR |
| Pixel-level | Pixel AUROC、Pixel AP、AUPRO；官方GT masks，声明connected-region integration limit |
| 稳定性 | 每个shot至少3次reference selections的mean ± std；固定seed与ID |
| 成本 | 特征提取时间、评分时间、峰值GPU显存、memory-bank大小；AE训练成本另列 |
| 图与失败 | 输入、GT、anomaly map、thresholded prediction；项目整体至少20个分类整理的FP/FN |
| 可复现 | 源码/模型/数据版本、split、分辨率/预处理、超参数、阈值与全部test-time refinement、配置/日志/结果 |

## D030整合时的历史缺口

下列是整合时快照，不是D031当前运行状态；最新评分与验收见[TASKPLAN](../TASKPLAN.md)及[课程结果目录](../research/outputs/course_p1p2/README.md)。

- 已完成的是AD四类K4/seed17的D027 pilot；其中pcb1、macaroni1不在共同六类中，不能当成六类课程基线完成。
- Part 1两种经典方法尚无实现/正式结果；Part 2完整shot/seed/六类结果尚未完成，AC真实诊断尚未跑。
- `research/outputs/p1_cpu_prep/`是历史准备阶段命名，内容主要为AD旋转诊断；不能据目录名认定课程Part 1已完成。
- 历史271图/48mask和confirmation隔离保持；新增六类课程split/正常训练与校准池另建manifest。已用过标签开发的样本保留development身份，不能重新当独立确认集；旧confirmation不会在本次计划整合中解码。

当前任务顺序见[TASKPLAN](../TASKPLAN.md)，原件来源回执见[课程原件核验](../research/outputs/course_source_audit.md)。
