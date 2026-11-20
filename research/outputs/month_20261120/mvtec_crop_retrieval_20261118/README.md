# MVTec AD 裁块检索对照

**全量评测已完成（2026-11-18）。** 两套结果均覆盖 15 类 × 3 个参考种子 × 3 个实验臂。已核对评测代码、协议的 SHA256，以及逐类逐种子结果与下表宏平均的一致性。

| 检索器 | 整图 Pixel AP | 低细节融合 Pixel AP | 原图融合 Pixel AP | 原图减低细节，百分点（配对 95% 区间） |
|---|---:|---:|---:|---:|
| DINOv2 缓存对照 | 49.22% | 53.22% | 53.48% | +0.25 [0.10, 0.41] |
| WideResNet-50-2 欧氏检索 | 54.81% | 56.14% | 56.66% | +0.52 [0.41, 0.66] |

按未舍入的宏平均差值计算，低细节裁块保留了 DINOv2 上 94.0%、CNN 检索器上 71.7% 的 Pixel AP 增益。结果来自同一批有既往开发暴露的 MVTec 图像及固定参考种子。[DINOv2 完整结果](dino_cached_metrics/results.json) · [CNN 完整结果](patchcore_style_metrics/results.json)

本实验复用 MVTec AD 15 类课程身份清单，每类 4 张正常参考图，运行 seed 0、1、2。每类另有前 20 张正常训练图用于 q95 报警阈值，模型与参考库均不使用这些校准图。1,725 张测试图与 300 张校准图共享三个实验臂。评分封存后才读取 GT。此前研发使用过 MVTec AD。

- **Whole** 使用 448×448 整图。
- **LoFusion** 将原图双线性降到 448×448，恢复原图宽高，然后裁四角窗口。四块各缩放至 448×448，与整图热图按 0.5/0.5 融合。
- **HiFusion** 直接从原图裁相同四个窗口，后续处理相同。Lo 与 Hi 同时改变查询和参考的裁块细节，因此差值衡量联合细节介入。

新检索器采用 ImageNet 预训练 WideResNet50-2 的 layer2/layer3 局部描述子和 Euclidean 最近邻。它借鉴 [PatchCore](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html)，使用固定密集参考库、共享 top-1% 和无拟合融合读出。Lo 与 Hi 均使用 12,544 个裁块参考描述子与每图 3,136 个裁块描述子，合计每个臂 5 个 encoder views。Whole 使用 3,136 个参考描述子与每图 784 个描述子，以及单个 encoder view。LoFusion−Whole 比较将额外局部视野、patch 覆盖、参考库容量和计算一并加入。HiFusion−LoFusion 的两个条件使用相同的计算规模、参考身份、窗口和融合权重。

辅助对照复用同课程清单下已封存的 DINOv2 Whole/Lo/Hi 距离网格，不增加 encoder 推理。该缓存方法沿用自己的 foreground mask 与八个参考旋转，与新方法之间同时存在 backbone、patch 表示、距离及参考扩增差异。

## 复现与回执

运行目录为 kliang-server 上的 `~/projects/related_baselines_setup_20261117/mvtec_crop_retrieval_20261118/`。共享 RTX A6000 本次未用于隔离测速。冻结项见 [protocol.json](protocol.json)。

```sh
../anomalib-env/bin/python produce.py --smoke
../anomalib-env/bin/python produce.py
CUDA_VISIBLE_DEVICES= ../anomalib-env/bin/python evaluate.py patchcore_style
CUDA_VISIBLE_DEVICES= ../anomalib-env/bin/python evaluate.py dino_cached
```

首烟测发现平方距离的 GEMM 恒等式在很近的 patch 间发生浮点消减，最大误差约 0.00103。[原始日志和首版源码](attempt01_failed/)保留。修复版用 GEMM 排序后直接重算近邻候选，对接近排除边界的查询做全库直接重算。第二次正常图 smoke 对三个分支的FP32 直接减法参考通过，覆盖 bottle 两张校准正常图。

图像指标为 AUROC、AP、q95 recall 和 FPR。448×448 像素指标为 AUROC、AP、AUPRO@0.30。报告按类别等权，再对参考 seed 求均值和样本标准差。配对 95% 区间使用 1,000 个源图 bootstrap 样本，类别内正常/异常分层，所有臂和 seed 复用相同索引，固定参考和校准图。像素主点估计另做 65,536 对 131,072 bins 检查。像素 bootstrap 使用 2,048 bins，另报告它在完整样本上和高精度直方图的差距。区间反映这批类别上测试样本重采样的不确定性。

09:44 CST 已核实正式评分依次封存 bottle、cable、capsule，正在计算 carpet。生产计划上限指单次正式运行，实际 19,809 个 encoder views。两次小烟测另计。当前会话分别为 `cv_mvtec_patch_retrieval_20261118`、`cv_mvtec_patch_metrics_20261118`、`cv_mvtec_dino_cached_crop_20261118`；日志为 `production.log`、`patch_metrics.log`、`dino_cached.log`。新的完整指标以相应 `*_metrics/results.json` 为准。

[新检索器正常烟测](normal_smoke_receipt.json) · [评测烟测](evaluation_smoke.json) · [正式评分启动收据](production_start_receipt.json) · [旧 DINO bottle K4 交叉复核](legacy_bottle_parity.json)
