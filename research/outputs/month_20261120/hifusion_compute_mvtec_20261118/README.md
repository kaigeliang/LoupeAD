# 同算力整图和 MVTec 四格（2026-11-18）

预注册协议：[PROTOCOL.md](PROTOCOL.md)。本目录存代码和同步回执；原始产物保留服务器。

- MVTec AD K4 三 seed、15 类四格：kliang-server `~/projects/related_baselines_setup_20261117/mvtec_factorial_20261118/`，正式生产 `cv_mvtec_factorial_full_20261118`、封存后评测 `cv_mvtec_factorial_eval_20261118`；日志 `k4.log`、`evaluate.log`。正常图烟测 15 类×2 张×3 seed，原 Whole 和全容量 Lo 锚点以及参考分解匹配最大绝对差均为 0，容差 2e-5。生产已启动，未完成前不读取标签。
- VisA12 K4 1008 与延迟选定尺度：TAI `/mnt/data/kaigeliang/hifusion_compute_match_20261118/`，`cv_visa_large_production_20261118`、封存后 `cv_visa_large_eval_20261118`，日志 `production.log`、`evaluate.log`。12 类×2 张正常图跨机器 Whole/Hi 热图最大差分别 1.8701e-6/1.0431e-7（容差 2e-5）；1008 正常图推理可行。
- 正常校准图、candle 和 cashew 上两个重复计时选出 840，HiFusion 中位 0.1441 s，840 中位 0.1260 s，快 12.6%；这是少量正常图上的共享机器、预热测量。两者均含原实现生成 Whole/Hi/Lo 视图的预处理；大整图另按固定 foreground support 计入 448 编码。不可将其表述成独占、等耗时测量。
- 同机效率表 `cv_visa_efficiency_20261118` 等待 VisA 分数及其评测结束，再进行 candle 正常图烟测；只有烟测成功才启动 VisA12 模板、官方 AnomalyDINO、Whole/Lo/Hi 正式计时。

## MVTec 四格完成

15 类 × 3 seed 的分数和统一评价已完成并自检，[完整指标](mvtec_results.json)、[逐类逐种子 CSV](mvtec_per_class_seed.csv)、[逐类效应 CSV](mvtec_class_contrasts.csv)、[生产回执](mvtec_production_receipt.json)、[烟测回执](mvtec_smoke_receipt.json)。Pixel AP 按 q0r0/q0r1/q1r0/q1r1 为 49.21±0.07 / 49.01±0.16 / 52.05±0.14 / 53.09±0.26%；全容量 Lo 53.22±0.23%，Hi 53.47±0.16%。按类先平均 seed 再类别配对自助采样 10000 次，参考切换效应：整图查询 -0.21 pp [-0.85, 0.46]，局部查询 +1.04 pp [0.25, 2.07]；交互 +1.25 pp [0.28, 2.46]。两种 bins 检查无超过 0.001 的单元，最大差 0.0007902；仍为同一流程自检，数据已有开发暴露，类别区间条件于已固定测试图和参考。生产回执里的编码/匹配耗时为共享计算四臂的累计值，不可作为每方法单图延迟。

## VisA 大整图结果

VisA12 K4 三 seed 的两种大整图评分与评测完成，[完整结果](visa_results.json)、[配对类别区间](visa_paired.json)、[尺度选择回执](visa_selection.json)、[正常图跨机器烟测](visa_smoke.json)。Pixel AP：Whole-840 47.88%，Whole-1008 49.15%；原 Whole-448 41.78%，原 HiFusion 47.83%。1008 减 HiFusion 为 +1.32 pp，按类平均种子后重采样 95% 区间 [-0.32, 3.07] pp；840 减 HiFusion 为 +0.05 pp [-1.15, 1.36]。直方图双 bins 最大差 0.000417，无单元超 0.001。旧和新均采用 448 原 foreground mask 投影、相同参考及测试身份；大尺度的先验前景掩码需额外运行 448 encoder。共享 GPU，同机正式效率任务仍在运行。

## 同机效率表

TAI RTX A6000、VisA12 K4 seed0，每类 20 张正常校准图，每方法独立进程、2 次预热。240 张查询合并统计；GPU 非独占，显存为查询期进程 PyTorch peak allocated，含模型与已建立参考库，不包括 CUDA 上下文与建库过程峰值。模板是独立 CPU 进程。AnomalyDINO 采用 CPU FAISS 与其原生预处理。Whole/Lo/Hi 的视图准备包含额外生成未使用的裁块；840/1008 包含 448 前景掩码编码，构成实测口径。

| 方法 | 均值 ms | 中位 ms | P95 ms | 查询期峰值 MiB | 类均建库 s |
|---|---:|---:|---:|---:|---:|
| template | 30.1 | 30.1 | 32.6 | 0.0 | 0.08 |
| ad | 1919.4 | 1766.9 | 2791.2 | 147.2 | 1.54 |
| whole | 79.1 | 79.2 | 80.9 | 198.1 | 0.61 |
| lo | 145.7 | 144.9 | 153.1 | 490.1 | 2.29 |
| hi | 144.7 | 144.5 | 146.9 | 490.1 | 2.30 |
| whole840 | 130.6 | 131.2 | 134.8 | 402.7 | 2.46 |
| whole1008 | 187.1 | 185.7 | 204.3 | 529.7 | 3.91 |

每图分阶段时间、参考 ID、描述子数量和烟测见本目录 efficiency_*.json。
