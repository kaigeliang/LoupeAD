# D027 · AnomalyDINO HPC 最小验证结果

**结论：NO_GO_CURRENT_M2。当前固定bank、query-only ×2的AnyUp接法，在冻结开发集上未获得支持，停止扩展本接法；不自动启动AC、全量E0或其他上采样器。**

这是一次四类、K=4/seed17的开发实验，96 query（48 normal / 48 anomaly）与128正常校准；不是独立confirmation、跨seed稳定性或全VisA结果。

## 五臂结果

四类等权macro；百分数越高越好，FP/TP为48 normal / 48 anomaly上的图片计数。各arm阈值独立由同一组每类16 threshold normals确定，目标FPR=10%，不使用异常标签选阈值。

| 方法 | AUPRO@5% | Pixel AP | Image AUROC | FP / 48 | TP / 48 | 原型处理均值 |
|---|---:|---:|---:|---:|---:|---:|
| M0 原版448 | 88.11% | 32.05% | 91.15% | 2 | 30 | 219 ms |
| M1 Bilinear query | 83.41% | 28.67% | 86.63% | 1 | 29 | 195 ms |
| M2 AnyUp query | 75.00% | 32.92% | 82.81% | 3 | 23 | 297 ms |
| M3 同W score-map | 88.05% | 38.76% | 87.33% | 3 | 29 | 299 ms |
| M4 原版672 | 86.89% | 33.95% | 92.53% | 6 | 34 | 255 ms |

M2相对M0：AUPRO@5%下降13.11个百分点，image AUROC下降8.33个百分点；Pixel AP仅上升0.87个百分点。FP从2增至3，TP从30降至23。四类的M2 AUPRO@5%均下降，pcb1下降最明显。单一Pixel AP轻微提高不足以支持继续。

M3相对M0：Pixel AP提高6.71个百分点，AUPRO@5%基本持平（-0.07个百分点）；但image AUROC下降3.82个百分点，FP增至3，TP降至29。因此只看到局部定位取舍，没有支持部署或整体改善；不自动转为后处理新主线。

M4的image AUROC与TP更高，但FP为6/48，AUPRO@5%也未全面提高。高分辨率不是这次子集上的无条件胜者。

## 分类别定位

| 类别 | M0 PRO@5% | M1 | M2 | M3 | M4 |
|---|---:|---:|---:|---:|---:|
| capsules | 91.30% | 87.91% | 79.44% | 88.20% | 87.84% |
| cashew | 89.03% | 85.22% | 88.72% | 92.80% | 87.51% |
| macaroni1 | 84.57% | 79.92% | 74.72% | 85.78% | 92.83% |
| pcb1 | 87.55% | 80.57% | 57.12% | 85.41% | 79.40% |

固定bank在M0–M3间项数/字节一致，不能把M2下降归因为bank扩张。普通bilinear-query也下降，说明本轮不能把失败全归因于AnyUp预训练权重；特征混合、检索度量和归一化的具体贡献尚未隔离。以上为研究解释，不是已证明的失败机制。

## 核验与范围

- GPU作业13249485：gpu1-38、单张A800，Slurm COMPLETED / 0:0，分配11分31秒；评分686.10秒。CPU评估13249486：cpu1-104、COMPLETED / 0:0，分配3分3秒。两项已结束。
- 704次DINO与224次AnyUp forward；1120份评分记录。只在全部评分后读取48张开发GT masks；训练更新0、confirmation解码0。
- 每类首图官方FAISS/末端路径检查均通过，数值容差2e-5；224次同W检查通过，注意力非负、行和及特征重建符合预设。
- 像素指标使用原图GT、8-connected组件与exact tied-score曲线；原版resize/crop后拉伸的几何保留，NOT_COVERED/mask损害另有诊断。
- 像素bootstrap未计算；FPR每类只有12张开发normal，Wilson区间见逐类JSON。不作显著性、共享机制或普遍无效结论。
- 原型耗时含冷启动与一致性桥开销，不含大缓存落盘；五臂同进程预加载模型及两档bank，峰值显存含共同驻留项，不能当成独立部署显存比较。672控制没有预先匹配成本。

## 可复核产物

- [汇总原始指标](summary.json)、[逐类指标](metrics_by_class.json)、[逐图分数与时序](scores.json)。
- [冻结运行协议](protocol.json)、[完成回执](completion.json)、[独立核验](verification_receipt.json)、[Slurm终态](slurm_accounting.txt)、[环境](environment.txt)。
- [原生数值一致性](native_parity.json)、[阶段组件诊断](component_stages.json)、[组件恢复/损害](component_pairs.json)。
- [提交回执](submit_receipt.json)、[实现](../../../scripts/diagnostics/run_ad_upsampling.py)、[CPU评估](../../../scripts/diagnostics/analyze_ad_upsampling.py)、[五臂核心](../../diagnostics/ad_upsampling.py)。

HPC原始缓存：`/hpc2ssd/JH_DATA/spooler/aiaa4220_015/aiaa3201-ad-minimal/runs/ad_upsampling_d027_20261021_v1/`。原有报告/Overleaf、归档和CPU准备回执未改写。A40待机申请13249471/13249472在运行前撤回，随后仅运行上述单张A800作业。
