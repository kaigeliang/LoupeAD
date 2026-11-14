# 原图裁块、位移误报与边界保护：研究结果及 B 接手入口

2026-10-23。`OUR_EXPERIMENT`：已有六类 development 数据上的研究链；有局部正向信号，**尚未得到检测和定位一起稳定提高的可晋级方法**。本入口承接参考稳定性/小缺陷研究，覆盖此前本地探索，具体当前任务与分支只维护在 [TASKPLAN](../../../TASKPLAN.md)。

用户已复核本机阶段，并授权B在服务器接续。先读[server-v2实际结果与下一方向](#server-v2-实际结果失败解释与下一方向)；下文原交接的本机安排和缺项属于历史。TAI缓存仅部分复制到kgliangserver后停止，本轮在独立目录重建所需两类。Git 保存代码、冻结协议、逐图分数、小型结果、失败记录、审计回执和代表图；原图及大型地图另存服务器。`evidence/` 是原件的逐字节快照，其中 LOCAL_ONLY、未 push、旧绝对路径及早期 NOT_RUN 属于历史记录，不能覆盖后续回执。它们是复现附件，不是并列的当前状态入口。[发布清单](publication_manifest.json)列出每个原路径、大小、SHA256 和未入 Git 项。

## VisA12 HiFusion 固定误报扩展

**2026-11-14。HiFusion 在新增六类同时保住了相对 Whole 的检出与热图定位收益。** 新增六类相比 LoFusion 也更容易检出异常，但报警后的缺陷区域命中率相当。用旧六类封存结果加新增六类冻结推理，覆盖全部 VisA12 clean，零训练。

| Cohort | 方法 | 每 seed TP（17 / 29 / 43） | 召回 | 图像 AUROC | Pixel AP | AUPRO@0.05 | 联合区域命中 |
|---|---|---:|---:|---:|---:|---:|---:|
| 原六类 | Whole | 551 / 530 / 519 | 88.89% | 96.24% | 48.59% | 81.64% | 57.16% |
| 原六类 | LoFusion | 553 / 544 / 541 | 91.00% | 97.49% | 53.63% | 85.27% | 64.03% |
| 原六类 | HiFusion | 555 / 544 / 552 | 91.72% | 97.57% | 54.07% | 86.41% | 65.09% |
| 新增六类 | Whole | 370 / 357 / 361 | 60.44% | 88.86% | 34.56% | 68.45% | 22.44% |
| 新增六类 | LoFusion | 398 / 409 / 422 | 68.28% | 92.00% | 40.51% | 77.22% | 28.19% |
| 新增六类 | HiFusion | 417 / 425 / 433 | 70.83% | 92.53% | 41.29% | 77.73% | 28.17% |
| 全十二类 | Whole | 921 / 887 / 880 | 74.67% | 92.55% | 41.58% | 75.04% | 39.80% |
| 全十二类 | LoFusion | 951 / 953 / 963 | 79.64% | 94.75% | 47.07% | 81.25% | 46.11% |
| 全十二类 | HiFusion | 972 / 969 / 985 | 81.28% | 95.05% | 47.68% | 82.07% | 46.63% |

新增六类对 Whole 净增 47 / 68 / 72 张 TP，分别救回 61 / 76 / 77 张、丢失 14 / 8 / 5 张原 TP。HiFusion 在 18/18 类别×seed 单元提高 Pixel AP 和 AUPRO@0.05，检出为 16 胜、1 平、1 负。PCB4 seed17 的 TP 从 93 降到 87，丢掉的 6 张没有补回来。

新增六类对 LoFusion 净增 19 / 16 / 11 张 TP，三 seed 平均召回高 2.56 个百分点，配对条件区间 [1.39, 3.72] pp。Pixel AP 和 AUPRO@0.05 分别高 0.79 和 0.51 pp。LoFusion 保留了 HiFusion 相对 Whole 的大部分定位增益。新增六类的联合区域命中为 Hi 28.17%、Lo 28.19%，小区域单独像素命中为 Hi 20.89%、Lo 21.23%。高清裁块的额外定位收益主要体现在热图排序指标。

| 新增类别 | Hi−Whole TP（17 / 29 / 43） | Hi−Lo TP（17 / 29 / 43） | Hi−Whole Pixel AP | Hi−Whole AUPRO@0.05 |
|---|---:|---:|---:|---:|
| macaroni1 | +13 / +17 / +15 | +4 / +3 / +1 | +6.60 pp | +6.91 pp |
| macaroni2 | +6 / +19 / +21 | −2 / +4 / +4 | +7.96 pp | +14.99 pp |
| pcb1 | +16 / +5 / +18 | +3 / −1 / +3 | +4.31 pp | +4.72 pp |
| pcb2 | +9 / +12 / +13 | +4 / +11 / +5 | +7.54 pp | +8.99 pp |
| pcb3 | +9 / +7 / +5 | +7 / +1 / −4 | +6.44 pp | +11.11 pp |
| pcb4 | −6 / +8 / 0 | +3 / −2 / +2 | +7.58 pp | +8.98 pp |

用原 rank49 正常校准阈值测试新增六类时，Whole / Lo / Hi 的 seed 平均 TP 为 342.0 / 394.0 / 397.7，FP 为 36.0 / 35.7 / 36.7。完整十二类的宏召回为 68.92% / 76.64% / 76.56%，宏 FPR 为 5.46% / 5.73% / 5.38%。因此固定测试正常预算下的 Hi 对 Lo 检出增益，到了独立正常校准工作点就明显缩小。**Main Conference 可以把 HiFusion 作为 VisA clean 的强对照，现有证据支持继续研究裁块收益的来源。** 高清细节的独立定位贡献、照明/位移鲁棒性和外部泛化仍缺支撑。

### 协议、复现与读表

- [冻结协议](evidence/visa12_hifusion_v1/protocol.json)；[汇总](evidence/visa12_hifusion_v1/summary.json)；[原六类明细](evidence/visa12_hifusion_v1/original/metrics.json)；[新增六类明细](evidence/visa12_hifusion_v1/added/metrics.json)；[执行与复核回执](evidence/visa12_hifusion_v1/receipt.json)。
- 2,162 张不同测试图，原六类 960 张（600 异常、360 正常），新增六类 1,202 张（600 异常、602 正常）。K4、seeds 17/29/43，每类另外使用 50 张正常图拟合尺度、50 张定历史校准阈值。三个 seed 复用同批测试图。
- Whole 与两个融合臂统一用 448 全图读出。Hi 用原图四裁块，Lo 用先缩至 448 再拉回原尺寸的四裁块；共享 Whole 前景 mask、相同裁块位置、平滑、归一化和融合规则。Hi–Lo 是保留原图细节的受控对照。
- 图像主表固定每类、每个 seed、每臂 5 FP。阈值从同批测试正常图的第 5/6 名确定。正常图数量随类别变化，原六类 / 新增六类每 seed 各 30 FP，对应汇总 FPR 8.33% / 4.98%；完整 VisA12 每 seed 60 FP，汇总 FPR 6.24%。另报只用 50 张阈值校准正常图取 rank49 的实际测试误报。
- Pixel AP 和 AUPRO 对所有热图独立评价，包含正常图和异常图背景。联合命中要求图像在 5 FP 工作点报警且某个缺陷区域有像素越过正常校准最大值阈值。联合命中仍使用逐臂像素阈值，明细同时给出正常图像素 FPR。像素指标取类×seed 等权均值。
- 从仓库根目录复现。 `FROZEN` points to the tracked `crop6_v1` evidence folder. `CROP6_ARCHIVE` is the complete TAI archive. `RGB_UNION` exposes all 12 class directories, `PROJECT` supplies the verified DINOv2 and AnomalyDINO sources and pretrained weights, and `PARITY` is the normal-only fixture bound by the execution receipt. 先创建 `RUN` 目录并选择可用 CUDA 卡。完整参数见三个入口的 `--help`。

```bash
manifest=research/course/visa12_v1/manifest.json
old_manifest="$FROZEN/assets/manifest.json"
python scripts/research/run_visa12_hifusion.py --frozen "$FROZEN" \
  --manifest "$manifest" --archive "$old_manifest" --project "$PROJECT" \
  --rgb "$RGB_UNION" --output "$RUN" --parity "$PARITY"
python scripts/research/evaluate_visa12_hifusion.py --cohort original --frozen "$FROZEN" \
  --manifest "$manifest" --archive-manifest "$old_manifest" --source "$CROP6_ARCHIVE" \
  --output "$ORIGINAL"
python scripts/research/evaluate_visa12_hifusion.py --cohort added --frozen "$FROZEN" \
  --manifest "$manifest" --archive-manifest "$old_manifest" --source "$RUN" \
  --rgb "$RGB_UNION" --output "$ADDED"
python scripts/research/summarize_visa12_hifusion.py --frozen "$FROZEN" \
  --manifest "$manifest" --archive-manifest "$old_manifest" --original "$ORIGINAL" \
  --added "$ADDED" --output "$SUMMARY"
```

新增六类中，macaroni1 和 pcb1 各 24 张测试图有历史试验暴露，其余 1,154 张历史暴露未确立。三 seed 是同批图像的重复检索。阈值条件下的配对区间以异常原图为单位按类重采样，保持三 seed 配对，不估计阈值重选或类别抽样的不确定性。范围是 VisA clean 和固定配方。独立复核核对了全部 108 个固定 FP 单元、600 张新增异常掩码、原六类 432 项定位数值及 pcb1/seed17 的独立原始热图重算。

### HiFusion 与 LoFusion 配对热图归因

新增六类的 Hi-only 报警多数有真实缺陷区的正分数贡献，原定位阈值压住了其中相当一部分。用全 VisA12 的 1,200 张异常图 × 3 个 reference seed 复算。固定原 5 FP 图像工作点，完整十二类 Hi-only／Lo-only 是 92／33 次图像×seed 判定，新增六类是 68／22 次。新增六类的 68 次对应 55 张图，其中 44 张只在一个 seed 出现，2 张在三个 seed 都出现。

| Hi-only 的图像分数归因 | 完整十二类（92 次） | 新增六类（68 次） |
|---|---:|---:|
| GT 内对图像报警余量有正贡献 | 69 | 52 |
| GT 内贡献为正且大于 GT 外 | 40 | 36 |
| 固定 Lo 图像读出与阈值，仅换 GT 内即可报警 | 43 | 33 |
| 固定 Lo 图像读出与阈值，仅换 GT 外即可报警 | 48 | 28 |
| GT 外扩 3 px 后，分别只换近缺陷区／该区外即可报警 | 47 / 36 | 35 / 16 |

归因量是 Hi 和 Lo 各自的图像分数距各自 5 FP 阈值的差值。分别交换 GT 内热图、GT 外热图、最后的 top1%/max 正常拟合、图像阈值，对全部 24 种交换顺序求平均。空间差异包含已冻结的融合分量 IQR 缩放。只换 GT 内和只换 GT 外是两个独立反事实，同一判定可以都成立。新增六类外扩后，近缺陷区外单独触发报警的案例从 28 降至 16，说明部分 GT 外贡献邻近缺陷。空间审计包含平滑及标注边界的影响，仍无法识别像素信号的物理来源。

| 像素阈值 | 新增六类 Hi-only 中至少命中一个 GT 区域 | 全图无像素过线 / 只有 GT 外过线 | Hi / Lo 联合区域命中率（宏平均） |
|---|---:|---:|---:|
| 原正常校准 rank49 | 33 / 68 | 34 / 1 | 28.17% / 28.19% |
| 同等测试正常像素 FPR，约 0.005% | 41 / 68 | 22 / 5 | 32.05% / 30.33% |

联合命中要求图像报警，且某个 8 连通缺陷区域至少一个像素过线。新增六类原阈值下的区域净差是 **+43（仅 Hi 报警）−29（仅 Lo 报警）+13（都报警）= +27**。其中 seed 29 净少 34 个区域，两臂都报警的图贡献 −30。对齐像素预算后净差变成 **+47−25+109 = +131**，三个 seed 的宏平均联合命中均领先。完整十二类的宏平均联合命中，原阈值为 46.63% / 46.11%，像素误报对齐后为 50.75% / 49.56%。

图像由 top1% 或 max 标准分数过线报警，像素则用原热图另过正常校准峰值阈值。pcb1/036.JPG（seed 17）是仅换 GT 内热图就能在 Lo 读出下报警的实例。两臂的最高点都在缺陷里，Hi 在对齐后的像素工作点仍没有命中这块缺陷。新增六类在固定像素预算下的优势支持进一步检查定位校准。这个工作点从测试正常像素回放得出，原正常校准下的联合命中仍基本持平。

[逐图归因原六类](evidence/visa12_hifusion_v1/support/original.json.gz) · [逐图归因新增六类](evidence/visa12_hifusion_v1/support/added.json.gz) · [逐类与逐 seed 汇总](evidence/visa12_hifusion_v1/support/summary.json) · [独立复核回执](evidence/visa12_hifusion_v1/support/receipt.json)。封存重放入口为 scripts/research/audit_visa12_hifusion_support.py，两组汇总入口为 scripts/research/summarize_visa12_hifusion_support.py，完整参数见各自的 --help。36 个类别×seed 单元的两臂均精确达到相同像素误报预算。仅 CPU 回放，零新前向和训练。

### 正常校准像素预算固定回放

**新增六类保留小幅平均区域命中优势。** Hi 相比 Lo，在旧等图像误报工作点多 0.85 pp。图像与像素阈值都仅用正常校准时，多 0.49 pp，三个 reference seed 中只有 seed 43 的宏命中率领先。

全 VisA12 clean，K4，seed 17／29／43。每类只用原封存的 50 张 threshold-normal 热图，各方法各 seed 把最高 501 个像素留在阈值上方（10,035,200 像素里的约 0.005%）。取第 501 与 502 大像素分数的 float64 中点，严格大于算命中。72 个类别×seed×方法单元全都恰好达到预算。阈值文件在读测试掩码前封存并做哈希核对，测试时逐单元沿用原阈值。历史 50 张 fit-normal 拟合、融合权重和图像分数保持原值。区域采用 448×448 标注的 8 连通区域，超过阈值任一像素即命中。下表为类别×seed 等权平均，最后一列为累计配对区域命中差。

| 范围 | 图像报警条件 | Hi 区域命中 | Lo 区域命中 | Hi−Lo 净区域数 |
|---|---|---:|---:|---:|
| 新增六类 | 所有异常图 | 39.26% | 38.89% | +32 |
| 新增六类 | 上轮固定每类每 seed 5 个图像 FP | 36.02% | 35.17% | +58 |
| 新增六类 | 原正常校准 rank49 图像阈值 | 36.74% | 36.25% | +43 |
| 完整十二类 | 所有异常图 | 56.47% | 55.11% | +176 |
| 完整十二类 | 上轮固定每类每 seed 5 个图像 FP | 54.54% | 53.00% | +197 |
| 完整十二类 | 原正常校准 rank49 图像阈值 | 53.65% | 52.74% | +150 |

新增六类共 7,224 个区域×seed 实例。在固定 5 个图像 FP 时，Hi 多命中 184 个、Lo 多命中 126 个。三 seed 的宏差值为 +0.89／+0.14／+1.52 pp，18 个类别×seed 单元中 10 胜、1 平、7 负。原来 68 次 Hi-only 报警中，45 次命中至少一个缺陷区域，这一数字在原像素 rank49 下是 33 次。此前直接对齐测试正常像素误报的回放是 +1.71 pp，这次正常校准的锁阈值约保留一半宏差值。

图像阈值也只用正常校准时，新增六类三 seed 的宏差值为 −0.17／−0.71／+2.35 pp，Hi / Lo 累计图像检出 1193／1182 次，图像误报 110／107 次。Hi 优势主要由 pcb1、pcb4 等贡献，pcb2 三个 seed 的联合区域命中都低于 Lo。

**像素预算从校准到测试发生漂移。** 新增六类测试正常像素的累计 FPR 为 Hi **0.01050%**、Lo **0.01221%**（38,055／44,245 个误报像素，分母 362,471,424 个像素×seed）。分别约为校准预算的 2.1／2.4 倍。Hi 的平均区域命中略强、实际正常像素误报略少，但三 seed 复用同一批测试图，类别与种子之间差值不稳定。

[新增六类封存阈值](evidence/visa12_hifusion_v1/calibrated_pixels/added/thresholds.json) · [原六类封存阈值](evidence/visa12_hifusion_v1/calibrated_pixels/original/thresholds.json) · [逐类逐 seed 汇总](evidence/visa12_hifusion_v1/calibrated_pixels/summary.json) · [复现回执](evidence/visa12_hifusion_v1/calibrated_pixels/receipt.json)。复用全部封存热图，仅 CPU 回放，零模型前向和训练。复现先用 scripts/research/evaluate_visa12_calibrated_pixels.py 的 calibrate 阶段输出阈值，再用 test 阶段产生逐图计数。scripts/research/summarize_visa12_calibrated_pixels.py 聚合两组结果。

### 像素误报漂移与 seed 43 类别贡献

**测试像素误报的增量主要发生在已经出现越阈像素的正常图上。** 对 600 张封存正常校准图和 962 张测试正常图逐图重放原阈值，每张图在 3 个 seed 各有一个结果。“有误报”指至少 1 个像素过线。

| 范围 | 方法 | 图像×seed 有误报比例，校准 → 测试 | 有误报时平均像素数，校准 → 测试 | 测试像素 FPR / 校准 |
|---|---|---:|---:|---:|
| 新增六类 | HiFusion | 10.89% → 11.79% | 92 → 179 | 2.10× |
| 新增六类 | LoFusion | 10.22% → 13.73% | 98 → 178 | 2.45× |
| 完整十二类 | HiFusion | 10.50% → 11.43% | 95 → 195 | 2.23× |
| 完整十二类 | LoFusion | 10.17% → 12.86% | 99 → 190 | 2.43× |

FPR 等于“有误报比例 × 有误报时的平均像素比例”。按两个替换顺序平均分解，新增六类 Hi／Lo 的 FPR 增量中 89%／66% 来自每次越阈时标出的像素更多；完整十二类为 89%／73%。这是描述性分解。全十二类中位数的峰值相对阈值只从 Hi 0.760→0.766、Lo 0.765→0.768，top1% 均值的中位数变化更小。

- 新增六类 602 张测试正常图中，Hi 的 479 张、Lo 的 465 张在三个 seed 都没有越阈像素。各方法最高的 10 张图累计贡献了 44.2%／40.3% 的误报像素。macaroni2 单类贡献了 45.0%／43.6%。两种方法最大单图都是 macaroni2/0569.JPG，合计 2,875／2,671 个误报像素×seed。
- 在校准和测试正常图中分别去掉最高的约 5% 原图，按同一原图三个 seed 的总误报像素数排序，新增六类保留部分的测试／校准 FPR 比仍为 1.43×／2.36×。完整十二类为 1.49×／2.23×。逐类别分别裁剪再宏平均也保留差距。增量呈上尾主导；即使去掉最极端的一小批图，剩余过线图仍贡献了更多误报。这个裁剪是事后诊断。
- 这些热图说明了误报增量出现在哪一段分布。其数据成因仍未验证，50 张正常校准图对罕见热点的覆盖程度也有待单独检验。

**seed 43 的收益主要集中在三个类别。** 新增六类在图像与像素阈值都只用正常图校准时，Hi 净多命中 57 个区域，六类宏平均 +2.35 pp。

| 类别 | Hi / Lo 联合区域命中数 | Hi−Lo |
|---|---:|---:|
| pcb4 | 55 / 27 | +28 |
| pcb1 | 122 / 108 | +14 |
| macaroni2 | 229 / 217 | +12 |
| macaroni1 | 395 / 391 | +4 |
| pcb3 | 87 / 84 | +3 |
| pcb2 | 106 / 110 | −4 |

pcb4 的 +28 来自 21 张净改善图，单图最大 +6。去掉 pcb4 后，仍为 +29 个区域、+1.60 pp。一起去掉 pcb4、pcb1、macaroni2 后，只剩 +3 个区域、+0.11 pp。全十二类 seed 43 净增 +100，原六类贡献 +43，其中 pipe_fryum 贡献 +31。所有区域数均是同一固定工作点下的配对描述。

[逐图正常热图回放](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/added.json.gz) · [完整汇总](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/summary.json) · [核验回执](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/receipt.json)。复现入口为 scripts/research/audit_visa12_normal_pixel_drift.py 和 scripts/research/summarize_visa12_normal_pixel_drift.py。零新增推理或训练。

#### Macaroni2 正常图热点叠图

在同一张 448×448 RGB 上叠加两臂三个 seed 的封存热图。白框表示超过上一轮各臂的正常校准像素阈值，十字是峰值。用分数／阈值作为各面板共同的颜色尺度。按两臂三个 seed 的误报像素总和预选前五张测试正常图，覆盖本类全部误报像素的 51.84%；另预选全六臂都活跃且总误报最小的图、最小非零图和编号最前的全零图。

| 比较 | 全 100 张正常图，双方非空的比较数 / IoU 中位数 | 误报最多五张，双方非空的比较数 / IoU 中位数 |
|---|---:|---:|
| 同一 seed，Hi 对 Lo | 61/300 · 0.706 | 14/15 · 0.745 |
| Hi 跨 seed | 42/300 · 0.336 | 13/15 · 0.565 |
| Lo 跨 seed | 48/300 · 0.357 | 13/15 · 0.565 |

- **0569** 六张图都沿左下通心粉左侧轮廓过线，共有 451 个像素在六张图中同时越阈。**0187** 六张图都落在左上通心粉尖端旁一处浅色点附近，共有 418 个像素同时越阈。
- **0394** 的高响应沿绿色垫面上的细斜线，seed 17/29 两臂都过线，seed 43 两臂均低于阈值。**0286** 两臂从下方两块通心粉之间的暗区，转到附近左侧通心粉尖端。**0159** 有多处过线，Hi 峰值一直在左下开口附近，Lo 峰值会在候选位置之间变化。
- **0178** 的 6 张图都在左上通心粉内部同一个小斑点附近越阈，各图仅 89–132 像素。**0621** 只有 Lo seed 43 有 6 个像素过线。**0011** 六张均未过线，较高响应仍可落在通心粉边缘附近。

同一个 seed 下两臂多半共享热点。更换 reference seed 时，部分位置持续，其他热点会缩小、换位置或消失。低误报对照说明同一位置反复变亮也可以只产生很小的过线区域。图像可判定热点贴合哪些结构，斜线和浅色点的来源未验证。

[全量重叠与逐图计数](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/macaroni2_hotspots.json.gz) · [独立复核回执](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/macaroni2_hotspots_receipt.json)。叠图留在本地，复现入口为 scripts/research/audit_macaroni2_hotspots.py。零新前向、零训练。

#### 正常校准图的高响应覆盖

沿用 VisA12 clean、K4、seed 17/29/43、两臂的封存像素阈值。对 600 张 threshold-calibration 正常图与 962 张测试正常图，逐类别、seed、方法比较过线面积与热图峰值。严格事件要求同一张测试正常图在同一个 seed 同时满足四项：Hi、Lo 的过线面积与峰值各自严格超过其 50 张校准图最大值。持续性按同一原图 ID 检查。这里的峰值除以所在单元的固定阈值，只为便于读表。

**macaroni2 的校准图已包含类似通心粉弯边、尖端、阴影和绿色垫面细线。观测到的缺口是响应强度和面积。** 校准图 0269、0578 已在边缘或开口旁过线，0212、0361、0644 的 RGB 中可见类似细斜线。它们各自全图六张热图合计只有 0、46、0 个过线像素，46 个像素的位置未单独归因。逐图形态对照是定性检查，未标注结构类别或像素边界。校准最高误报图 0269 的六张热图合计 610 个误报像素，测试最高的 0569 合计 5,546 个，约 9.1×。六个方法×seed 单元各自的校准面积最大值为 104–203 像素，测试最大值为 644–1,157 像素；对应峰值最大值的范围是阈值的 1.064–1.127× 和 1.544–1.634×。各单元的最大值可来自不同图片。

| 类别 | 严格事件同一图至少 2 seed | 严格事件同一图全 3 seed | 校准 / 测试最大单图误报像素×seed×方法 |
|---|---:|---:|---:|
| macaroni2 | 8 | 3 | 610 / 5,546 |
| chewinggum | 2 | 1 | 1,235 / 6,704 |
| pcb1 | 2 | 1 | 1,079 / 4,769 |
| macaroni1 | 2 | 0 | 1,077 / 4,052 |
| pcb2 | 2 | 0 | 1,084 / 1,757 |
| candle | 1 | 0 | 463 / 3,524 |

其余六类在至少 2 seed 的严格判据下均为 0。面积单独看时，candle 有 4 张图三个 seed 都高于两臂各自校准最大面积，峰值条件未同时达到。chewinggum/342 的稳定过线区域在糖片表面，pcb1/0920 则落在板左侧灰底上的深色痕迹。其他类复现的是校准响应尾部的缺口，叠图中的结构各异。

将各类测试正常池均匀抽到 50 张且保持原校准集合不动，保留至少一张已观察到的三 seed 严格事件图的精确概率为 macaroni2 87.9%、chewinggum 100%（原本 50 张）、pcb1 50.0%。这是测试样本量敏感性检查，校准重新抽样后的泛化未验证。响应差异本身无法区分校准样本量、采集差异、结构强度和样本空间配置。

[十二类明细](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/calibration_coverage.json) · [独立复核回执](evidence/visa12_hifusion_v1/calibrated_pixels/normal_drift/calibration_coverage_receipt.json)。叠图留在本地。复现入口为 scripts/research/audit_visa12_calibration_coverage.py 与 scripts/research/render_visa12_calibration_coverage.py。零新推理、零训练。

## 1. 先理解结果与局限

原六类 `candle/capsules/cashew/chewinggum/fryum/pipe_fryum`，K=4、seed=17/29/43，clean、dim_070、bright_130、shift_12_m8。每类50 normal-fit和50 normal-threshold另计，不能宣传为仅使用4张正常图。960张不同测试图反复用于各条件/seed，重复判断不是独立样本；这些图已用于方法开发，不能重标为独立确认集。

| 阶段 | 已核验内容 | 结论边界 / 冻结附件 |
|---|---|---|
| 参考支持 R2、共同偏移 Q | CPU 有限筛选，未达到停止门槛要求 | 不复活失败方案；[历史总览](evidence/README.md)、[筛选结果](evidence/screen_v1/summary.json)、[文献阅读记录](evidence/literature_review.md) |
| 两类裁块 pilot | 局部检出/定位收益，低细节裁块也有收益 | 不能据两类外推；[pilot](evidence/crop_v1/README.md) |
| 六类×三seed×四条件 | AD_P→HiFusion：Recall79.319→87.389%，FPR5.972→9.611%，AUROC95.444→97.045%；同读出whole的PixelAP48.100→53.215、AUPRO@.05 80.496→84.873 | 原版联合门槛仅25/72通过，NO_GO；光照/位移误报不稳定；[完整结果](evidence/crop6_v1/README.md) |
| 相同误报率比较 | 5%确定性FPR上限：AD82.542→HF87.764%召回，实际FPR4.019→3.648%；53胜10平9负，capsules位移−20.33pp | 使用测试标签的ROC诊断，不能部署该阈值。LoFusion87.861%略高于HF，不能声称高频细节是检出提升原因；[完整分析](evidence/crop6_fpr_analysis_v1/README.md) |
| 位移机制诊断 | capsules既有排序退化又有边界热点；chewinggum更多是正常分数漂移和物体支持区域热点 | 因果未完全隔离；[诊断](evidence/crop6_shift_diagnosis_v1/README.md) |
| 原图/热图及全图配准 | capsules稳定新增FP的9次判断中8次峰值在外14px、7次在反射条带；chewinggum正常峰值不在画布外14px。20个seed17稳定新增FP全部由top1%而非max主导 | 删除max不是充分修复。统一median正常模板+全图phase correlation未过≤1px/≤5%回退门槛；[CPU预检](evidence/crop6_shift_cpu_preflight_v1/README.md) |
| 边界whole接管 / 正常前景定位 | capsules图像级正向信号；chewinggum质心相对位移几何稳定 | 两类均有边缘定位损失；[原交接完整结果](evidence/crop6_boundary_foreground_v1/README.md) |

相同FPR诊断不能掩盖部署困难：仅用clean正常阈值50图，把HF的alpha从5%降到2%，相对原AD的召回增益只剩1.319pp；位移FPR仍9.056%，高于AD的6.278%。更严格阈值会吃掉召回，不是已经解决误报。

### 原交接两类结果：必须保留强 whole 对照

均为三seed均值，位移条件。新方法正常校准后固定阈值；没有按测试标签选边界宽度。

| 类别 / 指标 | HiFusion | 新边界接管 | whole同读出 |
|---|---:|---:|---:|
| capsules Recall (%) | 87.33 | 83.67 | 81.67 |
| capsules FPR (%) | 16.67 | 3.33 | 5.00 |
| chewinggum Recall (%) | 99.33 | 95.67 | 95.33 |
| chewinggum FPR (%) | 64.67 | 12.00 | 9.33 |

capsules相对AD_P保留约63.3%的原召回增益；但三seed召回92/91/68%，seed差异仍在；reference和正常校准操作点的作用尚未因果分离。边缘GT像素召回8.14→5.39%，any-hit33.33→29.17%；`Anomaly/062.JPG` seed17位移时，图像仍检出但边缘GT从命中变成零命中。**没有直接清零边界不等于边缘缺陷被保护。**

chewinggum正常25-fit/25内部validation质心等变误差p95=0.206px、max=0.380px、拒绝0%，只是几何准入。边界接管未明显优于whole，边缘像素召回82.95→76.63%、any-hit93.86→89.04%。clean拟合的对比度拒绝规则在dim测试150/150图全部回退whole；该条件的“edge”队列因此变成整图，不能与其他条件的前景边界队列直接比较。

接管公式 `M=(1−0.5g)W/IQR_W+0.5gH/IQR_H`。capsules的g在画布外14px为0、14–28px过渡、内部为1；chewinggum在估计前景边界两侧采用同一宽度。新图处处至少保留0.5倍标准化whole，但whole本身也会漏检。原交接仅诊断边缘像素Recall/any-hit，未重跑完整PixelAP/AUPRO；后续server-v2已补齐capsules五臂完整定位评价，见下节结果。

## 2. 原交接资产与重建依据（保留追溯）

原交接决定：**停止大热图迁移，B先在自己的本机分析并按需重建缓存。** 最新服务器授权与实际运行另见server-v2，不再以本机CUDA缺项阻止本轮执行。 服务器已有原图可作为下载来源；“服务器已存在”不等于B本机已有，B须检查自己的本地数据路径和哈希。 本研究的六类是原课程六类，不是新增六类。约30GB的大头为模型产出的W/H/L热图，下载官方VisA只含数据，不会包含这些热图。

kgliangserver在本机的SSH别名为`kliang-server`，用户已确认B也以`kgliang033`登录。现有原图根目录：

```text
/data/disk1/home/kgliang033/projects/aiaa3201/data/visa_course/raw
```

本次已逐文件核验：研究所需**1,631张RGB全部与冻结assets_inventory的SHA256一致**，无需重新下载。原VisA归档也已存在于`/data/disk1/home/kgliang033/projects/aiaa3201/data/downloads/VisA_20220922.tar`。新增六类baseline使用自己的独立data/visa12目录；不要移动、重写它的文件。

停止前的副本保存在：

```text
/data/disk1/home/kgliang033/shared/aiaa3201/p3_crop_handoff_20261023/
```

[私有源清单](private_assets_manifest.json)是TAI原始完整34.65GB的身份清单，**不代表目标已收齐**。[停止与复用核验回执](private_transfer_receipt.json)列出2,664个已校验文件、6.82GB有效内容、缺项与4个中断文件。已完整验证的rawmaps仅`candle_s17`、`capsules_s17`、`capsules_s29`；其余不能凭文件存在复用。中断文件原样保留，不覆盖为“完成”，本轮未删除。

已有可用内容还包括六类assets（RGB、正常缓存、权重等）、GT/索引，以及完整的两类热点诊断包`p3_shift_cpu_preflight_20261023/bundle.tar.gz`（534原图、48组seed17切片，约156MB，SHA256 `3fcf120a07c38950965f080be99017870996ab2a07ef51a44441a6b3a8100f03`）。B优先下载这个小包到自己的电脑看案例并做正常前景CPU检查；重建时按manifest补齐所需两类原图、权重、clean baseline和索引，不下载30GB全部地图。服务器只作已有资料来源，计算默认放B本机。

TAI原件保留；全部分数、协议、源码与审计在Git中。**shift PCA keep原实验未保存**，不能从旧地图反推精确keep；移动输入crop的新方法成绩也不存在。

### B的一次缓存重建范围

用户最新允许B在自己的本机跑一次既有方法，以计算替代慢传输；这项授权只用于重建缓存。先记录本机OS、Python/PyTorch版本、GPU型号/显存、CUDA可用性、RAM与磁盘，再做CPU接入和依赖/权重/正常样本parity。确认本机资源无冲突后，优先`capsules/chewinggum`、K4、seed17/29/43、原四条件。已验真的完整组可复用；缺项放**新独立运行目录**，不在中断文件或冻结输出上继续写。其他四类按后续分析需要处理，暂不自动跑全六类，更不扩十二类新方法。

历史A6000六类累计36.52卡分钟（含worker CPU/I/O/审计，非纯CUDA时间）；chewinggum类阶段约293秒，capsules原阶段约317秒但含恢复历史。两类重建可先按**10–20卡分钟的粗估**准备，接入、冷启动、parity、哈希、CPU评价及等待另计；不是B本机实测承诺，不能把这个时间直接套到笔记本或其他GPU。历史峰值allocated约1.64GB，实际进程约2.1GB也不是新机器显存保证。B先用正常小样本benchmark复核预计时长与内存，再执行有限重建。

旧`evidence/crop6_v1/run.py`是六类冻结producer，含18组/13,320条记录及旧pilot原始地图的强校验，**不能直接照搬为两类runner或删断言强行跑过**。B应在新版本中适配两类矩阵、本机路径和资源检查，记录diff与新源码SHA；保持DINOv2 ViT-S/14权重SHA、原manifest的K/fit/threshold/test IDs、参考抽样、448几何、W/Hi/Lo、四扰动和读出规则。共有查询只编码一次供三个seed匹配，避免把成本扩大三倍。

原producer使用`.cuda()`等CUDA接口，本次未验证CPU/MPS推理兼容性。若B没有可用CUDA GPU，先完成本机CPU分析与数据准备，明确报告推理适配缺项和测速；不能声称原脚本可原样在Mac运行，也不自动切回共享服务器开任务。B本机有可用设备且parity通过后即可执行此次有限重建，不需要等待无资源关联的服务器baseline结束。

用Git中旧逐图scores和已校验地图作为parity锚，先在正常图验证，再冻结新分数；比较score误差、阈值决策、逐类/seed指标及源身份。重算地图可能因运行库不同不逐字节相同，**不能写回旧哈希**；超出事先声明的容差就停止调查，不用测试异常调参消除差异。参考旧parity门槛与回执，明确任何新门槛依据。这是复现，不是新独立确认，也不是新方法效果。

## 3. 无 GPU 复现：先校验，再在临时副本运行

[handoff.py](handoff.py)仅使用标准库校验/准备，不启动模型。`evidence/`不可直接执行会写输出的历史脚本；它们有固定路径和结果哈希。prepare复制到新的ignored cache，允许在副本重放，不改原件。新路径已存在时拒绝覆盖。

基础依赖：Python3、NumPy、SciPy、Pillow；独立指标审计另需scikit-learn，几何绘图另需matplotlib；冻结crop几何模块使用OpenCV。使用独立环境，别修改正在跑baseline的环境。结果原运行版本见各回执，新环境复算须披露版本差异。

```sh
python3 research/outputs/p3_crop_boundary_v1/handoff.py verify
python3 research/outputs/p3_crop_boundary_v1/handoff.py prepare --workspace cache/crop_replay_b
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_replay_b/crop6_boundary_foreground_v1/audit.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_replay_b/crop6_fpr_analysis_v1/analyze.py --self-test
# 完整等FPR/normal-only/配对bootstrap分析：只读取Git中的compact scores。
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_replay_b/crop6_fpr_analysis_v1/analyze.py
```

本次从交付副本重放：边界指标审计7,728项、FPR合成/显式bootstrap检查1,260项通过；完整FPR分析的15份结果与原件逐字节一致。目标服务器正常前景复算450行分类/拒绝结果一致，最大数值差5.69e-14（依赖版本不同）。完整等FPR原轮另有独立16,390数值核验。详见[发布验证](publication_validation.json)。

以下是**已有kgliangserver副本的原路径复现示例**，用于理解资产布局，不是要求B在服务器运行。B默认在自己的电脑执行：先下载所需资产，保留`p3_native_crop6_v1_20261023/assets/rgb`及`p3_shift_cpu_preflight_20261023`布局，将`ASSETS`换成本机绝对路径。`available`只适用于完整取得停止回执中所有已验证文件的副本；若只下载小诊断包，按包SHA及其中export_receipt核验即可，不必补齐6.82GB副本。

```sh
ASSETS=/data/disk1/home/kgliang033/shared/aiaa3201/p3_crop_handoff_20261023
python3 research/outputs/p3_crop_boundary_v1/handoff.py verify-assets --assets-root "$ASSETS" --profile available
python3 research/outputs/p3_crop_boundary_v1/handoff.py prepare --workspace cache/crop_maps_b --assets-root "$ASSETS"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_maps_b/crop6_boundary_foreground_v1/chewinggum.py
# 两类完整地图尚未收齐：先只运行上面的正常前景几何检查。
# 地图重建及新receipt/parity完成后，B在自己的新版本中接入地图CPU脚本。
```

prepare仅在副本中替换两份地图CPU脚本的输入/输出Path常量，记录原/新代码SHA，不改变算法；新回执属于重放，不能覆盖原冻结回执。原图与切片用只读用途的符号链接接入，勿修改链接目标；prepare不保证完整地图可用，须先查看停止回执。原脚本的GPU producer仍保留以追溯，但**上述CPU命令不调用它们；一次缓存重建按§2独立适配，不直接运行历史run.py**。旧reference/screen执行脚本也依赖当时缓存，本交接不声称重新完成其encoder/特征生成。

## 4. B 的研究工作包、各版本结果与停止条件

原交接指定B在本机继续CPU探索及一次缓存重建；后续授权已改为独立服务器执行，具体版本见本节末。A复核方法、证据和预算并串行集成。既有十二类baseline的独立运行保持，不切其分支、不修改源码/输出、不重启该任务或争用其GPU。新增授权仅为§2的一次既有缓存重建；其他探索先CPU。MVTec AD 2仍只做接入准备。

1. **先复核可交接性。** 读AGENTS、TASKPLAN、本入口；校验Git附件、已有原图和已完成缓存，重放7,728项指标审计及FPR分析；缺少地图时按§2一次重建，不重启慢速全量迁移。把环境版本、数据身份、失败例062和未保存keep写入复核结果。
2. **capsules：研究检测读出与定位地图的关系。** 可先基于冻结图比较新检测分数+原定位地图，但必须同时统计端到端定位：image漏检后地图是否被隐藏、缺陷区域/边缘的召回、false-positive pixel负担。不能用“旧图未改”宣布定位保住；不能扫14/28宽度或根据异常GT选择权重。先写正常样本规则与可证伪门槛，再计算新结果。
3. **chewinggum：保留正常前景几何模块，重新审查质量门槛的光照稳定性。** 仅用normal-fit和预定光照/位移变换设计相对/归一化质量统计及正常内部验证（已有样本仍属development）；不在已见异常上追分。验证绝对位置和相对等变性区别、目标未被裁掉、缺陷暗区不会被mask删除。当前边界whole接管不晋级。
4. **真正的前景坐标裁块是待验证假设。** CPU先检查crop坐标、有效覆盖、正常参考/查询的对称处理、fallback与预算。平移已有热图不能模拟重新裁图再编码。需要新特征时，提交冻结协议、同条件whole/Hi/Lo对照、估算GPU小时和停止条件，等待用户新授权。
5. **固定共同报告口径。** clean/亮/暗/位移逐类逐seed；image AUROC/AP、Recall/FPR；PixelAP/AUPRO、边缘缺陷及端到端召回；正常校准阈值和预算、耗时、失败/回退率。新增像素方案要补完整定位评价，不能只报误报下降。保留强whole与低细节Lo对照，并按原图ID做配对分析。

### 下一步先交付这两个实验，不并行铺开更多方向

| 顺序 | 具体实验与对照 | 本轮需要回答的问题 / 交付 |
|---|---|---|
| B1：capsules检测与定位分开 | 固定比较原HiFusion、原边界接管、边界接管检测分数+原HiFusion定位图，保留whole/Lo。检测规则与像素阈值分别只用正常fit/threshold确定；计算新结果前冻结版本 | 能否保留误报下降，同时恢复边缘像素/区域召回？同时报未门控定位与image判正常后不输出地图的端到端定位，逐seed/条件列出FP/FN和062失败例；不得把“原地图未改”当通过证据 |
| B2：chewinggum前景质量的光照稳定性 | 保留当前Otsu/质心模块，先仅用正常fit和预定亮/暗/位移测试相对或归一化对比度质量规则；固定fit/内部validation分工，以原绝对对比度拒绝规则作对照 | 能否避免变暗时全部回退，而不引入错误前景/裁掉目标？交付等变误差p95/max、拒绝率、目标覆盖和失败图，沿用≤1px/≤5%的几何门槛；几何通过也不能称检测成功 |

先完成B1/B2的正常规则与CPU复核，再决定是否值得提议“按前景位置重新裁原图”的下一版。那一版要真正重新编码，属于新方法实验，不能混入此次旧缓存重建授权。上述是原交接计算前的计划；B1/B2实际结果见本节后续两个版本。原异常测试集只用于冻结后的开发评价，不用来扫参或选择阈值。

若误报下降主要来自退回whole、召回/边缘定位损失、seed不稳定或低细节对照已解释收益，就如实保留负结果，不改原门槛。旧六类继续作为development；任何“未见确认”先核对样本历史与十二类共同协议。现阶段不重启DPM/RHPM/RDR，不自动扩十二类P3或AD2正式评价。

### B 本机接手：复核与固定执行顺序

本机接手起点为 `e0635e6`。 [CPU重放回执](member_b/cpu_audit.json)（CBB-CPU-001，OUR_EXPERIMENT / VERIFIED）核对369份冻结文件；7,728项边界检查、1,260项FPR自检通过，17份输出逐字节一致。这只独立重放compact分数/派生计数，不冒充原始地图或GT重算。

[环境与小包核验](member_b/local_environment_assets.json)（CBB-LOCAL-001，OUR_EXPERIMENT / VERIFIED）记录Apple M5、32GiB统一内存、约512GiB可用磁盘、Python3.11.9、PyTorch2.13及完整CPU依赖版本。MPS可用，CUDA编译/runtime及nvcc均缺失；原CUDA producer尚不能在本机执行。约156MB小包SHA与交接一致，其中534张RGB及6份附件均通过内容哈希，RGB全部可解码；这不是收到完整三seed热图。权重和官方model source尚未下载到本机，不为无CUDA的阻塞任务先搬大资产。

按用户顺序先冻结[B1协议](member_b/b1_protocol.json)，执行capsules五臂逐seed/四条件的compact图像指标和可得的独立/端到端边缘计数；完整PixelAP/AUPRO、Lo像素及FP pixel负担缺地图时明确BLOCKED。再执行[B2协议](member_b/b2_protocol.json)：保留原Otsu/质心，25 clean正常拟合、25内部validation，单一候选为contrast/(gray P95−P05)，质量下限仍为0.8×fit最小值；area/touch规则保持。验证原四条件并作预定3亮度×9位移正常stress，不扫描参数。每cell同时报误差、拒绝和目标覆盖代理；覆盖代理来自平移后的clean估计前景，未经产品GT证实，几何通过不等于检测有效。

[两类重建协议](member_b/rebuild_protocol.json)与[实际预检](member_b/rebuild_preflight.json)（CBB-REBUILD-PREFLIGHT-001，OUR_EXPERIMENT / BLOCKED）核算：534张原图、1,440个query-condition共享三seed、4,320条输出记录、14,692次image forward（含4次正常feature probe）；W/H/L约9.69GiB，normal parity副本另约1.35GiB，输出至少预留16GiB。737份必要资产已核535份，缺202份约109.24MB（权重、198份官方源码、两类clean baseline与parity.npz）。[静态适配核验](member_b/rebuild_static_audit.json)保留旧数值函数与校验身份，用新的两类矩阵和全部200正常图/6组旧分数阈值parity替代旧六类CLI依赖；13项CPU安全/身份测试通过，GPU路径仍NOT_GPU_VALIDATED。正常parity未运行，不声称地图等价。本机时间无法给出有效CUDA预算；历史A6000的10–20卡分钟仅作设备不同的先验。

**冻结后B1结果。** [逐cell图像表](member_b/b1_results/image_metrics.csv)、[独立/端到端计数](member_b/b1_results/localization_counts.csv)、[062](member_b/b1_results/case_062.csv)与[验收](member_b/b1_results/acceptance.json)保存三seed四条件全表（CBB-B1-RESULT-001，OUR_EXPERIMENT / VERIFIED，仅compact范围）。以下为位移三seed均值，百分数；端到端指标包含判正常后不输出地图的漏检：

| capsules arm | Recall | FPR | 端到端边缘像素Recall | 端到端边缘any-hit |
|---|---:|---:|---:|---:|
| HiFusion | 87.33 | 16.67 | 8.14 | 33.33 |
| BoundaryWhole | 83.67 | 3.33 | 5.39 | 29.17 |
| BoundaryDetect_HiMap | 83.67 | 3.33 | 8.14 | 33.33 |
| whole同读出 | 81.67 | 5.00 | 1.98 | 12.50 |
| LoFusion | 87.00 | 6.67 | BLOCKED | BLOCKED |

混合方案在这12个cell的端到端边缘计数与HF相同，062 seed17位移保留2个edge TP，原Boundary为0；这由实际计数核对，不能推广为任何image gate都不损定位。检测仍继承Boundary：位移Recall为92/91/68%；7/12cell召回低于whole或Lo，seed17 bright的FPR由HF的1.67%升至3.33%。预设门槛NO_GO。完整PixelAP/AUPRO、connected-region、normal/background FP pixel负担和Lo像素缺三seed完整地图，均BLOCKED；没有用小包切片冒充全集。[独立审计](member_b/b1_results/independent_audit.json)1,280项通过，最大误差2.22e-16。

**冻结后B2结果。** [逐seed/27cell表](member_b/b2_results/geometry_by_seed_cell.csv)、[回执](member_b/b2_results/receipt.json)、[失败图](member_b/b2_results/normal_failure_cases.png)记录50张正常图产生的1,350个变换观察，三seed只重复相同几何，不能把8,100行当独立样本（CBB-B2-001，OUR_EXPERIMENT / VERIFIED，正常几何范围）。25fit+25validation与12个独立reference合计62张正常图，threshold/test未使用。

| chewinggum validation条件 | 原规则拒绝率 | 归一化拒绝率 | 两规则共同质心误差p95 / max (px) | 14px扩张框的最小coverage proxy |
|---|---:|---:|---:|---:|
| clean | 0% | 0% | 0 / 0 | 100% |
| dim_070 | 100% | 0% | 0.293 / 0.360 | 100% |
| bright_130 | 0% | 0% | 5.493 / 8.160 | 100% |
| shift_12_m8 | 0% | 0% | 0.165 / 0.276 | 100% |

归一化规则解除本轮dim全部回退，但bright及其9个stress cell仍超≤1px门槛，整体几何未通过；不改阈值重新追分。coverage proxy仅是可见的平移clean Otsu support，不能证明真实产品完整覆盖；coverage高也不保证中心正确。最差图按冻结排序集中为Normal/401.JPG的bright变换。[独立复核与补充统计](member_b/b2_validation_review.json)对324cells作3,240检查，数值差0；[accepted-only/fallback表](member_b/b2_validation_accepted.csv)不把whole-only fallback赋成0中心误差，其值为NOT_DEFINED。原脚本对empty/all-foreground会中止而非逐行记reject，当前1,350条未触发，现有数值不受影响；若复用到新数据须先补完整invalid统计，不能删掉失败样本后称通过。没有检测有效性结论。

本机CPU复现（结果目录必须全新；示例路径不是覆盖命令）：

```sh
python3 scripts/crop_boundary_b/audit_handoff.py --help
python3 scripts/crop_boundary_b/evaluate_b1.py --freeze-commit 6c9f99d --out cache/b1_repeat --details-out cache/b1_repeat_details
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/crop_boundary_b/study_b2.py \
  --assets cache/crop_boundary_assets/diagnostic --out cache/b2_repeat --raw-out cache/b2_repeat_raw
python3 scripts/crop_boundary_b/rebuild_cache.py preflight --help
```

完整原始行和小包留ignored `cache/`，由回执记录SHA；不上传大地图或模型权重。B1已知门槛失败、B2仅dim改善而bright失败，均保持development身份。用户已复核这些负结果并授权服务器接续；下一版见下节，仍不把缓存复现混作移动crop重编码。

### 复核后 server-v2：先解释失败，再补证据

本节承接用户最新服务器执行授权，上文本机限制/阻塞描述保留其历史含义。新版本从`e7a80bc`独立接续；旧B1/B2协议、源码、结果和NO_GO不改写。普通研究说明仍在本入口，状态只维护TASKPLAN。

- **CBS2-B1-CODE-001 / CODE_OBSERVATION / VERIFIED：** `e7a80bc:scripts/crop_boundary_b/evaluate_b1.py:167–195`中Hybrid继承Boundary的检测分数/阈值，只换定位图，不能恢复image漏检。旧12cells边缘命中相等也不足以证明完整定位；必须补五臂独立及端到端PixelAP/AUPRO和正常FP负担。
- **CBS2-B2-CODE-001 / CODE_OBSERVATION / VERIFIED：** `e7a80bc:scripts/crop_boundary_b/study_b2.py:88–103`在质量判断前计算相同Otsu中心；normalized contrast只改变拒绝，无法改变bright中心偏差。原401.JPG在无位移bright已偏8.160px；coverage proxy=1仍不能证明中心正确或真实产品完整覆盖。
- **CBS2-B1-HYP-001 / OUR_HYPOTHESIS / UNVERIFIED：** 需要区分HF排序退化与Boundary正常尾部操作点代价。旧表Boundary位移AUROC仍为98.65/98.45/98.73%，但Recall为92/91/68%；不能仅凭seed阈值大小归因坏reference或坏calibration。固定[CPU诊断脚本](../../../scripts/crop_boundary_server_v2/diagnose_b1.py)只解释既有development分数，post-hoc等FPR统计不输出部署阈值、不翻案。
- **CBS2-REBUILD-CODE-001 / CODE_OBSERVATION / VERIFIED：** 旧B适配误接历史`run.py`的固定2e-4 clean-AD_P gate；最终六类producer实际使用`numerical_parity_audit.py`的raw误差/IQR传播证明，capsules_s29历史score误差约0.000509而raw仅1.85e-6、决策不变。13项静态测试未覆盖这条实际集成。server-v2接回固定哈希的最终审计，保留raw<2e-5、exact decision及与最终scores的2e-4校验，不根据新结果放宽。

[服务器实际预检](member_b/server_v2/preflight.json)（CBS2-REBUILD-PREFLIGHT-001 / OUR_EXPERIMENT / VERIFIED）已核737/737资产，PyTorch2.5.1+cu121、A6000实际可用，官方DINO/背景mask模块CPU import通过且未构建模型。初始禁用CUDA的探测与`opencv-python-headless`包名误报已单独辨明，没有安装或更改baseline环境。[重建协议](member_b/server_v2/rebuild_protocol.json)和[静态核验](member_b/server_v2/static_review.json)给出修复依据及19项测试。

[服务器CPU自诊断](member_b/server_v2/b1_diagnosis/receipt.json)（CBB-NEXT-B1-DIAG-001 / OUR_EXPERIMENT / VERIFIED）复算48cells；HF→Hybrid新增17个异常漏检判断（涉及12张独立图像；跨seed/扰动重复，不是17个独立新样本），这些判断在HF原像素阈值下本来全部0 TP。因此边缘计数持平可能掩盖image漏检，不能据此宣称完整定位守住；完整地图排序信息仍待评价。正常尾部ID仅对有逐图分数的HF/whole/Lo给出，不虚构Boundary校准ID。

执行顺序：先服务器实际import/737资产身份检查与固定CPU诊断；再在共同GPU锁内一次复现capsules/chewinggum、K4、三seed、原四条件。先全部200正常parity与4feature probes，benchmark估算总时长<1800秒后才编码test；预算14,692 image forwards、地图9.69GiB+正常副本1.35GiB，至少16GiB磁盘。历史A6000粗估10–20分钟不代替这次实测。新地图单独seal，不能写回旧SHA。[完整B1评价协议](member_b/server_v2/b1_full_protocol.json)额外保留原B1更严的score<1e-5、pixelτ<1e-6及原逐图GT/TP完全一致门禁，不因重建通过2e-4就声称可直接评价。

[B2冻结协议](member_b/server_v2/b2_protocol.json)只允许一个新正常候选：25 clean-fit原Otsu bright occupancy中位数决定固定quantile；其余448几何、component/centroid及正常quality规则保持。原25validation与12reference仍是已暴露development，分别记录光照误差、平移等变误差与总误差、invalid/reject、accepted-only及support proxy。逐27cells沿用p95≤1px、reject≤5%、coverage proxy≥99%；任何失败即NO_GO，不扫occupancy，不进入移动crop重编码。[正常反射支撑诊断](member_b/server_v2/support_protocol.json)另固定capsules原60张已暴露test-normal、三seed、clean/shift与四臂，只统计top2007响应落在实际反射源条带的比例及面积enrichment，以同位置clean对照；cutoff ties统一fractional inclusion，不按坐标拆分。它既不修改地图也不选阈值；patch context/平滑仍可能扩散响应，空间关联不能代替padding反事实因果实验。

关于它可能稳定光照支持区域的期待为 **CBS2-B2-HYP-001 / OUR_HYPOTHESIS / UNVERIFIED**，几何通过仍不等于检测有效。

### server-v2 实际结果、失败解释与下一方向

[缓存复现回执](member_b/server_v2/rebuild_results/rebuild_receipt.json)、[正常门禁](member_b/server_v2/rebuild_results/normal_parity_receipt.json)及[独立缓存审计](member_b/server_v2/cache_audit/receipt.json)（CBS2-CACHE-INDEPENDENT-AUDIT-001 / OUR_EXPERIMENT / VERIFIED）记录一次两类重建：737资产、6组、4,320条记录全认证，normal阶段600条seed-record分数/阈值误差0；最终最大score差4.36e-10、决策差0。capsules_s17/s29完整旧图分别仅1/2个W像素相差3.73e-9/7.45e-9，H/L逐数值一致；其余4组新地图SHA与Git中历史期望一致。服务器现存s43/chewinggum的旧文件有截断/缺失，未拿这些文件做数值比较，更未继续在其中写入。GPU任务总墙钟911.32秒（15.19分钟，含CPU/I/O，非纯kernel时间），峰值allocated 1.526GiB；未训练、未运行新crop编码。

[完整B1回执](member_b/server_v2/b1_full_results/receipt.json)、[像素表](member_b/server_v2/b1_full_results/pixel_metrics.csv)、[验收](member_b/server_v2/b1_full_results/acceptance.json)（CBS2-B1-FULL-001 / OUR_EXPERIMENT / VERIFIED）补齐五臂120个独立/端到端cell，原更严score/pixelτ及逐图GT/TP门禁全部通过。两套histogram的最大指标差1.51e-5，120cells均通过<.001资格；CPU墙钟198.58秒，进程峰值RSS约2.57GiB。位移三seed均值如下，AP/PRO为百分数，FP负担为每张正常图像素数；完整逐seed/四条件在链接表内。

| arm | 独立 PixelAP | 端到端 PixelAP | 独立 AUPRO@5% | 端到端 AUPRO@5% | 端到端正常FP像素/图 |
|---|---:|---:|---:|---:|---:|
| HiFusion | 40.27 | 40.00 | 87.06 | 73.24 | 36.19 |
| BoundaryWhole | 43.91 | 43.54 | 88.09 | 73.31 | 5.27 |
| BoundaryDetect_HiMap | 40.27 | 40.53 | 87.06 | 72.82 | 10.56 |
| whole同读出 | 38.77 | 38.15 | 81.83 | 68.35 | 6.63 |
| LoFusion | 43.32 | 42.75 | 86.17 | 71.73 | 10.27 |

**B1为什么不晋级。** Hybrid的误报负担下降是真实收益，不能说所有指标都差；但12/12cell的端到端PixelAP低于Lo，原7/12cell检测Recall代价保持。位移AUPRO@5%相对HF三seed变化为+4.83/−2.02/−4.07pp，seed43四条件还低于whole/Lo。先前17个新增FN虽在HF固定像素阈值下均为0TP，地图仍有阈值以下的排序信息；image gate隐藏地图会改变PRO。因而“旧图未改/edge TP相等”并不能证明端到端定位被保住。边界处理改善了部分排序与误报，但剩余正常校准操作点/参考库因素尚未因果拆分，不改门槛翻案。

[反射支撑诊断](member_b/server_v2/support_results/receipt.json)及[区域摘要](member_b/server_v2/support_results/region_summary.csv)（CBS2-SUPPORT-001 / OUR_EXPERIMENT / VERIFIED）只分析capsules 60张已暴露normal；HF三seed新增FP分别15/10/4次判断。新增FP群体的top2007中29.21/30.06/30.77%落在面积仅4.85%的反射源支撑（enrichment 6.02/6.19/6.34），约34%仍在真实源outer28，约35–36%在内部。Boundary剩余新增FP的seed17两例/seed43一例在反射支撑的top share均0。故反射支撑有关联，但不足以支持“删这条带即可解决”；context/PCA/平滑等机制仍属OUR_HYPOTHESIS / UNVERIFIED。历史20张跨seed稳定新增FP是capsules3张+chewinggum17张，本诊断不能推广到后者。大逐图区域/配对明细留服务器，由receipt固定SHA。

[新B2结果](member_b/server_v2/b2_results/receipt.json)、[逐seed/cell表](member_b/server_v2/b2_results/geometry_by_seed_cell.csv)、[独立审计](member_b/server_v2/b2_independent_audit.json)（CBB-SERVER-B2-001 / OUR_EXPERIMENT / VERIFIED）显示：25clean-fit冻结occupancy=0.1982770647，27个validation cells均通过原门槛，三seed仅重复同一几何。50正常图共1,350个变换、三臂4,050行；25fit+25validation+12reference仍是62张已暴露development。旧450逐图/324汇总parity通过，独立284,852项检查最大数值差7.28e-12；CPU479.56秒、峰值RSS185.6MiB。

| validation条件 | 原Otsu+normalized p95 / max(px) | 固定occupancy p95 / max(px) | 新拒绝率 | 最小padded coverage proxy |
|---|---:|---:|---:|---:|
| clean | 0 / 0 | 0 / 0 | 0% | 100% |
| dim_070 | 0.293 / 0.360 | 0.0106 / 0.0148 | 0% | 100% |
| bright_130 | 5.493 / 8.160 | 0.451 / 0.470 | 0% | 100% |
| shift_12_m8 | 0.165 / 0.276 | 0.0228 / 0.0340 | 0% | 100% |

全部27cells最差p95=0.456px、最大误差0.481px；最差平移误差p95=0.0288px。[worst-case图](member_b/server_v2/b2_results/normal_failure_cases.png)按固定排序保留，即使本轮没有超门槛也不改名删除。结果支持“改变前景支持区域可改善本批光照/位移稳定性”，不支持绝对定位正确、真实产品完整覆盖、OOD拒绝可靠或检测提升。固定occupancy会让area约束近乎按构造满足，reject=0不能作为前景语义正确的证据；candidate clean support与旧Otsu本就不同，最小proxy IoU约0.936。使用共同旧clean Otsu support作为coverage目标避免自行更换容易目标，但它仍非产品GT。

**下一方向与尚缺条件。** 保留B2前景定位，下一阶段优先检验“前景仅用于裁块坐标、whole始终保底”，不把mask直接删掉暗缺陷；B1边界组合不晋级。先取得并固定正常产品轮廓/外框，审查safe interior coverage、reference/query对称坐标和回映射，再冻结真实crop编码实验。原四窗贴四角，任意非零刚性移动都会至少一窗出界；整grid clamp会退化为零移动，逐窗clamp或padding都改变方法，当前未选择。这是具体尚缺的方法定义，不能把平移旧热图当新crop，也不能因正常几何通过就直接开GPU。

下一真实方法仅建议chewinggum、K4、三seed、四条件，保留fixed whole/Hi/Lo及matched moving-Lo以区分坐标与高细节收益；normal-fit/threshold仍各50，几何25+25来自该normal-fit，不额外偷用test；加上三seed的12张reference合计112张目标正常图（每seed104），不可称仅K=4。若未来明确保留4个moving-Hi+4个moving-Lo视图，且旧whole分支身份/parity满足复用，算术成本为700×8+12reference×8angles×8views=6,368次448 forward；边界/fallback/地图融合规则未冻结，这只是条件性工作量，不是READY或获准执行的新方法。本轮到正常几何资格与完整自诊断结束，未建立独立confirmation，也未声称检测有效。

## 5. 分支、推送与简洁维护

发布与接手分支由TASKPLAN登记。B在自己的独立clone/worktree接续；本机阶段分支为`research/crop-boundary-b`；已经从旧交接分支开始的工作用正常merge同步dev。不要在运行中的baseline目录切分支，不直接push dev，不force push。

可复核小里程碑完成就显式暂存本任务代码/协议/摘要/回执，push自己的分支并开指向dev的PR，由A复核集成。大数组留独立工作目录的Git外路径或服务器缓存，用manifest/hash交接，不为交接自动上传全部数组。负结果保留；临时调试和重复状态不塞入Git。后续普通进展与方案写本入口的对应章节，实际状态只改TASKPLAN；不要为每次讨论新建一份README。原冻结附件不为改链接或清理而重写；它们的旧绝对链接按publication_manifest的原路径解释，代表图从本入口进入：

- [capsules位移热点](evidence/crop6_shift_cpu_preflight_v1/plots/capsules_402.png)、[chewinggum位移热点](evidence/crop6_shift_cpu_preflight_v1/plots/chewinggum_377.png)
- [正常前景定位验证图](evidence/crop6_boundary_foreground_v1/chewinggum_localization.png)、[相同FPR比较](evidence/crop6_fpr_analysis_v1/plots/equal_fpr_recall_overview.png)

## 用户授权后的限定 moving crop 实验

本轮承接server-v2 B2正常几何，限定chewinggum/K4/三seed/原四条件。普通说明集中于此；[冻结机器协议](moving_v1/experiment_plan.json)独立保存用于运行哈希约束，当前状态只在TASKPLAN。

先对原62张normal development RGB作模型视觉审阅，冻结[保守产品外框](moving_v1/normal_product_boxes.json)。这些是Codex模型标注和复核，不是人工gold或像素级产品轮廓GT；阴影不计产品，不能据此声称独立确认。第一版320×288内缩网格安全coverage不足，保留[NO_GO](moving_v1/geometry_receipt.json)。第二版仅从25张normal-fit外框按确定公式推导61×29偏移，未扫描test参数；[完整正常压力测试](moving_v1/geometry_v2_receipt.json)仍保留一张平移reference越界失败。实际方法只用clean reference再crop-then-rotate，[限定资格](moving_v1/qualification.json)通过所有query条件和clean-reference检查；不宣称支持受扰动reference。

每图4个256/448大小窗口，native RGB裁块后448编码；reference/query同规则，出界或质量拒绝则whole-only，不隐式clamp/padding。14px安全内边缘、原坐标回映射和归一化sigma4平滑均冻结。前景只提供坐标，不直接mask异常图；whole在有crop处至少保留0.5权重、其他位置单独保留。新增matched static Hi/Lo与moving Hi/Lo，同时复用已认证的whole/原HiFusion/LoFusion，共七臂。112张正常目标图预算保持披露，含50fit、50threshold和12个独立reference。

新GPU源码冻结`ab25873`，最多12,740次forward、1小时，先100正常图/feature parity和成本门禁再编码测试；原始map留独立服务器目录。检测、独立/端到端PixelAP、AUPRO及normal FP像素都进入冻结CPU评价。晋级须同时对各强对照无退化；失败保留，不追加参数搜索或扩十二类。

### moving v2 完整结果：NO_GO

[分数封存](moving_v1/run_results/score_receipt.json)、[完整评价](moving_v1/evaluation_results/receipt.json)、[逐cell表](moving_v1/evaluation_results/per_cell_metrics.csv)和[独立审计](moving_v1/evaluation_results/independent_audit.json)已交付。168项独立/端到端定位评价、684项图像/阈值独立复算通过；最大图像数值差2.22e-16，双bin差3.42e-5、exact子集差7.49e-6，均低于.001门槛。以下为三seed×四条件macro，百分数；Pixel AP与PRO均为**端到端**。

| 方案 | AUROC | Recall | FPR | Pixel AP | AUPRO@5% |
|---|---:|---:|---:|---:|---:|
| whole同读出 | 97.715 | 93.833 | 9.333 | 64.669 | 72.630 |
| 原HiFusion | 98.145 | 96.167 | 24.833 | 70.478 | 77.315 |
| 原LoFusion | 98.342 | 96.667 | 23.667 | 69.614 | 75.797 |
| matched StaticHi | 98.452 | 95.917 | 10.667 | 70.727 | 76.422 |
| matched StaticLo | 98.422 | 96.083 | 11.333 | 70.889 | 75.163 |
| MovingHi | 98.302 | 95.583 | 8.000 | 71.903 | 75.769 |
| MovingLo | 98.423 | 96.167 | 12.500 | 71.529 | 74.752 |

MovingHi相对原HiFusion减少FPR16.83pp、增加端到端PixelAP1.43pp，但Recall损失0.58pp、AUPRO@5%损失1.55pp；相对StaticHi的Recall和PRO也下降，MovingLo的AUROC/Recall更高。只有对whole的联合检查通过，其他五个强对照未全部通过，所以冻结判定**NO_GO，不晋级、不自动扩类或扫描参数**。前景坐标有部分可用信号，尚不支持可靠联合升级或高细节必然带来检出收益。

实际12,554次forward、运行墙钟778.33秒（含CPU/I/O，非纯CUDA kernel），峰值allocated 2.51GiB；CPU评价363.60秒。GPU及本轮进程结束。大地图与support保留kgliang-server的 `~/projects/aiaa3201-moving-v2/runs/moving_v2_attempt01/`，小型参数/分数在本入口附件，全部由封存SHA绑定。新结果仅chewinggum已暴露development，不改写旧六类结论、无十二类P3或独立confirmation声明。

## 逐图失败归因与参考来源诊断

用户授权后按[冻结诊断协议](diagnosis_v1/plan.json)执行：复用moving全部逐图预测/地图，分开判断变化、固定像素阈值覆盖、裁块支撑及独立地图与image gate影响；局部背景分位数覆盖仅作诊断，不等同正式AUPRO。参考来源限定chewinggum/capsules、三seed、固定正常预算及按哈希选定的16张已暴露测试图/类；复用整图448特征，验证来源顺序和原1NN数值后，比较来源间距、普通top2间距、移除单来源与正常校准bootstrap。它不直接解释moving crop的token匹配，也不产生候选效果或独立确认。保留原NO_GO，不调参、不据测试重定阈值；当前状态只记TASKPLAN。

### 诊断结果与下一步选择

[配对汇总](diagnosis_v1/paired_totals.csv)、[逐图记录](diagnosis_v1/attribution/paired_images.csv)、[组件分层](diagnosis_v1/component_summary.csv)、[来源诊断](diagnosis_v1/source_summary.csv)及[决策回执](diagnosis_v1/decision.json)完成；本轮零encoder forward、零GPU分配。服务器GPU当时被其他用户占用，使用已有特征和地图CPU处理，未终止或修改他人任务。

MovingHi相对各对照的变化如下，计数为三seed×四条件的**重复判断**，不是独立图像数；唯一原图数量另在配对汇总披露。

| 对照 | 救回FN | 丢失TP | 纠正FP | 新增FP |
|---|---:|---:|---:|---:|
| HiFusion | 6 | 13 | 107 | 6 |
| StaticHi | 0 | 4 | 23 | 7 |
| StaticLo | 0 | 6 | 29 | 9 |
| MovingLo | 5 | 12 | 30 | 3 |

**检测损失与定位损失不是同一批原因。** 相对StaticHi的4次新增漏检仅涉及原图037（三个条件、seed17）与034（shift、seed43），缺陷全部在moving安全支撑内，未发生越界/回退。037的独立固定像素阈值覆盖甚至由16.31%升至22.15%（clean），但整图分数未过各自冻结阈值；这支持继续检查读出/校准，不能称缺陷被裁掉，也不能据这张图重调阈值。[漏检明细](diagnosis_v1/lost_detection_cases.json)与[病例页](diagnosis_v1/attribution/cases_1.png)可复核。

定位方面，[分组配对分解](diagnosis_v1/fallback_decomposition.csv)发现：7张异常原图、18个image-condition组合因out_of_bounds回退whole-only，涵盖264个component-seed-condition判断，占本轮**组件等权、局部背景分位数覆盖诊断净下降的89.20%**；并非正式全数据AUPRO的89.20%或因果解释。该子集local PRO5均差−6.61pp，完整支撑子集−0.059pp。没有“接受裁剪但缺陷支撑不足99%”的组件；定位下降集中于回退子集，而整图新增漏检在接受子集。[最差回退示例](diagnosis_v1/fallback_gallery/fallback_cases.png)为事后解释案例，固定显示seed17，不能代表发生率。原图像素与448变换组件的身份区分保留。

**来源诊断不足以优先启动R。** 24个按原图分组的reference bank、696次原1NN重放最大误差1.26e−6；1126份输入文件与原A–F封存哈希相符。chewinggum的缺陷绝对来源间距有信号，但capsules未在所有seed一致复现；六个class-seed中，缺陷相对间距(d2−d1)/d1均低于正常fit的对应统计。正常图移除一个参考来源后，native top分数相对增量的中位数约4.36%/3.92%（chewinggum/capsules），提示合法正常结构也受影响。R是`DEPRIORITIZED / INCONCLUSIVE / NOT_TESTED`，不是已运行后判NO_GO，也不否定其他匹配方案。

原whole同读出在正常fit的跨bank成对判断分歧为9.33%/5.33%；固定bank、50 threshold的2000次bootstrap判断不稳定度为2.84%/2.30%。二者不是可相减的方差贡献，不证明“多少比例由reference造成”；bootstrap未选新阈值。新的来源诊断使用whole448特征，不能直接解释moving crop的token机制；每类仅8张按哈希选择的异常图，仍是已暴露development。

**下一优先级：单独冻结一个moving→static回退对照。** moving几何有效时用moving；被原规则拒绝时用matched StaticHi，whole仍保留。先按固定规则选择原始crop/support，再在原50fit上统一拟合candidate的尺度和readout、用另50张独立threshold取第49位；不能拼接不同归一化坐标或沿用不匹配阈值。既有缓存足够做CPU评价；需在新评分前冻结唯一候选、相对MovingHi/StaticHi的机制与检出/定位保护门槛，保留HiFusion/MovingLo上下文。该诊断轮仅提出候选；用户随后授权的单一对照实测见下一节，不扫描参数、不扩十二类，原moving NO_GO不变。037的检测问题与回退定位问题分开，下一候选不预设能同时解决。

验收：[744项独立计数/像素复算和历史哈希核验](diagnosis_v1/portable_audit.json)、3600项support重建、4项CPU单元测试通过；[可视复核](diagnosis_v1/visual_review.json)为模型复核而非人工gold。归因CPU墙钟115.71秒，来源诊断258.36秒，二者并行，不作为部署效率比较。两项源码固定`bc7bf8d`，运行回执见[归因](diagnosis_v1/attribution/receipt.json)和[来源](diagnosis_v1/reference/receipt.json)。大型来源距离数组仅存kgliang-server `~/projects/aiaa3201-p3-diagnosis/runs/reference01/`，SHA在来源回执；可移植审核不重放这些大数组。绘图脚本另有来源SHA，未改变冻结诊断源码。复算：`python3 scripts/p3_diagnosis/summarize.py`；新输出目录参数见两个producer的CLI。

## Moving→Static回退单一对照

用户“继续”后按[新冻结协议](static_fallback_v1/plan.json)实现一个候选MovingStaticFallback：moving几何接受时保持moving，拒绝时使用matched StaticHi的原始crop/support，whole贡献保持；static本身不合格则阻断。先选择raw分支，再在原50fit统一拟合crop尺度、top1%/max读出，用另50threshold固定第49顺位；不拼接不同标准化坐标，不沿用旧tau。零新encoder/GPU，全部复用已认证缓存。

机制门槛和整体保护分开：越界异常组件的局部PRO5相对MovingHi须总体改善、三seed均不降；整体macro的IAUROC/Recall/FPR与独立/端到端PixelAP、AUPRO5须不劣于MovingHi和StaticHi，且每条件Recall/FPR不劣于MovingHi。HiFusion/MovingLo作为强上下文完整报告。数值差异不足以判定符号时标INCONCLUSIVE；若有明确其他退化则保留NO_GO。该候选基于已暴露诊断提出，仅development，不自动扩类或搜索参数。实际状态只维护TASKPLAN；原诊断决策与moving失败回执不改写。


### 单一对照结果与取舍

**OUR_EXPERIMENT / VERIFIED：机制改善，整体保护失败，MECHANISM_ONLY_NO_GO。** [完整裁决](static_fallback_v1/decision.json)和[冻结门槛回执](static_fallback_v1/evaluation/receipt.json)保留全部失败项；停止该候选，不扩类或扫阈值。该轮只覆盖chewinggum、K4、3 seeds、4 conditions，已用于开发；不作为未见确认或通用改进。

下表为12个seed-condition单元macro，单位%，像素列均为端到端口径；[完整指标](static_fallback_v1/evaluation/metrics.csv)另含独立定位、PixelAUROC、AUPRO30、AP、像素召回和正常图FP像素数。

| 方法 | Image AUROC↑ | Recall↑ | FPR↓ | Pixel AP↑ | AUPRO5↑ |
|---|---:|---:|---:|---:|---:|
| MovingStaticFallback | 98.2983 | 95.5000 | 8.1667 | 72.2799 | 76.3083 |
| MovingHi | 98.3017 | 95.5833 | 8.0000 | 71.9034 | 75.7687 |
| StaticHi | 98.4517 | 95.9167 | 10.6667 | 70.7268 | 76.4224 |
| HiFusion | 98.1450 | 96.1667 | 24.8333 | 70.4784 | 77.3150 |
| MovingLo | 98.4233 | 96.1667 | 12.5000 | 71.5285 | 74.7520 |

- **机制验证通过。** 7张异常原图、18个image-condition组合、264个组件判断的回退子集，local PRO5相对MovingHi提高7.5489pp，三seed分别+6.8718/+6.9238/+8.8512pp。接受moving的3570个组件判断平均−0.0640pp。这里是每图局部背景分位数诊断，不是正式数据集AUPRO；[分组明细](static_fallback_v1/evaluation/mechanism.csv)保留两种对照。
- **全体保护失败。** 相对MovingHi，端到端PixelAP +0.3765pp、AUPRO5 +0.5395pp，但Recall −0.0833pp、FPR +0.1667pp；bright的Recall/FPR和shift的Recall也失败。相对StaticHi，Recall −0.4167pp，端到端AUPRO5 −0.1141pp，独立AUPRO5 −0.0207pp。不能用定位局部修复覆盖这些退化。像素差异的观察敏感度带为0.004193pp，非统计置信区间；本轮失败不依赖微小像素差的符号。
- **逐图变化来自共享重拟合的影响。** 相对MovingHi，救回2次FN（037、seed17、clean/dim），丢失3次TP（034 clean、086 bright、028 shift，均seed43），新增1次FP（Normal/284 bright、seed17），没有纠正FP。六次判定变化都在接受moving的样本中，回退测试子集没有图像判定变化。[完整切换表](static_fallback_v1/audit/changed_vs_moving.csv)包含阈值margin。50fit中2张走static，50threshold中0张、600个test image-condition中21个走static；重新拟合仍会改变所有图的尺度/读出。seed43的crop IQR增加14.0598%，whole IQR不变；[参数变化](static_fallback_v1/audit/calibration_changes.csv)支持这一流水线解释，但没有单独因果消融来分离尺度、读出及阈值的贡献。

相对StaticHi，配对计数为救回FN 0、丢失TP 5、纠正FP 22、新增FP 7；HiFusion/MovingLo的完整配对结果见[计数汇总](static_fallback_v1/audit/paired_totals.csv)。计数单位为image-seed-condition判断，多次变化可能来自同一原图。

**下一步取舍：将本轮作为受控负结果交给论文审阅，停止这个候选。** 原moving NO_GO和R来源诊断结论保留。若后续继续方法研究，应另行冻结normal-only读出/校准假设及强对照，再评价；不能针对037/034等已暴露病例改阈值，也不因本轮机制成立就扩十二类。

### 复现、异常恢复与验收

冻结运行源码`78e1dcd0407bc4d270ce135a9cad553740586b24`；先[无GT分数封存](static_fallback_v1/scores/score_receipt.json)，再打开原GT评价，四个原对照96行指标逐字典一致。kgliang-server运行目录`~/projects/aiaa3201-static-fallback/`，成功产物`runs/scores02`、`runs/evaluation02`、`runs/audit02`；原始大数组仍在原moving-v2/member-b-crop-v2运行目录，路径和哈希通过源码及原回执恢复。本地只交付约2.4MB可移植结果，不含原始大数组。

[原始图/标量独立审核](static_fallback_v1/audit/receipt.json)：18项拟合/阈值、2100条分数、96项图像指标、330项原始图/尺度检查通过；图像指标最大误差2.22e−16，重建最大误差3.55e−15。72项原MovingHi/StaticHi分数parity误差0。[24项像素数值检查](static_fallback_v1/evaluation/numeric_checks.json)通过：双bin最大差7.81e−6，固定2正常+2异常exact subset最大差4.81e−6；没有独立重写完整像素评价器。可移植复算`python3 scripts/static_fallback/summarize.py`另核验35份哈希、70项macro、22个门槛、12行机制分组、3834组件和7200条配对记录，见[回执](static_fallback_v1/audit/portable_receipt.json)。4项单元测试通过；课程文档校验为来源/导航审核，不是科学复现或人工验收。

首次执行`e17a4dc`在JSON回执写入时因NumPy int64计数失败，评价没有启动；只转换回执计数类型后另开attempt02。原失败源码、日志、服务器输出保留，[恢复核验](static_fallback_v1/preflight/attempt_recovery.json)证实全部9个已生成文件与成功重跑字节一致。独立raw审核首次把crop运算全提升为float64，超过原2e−7容差；按冻结实现保留float32 crop再与float64 whole相加后通过，完全float64敏感性最大差5.96e−7。两份审核源码/失败日志均保留，producer/evaluator及实验数值未因此改动。

全程零encoder forward、零GPU。成功producer CPU墙钟18.88秒、评价66.99秒、raw审核13.03秒；首次失败重算成本另存在日志，不计作部署效率。部署需要两套reference bank及一个按路由选择的query分支，真实延迟/内存收益仍为NOT_MEASURED。执行退出码见[记录](static_fallback_v1/execution/exit02.json)。
