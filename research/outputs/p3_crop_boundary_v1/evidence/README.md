# P3 下一轮方向（本地探索，2026-10-23）

用户最新要求：探索性记录先留本地，不自动推送。当前文件夹受 cache/ 忽略规则保护，不改运行中的 DPM、dev 或既有冻结结果。

- [文献与机制边界](literature_review.md)：common-mode、reference支持/密度、原图对称裁块；定向原文和代码阅读，非全面新颖性证明。
- [参考来源正常探针](reference_probe/diagnostic.json)：冻结18张normal-fit、1152次独立CPU采样检索，数值/来源PASS；正常分数也会升高，未证明效果。
- [双候选冻结协议](screen_v1/protocol.json)：R2双来源距离、Q真实keep上的低半均值偏移消除；固定旧六类4条件K4三seed，保留强控制。
- [独立评价协议](screen_v1/evaluation_plan.json)：主候选P读出，对照AD-P；同时保护clean与all4 Recall/FPR、clean统一诊断几何PixelAP/AUPRO；按原图分组bootstrap。
- [原图裁块预备](native_crop_preflight.json)：仅几何/成本算术，未执行新编码，5视图不等于总计算仅5倍。
- [静态复核](reference_probe/screen_static_review.md)：source轴/truekeep/独立校准/指标与单位检查。

结果以 screen_v1/ 的封存 score_receipt.json 和独立 evaluation_receipt.json 为准；没有回执不能把计划写成成功。所有候选成绩均属于反复使用的旧六类 development，不是十二类或独立确认。


## 本轮完整结论

**两条固定候选都未通过预先门槛；双来源匹配有有限正向信号，不能称整体升级。** 所有数字来自旧六类、K4、三seed、四条件的development筛查，非十二类或独立确认。P读出为预先指定主候选，top读出只是消融，没有事后改选。

| 四条件平均macro | Recall % | FPR % | Image AUROC % |
|---|---:|---:|---:|
| AD-P | 79.21 | 5.77 | 95.46 |
| R2-P 双来源 | 78.79 | 5.16 | 95.66 |
| Q-P 低尾公共偏移校正 | 78.07 | 5.16 | 94.94 |

- R2-P在clean/暗/亮/位移的Image AUROC均略升（约+0.07至+0.30pp）；四条件累计少18次FP但多30次FN。位移条件单独有Recall+0.39pp/FPR−0.24pp的局部收益，不能挑该条件作为整体成功。
- R2-P clean少8次FP、多6次FN（跨seed重复决策）；40次原FN被救回，同时丢失46次TP。新旧错误必须同时保留。
- R2-P的原图配对、类/标签分层conditional bootstrap：四条件macro FPR差95%区间约[-1.222,-0.018]pp，Recall差约[-1.111,+0.320]pp。支持本开发样本上的误报下降信号，但Recall可能受损；区间不包含开发选择不确定性，也不证明新类别泛化。
- Q-P四条件少27次FP却多82次FN，Recall差区间[-1.611,-0.653]pp；拒绝本版，不继续同一标签集扫低尾比例/权重。

### 定位为相同诊断几何，不能混比历史平滑地图

统一native32×32每格重复14×14到448，PIL nearest448 GT；精确像素排序AP/AUROC和8连通等权AUPRO。像素阈值用50正常threshold地图最大值的第49顺位，不能把image P分数阈值套到原生距离单位。

| clean macro | Pixel AP % | AUPRO@.05 % | common448小组件any-hit % |
|---|---:|---:|---:|
| C0原生距离 | 37.71 | 76.03 | 37.96 |
| R2双来源距离 | 37.23 | 76.29 | 39.36 |
| Q偏移校正 | 27.79 | 76.09 | 35.82 |

小组件是本448 GT下面积≤196，非原始分辨率组件。R2的覆盖收益伴随AP轻降，未通过双指标保护。Q在前景减偏移而背景保持0，会改变前景/背景排序；其Pixel AP大降与这一风险相容，不能声称证明了唯一原因。

### 下一步优先级

1. **R2保留为有局部收益的研究线，不晋级。** 要证明来源约束价值，先补普通pooled-top2关键对照；normal probe的小样本外推完整clean约2 CPU小时，非测得全程工时，本轮未启动。不能把便宜的per-source距离聚合冒充已完成普通top2对照。不要立即组合DPM或改alpha。
2. **更值得投入新信息的候选是原图对称裁块。** 已写几何/强控制与成本构成，但无新结果，不预定成功；新forward需GPU排期。原图672的旧收益/代价保留为对照，不改名当新正结果。
3. **不继续Q本版，也不重启已失败的区域读出、RHPM/RDR参数搜索。** 保留负结果本地，寻找新机制而非在同一测试集反复挑权重。

### 交付与复核

- [结果摘要及区间](screen_v1/summary.json)、[576行image指标](screen_v1/image_metrics.csv)、[54行pixel指标](screen_v1/pixel_diagnostics.csv)、[救回/丢失对照](screen_v1/decision_changes.csv)。
- [分数封存](screen_v1/score_receipt.json)、[评价回执](screen_v1/evaluation_receipt.json)、[跨主机独立复算](screen_v1/cross_host_verification.json)：本地/远端576行image指标最大差0，13,320源包hash全通过，旧26,640个baseline分数精确匹配。C0重建P决策与旧AD-P全相同。
- 8项toy tests及两次静态独立审查通过；候选score约468.76秒，独立评价约23.98秒，新增GPU/encoder/训练均0。DPM未改。
- 网络传输慢，完整maps保留远端临时目录 `/tmp/p3_next_screen_v1_20261023/maps.npz`（SHA在score receipt），本地保留脚本、全部分数、参数、哈希和结果，可从不变的原始缓存复现；远端临时目录不当永久备份。无效.partial传输已清理。入口路径惰性求值修复有[独立记录](screen_v1/runtime_repair.json)，旧脚本/计划与失败log保留；公式、参数、分数不变。
- 所有本轮探索文件均在ignored cache中，无tracked改动、commit或push。仓库中的旧研究文档不等于本地最新实验状态；本页为本轮local-only交接入口。

## 后续原图裁块小试（已完成，仍为local-only）

[两类小试及完整限制](crop_v1/README.md)：固定HiFusion在旧两类、K4、seed17、clean上通过检测/定位联合门槛；不是十二类结论。低细节裁块也有收益，原图细节独立归因尚未通过。详见新回执，前文CPU两候选的负结果不变。

## 原六类 × 三 seed 裁块扩展（2026-10-23）

[完整本地报告](crop6_v1/README.md)：全部实验与独立评价完成；定位改善较一致，但更亮/位移误报升高，联合门槛 NO_GO（25/72）。保留低细节对照，未 push。

同批封存分数的 [CPU 同误报率召回分析](crop6_fpr_analysis_v1/README.md)：包含全六类/三seed/四条件、1/2/5/10%预算、只收紧阈值保留量及normal-only校准诊断；本地结果，未push。

[位移机制诊断与正常样本方案](crop6_shift_diagnosis_v1/README.md)：重点capsules/chewinggum，分数诊断完成；配准裁块与原图分组扰动校准仅为设计，未跑新模型。

[位移热点原图核验与正常配准CPU预检](crop6_shift_cpu_preflight_v1/README.md)：原图/已有热图已取回；当前全图模板配准六个class×seed均未过门槛，停止该版GPU推进。

[边界whole接管与正常前景定位CPU小试](crop6_boundary_foreground_v1/README.md)：两类位移误报下降但边缘定位受损；capsules保留检测正向信号，chewinggum前景几何通过、接管方案未晋级。无GPU、未push。
