# P3 下一步：正常热点校正与校准稳定性

日期：2026-10-22；决策 D036。状态：**DESIGN_ONLY / OUR_HYPOTHESIS / UNVERIFIED**。本次用户要求先推送完成内容，再制定计划；本文件不表示新实验已经执行。

首轮实现、四配置消融及完整回执已提交为 `1902ece5a851c4008acdbdf6a59588a228c2f4dd`，已核对 GitHub `work/required-p1-p2` 分支。原 [D034 设计](P3_IMPROVEMENT_PLAN.md)、[D035 结果](../research/outputs/course_p3_readout_v1/README.md) 及冻结源码保留不变；本计划使用新的实现和输出目录。

## 1. 下一步要解决什么

不是单纯把判异常的阈值调低。目标是在固定正常信息预算下，提高排序质量，并在不增加误报的情况下保住或增加召回；若修改了地图，另外检验定位质量。

| 已完成的开发证据 | 含义 | 下一步检验 |
|---|---|---|
| AC：P 相对 B1 的 I-AUROC +3.50 pp、Recall +16.50 pp、FPR +1.17 pp | 局部信息有价值，但未通过原误报增幅目标 | 减少正常局部高响应，同时保住已救回缺陷 |
| AC：chewinggum/fryum 的 FPR 各增加 6 pp；已审查新增 FP 涉及正常边缘/表面 | 支持提出正常热点假设，尚非全部误报的因果解释 | 用正常图统计校正，禁止针对这两类手工画 mask 或选参数 |
| AC：P 救回 128 FN，也丢失 29 TP | 净改善不能掩盖原有检测能力损失 | 同时报 rescued FN、lost TP、introduced FP、removed FP |
| AC：B4 的 AUROC 93.02% 高于 P 的 92.63%，但 FPR 5.17% 高于 3.33% | 平均融合只是另一种取舍 | 保留 B4，不据此事后改名为成功主方案 |
| AD：P 的 Recall 差 +0.44 pp，区间跨 0；FPR −2.50 pp | 主要收益是降低误报，不能预设共享漏检机制 | 固定规则在三个 seed 上检查迁移，允许结论仅适用于 AC |
| 首轮地图完全未改 | Pixel AP / AUPRO 不会因整图判断改变而提高 | 新候选保存派生地图，单独评价空间排序 |

以上均为 **OUR_EXPERIMENT / VERIFIED**，指文件与复算支持；来源为首轮 `per_class.csv`、`paired_deltas.csv`、`decision_changes.csv`、`selected_cases.json`。新方法仍是 **OUR_HYPOTHESIS / UNVERIFIED**，不作新颖性或预期涨分保证。

## 2. 范围与数据预算

- 仍为 common448、六类、AC 与 AD K4 seeds 17/29/43；不加模型 ensemble，不改 backbone、reference、prompt、PCA mask、几何、sigma4。
- 主结果严格沿用原 `normal_split_design.json`：每类 50 张 `C_fit` 拟合，另外 50 张 `C_threshold` 定阈值。AD 是 K4+100 target normals，AC 是 target-normal adapted。
- 现有 6240 条缓存包含四配置的 test/calibration；新统计需要服务器上的完整 448 地图，portable scalar 文件不足以生成空间校正。
- manifest 内的每类 64 张 validation normals 没有这四配置的现成预测缓存；使用它们需要另行补 forward，不能算本轮零 forward 的现成验证。
- 960 张 test 已暴露。所有后续结果均为 development evidence；重新切分这些图、增加 normal split 或把三个 AD seed 当三份测试数据，都不能产生独立确认。
- 原始 NPZ/JSON、首轮参数/分数/地图和报告保持只读。新目录建议 `research/outputs/course_p3_hotspot_v1/`，新 core/runner 不修改已冻结的 `p3_readout.py` 与 `run_p3_readout.py`。

## 3. 先诊断校准敏感性，不挑最好划分

以原 B1/B2/B3/B4/P 的 scalar 为输入，另外预先固定 16 个正常 50/50 划分：对每类 100 张 calibration IDs 按 `SHA256("p3-calibration-stability-v1|" + two_digit_split_id + "|" + image_id)` 排序，`split_id=00..15`，前 50 fit、后 50 threshold。四配置共用 ID 划分，保留原划分作为主结果。

先保存全部 split IDs、各臂阈值和无标签分数，再一次性评价。报告各 split 的 Recall/FPR/AUROC 差、阈值、单类 FP/FN，以及中位数、范围和原工程目标达到次数。B1–B3 的排序指标应跨 split 不变，可作为实现检查；B4/P 因标准化改变，排序允许变化。

这些是同一数据上的敏感性统计，不是 16 个独立实验，也不产生覆盖校准不确定性的正式置信区间。不得选择最好的 split、删除失败 split、平均多个 split 分数形成未经预定的新 ensemble，或调整 alpha 追求门槛通过。结果用于解释首轮变化是否依赖单次校准；不据其结果修改下述已指定公式。

## 4. 唯一主候选：正常热点校正后的局部分数

记最终缓存地图为 `M(x,p)`。每个宿主/类别/AD seed 独立按相同规则拟合，所有分位数采用 linear interpolation：

\[
b_p=\operatorname{median}_{i\in C_{fit}}M(i,p),\quad
v_p=Q_{.75,i}M(i,p)-Q_{.25,i}M(i,p),
\]

\[
\epsilon=10^{-6}\max(1,\max_{i,p}|M(i,p)|),\quad
d_p=\max\{v_p,\operatorname{median}_q v_q,\epsilon\},
\]

\[
R_H(x,p)=\frac{M(x,p)-b_p}{d_p},\qquad
\ell_H(x)=\max_p R_H(x,p).
\]

不 clip、不逐图 min-max，不引入新边缘 mask、形态学滤波或额外平滑。整个 448 网格与首轮 local-max 读出范围相同；不改变原模型的 mask。`median_q v_q` 是全图共享尺度下限，避免仅因某一位置正常波动极小而无限放大；零分母仍由固定 epsilon 处理。保存分母分布、floor 触发比例和 b/v/d 参数图，而不是依据 test 成绩重新选下限。

仍按首轮 `fit_scale` 的 median/IQR 公式，用同 50 张 `C_fit` 估计 `g` 与 `ℓ_H` 的中心/尺度；拟合图的 `ℓ_H` 使用已由这 50 张拟合的 `b,d`，该 in-fit 分布不作为泛化检验，也不新增 LOO 变体。主候选：

\[
H(x)=\max\{z_g(x),z_{\ell_H}(x)\}.
\]

冻结 `b,d` 和 scalar 统计后，独立 `C_threshold` 的 50 个 H 分数取第 49 顺位，严格 `H>\tau_H` 判异常，alpha 仍为 0.05。阈值集和 test cohort 不参与上述统计。此 normal-only 校准规则不保证当前类别或分布漂移时的实测 FPR。

直观假设：正常图反复出现的高响应及高波动位置，不应与在正常图中少见的局部响应具有同样的异常强度。风险也明确：物体位置不齐时空间统计可能失效；50 张图可能不足；真实边缘或微小缺陷可能被一起压低。这些风险由负结果和保留的异常响应检查判断，不能先假定已解决。

## 5. 消融只增加两个臂

| Arm | 地图/局部分数 | image score | 作用 |
|---|---|---|---|
| B0-context | 原地图 | 原 g + 原100-normal阈值 | 历史上下文，不作匹配归因 |
| B1/B2/B3/B4/P | 首轮冻结定义 | 首轮冻结定义 | 原生、max、top1%、平均和 max 融合控制 |
| C | `R_C=M−b`，`ℓ_C=max R_C` | `max(z_g,z_ℓC)` | 只扣正常位置背景的简单控制 |
| H（主候选） | 上述 `R_H`，`ℓ_H=max R_H` | `max(z_g,z_ℓH)` | 检验位置波动归一化的额外价值 |

C/H 的 scalar 拟合与阈值规则完全相同，新增量仅为空间校正。原 B1–P 主划分结果必须逐值复现首轮。即使 C 或 B4 更好，也保留 H 为预指定主候选，完整报告其失败；不事后换主候选或增加权重搜索。新增局部 scalar `ℓ_C/ℓ_H` 可保存作解释，但不另加未经预定的决策臂。

主划分完成技术核验后，空间 C/H 再固定复核上节的 split 00–03，不因主结果好坏跳过某个 split。仅做 image metrics 的敏感性，不新增公式；这四次结果亦不能取代主划分。固定上限为主划分加四个空间划分，禁止逐类/逐 seed 网格搜索。

## 6. 评价与数值检查

1. **整图**：I-AUROC、I-AP、Recall、FPR、四类判断变化；六类 macro、逐类和 AD 三 seed mean±SD。主要比较 H−P，并列 H−B1/B2/B3/B4/C。继续用 2000 次、seed 20261022、类/normal-anomaly 分层的 paired image bootstrap；同图跨臂和 AD seeds 共享索引。区间条件于固定拟合/校准，不覆盖开发选择偏差。
2. **定位**：原 M、R_C、R_H 单独计算 Pixel AP/AUROC、AUPRO@0.05/0.30，448 几何和 GT 缩放规则保持。不能继承首轮“pixel 不变”声明。R 允许负值及大于 1 的值；按 configuration×class×map-arm 的全部冻结 test maps 统一计算实际 min/max 作为数值分桶边界，两种 bins 共用同一范围，不能裁到 [0,1]。这些边界只服务指标计算，不回传到评分、拟合或阈值。
3. **近似误差**：沿用 65536/131072-bin 双分辨率核对及确定性 exact 子集验证；任何指标绝对差 >0.001 就停止发布该近似数字并进一步核查。记录 bins、范围、误差和 GT 消失组件，不能把近似结果写成 exact。
4. **定位阈值**：分别对 M/R_C/R_H 用相同 `C_threshold` 的 map maxima 校准第 49 顺位，比较 background-pixel FPR 和 component coverage；原100-normal地图阈值只作 context。保持 image decision 与 pixel map 分离，不用整图 NG 给地图清零或放大。
5. **保留有效检测**：固定复查首轮 24 例；新救回 FN/新增 FP/丢失 TP 每配置按 image ID 各取前两例。单列原有 tiny/small 缺陷面积分组、边缘缺陷的实际案例，以及正常热点重合和缺陷被抑制的情况；不得只展示减少误报的案例。
6. **工程**：拟合、CPU 额外读出 p50/p95、内存、派生缓存字节和磁盘读取分开；目标纯读出 p95≤5 ms，实测前不承诺。按配置/类别流式处理50张拟合图，控制并发，不将全部6240张地图堆进内存。训练/GPU/model forward 都应为0。

## 7. 预先写清成功与停止条件

以下为新的工程目标，不是预计结果；pp 为百分点。

**AC 整图改进目标同时满足：**

- 相对原 P：ΔI-AUROC≥+0.5 pp、ΔRecall≥0、ΔFPR≤0。
- 相对同预算 B1：仍满足原 ΔRecall≥+5 pp、ΔFPR≤+1 pp、ΔI-AUROC≥−0.5 pp。
- 逐类相对 B1 的 FPR 增加均不超过5 pp；不得用 macro 掩盖新的局部失败。
- 与 C、B2/B3/B4 的取舍明确；若 H 被任一简单臂在 AUROC、Recall、FPR 上完全支配，复杂归一化的必要性不获支持。若仅 C 达标，记为 C 的开发证据，不能写 H 达标。

**定位改进另外判断：** AC Pixel AP 相对 M 至少+1 pp，AUPRO@0.05 下降不超过0.5 pp；同时报告小缺陷和丢失 TP，不能以抹掉有效缺陷换取低 FP。未达到此目标时不声称定位改善，即使整图目标达到。

C 使用同一套 AC 整图/定位门槛分别判定（将上述 H 替换为 C），不另设宽松标准。原划分决定主结果；四个辅助空间划分不能把失败的主结果改判成功。仅当原划分通过整图目标，且辅助划分至少3/4也通过同一套 AC 整图目标时，才称整图收益对这组划分较稳健；不足3/4则记录校准敏感、停止扩大范围。该计数是工程规则，不是显著性检验，辅助划分不提供新的定位结论。

**AD 是冻结迁移：** 列出全部三 seed。相对原 P 的 macro FPR 不增加、Recall 的 paired CI 下界>0 且三个 seed 的 Recall 差均非负，才支持本轮“跨 AC/AD 减少漏检”的表述；达不到就明确限定收益范围，不改变 AD 权重或阈值来补救。AUROC/Pixel 指标的负结果仍须并列。

**停止：** 完成上述有限矩阵后，若 H/C 都未带来受控净收益，或改进依赖最佳划分/个别 seed，记录该路线未获支持并停止本轮。技术错误允许修复后按新版本重新冻结，方法参数修改则是下一轮开发。不得为了追分继续加 pooling 比例、空间尺度、类别路由、K、GPU模块或重训练。

不把通过工程门槛等同于统计显著或独立泛化；通过时才讨论后续迁移到其他 K/P1，并另做未曝光数据的来源/重叠审计。现有缓存不足以证明独立泛化。

## 8. 建议执行顺序与交付

| 步骤 | 产物 | 状态 |
|---|---|---|
| S0 | 本计划、固定split IDs、代码/数据哈希、arm/指标规范 | 计划已写；新执行协议未生成 |
| S1 | 原标量方法16个split的完整稳定性表 | NOT_RUN，CPU缓存诊断 |
| S2 | C/H实现、常量图/无热点退化/独立query/负值指标测试，拟合图和成本 | NOT_RUN |
| S3 | 原划分四配置全六类冻结分数/派生地图，随后统一评价和案例复查 | NOT_RUN |
| S4 | 预定4个空间split的image敏感性、跨机器复算/源文件保护核验 | NOT_RUN |
| S5 | 结论、负结果、适用范围及是否值得迁移的决策 | NOT_RUN |

推荐先执行 S0–S4 这一轮有上限的 CPU 实验。所有既有实验和首轮负结果保留；本次任务交付止于同步已完成成果和制定计划，没有启动 S1–S4。
