# Equal-FPR 诊断协议复核

状态：协议设计已复核；本文不含新的真实结果，执行与数值复核待主分析完成。2026-10-23。

本轮只读取 `crop6_v1` 已封存的 score、index、parameter 与标签文件，在新的忽略目录写 CPU 分析。不修改原实验、模型、热图、DPM、报告或远端 Git。旧六类已用于开发；这次分析仍为 development diagnostic，不是独立确认，也不构成新的部署阈值选择。

## 固定比较单位与对照

- 单位为 class × seed × condition，共 6 × 3 × 4 = 72 个 cell。先在每个 cell 独立比较，再等权 macro；不得跨类别直接混合不同标准化分数生成主要 ROC。
- 固定候选 `HiFusion`；必含 `AD_P`、`W_same_readout`、`LoFusion`。若保留 `HiCrop` / `LoCrop`，只能作为完整性次要表，不据新结果更换候选。
- 主报告 target FPR 为 1%、2%、5%、10%，每个点同时报告实际 FPR、Recall、FP / N_normal、TP / N_anomaly。各类与四种条件全部保留；三个 seed 的 mean、std 和最差差值保留。
- 相同原图跨 seed / condition 重复，不能把 11,520 个 test decision 当成独立样本量。每个 arm 的 unique test image 数为 960。

## A. 同一误报预算下的确定性 empirical ROC

设正常测试分数的降序排列为 z_1 >= ... >= z_n，目标为 alpha，允许的整数误报数为 k = floor(alpha*n)（计算应避免浮点乘积略小于整数）。若 k<n，取阈值 t=z_(k+1)，预测规则固定为 score > t；若 k=n 则 t=-infinity。这给出不超过预算、且在正常分数阶梯上最宽松的确定性阈值；分数并列时不可拆开 tied block，可能留下未用预算。

这是使用测试正常标签定义的 ROC 诊断点，仅用于比较分数排序能力，不能保存为正式运行阈值。实现也可枚举全部不同分数产生的 ROC 顶点，验证最大 Recall subject to FP<=k 与上述规则相等。严格大于规则必须贯穿阈值生成和复算。

小样本的离散分辨率必须直说：50 张正常图中一次 FP 就是 2%，60 张是约 1.67%，100 张是 1%。因此某些类别的 1% 点实为 0 FP，而非精确 1%；不能把不同类别实际用掉的预算隐藏在一个“1%”标题中。

## B. 精确 FPR 的插值 ROC 辅助诊断

可另报连接相邻 empirical ROC 顶点的线性插值 TPR(alpha)，同一 FPR 的竖直段取可达的最高 TPR。必须保留 ties 为整体，不能按原图顺序拆 tie，也不能把 ROC convex hull 偷换成普通 ROC 插值。

插值点可解释为相邻阈值随机混合后的期望 FPR / TPR。它通常不是单一确定性阈值的实际结果，也没有整数 FP / TP，不可与 A 的实际计数混写。A 为主，B 用于判断低 FPR 离散化是否改变结论。

## C. 相对原阈值的“收紧后保留提升”

对每个 baseline 分别读取原 `parameters.json` 的固定 clean 阈值，计算该 baseline 在当前 cell 的实际误报整数预算 k_b。HiFusion 以 A 的规则计算满足 k_b 的测试诊断阈值 t_budget，再使用 t_tight=max(t_original_HiFusion,t_budget)。这保证只收紧 HiFusion，不将本来低于预算的候选放宽后称为“保留”。

报告以下百分点差值，禁止先筛选原来有正收益的类别再汇总：

1. 原始召回增益：R_H(original) - R_B(original)。
2. 收紧后的召回增益：R_H(tight) - R_B(original)。
3. 为压误报损失的召回：R_H(original) - R_H(tight)。
4. 收紧后实际 FPR 与 baseline 实际 FPR；前者可能更低，不能称数学上完全相等。

可在原始增益严格大于零时补充保留比例；原始增益为零或负时必须为 null / 不适用，不得除以 epsilon 或把负值截成零。主要解释应使用百分点，避免很小分母产生夸张比例。测试预算产生的 t_tight 同样只能用于诊断，不能部署。

## D. 真正 normal-only 的 clean 校准阈值扫描

独立的 clean `normal_threshold` 恰有 n=50 张，不使用 normal_fit 的 50 张补样，也不使用测试正常图。对于 alpha=1%、2%、5%、10%，用 one-sided split-conformal order statistic k=ceil((n+1)*(1-alpha))，一基序号。k>n 时 threshold=+infinity，否则 threshold=sorted_calibration[k-1]，仍为 strict score > threshold。

| 目标 alpha | rank | 阈值 | 连续且可交换正常分数下的离散误报上界 |
|---|---:|---|---:|
| 1% | 51 | +infinity | 0%，无非平凡检出能力 |
| 2% | 50 | 最大校准分数 | 1/51 ≈ 1.96% |
| 5% | 49 | 第二大校准分数 | 2/51 ≈ 3.92% |
| 10% | 46 | 第五大校准分数 | 5/51 ≈ 9.80% |

5% 必须精确复现旧实验的 index48 / rank49 参数与决策。不能用一般线性 quantile 替代此 order statistic。并列使规则更保守。上述界为在 normal exchangeability 条件下的 marginal statement，不是这 50 张分数条件下或有限测试集实际 FPR 的保证；旧集已反复开发也限制其统计解释。

同一 arm / class / seed 的 clean 阈值必须固定应用到四条件。光照、位移造成分布变化后不能宣称 clean 的误报保证仍成立。主报告以实际 Recall / FPR 表明能否在不借测试标签调阈值的情况下保留收益，不根据该测试集挑一个“最优 alpha”。1% 无穷阈值应显示“50 张校准正常图不足以支持非平凡 1% 保证”，不可掩饰成模型性能崩溃。

## 不确定性与结论边界

- 若给 bootstrap CI，应按 class / label 分层对原始 image ID 重采样；同一 ID 的权重须跨 arms、seeds、conditions 共享。每轮 A/B/C 应重新建立测试 ROC / 预算，D 的训练校准阈值固定不动。class / label 分层保持各类正负总数；不要把各 seed 作为独立数据集重采样。
- 这类 CI 描述固定 reference / calibration 下测试样本波动；不包括重新抽校准集、训练模型、类别外推的不确定性。72 cell、多个 alpha 的检查具有多重比较，未校正的区间不能称全局显著。
- 稳定性需同时检查各条件、各类、各 seed 和 72 cell 改善 / 持平 / 下降个数。均值增加不能替代“各类稳定”；定位热图本轮不改变，不能因 image threshold 改变重新宣称 Pixel AP 改善。
- AD_P 用于对原检测基线，W_same_readout 用于分离读出贡献，LoFusion 用于分离裁块 / 信息量贡献；如果 Hi 和 Lo 接近，不能把排序收益全归因于原图细节。
- 源输入 SHA、分析脚本 SHA、冻结方案、CPU 自测、结果回执应形成新的本地证据链。记录原始 score receipt 的全部输入核验，不把原报告值手抄为新计算结果。

## 必要 CPU 单元检查

1. 全部 score 相同：strict tie 不能产生分数相同但决策不同的样本；interpolated 结果与 deterministic 分开。
2. 0 FP 仍可识别分数大于所有正常图的异常；不能将 0 FPR 错当成 Recall=0。
3. 小 N 的 1%、2% cap、整数边界和 negative tie 给出可核验计数。
4. ROC 顶点穷举与正常排序 boundary 的 TPR / FP 一致；exact interpolation 在目标恰为顶点时返回正确最高 TPR。
5. Tighten-only 规则不增加任何 HiFusion 预测阳性，且误报不超过 baseline 预算；原候选 FPR 已低时原阈值保持。
6. n=50 的 1/2/5/10% 分别得到 infinity/rank50/rank49/rank46；5% 与旧参数及所有旧决策精确一致。
7. 原增益<=0 时保留比例不适用；绝对增益和召回损失仍保留，不截断负结果。
8. Bootstrap 重复 image ID 与显式复制样本的 ROC / 加权计数一致；权重跨 seed / condition 共用。

审查结论：按上述分开报告 A、B、C、D 可回答“同样误报预算时还能保留多少检出收益”，同时避免将测试标签调阈值误写成可部署结果。执行前需由主分析冻结具体算法 / 字段与源哈希；本文不授权修改原协议、运行 GPU 或发布结果。
