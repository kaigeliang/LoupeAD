# Δ-Memory：跨层差分记忆小试

**方案及解释边界。** 用户在2026-11-02接受五臂小试；当前执行状态只维护在[TASKPLAN](../../../TASKPLAN.md)。本页集中公式、冻结协议、结果和复现，不重启已停止的BNM。所有样本均为已曝光development，不能称独立确认。方法名是工作名称，不代表新颖性已成立。

## 固定方法与五臂

正常参考及query的DINOv2-S/14第6、12层单位特征记为`mid, deep`。构造同patch的`delta = deep - mid`，不再次单位化。正常delta组成完整记忆库；`d_delta = min_j ||delta_q - delta_j||² / 8`。候选`delta_mean = (d_official + d_delta)/2`，两分支分别检索。除8只对齐理论[0,2]范围，不是正常分布校准。

五臂顺序固定为：`official`、`independent_mean`、`delta_only`、`delta_mean`、`shuffled_delta_mean`。前两臂逐值复用[BNM受控小试](../bnm_pilot_v1/README.md)；第四臂为唯一候选。第五臂使用`delta_Q = deep - mid[:,perm]*sign`，Q为同一个固定正交signed permutation，生成seed=20261103，对全部query/reference/class/reference-seed统一使用。显式数组及canonical SHA写入[协议](protocol.json)。它保留每层自身的距离与patch身份，只改变跨层通道对应；不是打乱参考token，也不代表随机化显著性检验。

同一参考下，差分距离包含`-2<e12,e6>`交叉项，故不同于两个标量距离的均值。共向变化可以抵消正常变化，也可能抵消真实缺陷。单位特征差不等于原始Transformer block更新；不能据表现变化就断言深层抹除了缺陷。相关工作已有[FBFT](https://arxiv.org/html/2407.04092v1)的层间预测，不声称首次利用层间关系。

## 数据、计算与评价

- 完全继承原两类capsules/cashew、K4、seeds0/1/2：每类32正常＋32异常test原图，20正常demo calibration；共128测试、40cal、24不同参考来源。旋转、mask、resize和postprocessing均继承原缓存。
- cal20仅产生每方法/类别/seed的q95图像阈值，不用于拟合差分、权重或Q。零额外normal-fit、零新encoder forward、零训练；不读取RGB或GT生成预测。
- 原features/banks/predictions与元数据在独立源run只读。新run复制cohort/feature_manifest/bank_manifest原字节；这些cache路径始终相对于`protocol.source_run`，不是新run。新协议绑定完整父级SHA链；全部blob在推断前验hash。
- 原始层距离仍为cosine对应的L2²/2；新非单位差分必须使用一般平方L2/8，不能误用`1-dot`。FP32全库穷举、TF32关闭，保留first-index ties；负浮点舍入clamp0，无上界截断、无逐图归一化。
- 主指标Image AUROC；所有正常及异常图一起评估native Pixel AUROC/AP。正常GT为零。FPR/FNR/Recall、逐图新增FP/FN和小区域损失一起保留。Query-normal像素阈值仅为诊断oracle，不是部署指标。像素直方图/精确子集核验沿用冻结BNM评价原语。
- 候选对其余四臂做2000次class×label分层的原图配对bootstrap，同原图在所有方法与三个参考组共用权重。Image AUROC报告95%及四比较校正98.75%区间；FPR/FNR为边际95%区间。参考组不是独立图像样本。
- 方向性排序收益需对official和independent_mean的调整后区间下界均大于零；坐标配对机制还需胜Q臂，仅支持坐标对应有用。必须披露误报、漏检和定位代价。只胜BNM或点估计更高不算已确认增益。固定五臂结束即停止，不扫层、Q种子、权重或替换cohort。

## 复现入口

- [producer](../../../scripts/research/run_delta_memory.py)：父缓存核验、五臂预测、baseline逐值重放及封存；`selftest`比较FP64直接距离、Q距离不变性、tie及零差分。
- [evaluator](../../../scripts/research/evaluate_delta_memory.py)：绑定自身和未修改的`evaluate_bnm.py`，显式使用第3索引候选，对四对照计算统计。先封存核验，再解码GT。
- [independent auditor](../../../scripts/research/audit_delta_memory.py)：独立FP64完整bank计算固定8个kept token/record，并重算全部图像分数、两baseline地图与元数据。
- [independent metrics audit](../../../scripts/research/audit_delta_metrics.py)：不导入producer/evaluator，以保存逐图分数独立重算q95、AUROC/AP/FPR/FNR、原图索引bootstrap及旧两臂结果一致性。新像素指标不称第二套独立重算。

在包含固定source、protocol以及父缓存路径的服务器独立run根执行：

```sh
python source/run_delta_memory.py selftest
python source/evaluate_delta_memory.py --selftest
python source/run_delta_memory.py infer --protocol protocol.json --run .
python source/audit_delta_memory.py --run . --source-run PARENT_RUN --output audit_matching --budget-seconds 1200
python source/evaluate_delta_memory.py --run-root . --protocol protocol.json --output evaluation
python source/audit_delta_metrics.py --run-root . --output audit_metrics
```

协议在运行前提交；结果与失败日志追加保存，不覆写原BNM或本轮已封存文件。当前没有性能结果，完成后在本页加入完整五臂结果及核验范围。
