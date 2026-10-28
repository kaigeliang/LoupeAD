# 探针分组交叉拟合：CPU开发性验证

**COMPLETE / EXPLORATORY_SIGNAL_FOR_CONFIRMATION。** 生产矩阵和独立复算均完成。该标记仅表示满足预先约定的探索方向一致性规则，不是统计显著、独立确认、跨算子机制成立或baseline替换。旧probe-transfer的INCONCLUSIVE原样保留。

## 主要结果

主终点：nested去冗余方案的同算子、新来源预测；先平均各repeat的MAE，再计算每类相对改善，最后四类宏平均。正数表示+probe优于同条件simple。

| 方案 | 同算子相对MAE改善 | 跨算子相对MAE改善 | 同算子正向划分 |
|---|---:|---:|---:|
| 原特征，固定λ | +0.4839% | -0.6471% | 2/3 |
| 去冗余，固定λ | +0.4709% | -0.6488% | 2/3 |
| 去冗余，内层选λ（主方案） | +0.0808% | -0.5555% | 2/3 |

主效应为 **+0.08079%**。三个划分分别+0.2192%、−1.1981%、+1.1519%，满足预定“平均点值为正且至少2/3划分为正”的探索标记；效应极小且存在划分差异，不能据此自动扩展计算。主效应不等于三个相对改善的平均（后者+0.05767%）。

去冗余本身几乎没有改变整体增量；内层选λ也没有放大总体probe增量。因此，不能把上一轮不确定简单归因于重复特征或没有调λ。新旧实验同时更改训练来源数、评价池和主效应定义，不能用旧0.618%与新0.08079%直接作收益升降比较。

## 类别边界

| 类别 | 主方案同算子 | 正向划分 | 主方案跨算子 | 正向划分 |
|---|---:|---:|---:|---:|
| candle | +3.446% | 3/3 | +0.070% | 2/3 |
| capsules | +2.132% | 3/3 | +1.156% | 3/3 |
| cashew | -5.458% | 0/3 | -0.795% | 1/3 |
| pipe_fryum | +0.203% | 2/3 | -2.653% | 0/3 |

![类别效应与三次划分](summary.png)

capsules在两种任务中均3/3方向为正，是本轮最值得进一步检查的类别线索；candle的同算子收益也较一致，但跨算子表现不一致。cashew先前的小范围正信号没有在本轮方案与评价池中保持，不能继续当作已经稳定受益的类别。以上类别均完整披露，事后观察到的受益类别不是确认组。

位置打乱比较也必须分任务：主方案同算子相对shuffle的宏平均改善+2.445%；跨算子为−0.199%，未恢复通用跨算子位置证据。预测收益、空间机制、baseline替换分别判断。

**结论：保留有条件适用的探针假设，优先考虑对capsules的新来源确认；当前不支持四类通用跨算子改进，也不自动进入真实缺陷/GPU阶段。** 本轮为已知结果后的开发重分析，三个划分共享数据，不能称三次独立复现。baseline replacement=NOT_ASSESSED；课程P3可使用受控消融和失败分析材料，CVPR充分性未建立。

## 执行与独立验证

- 96张已暴露正常来源（每类24）；3固定划分seed×4外层来源fold，每fold18训练/6评价；训练内3fold选mean-loss λ=[.01,.1,1,10]，标准化和选择均限训练来源与训练算子。
- 三recipe×三arm同划分配对；输入原始signed map delta；固定去掉4个确定冗余/恒零控制列，信息来源和编辑输出保持。参考bank仍为旧K4/seed17；新seed只控制来源划分。
- 生产4320次闭式ridge拟合、82944条scalar预测，CPU矩阵及保存约2.24秒；**新增encoder/GPU前向0，累计仍3400/4000**。独立审核的闭式重建另计，均为CPU。
- 4项CPU回归通过；[协议复核](protocol_review.json)另以不对称合成数据核对汇总轴。
- [独立结果审核](audit/receipt.json)重建864个outer模型及3456个inner拟合，核对全部82944预测、λ选择、标准化、来源隔离与探索标记；inner误差≤4.44e−16、预测≤9.13e−15、summary≤8.15e−16，105项输入前后SHA保持。首轮审核通过，无生产/审核重试。
- 未使用新图像、异常GT或新backbone；未改冻结旧结果、报告或Overleaf。

## 冻结身份与复现

执行源码commit：`ce0f6b4737ad678d4d113f739c725abe77388188`，运行前已push核对远端。[科学合同](protocol.md)、[机器配置](protocol.json)、[freeze](freeze.json)绑定源码/划分/输入。[完整选择轨迹](run/fits.json)、[预测数组](run/predictions.npz)、[结果](run/results.json)与[回执](run/receipt.json)均随分支保存。

服务器根：`/data/disk1/home/kgliang033/runs/probe_refit_v1_20261028`，source为冻结执行副本、run为输出。输入根为原`/data/disk1/home/kgliang033/runs/probe_transfer_v1_20261028/run`。原96测量逐个核对旧已审artifact SHA，避免重新封存被更改的缓存。

生产：`python scripts/research/run_probe_refit.py {prepare,execute} --input OLD_RUN --output NEW_RUN`。execute需要封存文件，拒绝已有attempt，不自动重跑。独立审核：`python scripts/research/audit_probe_refit.py --repo FROZEN_SOURCE --input OLD_RUN --run REFIT_RUN --output NEW_AUDIT_JSON`。重算只用于审查，不能重命名为新数据确认。

本次整理沿用单一结果入口；临时绘图及独立审核副本在归档和SHA核验后精确移除，保留正式复算工具、全部冻结输入/输出及历史失败材料。
