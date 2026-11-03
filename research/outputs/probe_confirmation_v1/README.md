# Capsules 新来源固定模型确认

**结论：INCONCLUSIVE。** 16个此前探针/重拟合池外的新来源全部完成，零重新拟合；跨算子主增量接近零。协议的通过边界是主效应条件化95%区间下界大于0，并未要求达到替换baseline的效果幅度。旧实验的原判定与开发线索均保留。

| 指标 | 相对MAE改善 | 来源级95% bootstrap CI |
|---|---:|---:|
| 跨算子 probe vs simple（主） | −0.0105% | [−1.8145%, +1.4843%] |
| 同算子 probe vs simple（次） | +0.9251% | [−1.8093%, +3.9337%] |
| 跨算子 probe vs shuffle（次） | −0.2778% | [−3.6356%, +2.6911%] |

跨算子的方向分解为 shift训练→flip评价 **+1.5405%**、flip训练→shift评价 **−1.7348%**，仅描述性、不择优更换主终点。11/16个来源误差下降，但其余来源的恶化抵消了平均收益，胜数不等于平均效果已确认。逐一删除某个新来源后的主改善范围为[−0.3578%, +0.6609%]，没有单来源删除后变成大幅收益的迹象；这些分析不用于改判或删样本。

## 解释与下一步边界

- **研究收益：** 同算子仍有小幅正点估计，但区间宽；跨算子增量在这组新来源上未确认。INCONCLUSIVE不证明增量不存在，也不能凭点估计或来源胜数宣布机制成立。
- **机制证据：** 当前只覆盖capsules、固定参考库和固定72个读出状态。方向不对称值得记录为后续假说，但本轮未证明其机制，也未建立位置特异性。不能宣称通用跨编辑族迁移或CVPR级贡献。
- **替换baseline：** NOT_ASSESSED。本轮目标是正常图合成编辑后的响应预测，不是实际缺陷检测AUROC/定位/漏检收益。
- **报告用途：** 可作为P3受控消融与失败边界证据，与已有检测改进/负结果整合；这16图诊断本身不替代课程要求的检测、定位、效率与定性评价。
- **明确建议：** 停止把当前跨算子探针当作已获确认的主路线推进阶段B；保留同算子小信号及方向不对称作为探索线索。若后续另立验证，应先在已有数据上解释方向差异并设计单一可证伪假说，不凭放宽门槛或事后选有利方向扩GPU。

类别及跨算子终点由此前开发结果选定；随后在新图片结果产生前冻结。本轮“新”限定为此前探针/重拟合开发池外，已排除278个旧来源并检查文件/解码RGB/448RGB精确重复；不能保证课程历史从未曝光、近重复或独立采集组。n=16的区间是固定模型组/参考库条件下的近似来源bootstrap，不包含重新训练不确定性。

## 冻结、预算与验证

- 运行源码commit：`79731116e5bf6f2d2cd0c370cd09ff72d9a1b426`；推理前已推送远端。
- [冻结协议](protocol.md)、[参数](protocol.json)、[源码/输入封条](freeze.json)、[独立协议复核](protocol_review.json)、[13项CPU测试](cpu_checks.json)。
- 新增 **578** 次：32参考+2旧图parity+16×34查询；旧3400+新578=**3978/4000**。零失败重跑、零新增拟合，未用剩余22次扩实验。
- 共享RTX A6000矩阵与封存用时32.293秒，PyTorch峰值allocated 248,518,144 bytes（不等于驱动总占用）；2次raw-grid parity误差0且mask一致，16次clean/sham误差0；GPU已释放，见[运行前](run/resource_before.txt)/[运行后](run/resource_after.txt)。
- [推理回执](run/inference/receipt.json)、[逐次账本](run/forward_ledger.jsonl)、[分析回执](run/analysis_receipt.json)、[完整结果](run/results.json)。[独立数值审核](run/independent_audit.json)通过：18432个固定状态预测最大误差1.39e−17，主/次汇总误差4.44e−16；512个原生编辑、parity与来源身份均核验，审核零encoder/零拟合。独立措辞复核亦通过，未改写研究判定。

## 复现与产物

生产入口：`scripts/research/run_probe_confirmation.py prepare|infer|analyze`，各阶段显式传入 `--data --assets --prior --refit --output`；infer拒绝已有inference目录，不自动重放。冻结状态只评价，不调用fit。

独立审核：`scripts/research/audit_probe_confirmation.py --repo FROZEN_SOURCE --run NEW_RUN --prior OLD_TRANSFER_RUN --refit OLD_REFIT_RUN --data RAW_DATA --output FRESH_AUDIT_JSON`，CPU-only，不导入生产分析模块或调用encoder。

完整运行根：`kliang-server:/data/disk1/home/kgliang033/runs/probe_confirmation_v1_20261028/`。`source/`保存冻结运行源码，`run/`保存全部原始数组、编辑描述、模型、预测、预算和回执。仓库保存compact JSON/ledger及小型固定读出预测NPZ；原始query/parity maps NPZ在服务器，完整身份见[artifacts](run/inference/artifacts.json)，没有删除。旧transfer/refit根分别为同服务器`runs/probe_transfer_v1_20261028/run`和`runs/probe_refit_v1_20261028/run`。

## 方向性CPU诊断：增益为何小

**完成；零新增encoder、零拟合，累计仍3978次。** [分析计划](direction_diagnostic/plan.json)在这轮诊断计算前固定，但两批结果均已被观察，所有发现属于post-hoc探索，不能重新包装为独立确认。旧24来源仅用原OOF预测，新16来源用全部固定状态，先计算绝对误差再按来源等权汇总。[实现复核](direction_diagnostic/review.json)、[结果](direction_diagnostic/run/results.json)、[160条来源明细](direction_diagnostic/run/source_losses.jsonl)、[执行回执](direction_diagnostic/run/receipt.json)与[独立复算](direction_diagnostic/run/independent_audit.json)齐备。

| 训练→评价算子 | 旧24来源OOF改善 | 新16来源改善 |
|---|---:|---:|
| shift→shift | +3.399% | +2.592% |
| shift→flip | +1.925% | +1.540% |
| flip→flip | +1.506% | +0.0004% |
| flip→shift | +0.331% | −1.735% |

这里的百分比都是相对simple读出的MAE下降，不是检测AUROC/AP的百分点。新数据同算子总体增量对应raw MAE从0.012219降至0.012106（仅0.000113）；尚无实际缺陷检测收益证据。

**更重要的参考检查：** 始终预测“编辑响应变化=0”的zero-reference，在新来源跨算子汇总MAE为0.014005，当前probe为0.015503，反而高10.694%；旧OOF亦高12.364%。问题主要在flip→shift：新probe误差0.014935，zero为0.008984，高66.24%。zero是本轮新增的事后诊断参考，不是已确认新方法，也不是输出所有图正常的异常检测器；原确认协议及INCONCLUSIVE不改写。原训练目标均值参考同样已完整报告，它不是MAE最优常数。

**目标尺度线索：** 新来源shift/flip的平均绝对目标响应分别为0.008984/0.019026，相差2.12倍；旧来源为0.008435/0.018796，相差2.23倍。方向差异与这种跨算子尺度差相容，但未通过干预证明尺度或截距失配就是原因。当前固定readout的跨算子适配问题，比单纯要求更低的显著性门槛更值得诊断。

**分布与结构检查：** 23个控制量的训练1%–99%经验区间越界率，旧各方向约4.05%–4.34%，新约4.16%–4.55%，没有明显整体跃升；这只是边际描述，不能排除联合分布变化或模型不适配。四个结构量固定为clean ROI均值、灰度纹理std、平均梯度、整图keep占比，全部按旧96个唯一锚点中位数分层，未搜索阈值。新来源全部32个分层单元中，效应范围−3.71%到+3.40%；没有出现明显的大幅收益区间。flip→shift的8个分层全部为负。分层可能共享来源，不是互斥独立人群；少数分层正值不改变主判定。

**本轮建议：** 当前收益偏小且未可靠确认，不值得继续扩大现有raw-delta固定ridge方案以追求CVPR性能主张。保留shift训练方向的小幅一致增量与目标尺度不对称，作为有边界的研究线索；若以后保留探针概念，需另立“跨算子响应标定是否改善迁移”的可证伪假说，并保留zero/强简单参考。该建议不授权新增拟合或GPU，本次按计划到此结束。可将现有对照和失败边界纳入P3分析，但不替代实际检测与定位要求。

独立审核覆盖160个来源条目、96次原训练状态检查、64个旧/新分层及3517个数值，最大误差4.86e−16，输入未变；2项来源权重回归测试通过。生产分析约0.161秒（CPU，不含加载环境），审核同样零encoder/零拟合。

复现：`python scripts/research/analyze_probe_direction.py --repo SOURCE --output FRESH_RUN`；独立审核：`python scripts/research/audit_probe_direction.py --repo SOURCE --run RUN --output FRESH_RECEIPT`。远端根`kliang-server:/data/disk1/home/kgliang033/runs/probe_direction_diagnostic_v1_20261028/`，固定源码版本`40be6fe`。这轮结束，不追加分层、选择器或再训练。
