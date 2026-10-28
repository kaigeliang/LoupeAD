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

## 已授权的方向性CPU诊断

用户于本轮结果讨论后授权检查收益为何小且方向不对称；当前准备执行[固定分析计划](direction_diagnostic/plan.json)。复用旧24来源OOF和新16来源的保存预测，新增encoder=0、拟合=0。检查目标尺度及无新增拟合参考、23控制量训练经验范围、四个结构量按旧96锚点中位数分层。原新来源结果现已被观察，后续诊断均属post-hoc探索，不再作为独立确认；不训练分流器、不挑阈值、不删除困难样本、不自动阶段B。
