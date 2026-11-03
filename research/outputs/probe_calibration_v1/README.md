# 响应能量参数化与稳健读出

**完成：EXPLORATORY_REPLAY。读出修正有收益，探针额外收益未建立。** 主energy_huber simple的跨算子MAE相对raw_ridge simple改善约10%；完整消融中raw_huber simple改善约14%且表现更好。新设计使用了两批已知结果，所有区间/点估计都是开发回放描述，不能冒充新的独立确认。

## 固定主比较

| 跨算子指标 | 旧24来源OOF | 已曝光16来源replay |
|---|---:|---:|
| energy_huber simple相对raw_ridge simple | +10.227% [5.455%, 16.184%] | +10.107% [5.736%, 15.019%] |
| energy_huber probe相对matched simple | +0.560% [−1.134%, 2.249%] | −1.102% [−2.761%, 0.356%] |
| energy_huber probe相对shuffle | +1.446% | −1.344% |

括号为来源配对bootstrap描述区间，未校正反复开发选择。读出修正达到事先指定10%实用目标；探针5%目标未达到，这两个目标不是研究价值或统计有效性的门槛。不能把simple读出修正记作探针贡献。主probe在两组跨算子评价的点估计均未优于zero、训练中位数和纯能量三个参考，相关区间跨零。旧原始确认仍INCONCLUSIVE，真实缺陷baseline替换仍NOT_ASSESSED。

## 完整消融与强简单参考

| simple读出（不含探针） | 旧OOF cross MAE | replay cross MAE | replay相对raw_ridge改善 |
|---|---:|---:|---:|
| raw_ridge | 0.015478 | 0.015501 | 基准 |
| energy_ridge | 0.016464 | 0.016418 | −5.918% |
| raw_huber | **0.013207** | **0.013307** | **+14.154%** |
| energy_huber（预定主方案） | 0.013895 | 0.013934 | +10.107% |
| zero-response参考 | 0.013615 | 0.014005 | — |
| train_median参考 | 0.013335 | 0.013576 | — |
| energy_only参考 | 0.013766 | 0.013761 | — |

raw_huber simple的旧OOF改善为14.669%；它在replay相对zero改善4.983%，相对训练中位数仅1.983%（旧OOF为0.955%）。因此“14%”主要衡量相对原较弱读出的修复幅度，不能等同强参考上的大幅创新收益，更不是检测AUROC/AP提高14个百分点。raw_huber属于事先指定消融，未替换冻结主recipe；这里只描述完整矩阵中的观察。

在本轮跨算子simple主比较中，energy_ridge比raw_ridge更差，energy_huber也比raw_huber更差；当前证据更支持稳健损失帮助读出，不支持将改善归因为能量参数化或声称已证明跨算子尺度差的因果机制。主energy_huber probe在replay的shift训练→flip评价增量为+0.466%，反向为−3.490%，方向代价仍存在。same-operator结果完整保留于JSON：主probe增量旧+1.059%、replay+0.562%，也不构成已确认突破。

固定λ边界完整记录在states：raw_ridge为1/10分别55/17个outer states；energy_ridge为1/10分别16/56；raw_huber为0.01/0.1/1分别3/40/29；energy_huber为0.01/0.1/1/10分别2/18/34/18。边界现象只报告，不据此扩grid；本结果仅约束当前有限矩阵。

## 建议及报告用途

保留raw_huber作为更强、成本低的读出对照；当前probe/能量参数化不进入GPU扩展。若继续科研，必须提出能在这些强简单参考之上增加信息的新假说，而不是把旧读出的10%–14%修复当作探针成功。课程P3可使用这轮2×2×3受控消融解释具体失效与改进，但本任务仍是正常图合成响应预测，不能替代实际异常检测、定位、效率和定性评价。报告/Overleaf未改动。

## 协议、预算与独立验证

- [协议](protocol.md)、[参数](protocol.json)、[53份输入身份](inputs.json)、[冻结封条](freeze.json)、[独立协议复核](protocol_review.json)、[6项CPU回归测试](cpu_checks.json)。运行前提交并推送`14c837b790a407dd489cd3d2095cd8ea2a0507c4`。
- 旧24来源按原3seeds×4outer/3inner source folds训练；16来源不参与拟合/选参。每折独立计算所有尺度，Huber残差保留原响应权重，截距不惩罚。完整4recipes×3arms运行一次，没有按结果追加参数。
- 科学运行3744次读出拟合+48次参考估计，15.919秒CPU；新增encoder **0**，累计仍 **3978/4000**。[账本](run/fit_ledger.jsonl)、[运行回执](run/receipt.json)、[模型状态](run/states.json)、[结果](run/results.json)、[预测数组](run/predictions.npz)。求解器最大梯度7.65e−7，最大迭代236，生产无失败/重跑。
- [最终独立审核](run/independent_audit_02.json)通过：另一套IRLS方法重算3744 fits+48 references，288状态、101376读出预测+25344参考预测、2176汇总值；全部λ选择一致。独立优化inner MAE最大误差1.90e−8、outer预测1.10e−7、objective gap8.60e−14；保存状态预测重放2.78e−17、汇总6.11e−16。审核60.987秒CPU，额外3792次审核估计单列，零encoder，不产生新数据证据。
- [首审核失败](run/independent_audit.json)发生在任何审核拟合前：审核器需要额外读取旧refit协议以验证fold生成盐，而最小执行源码包未带该文件。增加显式只读`--refit-protocol`及SHA核对后通过，未改生产输出、实验源码或数值容差。[修订记录](run/auditor_amendment.json)与[初版审核器](run/initial_auditor.py)保留，用于恢复首失败；并非第二轮科学实验。

## 复现与产物

生产：`python scripts/research/run_probe_calibration.py --output FRESH_RUN`，需要已封存输入/源码，拒绝已有目录。独立审核：`python scripts/research/audit_probe_calibration.py --repo FROZEN_SOURCE --run RUN --refit-protocol OLD_REFIT_PROTOCOL_JSON --output FRESH_RECEIPT`。

完整远端根：`kliang-server:/data/disk1/home/kgliang033/runs/probe_calibration_v1_20261028/`；`source/`为运行冻结源码，`run/`保留状态、预测、预算与审核。旧协议位于`runs/probe_refit_v1_20261028/source/research/outputs/probe_refit_v1/protocol.json`，SHA在修订记录中。全部小型核心产物已随本分支交付。原始图/encoder maps仍在此前run根，未修改。临时上传/审阅副本按哈希归档后清理，原始失败证据保持。
