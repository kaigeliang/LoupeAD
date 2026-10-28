# 探针分组交叉拟合：CPU开发性验证

FROZEN_READY，独立合同复核及4项CPU检查通过，尚未执行实际矩阵。用户授权去确定冗余、按来源分组交叉拟合，并在训练折内选正则化；[科学合同](protocol.md)与[机器配置](protocol.json)在执行前独立审核、封存。旧[probe-transfer](../probe_transfer_v1/README.md)结果保留。

仅复用96来源已保存响应，计划4320次闭式ridge拟合、82944条预测、0新增encoder/GPU前向。所有来源已用于开发；新结果不称独立确认，不作baseline替换判断。

入口：`python scripts/research/run_probe_refit.py {prepare,execute} --input OLD_RUN --output NEW_RUN`。prepare封存来源划分，execute需要freeze.json，拒绝已有attempt。结果及独立复核将在本入口汇总。
