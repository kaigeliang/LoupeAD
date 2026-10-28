# 局部探针跨算子预测小规模验证

当前状态见TASKPLAN；已通过独立协议复核和5项CPU检查并封存，尚无研究结果。科学合同见[冻结协议](protocol.md)、[机器配置](protocol.json)，输入及源码身份由[freeze.json](freeze.json)绑定。

本轮最多4000次前向，计划3400；研究预测收益、位置机制和baseline替换分开。保留历史负结果，不更改报告/Overleaf。

入口：`python scripts/research/run_probe_transfer.py {prepare,infer,analyze} --data RAW --assets ASSETS --output RUN`。prepare仅CPU；infer只在复核封存后运行，拒绝已有ledger/inference目录；analyze只读取完整工程回执和保存响应。原始数组保留服务器，紧凑结果随本分支交付。
