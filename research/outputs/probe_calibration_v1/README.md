# 响应能量参数化与稳健读出

状态：FROZEN_BEFORE_CPU_REPLAY；独立协议/实现审核通过。本轮用户授权尝试响应标定方向；复用已有capsules来源，不新增encoder。已知两批结果参与设计，本轮始终是探索回放。

固定[协议](protocol.md)/[参数](protocol.json)为2×2参数化/损失×simple/probe/shuffle，主recipe energy_huber；3744次读出拟合+48个参考估计，600秒CPU上限。读出改善与探针增量分开，5%/10%仅实用目标，不是研究价值门槛。旧结果保持，阶段B/GPU不自动启动。

生产入口：`python scripts/research/run_probe_calibration.py --output FRESH_RUN`。执行前需要输入/源码封条及独立复核，拒绝既有输出。
