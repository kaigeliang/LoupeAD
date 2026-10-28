# Capsules 新来源确认

状态：FROZEN_BEFORE_NEW_SOURCE_INFERENCE；独立协议/名单复核通过，13项CPU测试通过，尚无新GPU结果。用户授权剩余600次前向内确认，计划578、累计3978。

冻结范围与停止条件见[协议](protocol.md)和[机器参数](protocol.json)。只用此前72个固定状态评价16个新来源，零重新拟合；跨算子相对MAE为主终点。研究增量与baseline替换分开。

执行：`scripts/research/run_probe_confirmation.py prepare|infer|analyze`，均显式传入 `--data --assets --prior --refit --output`。原始数组与运行源码保存在服务器独立 run 根，结果完成后在本页记录确切路径及验证回执。
