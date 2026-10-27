# 同参考锚点跨深度筛查：导入顺序工程修订 v1.1

**状态：FROZEN / NOT_RUN。** [v1首次尝试](../cross_depth_anchor_screen_v1/README.md)在模型加载前出现ModuleNotFoundError，0编码、0训练、无分数；独立版本只把 `src.utils` 导入移到冻结模型加载之后，并固定[原失败日志](../cross_depth_anchor_screen_v1/attempt01/anchor01.log)哈希。候选公式、完整输入、对照、决策和604前向预算不变。原失败记录不覆盖，不作为性能失败。参见[冻结协议](protocol.json)。
