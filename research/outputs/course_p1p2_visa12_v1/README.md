# VisA 新增六类 P1/P2 执行

本轮在已接受数据协议后，按用户“复核完毕，开始跑”授权执行新增六类基线。当前状态、分支与PR统一见 [TASKPLAN](../../../TASKPLAN.md)。执行设置固定于 [protocol.json](../../course/visa12_baselines/protocol.json)，输入保留 [已审manifest](../../course/visa12_v1/manifest.json) 原字节；不把其中历史P3提案当运行许可。

## 范围与解释

新增 `macaroni1/macaroni2/pcb1/pcb2/pcb3/pcb4`，共174 class-config：ECC/no-alignment各6、AE6、AD common/native各72、AC common/native合计12。模型设置、normal-only checkpoint选择、100 calibration阈值及几何沿用旧P1/P2；reference从AE fit嵌套抽样，验证64另计。来源与历史暴露保持审计结论，不能将新增六类称独立holdout。（V12-M01/P01–P04，见[基线证据](../../course/visa12_v1/baseline_plan.json)）

## 执行隔离与门槛

服务器独立目录 `~/projects/aiaa3201-member-b-baselines`；新data位于 `data/visa12/raw`，新run/cache位于 `runs/course_p1p2_visa12_v1`。weights/third_party读取旧固定资产，禁写pycache，不下载或重训foundation模型。代码复制数值逻辑到独立版本，不改变旧模块全局变量。每份输出/缓存绑定源码、数据、协议、权重及环境identity，恢复时不匹配即失败。

先materialize并逐文件哈希验证，再执行normal-only AD/AC parity；parity失败不继续正式矩阵，不选参数。模型阶段串行使用一张RTX A6000；任何异常停止整条流水线并保留失败回执。CPU评价在分数冻结后读取GT。原六类复用有单独CPU审计：本轮内容与image指标复核和历史pixel核验的继承范围分别记录；lineage不足不得生成声称完整的十二类结果。

## 成本与交接

历史估算模型阶段约2.1单卡小时，新增主maps未压缩约39GiB，至少预留60GiB；这是 OUR_HYPOTHESIS / UNVERIFIED，非实测或上限，完整CPU指标/IO/重试另计（V12-C05）。启动/结束、GPU UUID、PID、源码commit、各阶段exit code与实际占用见运行回执；没有回执不得称完成。P3、DPM、AD2及报告写作不在本轮范围。
