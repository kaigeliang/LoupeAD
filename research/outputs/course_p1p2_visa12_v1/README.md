# VisA 新增六类 P1/P2 执行

本轮在已接受数据协议后，按用户“复核完毕，开始跑”授权执行新增六类基线。当前状态、分支与PR统一见 [TASKPLAN](../../../TASKPLAN.md)。执行设置固定于 [protocol.json](../../course/visa12_baselines/protocol.json)，输入保留 [已审manifest](../../course/visa12_v1/manifest.json) 原字节；不把其中历史P3提案当运行许可。

## 范围与解释

新增 `macaroni1/macaroni2/pcb1/pcb2/pcb3/pcb4`，共174 class-config：ECC/no-alignment各6、AE6、AD common/native各72、AC common/native合计12。模型设置、normal-only checkpoint选择、100 calibration阈值及几何沿用旧P1/P2；reference从AE fit嵌套抽样，验证64另计。来源与历史暴露保持审计结论，不能将新增六类称独立holdout。（V12-M01/P01–P04，见[基线证据](../../course/visa12_v1/baseline_plan.json)）

## 执行隔离与门槛

服务器独立目录 `~/projects/aiaa3201-member-b-baselines`；新data位于 `data/visa12/raw`，新run/cache位于 `runs/course_p1p2_visa12_v1`。weights/third_party读取旧固定资产，禁写pycache，不下载或重训foundation模型。代码复制数值逻辑到独立版本，不改变旧模块全局变量。每份输出/缓存绑定源码、数据、协议、权重及环境identity，恢复时不匹配即失败。

先materialize并逐文件哈希验证，再执行normal-only AD/AC parity；parity失败不继续正式矩阵，不选参数。模型阶段串行使用一张RTX A6000；任何异常停止整条流水线并保留失败回执。CPU评价在分数冻结后读取GT。原六类复用有单独CPU审计：重新核对当前文件内容、image与pixel指标，并将数值复用资格和历史字节连续性分开记录；数值核验未通过不得生成声称完整的十二类结果。

## 成本与交接

历史估算模型阶段约2.1单卡小时，新增主maps未压缩约39GiB，至少预留60GiB；这是 OUR_HYPOTHESIS / UNVERIFIED，非实测或上限，完整CPU指标/IO/重试另计（V12-C05）。启动/结束、GPU UUID、PID、源码commit、各阶段exit code与实际占用见运行回执；没有回执不得称完成。P3、DPM、AD2及报告写作不在本轮范围。

## 启动验证与复现

[V12B-TEST-001](prelaunch_checks.json)：服务器原生 Python3.11 / NumPy1.26.4 上22项测试通过；六合成类的新旧评价器指标、预测与components逐字段相同；缓存污染、预算、复用门槛和seed SD检查通过。14条warning来自第三方Matplotlib/Pyparsing弃用提示。GPU parity是后续流水线门槛，不由这些CPU检查代替。CPU测试接入的本地NumPy2.4兼容问题未改动冻结metric kernel，正式运行使用服务器原环境。

[V12B-PREFLIGHT-001](preflight.json) 保存数据、官方源码与权重内容核验；[V12B-RUN-001 启动快照](launch_receipt.json) 保存观察时刻的阶段、PID和固定运行源码。快照不是实时状态，服务器 `research/outputs/course_p1p2_visa12_v1/execution_receipt.json` 持续更新；当前交接以 TASKPLAN 为入口。后续仅文档/回执提交不更新运行中的源码目录。

服务器执行命令（同一run仅允许一条流水线）：

```sh
cd /data/disk1/home/kgliang033/projects/aiaa3201-member-b-baselines
PYTHONDONTWRITEBYTECODE=1 /data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python -u scripts/visa12/run_pipeline.py \
  --legacy-root /data/disk1/home/kgliang033/projects/aiaa3201
```

正式启动以独立进程组脱离SSH，日志写 `runs/course_p1p2_visa12_v1/pipeline.log`；逐阶段日志在 `logs/`，资源采样在 `resources.jsonl`。`execution_receipt.json`记录PID、阶段、源码和exit code。不要重复启动；失败后先检查回执，原预测与失败日志保留。模型阶段之后的新六类评价、旧六类CPU pixel重算与汇总按固定顺序自动执行。

旧六类historical stat摘要与当前不一致，所以复用审计显式使用 `--recompute-pixels`。其在同一遍当前map读取中重新核对image及pixel数值并对照Git冻结成绩；即使通过，也不声称历史文件字节连续性已获认证。大型prediction hash清单保留服务器，不提交Git。

AE wall time包含逐样本RGB缓存内容哈希核验，不能直接当成与旧训练无额外开销的效率比较。完整报告仍需单独安排isolated efficiency、pixel oracle/嵌套reference核验和案例审阅；流水线完成标记只代表矩阵评价，不冒充report-ready。

## 恢复修复与版本边界

PR #4 审查后修复两处中断恢复问题，验证见 [V12B-RESUME-001](resume_checks.json)：30 项 CPU 测试通过，包含新增的 8 项恢复检查。AE 将 sampler 与 worker 的随机数生成器分离，保留原连续训练的首次 shuffle 和后续 epoch 顺序；checkpoint 保存独立 `sampler_rng`。三个 seed、两个 epoch 恢复点的合成 CPU 检查验证样本顺序、损失和最终参数逐项一致；seed 17 使用正式设置的四个 persistent workers。该检查不冒充真实 GPU 模型恢复验证。

新版流水线每次启动分配独立 `reuse_audits/<attempt_id>/`，将本次审计回执传给汇总。`pipeline_attempts/<attempt_id>/` 保留本次完整执行回执及启动前的原回执，顶层 `execution_receipt.json` 仍供实时读取。审计失败、审计成功但汇总失败两种重跑均通过合成流程检查；旧审计目录和失败证据原样保留。每次成本只属于对应 attempt，跨次成本需合计各次回执，不能只读最新一次。

运行版本 `43b8a2d` 仍可从 Git 恢复，启动快照和原 prelaunch 回执仅证明该冻结版本。修复不部署到正在运行的目录，也不迁移其 checkpoint 或缓存；新旧源码身份不同，跨版本复用继续拒绝。复现原实验使用原 commit；使用新版恢复能力须从新版开始独立运行。若旧版实验中断，先保留失败现场并单独审查恢复，不能通过替换源码或重写 identity 强行续跑。

## 本轮完整矩阵与补充核验

原流水线于2026-10-23 22:04（Asia/Shanghai）结束；[执行回执](execution_receipt.json)、[汇总回执](evaluation_receipt.json)、[十二类表](tables/macro_mean_std.csv)保存新六类/旧六类/全十二类及三seed sample SD。348 class-config齐全，无缺项或binning-review项。大型预测保留服务器，原CSV的CRLF字节保留以匹配冻结哈希。

[补充核验](closeout/verification.json)逐文件检查52,258条新预测、独立重算图像指标，32,436项嵌套map/score检查最大违反0；十二类macro独立复算通过。[旧六类复用](reuse_audit/reuse_receipt.json)重算当前像素指标与历史冻结值一致，但历史每文件字节连续性仍UNKNOWN。

[新六类exact pixel oracle](closeout/pixel_oracle_validation.json)覆盖7配置×6类，每组固定4正常+4异常，仅为数值精度资格，不能称全数据exact排序。[20个案例](closeout/gallery/receipt.json)及四页图已由Codex视觉复核，保留分类与逐例说明，不冒充人工审批；主要包括细点/细线/引脚漏检、正常轮廓/元件及背景热点误报。每图热图独立色标，只用于描述，未调整阈值。

[最终收尾回执](closeout/receipt.json)为BASELINE_CLOSEOUT_VERIFIED。[独立计时汇总](closeout/efficiency_summary.csv)覆盖78个class-config、624计时图、156 warm-up；各阶段无其他GPU进程且无本项目CPU审计并行，正式分数误差0。common448 AD K4为65.60ms/图，AC为131.56ms/图；native几何分别为152.79/195.44ms，不混作同分辨率对比。旧六类计时保持历史身份，不称新鲜十二类联合计时。

首轮记录保留 `closeout/efficiency/`，当时有CPU审计并行且模型模块哈希字段沿用旧路径，不能作为最终效率/来源证明；最终 `closeout/efficiency_isolated/` 已修正来源并独立重测。按 `python3 scripts/closeout/summarize.py` 复算本收尾回执。当前状态只看TASKPLAN。
