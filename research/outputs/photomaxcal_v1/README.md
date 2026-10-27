# PhotoMaxCal-v1：parity gate stop

**状态：`STOPPED_PARITY_FAIL / CANDIDATE_EFFECT_NOT_EVALUATED`.** 本结果通过 [Draft PR #26](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/26) 交付到 `dev`。 本轮只完成正常阈值图的特征/分数采集与 clean-score parity 检查。54个 clean parity checks（18张图×3 seeds）中，最大 E_mean 绝对差为 `4.281144053874808e-6`，超过冻结门槛 `1e-6`。按协议在重算阈值、评估测试条件或访问GT前停止。这个执行门槛失败不等于 PhotoMaxCal 方法效果为NO_GO；方法效果没有被测量。

首个 GPU 尝试在任何 encoder forward 前因旧 common448 feature cache 缺失而退出。隔离重跑补上等价在线特征构造，完成 568 个 common448 reference-bank forwards、618 个 DINO query forwards和618个 AC forwards。随后发现 runner 的最终断言把18张 parity images错当成18条 seed-expanded rows；CPU-only审计确认正确是54条，并重现 parity 门槛失败。原始运行日志和所有中间标量均保留；没有重复GPU前向。远端bank 18/18 SHA-256回核通过；shared A6000 run 总时长约216秒，结束后显存恢复到360MiB used/48,191MiB free、0% utilization（仍有1个共享compute process）；[资源收尾快照](remote_retry01/resource_end.json)已保存。

## 证据与限制

- 冻结臂、效应量、阈值与forward预算见[协议](protocol.json)；输入/split/图片身份的CPU核验见[preflight](preflight.json)。
- [远端原始产物](remote_retry01/)含 normal-only scalars、bank清单与hash回核、脱敏GPU资源快照、执行源码/协议副本、失败日志、parity诊断和结果回执；[文件hash清单](evidence_inventory.json)覆盖本地完整交付。完整bank仍保存在 `/data/disk1/home/kgliang033/runs/photomaxcal_v1_retry01/`；旧runs未改写。
- [首轮失败日志](remote_initial_failed/produce.log)记录cache缺失；重跑日志保留完整encoder counts与最终断言。远端runs都在独立新目录。
- [审计源码](../../scripts/photomaxcal/audit_parity.py)仅计算clean normal parity并输出STOPPED回执；阈值效果分析脚本在clean parity gate处强制停止。
- parity组件审计显示 DINO global误差为0、DINO map-max最大误差`1.49e-8`；AC global最大误差`6.56e-7`、AC map-max最大误差`1.85e-6`，对应AC_P最大误差`5.33e-6`。数值偏差触发了预声明stop gate，未用结果调宽门槛。
- 没有生成或评价五个阈值臂、没有测试集FP/FN/Recall/FPR、没有bootstrap区间、没有pixel/map变化或small-component联合保护结论。完整VisA测试证据仍是development；无独立confirmation主张。

若后续恢复此方向，应先解释/修复 AC clean parity 数值差的来源，再另立版本并重新冻结容差与运行代码；不能把本次normal raw scores直接当成通过的校准或效果结果。

## 2026-10-27 定向来源核对：偏差原因仍未定位

旧 clean AC 分数沿 `scripts/course/run_p3_af.py::score_ac` 继承 P1/P2 产物；其原 `scripts/course/run_baselines.py::run_ac` 从 `runs/course_p1p2_v1/rgb448` 读取缓存 RGB，缓存最初由 `research/course/models.py::rgb` 的 PIL 双线性缩放生成。本轮 `scripts/photomaxcal/produce.py` 对 clean 图直接调用同一 `models.rgb`，再使用相同 CLIP 归一化和输出计算。源码相似不能证明实际输入字节或浮点内核一致。旧流程 `run_baselines.py::init` 使用6个 Torch CPU线程、seed 17；本轮运行初始化为2线程、seed 20261027 并启用 deterministic algorithms。这些差异仅为 `CODE_OBSERVATION`，尚无证据证明哪一项导致误差。

仅针对这一路径核查：旧 `rgb448` 目录在本地稳定副本与 kliang-server 项目路径均不存在；`course_p3_af_v1/input_inventory.json.gz` 中没有 `rgb448/` 条目，因而目前无法据该清单核对18张 parity 图的历史缓存像素。没有读取确认表现、重跑模型或重新计算候选阈值。现有回执仍为 `STOPPED_PARITY_FAIL / CANDIDATE_EFFECT_NOT_EVALUATED`；在取得可验证的实际输入或数值原因前，不恢复该候选、不放宽旧门槛。
