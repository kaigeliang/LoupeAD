# D043 A–F有限筛选：复现与已有产物核验

方案：[D042设计](P3_AF_SCREENING_PLAN.md)；精确执行：[D043说明](P3_AF_EXECUTION.md)；结果：[完整报告](../research/outputs/course_p3_af_v1/README.md)、[方向结论](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md)。原始数组、feature、head、bank及日志保留在服务器 `runs/course_p3_af_v1/`，Git只保存源码、metadata、表、图和回执。

## 已有结果：优先只读核验

服务器项目为 `/data/disk1/home/kgliang033/projects/aiaa3201`，依赖环境沿用已锁定的P1/P2环境：

```bash
export TASK_PYTHON=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$TASK_PYTHON" -m unittest discover -s tests -p 'test_p3_af*.py'
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$TASK_PYTHON" scripts/course/verify_p3_af.py
```

verify会重新检查数据/公式/来源，写入本轮独立核验回执；若要保留旧回执字节身份，应在独立副本执行。它不训练或运行图像encoder。`check_p3_af_numeric.py`另含六次AC image forward，是GPU数值核验，不能当CPU命令自动执行。源码/环境/参数与原输出不同需另行记录，不能覆盖原回执伪称同次核验。

## 完整重跑：使用隔离的新工作副本

**不要在已有冻结 `course_p3_af_v1` 结果目录直接重跑。** 某些收集/评价命令会写入同名文件。先建立独立的新checkout；将该副本自带的AF便携结果移到副本外的备份目录（仅操作自己的副本），使新AF输出目录不存在；原服务器工作目录、旧结果和报告保持。该副本需要：

- 相同Git源码、`research/course/protocol.json`、六类manifest、D035 normal split与D040 primary参数/控制产物；逐项哈希由freeze/check核对。
- 官方固定source/weights以及完整六类原图/GT和materialization清单；setup说明见[课程复现](COURSE_REPRODUCTION.md)，不得将这些大资产提交Git。
- 已核验的 `runs/course_p1p2_v1/{features/common448,predictions,rgb448}`。可通过只读资产副本/链接复用，代码不改旧缓存。所有新feature/head/bank只写新副本的 `runs/course_p3_af_v1`。
- 单张CUDA GPU；启动需≥14GB free，当前进程allocator上限24%，不能终止其他任务。比较延迟时记录并发，尽量使用同条件独占窗口；本次并发观测不作为稳定加速保证。

先完成7项检查，再在新副本运行：

```bash
mkdir -p runs/course_p3_af_v1/logs
"$TASK_PYTHON" -m unittest discover -s tests -p 'test_p3_af*.py' > runs/course_p3_af_v1/logs/tests.log 2>&1
bash scripts/course/run_p3_af_pipeline.sh
```

固定阶段为freeze → audit → banks → synth → score-ad → score-ac → finalize。产生 `SCORES_FROZEN_BEFORE_LABEL_EVALUATION` 后，才允许真实GT评价：

```bash
"$TASK_PYTHON" scripts/course/audit_p3_af_assets.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$TASK_PYTHON" scripts/course/evaluate_p3_af.py --workers 4
"$TASK_PYTHON" scripts/course/benchmark_p3_af.py dino
"$TASK_PYTHON" scripts/course/benchmark_p3_af.py ac
"$TASK_PYTHON" scripts/course/benchmark_p3_af.py joint
"$TASK_PYTHON" scripts/course/benchmark_p3_af.py selective
"$TASK_PYTHON" scripts/course/verify_p3_af.py
"$TASK_PYTHON" scripts/course/check_p3_af_numeric.py
"$TASK_PYTHON" scripts/course/audit_p3_af_visibility.py
"$TASK_PYTHON" scripts/course/collect_p3_af.py
"$TASK_PYTHON" scripts/course/replay_p3_af_strong_control.py
"$TASK_PYTHON" scripts/course/report_p3_af.py figures
"$TASK_PYTHON" scripts/course/report_p3_af.py gallery
```

资产审计也可在预测前执行，要求原图与RGB cache逐像素一致、GT只hash；本次另保留其在初始hash审计后、真实GT评价前完成的具体顺序。上面阶段也可由更新后的finish_p3_af.sh串接；它在已有completion_receipt时拒绝覆写，并停在artifacts_complete_visual_review_pending。必须实际查看新图、写本次视觉记录/结论后才运行 `report_p3_af.py report`。

本轮最初执行的串接脚本保存在结果目录executed_finish_p3_af.sh，原postprocess_exit为complete/0；额外资产/数值/可见性、便携收集与AD-B2补表由本轮明确执行的独立命令完成。更新后的串接仅合并已完成步骤并增加防覆写/审阅停止保护，没有改变本轮模型、分数、阈值或指标。

## 报告与核验口径

- 六类、每seed一个K4 detector，seeds17/29/43不是推理ensemble。相同100 target normals分50fit/50threshold；rank49、strict `>`，实际FPR不保证≤5%。本轮未增加D041的918个normal。
- A为448 canonical RGB后的672尺度，不是从原始高分辨率直接取672；B沿用原PCA proxy，不能把mask叫真值；C只用K4 normal source，8个变体不是8张独立图片。C生成/训练与source split、200更新上限见执行协议。
- 原生AD_B1、旧AD-P和D/E-mean均保留；不能只拿一个有利对照。D的地图仍为AD，F uncertain不是TP。
- 所有21臂在四条件都评价，图像/像素及成本分开。Pixel histogram两分辨率及exact子集敏感性超过0.001时，全量exact修复评价；不改变方法。原始小GT组件在原图坐标检查，GT裁切另计。
- 条件paired bootstrap2000次，共享图像索引跨seed/臂/条件；不把三seed当独立图像扩样。全部是已暴露development，不是独立确认。
- 查看固定24案例/六页和12份synthetic示例后再写实际视觉记录；生成图不等于审阅。新重跑不得沿用旧agent的visual-review完成标签。方向判断不是自动由单一AUROC选赢家。

阶段状态看 `runs/course_p3_af_v1/{pipeline_exit,postprocess_exit,progress}.json` 与 `logs/`；效果、执行完成、数值正确、视觉审阅和最终报告/提交分别记录。固定矩阵完成即停止，不追加参数、K、类别或训练。
