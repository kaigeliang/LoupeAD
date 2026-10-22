# P3 正常热点校正复现（D037）

这是 D036 固定方案的执行记录。主候选 H 与简单对照 C 使用原缓存；未新增模型 forward、训练或 GPU 工作。全部960张官方测试图已经暴露，结果属于 development evidence。原方案、D035 源码和结果不覆盖。

## 输入与环境

- 服务器仓库：`/data/disk1/home/kgliang033/projects/aiaa3201`。
- Python：`/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`；NumPy 1.26.4。
- 输入：`research/outputs/course_p1p2/manifest.json`、D035 导出、`runs/course_p1p2_v1/predictions/`。四配置为 AC common448 与 AD common448 K4 seeds 17/29/43。
- 每配置960 test + 600 calibration；共6240缓存地图、12480原始NPZ/JSON文件。主划分每类50 fit/50 threshold，预算为 K+100（AC使用100 target normals）。
- 设置 `CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。流程最多两CPU worker；全量exact像素排序始终单进程逐类。
- 约20GiB主派生地图保留服务器 `runs/course_p3_hotspot_v1/maps/`，不提交Git。拟合数组在同目录 `fits/`；便携分数/指标/回执在 `research/outputs/course_p3_hotspot_v1/`。

## 冻结顺序与命令

以下命令在上述服务器仓库根目录及指定 Python 环境执行。

```sh
python -m pytest -q tests/test_p3_readout.py tests/test_p3_hotspot.py tests/test_p3_hotspot_pixels.py
python -u scripts/course/run_p3_hotspot_pipeline.py
```

原流程先冻结执行协议、16个scalar分割及原主划分/4个空间分割，再导出分数，最后读标签评价。`execution_protocol.json`绑定评分/评价源文件与固定方案SHA；`score_receipts/`绑定导出；原B0–P逐值复现。

本轮原流程因AD的H地图数值跨度过大，在预定0.001像素近似精度门槛停止。三个AD seed的cashew/chewinggum/fryum共9行失败；失败part完整保存，既不是方法成绩通过，也不是模型运行失败。按原计划“精度不够则修复评价”完成既定矩阵：

```sh
python -u scripts/course/run_p3_hotspot_recovery.py
python -u scripts/course/resolve_p3_hotspot_pixel_precision.py --all
```

`recovery`验证并复用已完成的评分，仅补齐固定辅助分割、缺少的pixel part及独立复算。精度修复先保存独立 `pixel_precision_protocol.json`，只对失败行计算全测试图、全448像素的exact tied-score曲线。原始9行失败数据、72个子集检查及SHA保留。最终表的63行是已通过双bins/子集核验的histogram，9行是全量exact；不放宽容差，不改变分数、地图、阈值或参数。

```sh
python scripts/course/run_p3_hotspot.py verify
python scripts/course/verify_p3_hotspot.py --portable
python scripts/course/verify_p3_hotspot.py --maps
python scripts/course/report_p3_hotspot.py
python scripts/course/finalize_p3_hotspot.py --server-audit
```

`--portable`只需要源码、便携输出与既有P1/P2/D035导出，可本地复算；`--maps`需服务器原始缓存、拟合及派生数组。独立空间复算使用手工线性分位数和另一条公式计算路径。两者通过不代表统计改进门槛通过。

报告脚本固定复查首轮24例，并按image ID选择C/P和H/P的救回FN、丢失TP、新增FP，每配置每组至多2例，去重后绘图。脚本只生成待审状态；实际逐页检查后另写视觉审查记录。已经审查的案例文件禁止被脚本覆盖。不要重跑报告以清空审查记录。

## 审计与停止边界

- `server_audit.json`：全部评分/数值评价/精度修复/独立复算的SHA链，以及原pixel parts、exact结果与运行日志的可移植内容寻址副本；报告/视觉审查由各自回执覆盖。
- `source_verification.json`：原始/派生文件、分数导出和拟合文件完整性。
- `portable_verification.json`：16 scalar与5 spatial矩阵独立分数、阈值和sklearn指标复算。
- `map_formula_verification.json`：120份空间拟合及6240份主派生图逐像素复算。
- `pixel_precision_resolution.json`：9行精度修复前后值与全部原失败证据；component coverage不依赖分桶，原样保留。
- `gate_assessment.json`：AC原划分及4辅助划分的各项工程门槛、AD三个seed的迁移判据；不能挑最好split或事后换主候选。
- 2000次bootstrap区间条件于固定校准和六类；16个重划分是校准敏感性分析，不是独立重复。
- 固定矩阵结束后按结果停止，不追加alpha、下限、pooling、类别权重、K或训练。本轮GPU许可不自动扩大实验范围。
