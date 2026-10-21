# 主方向最小诊断：CPU准备交接

2026-10-21。**接口与合成检查已准备；真实诊断WAIT_FOR_USER_GPU_COMMAND，模型效果NOT_RUN。** 没有实现自适应插件、运行encoder、加载新权重、训练或解码confirmation；旧旋转/三模型执行计划不自动恢复。

## 本次补齐

- `research/diagnostics/spatial/stages.py`：接已有AD/AC `DiagnosticRecord`，保存native、AD可选pre-mask、AC可选逐层、插值后prepost、原版post。原生image score单列保留。NPZ禁pickle，JSON记录shape/dtype与SHA256，读取复验；文件不覆盖。GT只在evaluator后接入。
- `geometry.py`：显式original/resize/crop/native/map坐标；原图8连通域ID保留，原始组件面积与native fractional occupancy单列；裁剪/alias导致不可见时记NOT_COVERED。AD原版把裁剪后网格伸展回原图的行为不被暗中修正。AC方形resize不能当成AD保比例crop。
- `baselines.py`：七个固定控制，均不调用encoder：原版post、不平滑、sigma2、U/V各半、3×3局部max、正常MAD尺度的bilateral、固定Laplacian。原版sigma4的map直接取缓存，不重新算一个近似版本。
- `evaluation.py`：固定32正常ID的16+16切分；正常统计与阈值独立；strict `score > threshold`；正常数量不足时阈值状态UNATTAINABLE，不伪造1%误报率。输出image AUROC/AP/FPR/Wilson区间、pixel AUROC/AP、按区域平均的AUPRO@0.30、逐组件峰值/局部对比/命中/覆盖率、背景误报与成对恢复/损害。支持按图片、按(class,label)分层的paired bootstrap。
- `reporting.py`：按model/class分组，macro平均而非跨类混合原生分数；导出JSON和component/native/paired CSV。非合成缓存必须绑定冻结role partition。官方image head与辅助map-max image score分开。

这些接口消费**已经算出的数值**，不提供GPU入口。既有GPU runner尚未更新为本次协议；不能声称一条GPU命令已可直接完成新诊断。未来接线必须同时为两组正常校准图导出maps，不只导出query maps或image scalars。

开发接线顺序为：已有scoring adapter返回record → 用显式Geometry调用 `stages.from_record` → export/cache → `StageBundle.load` → 用冻结partition调用 `reporting.evaluate_records` → `export_report`。Annotation只在最后的evaluation端提供；每个model/class必须具备完整fit、threshold、query三种角色。旧简化record中只有input_hw时不能自动猜crop和map frame。

## 固定简单控制

| arm | 精确操作 |
|---|---|
| official | 原始缓存V，逐值保持 |
| no_smoothing | 缓存U，不重跑插值 |
| gaussian_sigma2 | U，sigma2，SciPy reflect/truncate4 |
| fixed_half_mix | 0.5U+0.5V |
| local_max3 | U的3×3maximum filter，reflect |
| bilateral | 9×9，spatial sigma2输出像素；range sigma为正常fit图逐图MAD的中位数；OpenCV REFLECT_101 |
| laplacian_fixed | U−0.25×Laplacian(U)，SciPy reflect；无clip，无minmax；不是PR-Net复现 |

正常尺度按图片等权，不把大图的patch当更多独立样本。全部基线共享fit和threshold IDs。正常图分配算法与冻结清单见[frozen_partition.json](frozen_partition.json)，只读元数据，不重选数据。

## 评估解释与边界

1. AD/AC原生image score都不从Gaussian后图计算，因此空间基线不改变它；修改map-max readout的数字只列作辅助控制。
2. 指标框架先声明model map frame。`full_map_frame`包含该输出frame中的全部GT；`covered_diagnostic`另施加有效几何域。两者不冒充课程统一原图benchmark；若模型crop/resize丢失组件，源组件分母、NOT_COVERED和原因仍报告，不能只挑covered成绩。
3. AUPRO使用每区域等权、正常像素FPR、相同分数整组阈值、FPR处线性插值，再除0.30；不是普通pixel recall。无正/负类或无区域时返回明确空值/状态。
4. bootstrap重采样单位是图片，同图全部regions一起；置信区间仅作小pilot描述，不据此自动判断创新或显著性。开发标签不能回流到正常统计/阈值。
5. 16张threshold normals的尾部分辨率约1/17；每类12张开发normal的FPR步长8.33个百分点，10%只是粗粒度目标。增加32张目标normal后，AC不再严格target-data-free；AD也不能叫严格总预算K-shot。

## CPU检查与回执

[preparation_receipt.json](preparation_receipt.json)记录当前测试、代码哈希、原有preflight和数据/权重/source pins保持情况。[cpu_tests.xml](cpu_tests.xml)为机器可读结果；合成maps和详细评估JSON保留在忽略提交的cache中，数字不是VisA效果。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_spatial_diagnostics.py

CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/diagnostics/check_spatial_cpu.py \
  --synthetic-only --output cache/spatial-selfcheck-new

python3 scripts/diagnostics/preflight.py --preflight
```

自检output必须为新目录。CLI没有input image、checkpoint或GPU执行参数；缺少synthetic-only时先拒绝，尚未导入数值模块。测试在独立进程阻断torch/torchvision/faiss/PIL依赖，验证合成CLI仍可完成；另用旧AC adapter的合成tokens验证新bridge，不运行任何encoder。

旧 `research/diagnostics/interface.py/evaluate.py/adapters.py` 等均未修改，保留原资产回执。后续真实执行还需指定GPU主机、冻结CUDA环境、原生一致性smoke、编码/时间上限与新的明确授权；confirmation继续封存。

PR-Net审查见[重叠与全文缺口](../literature_review/prnet_overlap.md)。宽泛重叠已确认，精确公式/消融受全文访问阻塞；当前只准备诊断，不宣称新方法已成立。
