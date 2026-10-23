# D050 DPM v1：复现与执行记录

当前状态以`research/outputs/course_p3_dpm_v1/README.md`和最终回执为准；本文件不把运行中任务标为已完成。D049原设计及D050原执行协议已封存，保留其历史文字。训练精确源码另在第一次梯度更新前封存。

## 环境与输入

远端工作目录`/data/disk1/home/kgliang033/projects/aiaa3201`，Python为`/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。GPU为A6000 49GB；运行时允许使用全部空闲显存，不终止其他任务。运行快照在`runs/course_p3_dpm_v1/resource_*.json`。

固定DINOv2-S/14、旧A的448及canonical448放大672特征、K4三seed、完整旋转参考bank。50fit中的40源图用于适配、10源图留出；另50threshold不参与S0。特征不支持脱离原几何/normal split混用。

原正常输入检查见`normal_input_audit.json`与`normal_input_inventory.json`；新数据检查见`synthetic_input_audit.json`、`feature_inventory.json`和`metadata_inventory.json`。文件哈希和图组记录均须一致，不以路径名称作为来源证据。

## 固定执行顺序

```bash
python scripts/course/run_p3_dpm_data.py freeze
python scripts/course/run_p3_dpm_data.py prepare
python -m unittest tests.test_p3_dpm tests.test_p3_dpm_training -v
python scripts/course/audit_p3_dpm_data.py
python scripts/course/train_p3_dpm.py train
python scripts/course/train_p3_dpm.py evaluate_s0
python scripts/course/verify_p3_dpm_s0.py
```

`freeze`前的旧正常/参考输入审计已通过，回执必须存在。训练只保留最终1000步checkpoint，完成配置由checkpoint SHA与逐配置回执联合识别；不能只按文件存在跳过不完整训练。全六类、三seed、六学习臂共108,000个每臂更新。S0另评identity M1；AD-P M0只在S1中比较，因此S0共126行，不能冒称已完成真实八臂576行。

实际开始时使用`run_p3_dpm_s0.sh`，等数据exit0后执行测试、审计、训练及S0评价。退出记录、日志和成本均独立保存。S0不通过时不运行真实测试、新扰动或384正常审计；只有全部预设条件通过才能进入下一阶段。

## 等价调度优化

`dpm_masked_backend.py`只省略原式乘固定二值mask后必为零的query行；query/reference对称映射、完整bank、FP32计算、梯度目标、batch来源数及步数均不变。六类正常样本上使用非零适配器核验完整地图和梯度，回执为`masked_backend_preflight.json`。FP32运算形状改变允许预登记容差内舍入差，不宣称逐bit相同或所有后续训练轨迹bitwise等同。

首次配置按原脚本完整训练。`resume_p3_dpm_masked.py`等待该配置最终checkpoint和回执，检查SHA后结束原进程，保留原退出记录，然后从未完成配置继续。已完成模型不重训；调度切换不是科学结果触发，不依赖早期资格结果。完成与否由`scheduling_resume.json`和最终退出记录确认。

```bash
python scripts/course/dpm_masked_backend.py verify
python scripts/course/dpm_masked_backend.py train
python scripts/course/dpm_masked_backend.py evaluate_s0
```

另进行了正常样本上的低秩点积展开计时，`algebra_schedule_benchmark.json`记录该分支更慢且存在少量最近邻近似并列的FP32索引差异，因此**不用于训练或最终评分**。它不是新增方法臂，不计入科学消融；GPU耗时单独披露。

## 数据适用范围

预设5280个编辑中3694有效、1586排除。排除主要为增亮饱和（1583组）；其余为前景可见编辑不足1组、编辑后饱和2组。六类实际参与合成训练来源依次为20、20、21、20、20、40。前四个20源类别仅有gain0.8，cashew另有1个gain1.2源；不能称全部40来源或充分双向曝光训练。分支median/IQR、整图loss IQR及q90使用全部40张训练正常图；局部loss IQR需要有效编辑区域，因此仅基于有有效编辑的训练来源（20/20/21/20/20/40）。留出10源不参与这两类统计。

六类各三个首个有效编辑例已实际查看并记录`synthetic_visual_review.json`。前景为PCA代理，仍有物体开口/边缘和背景内容；copy-move可能明显强于训练编辑。sham字节相同，损失严格为0，只是流水线检查，不能作为已验证的训练贡献。

S0的60个留出正常来源、多个编辑、两个视图和三个参考seed不是独立样本集合。`verify_p3_dpm_s0.py`从标量原始读出重算阈值/增量/指标/门槛，对最终UV矩阵作完整SVD检查，并以原始来源为配对bootstrap单位。资格集诊断区间不等于真实异常泛化保证；所有实际FP/FN、AUROC、Pixel AP须来自通过S0后单独冻结的S1。

## 条件性S1接口（尚未执行）

`run_p3_dpm_s1.py`的prepare/score/finalize及`evaluate_p3_dpm_s1.py --workers 4`均要求S0 GO；预测阶段还要求独立S0审计PASS。M0/M1沿用冻结AD-P/A，七路identity+学习特征推理中的identity逐图核验旧AD/A672；六学习臂各自用原50fit重拟合两个尺度统计，再用独立50threshold的同一rank规则校准。所有真实预测封存后才启动GT评估。接口已导入检查并确认在S0缺失时拒绝准备，但尚无真实S1结果或端到端数值核验。

机制门槛落实为M5相对M3/M6/M7三条件平均Recall至少+1pp、配对区间下界>0且至少两seed同向；四条件FP与Pixel AP均不退化。M4去尾部对照要求四条件FP不增加且至少一项下降、Pixel AP不降、三条件平均Recall下降不超过0.5pp。尾部分数比较使用S0留出正常的固定训练坐标q90均值，避免S1各臂重拟合尺度后直接比较不一致的原始分数。该定义在S0最终结果产生前记录；不会从结果选择更有利坐标或条件。

## 选中参考的梯度重算与持续接续

`dpm_selected_reference_backend.py`继续用全部参考向量做同一FP32最近邻搜索，但仅对选中参考重算同一pointwise adapter的梯度，避免先创建整个bank的反向图再scatter梯度。六类×六臂×8个正常视图的检查中地图差为0、梯度最大差约4.1e-9，预检耗时比masked版减少约21%–39%；实际训练速度另从日志统计。源码与数值证据封存在`selected_reference_preflight.json`。

`resume_p3_dpm_selected.py`在candle_29完成并保存后切换，保留candle_17与candle_29两个模型，原masked退出另存`masked_pipeline_exit.json`。成功接续以`selected_scheduling_resume.json`为准，不因脚本已准备就声称完成。后续依次训练剩余配置、评价S0、运行独立复核；最终退出为`runs/course_p3_dpm_v1/s0_selected_exit.json`。日志为train_selected.log、s0_evaluation.log、s0_independent_audit.log。之后运行`report_p3_dpm_s0.py`并人工审查其生成内容，再完成结论与完成回执。

用户要求完成后提供完整结果，本线程已创建每15分钟的heartbeat“DPM 完成与结果核验”（id=dpm）接续剩余核验与条件性实验；正常训练无须重复报告。只有全部应执行阶段完成、结果核验、dev推送和完整交付后才停用。它不会把单纯作业退出当作整轮完成。


## Identity 数值检查修复（科学定义不变）

candle 三个配置完成后，capsules_17在首个梯度更新前因 `identity_max_error=0.0002043396` 超过原标准化绝对容差2e-4退出。原退出、完整日志及两份原源码保存在输出目录 `identity_guard_failure/`，其SHA写入 `identity_guard_resume.json`，没有覆盖失败记录或改判其原检查通过。

`audit_p3_dpm_identity.py`对全部六类三个seed重放300张正常源图（900次检查、600个源图/尺度特征比较），不读取真实异常GT、不更新参数。原后端与选中参考后端的完整标准化地图差为0；原生距离最大差9.477e-6、特征最大差1.608e-5，均低于既有2e-5检查。900次中的5次同时在原后端和加速后端超过原标准化2e-4容差，最大为0.0003573。差异由FP32/cache重放及固定IQR缩放解释；不能将原生距离容差直接当作所有类别标准化地图的统一绝对容差。

修复通过独立 `dpm_audited_identity_backend.py` 安装，仅将冻结train函数中identity的一条assert替换成经审计检查：逐图匹配重放误差（差<1e-6），同时不超过两个尺度实际原生误差各除固定IQR后均值再加2e-5的传播界。原始文件字节与冻结哈希不变；安装回执保存完整修改后AST，可核对仅一条检查变化。原生/特征容差、分数、损失、随机采样、优化器、1000步和S0资格门槛均不变。900条正确记录通过，人工注入0.001误差被拒绝。此处是正常数值保护修复，不是将失败科学门槛放宽成GO。

`resume_p3_dpm_identity.py`核验并保留candle_17/29/43三个checkpoint，确认capsules没有梯度更新后接续，丢弃更新0。训练日志改为 `train_identity.log`；S0评价仍用原选中参考后端，独立审计不变；最终仍写 `s0_selected_exit.json`。独立诊断耗时150.22秒；失败时已做的teacher/identity工作及人工排查不计入完成配置训练时间，报告中分别披露。结果生成器核验修复链，不再无条件声称旧identity绝对容差全部通过。


## 最终谱约束失败与诊断性收尾

全部18个配置训练及S0评价完成后，原独立审计在double完整矩阵SVD发现谱范数超过0.250001而退出1。该退出仍保留于 `runs/course_p3_dpm_v1/s0_selected_exit.json`，不改写成成功；便携副本、失败日志和原审计源码位于 `s0_audit_failure/`。全部108个模型重查发现8个超过原检查界，最大0.250001779155；double QR/SVD交叉确认，未放宽阈值、重投影、重训或替换checkpoint。

`verify_p3_dpm_s0_forensic.py`保留该FAIL，仅继续执行原标量/阈值/增量/门槛复算并生成完整诊断；其替换限于将原谱范数中断改成记录失败，且强制最终资格仍为NO_GO，不能放行S1。`independent_S0_audit.json`状态为 `PASS_RECONSTRUCTION_CONSTRAINT_CHECK_FAILED`，不是原审计全部PASS；[结果结论](../research/outputs/course_p3_dpm_v1/RUN_CONCLUSION.md)明确区分两者。资格门槛的三类q90非正导致不可辨识问题也完整保留，不事后调整零点或规则。

复算与报告命令（CPU，保留原失败前提）：

```bash
python scripts/course/verify_p3_dpm_s0_forensic.py
python scripts/course/report_p3_dpm_s0.py
python scripts/course/finalize_p3_dpm_s0.py
```

报告包括七臂S0、逐类/seed、编辑族/面积档、原始来源聚类区间、配对决策迁移及成本。S1/S2/S3均未运行，无真实异常性能主张。完整便携结果/日志/完成回执在 `research/outputs/course_p3_dpm_v1/`；大特征和模型仍保存在服务器原runs目录。原自动流程失败与诊断报告交付完成是不同状态。
