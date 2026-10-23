# D050 DPM v1 — RUNNING_S0

固定方案见[设计](../../../docs/P3_DEFECT_PRESERVING_METRIC_PLAN.md)及[执行协议](../../../docs/P3_DPM_EXECUTION.md)。当前为正常/合成资格实验，**没有真实异常FP/FN、AUROC或Pixel AP结果**。

- 实现与7项单测通过；1218份正常/参考输入及1500份新特征/mask文件核验通过。
- 300张正常源图：每类40训练候选、10留出。3694组合成有效，1586组排除；16000次新encoder forward。
- 排除造成实际参与合成训练来源为20/20/21/20/20/40；前五类增亮覆盖极少或没有。分支/整图正常统计使用原40源，局部loss尺度仅用有效编辑来源；阈值50图未参与训练。详见synthetic_input_audit.json。
- 6学习臂×6类×3seed×1000步正在运行；M1 identity仅评价，M0 AD-P留待S1。固定最终checkpoint，不按早期结果删臂或调参。
- 六类正常样本的masked-query加速对照通过，分数图误差<4e-6、梯度误差<2e-9；在完成配置边界接续，保持FP32全参考库NN。
- S0完成且通过后才运行真实六类三seed八臂；S1系统/配对机制均达标后才做新扰动与384正常审计。

当前进度来自远端runs/course_p3_dpm_v1/progress.json、logs/train*.log与逐配置training回执。独立S0复核脚本已准备，尚未执行；不得把准备状态写为实验完成。

实时进度统一见[当前任务检查点](../../../TASKPLAN.md#d050持续执行检查点)。正常identity数值检查曾触发退出，原失败记录保留于 `identity_guard_failure/`；900次正常重放与仅检查修复的依据见 `identity_roundoff_audit.json`、`identity_guard_resume.json` 和[复现说明](../../../docs/P3_DPM_REPRODUCTION.md)。科学定义与门槛不变，仍无最终S0结论。
