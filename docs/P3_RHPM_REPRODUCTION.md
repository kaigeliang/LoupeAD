# RHPM D046 执行与复核入口

设计：[区域留出光度匹配](P3_REGION_HELDOUT_MATCHING_PLAN.md)。实现为 `research/course/p3_rhpm_v1.py`；独立运行输出 `research/outputs/course_p3_rhpm_v1/`，大型数组在服务器 `runs/course_p3_rhpm_v1/`。本轮是原六类development评价，不能作为独立确认。

服务器工作目录 `/data/disk1/home/kgliang033/projects/aiaa3201`；Python `/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。不要重复启动正在运行的pipeline，不覆写已冻结输出；复现应先核验回执/哈希，另设隔离输出目录并记录版本。以下是本轮实际阶段顺序，不是再次运行授权。

1. `python -m unittest discover -s tests -p test_p3_rhpm.py -v`：六项必要数值检查。
2. `bash scripts/course/run_p3_rhpm_pipeline.sh`：freeze → audit → preflight → references → bases → synthetic → score → finalize。
3. `bash scripts/course/finish_p3_rhpm.sh`：等待预测exit0；GPU新鲜端到端benchmark与两CPU worker像素评价并行；随后独立CPU oracle及所有输入/输出哈希复核。
4. `python scripts/course/analyze_p3_rhpm_synthetic.py`：正常合成干预汇总，不参与参数选择。
5. `python scripts/course/collect_p3_rhpm_controls.py`：校验旧D043封存哈希后复用A、E-mean、AD-B2强控制。
6. `python scripts/course/report_p3_rhpm.py`：固定门槛判定和完整表格。
7. `python scripts/course/render_p3_rhpm.py`：冻结评价后的案例与比较图，实际视觉审查另记回执。

实际CPU评价起初使用两个worker，完成三个分片后确认12核主机空闲、内存充裕，停止本任务三个评价PID并用 `resume_p3_rhpm_evaluation.sh` 恢复为四worker。已完成分片复用，评价源码、分数、阈值和统计规则未变；GPU benchmark已完成，未重跑。原 `postprocess_exit.json` 的143是这次主动调度中断，不是方法或数值失败；最终以 `postprocess_resume_exit.json` 为准。原日志、首次evaluation_protocol和 `evaluation_resume.json` 保留供追溯。

`check_p3_rhpm_image.py` 用独立weighted-ranking实现复算648行图像指标，最终与主评价的sklearn结果及FP/FN逐项核对；`analyze_p3_rhpm_states.py` 记录留出/共享选择分歧、fallback、边界状态和块边界跳变。这些诊断在分数封存后运行，不用于改参数。

参考库：71张原正常source，九曝光状态×八旋转，identity继承旧缓存，新增4544个view编码。S0固定48张fit正常图、三种合成干预共144份新query前向；另有360份新鲜成本测量前向。正式S1的4440个unique query/condition特征完全复用，三seed形成13320份记录。训练更新为0。

C0–C6保存完整 `[1024,4,9]` source/state距离与局部NN索引；C7/C8保存投影后的地图。每条raw记录另有区域状态/池/损失audit及压缩排序索引；排序的前floor(trim*n)项就是各状态实际保留patch。C3/C4/C5使用同一块外排序，C6单列随机排除排序；fallback另标。排序保留用于审计，不计入部署必要耗时。

阶段回执位于 `runs/.../pipeline_exit.json` 与 `postprocess_exit.json`；`progress.json`只表示最后一次进度，不代表进程存活或完成。须结合PID、退出码及输出回执。结果以 `gate_receipt.json` 和 `evaluation_receipt.json` 为准，不能把预测exit0当作实验目标达成。

同一50-fit/50-threshold ID逐臂拟合与校准，clean rank49阈值固定用于所有扰动；先封存全部score/threshold再读GT。原960图和三个seed均有开发依赖，2000次配对bootstrap不能消除方法选择偏差。

S1未通过即停止当前版本，S2新扰动及S3预留384正常审计不运行。若S1通过，必须按原设计冻结参数执行S2，S2通过才执行S3；不得用正常审计选择阈值，正常审计也不能证明异常召回。
