# HiFusion context-halo 有限开发实验

状态：COMPLETE / NO_GO。三类×三seed×clean/shift推理、CPU评价和独立标量审计已完成。两候选降低位移FPR，但损失召回与定位，不替代原HiFusion，不自动扩类或调参。用户于本聊天明确要求“你启动实验试一下吧”。

单一假设：扩大裁块上下文可能改善正常与异常排序；重叠区加权的额外价值单独对照。原 4/7 宽高改为 5/7、仍为四角 448 输入，相同结构的线性采样密度为原来的 0.8。ContextHaloUniform 均匀拼接；ContextHaloWeighted 使用距 crop 边缘 0/1/2 token 对应 0.25/0.625/1 的权重归一化拼接，再用原 foreground 与 sigma4。单crop覆盖处权重会抵消，不能声称直接清除反射补边或识别物理有效像素。Whole 保留相同 0.5 标准化系数。

capsules、chewinggum、candle；K4；seed17/29/43；clean 与 shift_12_m8；50 fit + 50 独立 threshold normal。所有数据为历史已暴露 development。候选分别拟合 crop IQR、top1%/max median-IQR 和正常阈值 rank49，严格大于报警；不扫参数，不以测试异常选择阈值。对照 Whole、原HiFusion、LoFusion。

实现：common.py 几何/拼接；produce.py 输入哈希、正常parity、新模型前向、正常校准与评分封存；evaluate_run.py 封存后读取GT并评价。预定主门：clean/shift分别macro FPR不增、Recall不降，shift FPR严格下降；逐类×条件三seed均值的保护失败必须报告；独立与图像门控 PixelAP/AUPRO@.05 均报告，任何明确下降不能称完整升级。small≤2007像素连通区域、画布外14px GT带单列正常校准定位诊断；这不是产品语义边界。

预算：单GPU共享运行≤90分钟、≤12000编码视图、峰值allocated<8GiB、新输出<8GiB、0训练。不影响其他任务。缓存只读，使用小网格保留复现信息，避免新巨型热图。两个fit正常图×每类×三seed重算原whole/crop，map与score最大误差≤2e−4且报警判定相同，否则停止。

A实现，B只读复核设计与代码；算术复核不等于独立模型复现。原worktree迁移后.git绝对路径失效，使用显式git-dir/work-tree操作，不修改其他工作树。

远端独立目录 `/mnt/data/kaigeliang/hifusion_context_halo_20261115`。复用已有 Python环境只读（torch2.1.0+cu121）；没有安装或修改依赖。协议对称记录微小正负像素差为数值不确定。8412为固定完整forward计数；实际计数以score_seal为准。

独立标量审计脚本 `audit.py` 由B编写、A审阅，自检PASS；正式审计待结果完成后运行 `python audit.py --root <run_dir> --expected-protocol-sha256 <protocol_sha> > independent_scalar_audit.json`。不调用producer/evaluator，实现独立混淆表、配对转移、AUC/AP、rank49和宏平均复算；像素仅核对汇总算术，不冒称独立像素重算。

## 服务器迁移与执行分账

2026-11-16：用户提出“怎么不在kgliangserver启动”，后续GPU工作转至 `~/runs/hifusion_context_halo_20261115`，运行环境 `~/venvs/aiaa3201-p1p2/bin/python`（torch2.5.1+cu121）。TAI原环境torch2.1.0；以原已存capsules两clean fit及一已暴露test-normal shift做数值资格，397新前向，网格最大绝对误差0且shift keep完全一致，不用这些样本选参数。

原方法协议与代码不改；`migration_protocol.json`约束执行位置和输入/新脚本，`migration_finalize_plan.json`冻结CPU封存与审计脚本。GPU完成后 `migration_controller.py` 自动回传小网格，TAI CPU执行 `migration_calibrate.py`、原 `evaluate_run.py`、`migration_audit.py`。本机controller状态与日志不进入Git；`COMPLETED_REVIEW_REQUIRED`之后仍需解读结果。

计算量：capsules保留2714前向＋kg剩余5698＝8412个有效视图；kg另含397迁移parity。TAI最后日志3692只是已执行下界，包含废弃chewinggum；本轮实际计算至少9787视图，精确总数未知。不能把8412称作本轮总计算量。原12000上限以内保留余量，不以中断为由重开无限预算。封存中实际总数为null、有效视图单列，审计按分账核对。

## 实验结果与结论

范围为capsules、chewinggum、candle三类×三参考seed的等权宏平均。与同范围原HiFusion比较；不能将这里的30.11%位移FPR与此前六类18.06%混用。全部为历史development。

| 方法 | clean FPR | clean Recall | shift FPR | shift Recall |
|---|---:|---:|---:|---:|
| Whole 同读出 | 5.85% | 81.11% | 6.89% | 82.22% |
| 原HiFusion | 5.74% | 87.78% | 30.11% | 89.56% |
| LoFusion | 6.15% | 87.67% | 24.89% | 89.11% |
| 扩大上下文＋均匀融合 | 5.48% | 85.89% | 8.74% | 85.22% |
| 扩大上下文＋重叠加权 | 5.81% | 85.67% | 8.00% | 85.11% |

均匀/加权位移FPR下降21.37/22.11个百分点，但Recall下降4.33/4.44个百分点；clean Recall下降1.89/2.11个百分点。加权在clean的macro FPR还略升。位移时均匀移除109、新增7次FP，救回8、丢失47次TP；加权移除112、新增5次FP，救回8、丢失48次TP。这些是图像×seed判断，非独立图像数。

反例：capsules clean FPR从0.56%升至两臂2.78%；candle clean Recall从83.33%降至77.33%/77.00%，shift从82%降至75.67%/75%。独立与image-gated PixelAP/AUPRO5的macro均有退化，不能声称定位保护。Weighted相对Uniform进一步降位移FPR约0.74pp，同时Recall低约0.11pp，未建立无代价加权收益。两臂有明确联合门失败，研究判定NO_GO，而非仅由数值不确定造成未通过。

机器结果：[results.json](results.json)；分数封存：[score_seal.json](score_seal.json)；kg GPU封存：[gpu_seal.json](gpu_seal.json)；独立标量审计：[independent_scalar_audit.json](independent_scalar_audit.json)。审计PASS：90张混淆表、90组配对转移、90组独立AUC/AP，1534标量比较，最大误差8.88e−16；像素仅汇总算术复核，没有独立模型重跑。后续不自动启动其他候选。

## 等 FPR 召回诊断（用户追加授权，纯CPU）

复用同一封存逐图分数。预先指定名义5%为主比较，1%/2%/10%为敏感性；每类每seed使用测试正常图第(floor(alpha*N)+1)高分作阈值、严格大于。阈值依赖测试正常标签，仅ROC工作点诊断，不能当部署阈值或独立确认。没有新增模型前向/训练，没有修改原normal-only结果与原联合门判定。

主比较实际FPR：capsules3/60=5%、chewinggum2/50=4%、candle5/100=5%；三类宏平均4.67%。每个class×seed×condition的FP在五种方法之间完全相同，无边界正常分数并列。原图510张、seed重复。

| 方法 | clean召回（FPR宏平均4.67%） | shift召回（同FPR） |
|---|---:|---:|
| Whole同读出 | 87.78% | 84.78% |
| 原HiFusion | 90.67% | 78.22% |
| LoFusion | 89.56% | 85.11% |
| 扩大上下文＋均匀 | 88.11% | 85.89% |
| 扩大上下文＋加权 | 87.56% | 86.89% |

相同FP预算下，加权shift相对HiFusion净多78次TP判断（救回86、丢失8），召回+8.67pp；clean净少28次（救回5、丢失33），召回−3.11pp。这不是仅靠抬高阈值降低误报，存在本批位移工作点的排序收益；但不能宣称普遍优势。

位移收益主要来自capsules：Hi/U/W召回67.67/90.67/92.33%；chewinggum94.33/95.00/95.33%；candle72.67/72.00/73.00%。三seed宏增益均正，但seed复用同图。按原图normal/anomaly分层、各seed/condition共享抽样的2000次paired bootstrap，Weighted−HiFusion位移召回差95% percentile区间[-2.33,+10.44]pp，跨0；条件性结果，不是跨新类别或新参考库泛化区间。

敏感性：实际FPR0.33%时shift加权比Hi低0.11pp，1.89%时高0.56pp，10%时高3.67pp；不存在全区间ROC支配。主4.67%时加权相对LoFusion仅+1.78pp；10%时LoFusion93.00%高于加权92.00%。

结论：保留为**位移场景的候选收益**，原normal-only联合门NO_GO保持。不能仅据此判定已经得到更好的部署方法。工作点/复采样规则见[equal_fpr_plan.json](equal_fpr_plan.json)，复算入口[equal_fpr.py](equal_fpr.py)，结果[equal_fpr_results.json](equal_fpr_results.json)。

[等FPR独立标量审计](equal_fpr_audit.json) PASS：72cell×5arm共360阈值/工作点，4560标量比较；逐cell五臂FP完全相同，最大误差2.22e−16。bootstrap区间保持条件性解释，非独立测试确认。
