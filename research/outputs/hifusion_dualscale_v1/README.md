# 固定双尺度图像评分：clean 与位移折中

用户2026-11-16授权“保住clean召回、保留位移提升，在kgliangserver试一个方案”，主要比较baseline和SubspaceAD。本候选是单一固定开发小试，不改上一轮context-halo原NO_GO，不扫权重、不扩类，也不作独立确认或定位改进主张。

## 方法与比较口径

同一冻结ViT-S/14保留原四个4/7细节裁块，同时使用四个5/7大视野裁块（ContextHaloWeighted）。复用封存HiFusion与Halo图像分数，每类/seed分别用相同50张normal_fit的median/IQR统一尺度，然后固定0.5平均；另50张clean normal_threshold的第49顺位、strict >，作为部署式阈值。参数对clean/shift相同，无条件识别、异常监督或测试标签选权重。候选0新encoder前向、0训练；实际部署需共享whole加8crop，共9个视图，相对HiFusion5个增加计算，本轮未测延迟。只定义图像评分，没有新的定位图。

主对照：**AnomalyDINO_controlled**是同参考、同square448几何的原生patch全位置top1%均值；它不是官方保持长宽比预处理的完整原版。历史AD_P额外融合max/zscore，不能叫官方baseline，仅作消融。**SubspaceAD**保留作者giant/672/30旋转/PCA99%配方，与候选骨干和算力不同。三类capsules/chewinggum/candle、K4、seed17/29/43、同图与同参考；原图RGB空间按(+12,−8)/448等效平移，reflect101，再各自预处理。

主指标固定nominal5% FPR上限：每cell最多floor(0.05×正常测试数)个FP。实际capsules5%、chewinggum4%、candle5%，macro4.667%。阈值用测试正常图选择，**仅ROC诊断，不是部署FPR保证**。同时报告clean-normal校准后两条件实际FPR/Recall及1/2/10%敏感性。另独立检查相对HF clean、相对Halo shift是否保住，不因胜两个主对照就自动称保住全部收益。2000次按原图分层配对bootstrap，三个seed和两条件共享采样；历史开发图、固定三类，不是确认集。

## 当前结果

候选已在kgliangserver CPU完成并封存；SubspaceAD全部510张shift图及输入预检通过，首单元capsules/seed17已出现CUDA模型进程（PID1725319，启动快照），clean parity待完成，完整胜负待定。见[启动回执](launch.json)。

| 方法 | clean Recall，同FPR | shift Recall，同FPR |
|---|---:|---:|
| AnomalyDINO，同几何受控 | 83.44% | 83.56% |
| SubspaceAD | 81.78% | 待补测 |
| **固定双尺度** | **88.78%** | **84.56%** |
| HiFusion（消融） | 90.67% | 78.22% |
| ContextHaloWeighted（消融） | 87.56% | 86.89% |

当前clean相对两个主对照分别+5.33/+7.00pp，shift相对受控baseline+1.00pp。双尺度相对HF clean仍−1.89pp，相对Halo shift−2.33pp，**尚未实现两种收益完全保留**；不继续按这些结果调权重。shift对受控baseline的配对95% bootstrap区间约[−8.11,+10.67]pp，不能认定稳定提升。

clean-normal校准后，候选clean FPR/Recall为5.56%/87.11%，shift为17.07%/88.56%；受控baseline分别8.93%/82.78%、11.81%/83.56%。候选位移FPR仍更高，不能将ROC优势写成部署误报改善。逐cell、配对得失TP与敏感性见[结果](results.json)。

## Image AUROC 补充比较

用户随后要求补看Image AUROC，复用同一批封存连续分数，不选阈值、0新前向。先每类计算AUROC、每seed对三类等权macro，再报三seed均值±样本标准差（百分数，std单位pp）；不能把三类结果与旧VisA12总体表混比。

| 方法 | clean Image AUROC | shift Image AUROC |
|---|---:|---:|
| AnomalyDINO，同几何受控 | 96.37 ± 0.82 | 95.89 ± 1.09 |
| SubspaceAD | 96.71 ± 0.35 | 全矩阵待完成 |
| **固定双尺度** | **97.69 ± 0.73** | **96.82 ± 0.83** |
| HiFusion（消融） | 97.80 ± 0.61 | 96.05 ± 0.74 |
| ContextHaloWeighted（消融） | 97.35 ± 0.88 | 97.03 ± 0.95 |

候选clean对baseline/Subspace为+1.32/+0.97pp，shift对baseline+0.93pp；这三项宏平均差在三个seed中方向相同，但不是独立样本显著性证明。并非所有类都胜：clean chewinggum低于Subspace约0.42pp，shift chewinggum低于baseline约0.11pp。相对HF，clean AUROC只低0.11pp、shift高0.76pp；全曲线AUROC接近并不意味着5% FPR处召回完全保住，更不代表固定clean阈值下误报受控。

[补算脚本](auroc.py)、[完整逐类/seed结果](auroc_results.json)：A自检用平均秩公式与正负逐对比较（ties记0.5）核99个AUROC，最大误差0，46份输入哈希通过；没有新增B独立审核，不混用此前Recall独立审核范围。Subspace服务器状态本次检查已完成capsules/seed17，462前向、两图parity误差0，seed29进行中；仅一单元不进入shift总体表。

## 执行与证据

[冻结协议](protocol.json)、[正常评分](score.py)、[评分封存](score_seal.json)、[评价](evaluate.py)。候选运行根为kgliangserver `~/runs/hifusion_dualscale_20261116`。首次补测准备阶段发现预算漏计PCA第二遍，在0模型前向时主动停止（EXIT143），原目录与源码保留；第二次准备又发现giant全部attention输出超过当前显存预算，仍在0forward主动停止并保留EXIT143。当前补测隔离根为`~/runs/hifusion_dualscale_memory_20261116`，tmux `cv_dualscale_memory_20261116`，日志`run.log`。SSH直连曾因MaxStartups拒绝，恢复持久连接；未迁移计算至TAI。

[SubspaceAD补测](subspace_extension.py)复用冻结作者匹配实现，截断在查询GT读取前；不改变特征/PCA/map/图像读出。每类补全shift test、同50张clean threshold-normal及2张historical clean test-normal parity，每seed重建同参考PCA。原生PCA均值/协方差各重提取124参考视图，共248、另shape/warmup2视图，预计总4248，硬上限4300/6h、单cell1h、无自动重试；显存allocator限制为整卡48%，保留共享卡余量。2张parity须满足absolute≤1e−4+1e−5×|原分数|，batch1下逐张立即检查、通过才继续cal/shift，这是有限样本资格，不是全量独立模型复现。显存补丁只在隔离runtime_code中关闭无用attention输出、强制eager并给不使用的saliency返回零占位；运行时禁止bg mask/specular/viz，实际导入路径/hash封存。PCA与评分源码保留，但不能因代码审查就宣称所有hidden state完全相同；需等待parity。所有9cell封存齐备且哈希/ID/parity复算通过后，评价才接入Subspace完整结果。

B独立静态审查了候选公式、评价、补测与原始matched_main查询循环：GT分支被截断，路径标签不影响分数；所提输入封存、完整cell问题在启动前修复；A/B初次预算审核均遗漏PCA第二遍，复核原pca.py后纠正并保留旧尝试，不改科学参数。候选结果独立算术审核PASS：未调用生产函数，9组拟合、3960候选分数、45阈值、189混淆/配对表、42宏平均标量，共21444比较，最大误差2.22e−16；输入/代码/分数哈希通过，未复算bootstrap。此处不把代码审查写成encoder/PCA独立重跑。

复现：先运行`make_inputs.py`，从仓库旧封存证据恢复被ignore的compact输入并逐文件校验SHA；在独立新运行目录执行`score.py`再`evaluate.py`。GPU补测只在已准备对应源数据/权重的kg、隔离目录运行`subspace_memory_execute.py`，按追加[显存执行计划](subspace_memory_plan.json)绑定冻结源码；[预算修正计划](subspace_execution_plan.json)保留初次漏计记录。结果已封存目录不覆盖重跑。冻结源/负结果保持原样，本轮未删除其他实验或改变报告。
