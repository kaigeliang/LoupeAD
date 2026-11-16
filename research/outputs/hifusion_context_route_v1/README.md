# HiFusion 上下文参考选择：结构小试

用户2026-11-16明确授权在kgliangserver试“把大视野结构性加入HiFusion”，主要对照baseline/SubspaceAD，观察clean与位移的Image AUROC和同FPR召回。此版为单一固定开发实验，现已完成。clean宏平均优于两个主对照，但shift同FPR召回低于受控baseline；大视野方案又弱于细节路由消融，不建议直接替换，也不宣称结构收益成立。不根据测试表现选权重或改路由。

## 固定结构

每个4/7细节裁块保留448输入；同角5/7裁块提供上下文，同一个冻结ViT-S/14编码。每token先L2，所有token等权平均后再L2构成query descriptor。每张正常参考的上下文prototype由4角×8旋转×所有token等权汇聚后L2得到。对K4参考的cosine取top1，精确tie遵循原manifest顺序。细节token只在这张参考的4细节crop×8旋转bank里自由1NN，不强制位置/角度对齐。

得到一张局部H地图后，沿用原HiFusion的whole+H地图归一化融合与top/max读出。大视野不产生独立图像分数；没有双尺度图像分数加权。原HiFusion内部0.5W/IQR_W+0.5H/IQR_H保留，不能误称整个方法没有任何权重。候选名`ContextRouteHi`。

最小强控制`DetailRouteHi`使用细节descriptor选择同一个source bank，其他完全一致，以区分大视野效果与单参考瓶颈效应。原HiFusion全K4bank也重算并逐图复现封存结果。主baseline为同参考、同square448几何的AnomalyDINO原生patch全位置top1%均值，**非官方长宽比预处理原版**。SubspaceAD复用已经运行的giant/672/30旋转/PCA99%对照，不重复启动，模型及算力预算不同。

限制参考bank后，原始token距离只能增加；本实现逐query核验restricted≥full（容差2e−6）。是否减少FP，只能由正常校准后的分离度/排名决定，不能先验保证。query局部descriptor对reference全角汇聚prototype也存在局部/全局及背景比例差异；这是外观选择假设，不是物理上下文对应。

## 数据、指标与预算

capsules、chewinggum、candle，K4，seed17/29/43；三seed复用同一图像特征。每类50normal_fit、50独立clean normal_threshold，原同批test，clean与原RGB空间(+12,−8)/448等效平移、reflect101。参考/fit/cal/test按ID隔离、846张唯一RGB SHA核验；所有测试已有历史开发暴露，不是独立确认。各臂独立正常拟合相同的地图尺度和图像读出；阈值为50cal第49顺位、strict>。只在全候选score seal之后打开评价标签。

- 主表：Image AUROC（每类算后等权macro，三seed均值±样本std），以及nominal5% FPR上限下Recall；实际capsules5%、chewinggum4%、candle5%，macro4.667%。测试正常图选阈值仅为ROC诊断，不是部署FPR。
- 补充：1/2/10% FPR敏感性、clean-normal固定阈值的两条件FPR/Recall、逐类结果、配对检出得失；source选择占比、cosine margin、正常/异常原始距离抬升。seed std不是置信区间；没有新定位图指标结论。
- 1320个query记录×9视图=11880；36唯一reference×72=2592；共**14472 encoder前向，0训练更新**。9query视图相对原HF5视图增加，不宣称免费提升。
- GPU分配上限8GiB、producer4h、整个controller含排队/评价/等待Subspace上限6h、磁盘16GiB、无自动重试。共享卡只管理本任务，不中止既有Subspace或他人进程。

## 执行与核验

当前：两任务全部完成，controller为`COMPLETE_REVIEW_REQUIRED`，候选14472、Subspace4248前向，0训练。结构任务耗时3231秒（含等待对照），没有自动重试；原先两次Subspace准备阶段0forward停止记录保留。完整[结果](results.json)、[评分封存](score_seal.json)、[独立数值审计](independent_result_audit.json)。运行根仍为kgliangserver `~/runs/hifusion_context_route_20261116`，Subspace完整小分数/receipt保存在本目录`subspace/`，大地图留服务器。

| 方法 | clean AUROC | clean Recall@同FPR | shift AUROC | shift Recall@同FPR |
|---|---:|---:|---:|---:|
| AnomalyDINO，同几何受控 | 96.37% | 83.44% | 95.89% | 83.56% |
| SubspaceAD | 96.71% | 81.78% | 64.56% | 15.78% |
| **ContextRouteHi 新结构** | **97.53%** | **88.78%** | **96.08%** | **81.67%** |
| DetailRouteHi 消融 | 97.60% | 89.89% | 96.35% | 83.33% |
| 原HiFusion | 97.80% | 90.67% | 96.05% | 78.22% |

表为三类×三seed类别宏平均；同FPR实际macro4.667%，每cell各方法FP完全相同。候选clean比受控baseline AUROC/Recall +1.16/+5.33pp、比Subspace+0.82/+7.00pp；shift比baseline +0.19/−1.89pp。三seed中shift召回对baseline分别持平/−1.67/−4.00pp，因此不能称同时超越两个主对照。相比DetailRoute，候选clean/shift AUROC−0.07/−0.26pp、Recall−1.11/−1.67pp，未证明扩大视野的额外收益。

正常clean阈值冻结后，候选clean FPR/Recall 5.19/85.78%，shift19.67/87.67%；baseline分别8.93/82.78%、11.81/83.56%。shift仍以更多误报换更高召回，不能把等FPR或AUROC结果写成部署误报改善。

Subspace shift的逐类AUROC为capsules82.39%、chewinggum61.93%、candle49.36%，同FPR召回38.33/6.33/2.67%。独立审核未发现label/ID错配、分数方向或指标计算错误；正常分数显著抬升，与异常分数分离度下降。每cell两张clean parity共18张误差0，仍不是全clean或encoder/PCA独立重跑，不将本配置与扰动下的失效泛化成SubspaceAD普遍不鲁棒。

B独立重算90AUROC、450混淆矩阵、360配对TP表、50macro统计；4219标量比较误差0、65本地文件哈希通过。A服务器复核2293项文件hash（包含bank/normalfit大地图），510张shift PNG与从原RGB重做位移的像素全部精确一致；3960条原HF分数parity最大误差5.18e−5、原生baseline误差0、subset距离不等式违反量0。[运行完整性回执](runtime_audit.json)。两类审计都不是新的模型重跑。

[冻结协议](protocol.json)、[生成分数](produce.py)、[评价](evaluate.py)、[有界调度](controller.py)、[依赖封存](dependencies.json)。B独立只读审阅了方案、实现、评价、原core/geometry及预算：49个代码/输入哈希匹配，三脚本compile通过。修复fresh refit HF分数/阈值决定parity、指定GPU UUID、controller总时限、Subspace输出→preflight→memory plan封存链后，最终技术PASS；这是启动前审查，不是模型独立复现或结果审核。

推理逐行检查原参数HF/native baseline parity，以及所有行fresh refit HF分数与strict>决定；异常即停止。保存50fit地图、各臂fused top/max、所有source选择和bank/prototype哈希，便于评分完成后的复核。Subspace只有完整9cell、4248前向、每cell输出hash/身份/parity及固定memory plan绑定通过后才进入全矩阵比较。

输入可从同仓库`hifusion_dualscale_v1/inputs`按协议hash恢复，并添加`p3_crop_boundary_v1/evidence/crop6_v1/assets/manifest.json`到`inputs/manifest.json`；前者可由其`make_inputs.py`重建。`collect_dependencies.py`是运行前准备工具，冻结后的`dependencies.json`不可覆盖。大normalfit地图仅保留服务器运行目录，不提交；本地compact输入已窄ignore，冻结旧实验和其他任务均未修改。
