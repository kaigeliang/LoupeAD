# 位移失败诊断与正常样本改进方案

2026-10-23。诊断 COMPLETE / VERIFIED；新方法 DESIGN_ONLY / NOT_RUN。仅 CPU、既有分数，本轮无模型推理、GPU、commit 或 push。旧冻结结果不改。

## 已能确认的失败模式

对同一原图 clean 与 shift(+12,−8) 配对，所有数值是三个 seed 等权平均。下表百分数来自 [cell_metrics.csv](cell_metrics.csv)，可用 [analyze.py](analyze.py) 重算。每类正常测试图 capsules60 / chewinggum50，异常各100；跨seed重复判断不能当独立样本。

| 类别/方法 | 原阈值 FPR clean→shift | AUROC clean→shift | 同5%FPR上限的Recall clean→shift |
|---|---:|---:|---:|
| capsules AD_P | 2.78→5.00 | 97.44→96.46 | 91.00→88.00 |
| capsules HiCrop | 0.56→43.33 | 99.34→84.71 | 97.67→43.33 |
| capsules LoCrop | 1.11→25.00 | 99.19→91.34 | 95.33→65.67 |
| capsules HiFusion | 0.56→16.67 | 99.41→95.09 | 98.67→67.67 |
| capsules LoFusion | 1.11→6.67 | 99.35→97.38 | 97.67→86.33 |
| chewinggum AD_P | 10.67→10.00 | 98.27→98.27 | 95.33→93.33 |
| chewinggum HiCrop | 4.67→95.33 | 98.33→95.51 | 96.00→83.00 |
| chewinggum LoCrop | 6.00→100.00 | 98.58→94.66 | 96.33→78.00 |
| chewinggum HiFusion | 8.67→64.67 | 98.64→98.06 | 95.67→94.33 |
| chewinggum LoFusion | 10.00→60.00 | 98.71→98.59 | 95.67→95.00 |

**capsules：裁块分支出现实质性排序退化。** HiFusion固定阈值Recall84.00→87.33看似升高，实际是在误报明显增加下取得；限定5%误报后掉31个百分点。正常图分数增量的逐seed中位数再平均为+1.040，异常为+0.535（本arm标准化分数单位，不可跨arm比较绝对值）；80%正常图分数上升。正常图clean/shift分数Spearman约0.268，异常约0.927，正常排序也大幅重排。统一加减常数或抬阈值不会修复同条件ROC，因此不能把它只当作阈值问题。LoFusion显著优于HiFusion提示高频细节/采样敏感性可能参与，但不是独立因果证明。

**chewinggum：融合结果主要是正常分数偏移、校准不匹配。** HiFusion固定阈值Recall96.00→99.33，但正常图96.7%分数上升，中位增量+1.939；异常中位增量仅+0.059，异常排序Spearman0.985。尽管正常排序也重排（0.269），HiFusion整体AUROC仅下降0.58pp，同5%预算Recall仅下降1.34pp。高/低细节裁块单独都几乎把所有正常图报错，故不能归因于“高分辨率独有噪声”；融合的whole分支在保留区分能力。这里优先修复正常分数稳定性有依据，但不能保证所有异常召回不受影响。

[paired_changes.csv](paired_changes.csv) 保留六arm的正常/异常分数增量、排名变化和决策转换；[image_transitions.csv](image_transitions.csv) 保留全部逐图记录。

## 重复误报案例，尚未进行热图视觉归因

HiFusion跨三个seed，capsules新增FP共29次、无FP恢复；chewinggum新增FP84次、无FP恢复。分别有3张和17张正常原图在全部三个seed都从TN变FP。这里是重复判断次数，不是29/84张不同图。

- capsules：`Normal/402.JPG`、`062.JPG`、`286.JPG`，三seed均新增FP，平均分数增量10.338、6.819、4.788。
- chewinggum：`Normal/377.JPG`、`400.JPG`、`084.JPG`，三seed均新增FP，平均增量4.365、4.337、3.756。
- 全部候选案例见 [cases.csv](cases.csv)，不只保留上述最高分案例；异常丢失/救回同样在逐图表中。

本地compact包没有RGB、逐视图地图、keep mask或完整raw maps，只有最终分数与native top等小文件。本轮未访问远端；不能声称热点位于胶囊边缘、文字或反射条带，也不能识别最终max/top读出中是哪一项主导。定位空间证据缺口明确保留，不用分数推测替代看图。

## 实现证据与可证伪的机制假设

CODE_OBSERVATION / VERIFIED（源文件来自封存crop6_v1；哈希绑定于receipt）：

1. `geometry.py:stress_rgb/load_views` 在原图上做整数位移与REFLECT_101填充，然后派生所有whole/Hi/Lo视图。因此不是whole和crop用了不同扰动。
2. 四个裁块锚定图像四角，边长约4/7，再放大到448。等效whole坐标位移(12,−8)在裁块内部约为(21,−14)，即横向1.5个ViT-S/14 patch、纵向1个patch。真实尺寸有round误差。物体相对裁块边界和patch网格的相位改变，参考库却始终为clean。
3. `pilot_core.py:match` 使用全bank最近邻，无显式同位置匹配；所以不是“物体平移后找错了相同坐标”。但patch内容、裁块截断、上下文和位置编码仍会变。
4. `stitch` 均匀平均重叠区域，先乘whole PCA foreground keep，再Gaussian sigma4；whole/crop共享keep，无法单凭共享就排除交互效应。clean缓存与stress重新算mask存在不同输入，已有normal parity只排除clean实现不一致，不证明shift mask等变。
5. 固定clean50 IQR作分支缩放、等权融合，image读出取标准化top1%与max的较大者；正常局部响应上升可能被缩放/极值放大。但缺少component maps，尚不能量化这一因果贡献。
6. 阈值仅用clean50，正常校准没有任何shift图。这与已观察正常shift分数偏移共同构成明确的分布失配。

OUR_HYPOTHESIS / UNVERIFIED：固定裁块与patch相位、截断上下文是首要待验证机制；反射边界、掩码变化、max读出放大是并列解释。capsules的高低细节差异支持采样因素参与；chewinggum高低都坏支持共享几何/校准问题参与。现有观测不能将这些机制排序为已证明的因果贡献。

文献只作机制支持，不作本项目归因：[Reviving Shift Equivariance in Vision Transformers](https://arxiv.org/abs/2306.07470) 摘要指出patch embedding与position encoding等可破坏平移等变性；本轮只读摘要，没有声称复现或全文审读。[Conformal Prediction Under Covariate Shift](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8fb21ee7a2207526da55a679f0332de2-Abstract.html) 摘要讨论加权可交换性下的扩展；这里没有已知密度比，不能直接借其方法声称旧clean阈值在shift下有效。

## 一个主方案：正常参考配准驱动裁块 + 按原图分组的扰动校准

暂名 **Aligned Crop with Orbit Calibration（ACOC）**，是本地工程假设，不宣称论文新颖性。先修复裁块输入的几何稳定性，再校准剩余扰动，不从已见异常选择参数，也不按类别写“capsules走Lo、chewinggum走Hi”的事后规则。

### 1. 保留whole路径，移动crop坐标

- backbone、K=4 reference来源、四crop数量、原0.5/0.5融合形式保持为受控起点。whole路径仍看原始输入；只改变crop采样坐标和逆投影。
- 用K张正常reference构建参考坐标：首张为固定anchor，其余通过CPU灰度低频phase correlation估计整数平移，按有效区域对齐后取median template。低频RGB只是估计位移，**真正送进crop编码器的仍是原始RGB细节**。
- 查询图与该normal template做相同平移估计，得到\(\hat t(x)\)；只估平移，不随异常热图优化，不做旋转/缩放形变，不选择“使异常分数最低”的位置。
- 原四裁块坐标\(B_j\)改为\(B_j+\hat t(x)\)，正常reference和query使用同一规则。预测地图投回相应坐标，输出仍在原图空间。
- 在无截断的理想平移下，若\(\hat t(T_\delta x)=\hat t(x)+\delta\)，则
  \[
  C_{B_j+\hat t(T_\delta x)}(T_\delta x)=C_{B_j+\hat t(x)}(x).
  \]
  因为输入crop完全相同，固定编码器给出相同crop特征。这是**条件性的裁块几何结论**，不是宣称PCA mask、whole路径、实测配准或最终模型已经等变。CPU整数数组测试已验证内部坐标抵消，但没有真实图像配准成功率。
- 出界坐标必须保存validity mask，禁止将补出的反射像素当新正常证据。只用正常fit集合确定允许位移及相关峰置信度范围；出界面积/低置信度触发whole回退并输出回退标识，不能静默返回“正常”。严重剪裁的信息不可恢复。回退会牺牲crop召回收益，必须单独统计。
- 目前仍保留原foreground处理以隔离crop几何因素；若normal-only地图诊断证明mask是主要失败，先停下报告该反证，不暗中叠加mask修改。

### 2. 拟合与校准的正常样本分工

reference K、normal-fit50、normal-threshold50、test按原图ID分离。所有template、配准置信度规则、融合尺度和读出标准化都只在reference/fit上确定；threshold50不得参与这些拟合。

- 拟议固定扰动集合 \(G=\{(0,0),(\pm12,0),(0,\pm8),(\pm12,\pm8)\}\) 共9个平移（whole448坐标等效，仍先施加于原图）。正负方向一并包含，不仅为已见(+12,−8)特化。
- 每个normal-fit原图产生9个相关视图；每张原图总权重相同。用同一组数据拟合Hi/Lo/whole的尺度，严禁把450视图当450张独立正常图。配准峰置信度下限用fit图自扰动的5%分位数，允许位移范围由正常参考对齐位置范围加预定扰动包络确定；这些是设计起点，不根据test挑选。
- 固定拟合后的图像分数记作\(S_\theta\)。对独立threshold正常图\(X_i\)计算
  \[
  U_i=\max_{g\in G} S_\theta(gX_i),\qquad
  \tau=U_{(\lceil(n+1)(1-\alpha)\rceil)},\quad n=50.
  \]
  主目标\(\alpha=0.05\)时rank49，严格\(S>\tau\)报警；若rank>n用+∞。**每张原图只产生一个U**，不是将450相关视图直接混合求分位数。
- 若新的正常原图与校准原图可交换，且整套\(S_\theta\)、G与回退规则在校准前固定，则秩对称性给出
  \[
  \Pr\{\exists g\in G:S_\theta(gX_{new})>\tau\}\le 2/51 < 5\%.
  \]
  这是对正常原图与校准集合随机性的marginal界，允许从有限G中挑最坏位移；不保证单次已固定校准集的实际FPR，不保证G以外位移、光照、类别外推。并列分数使strict规则保守。已有开发集合上的设计选择不构成确认性验证。
- 查询时只需实际输入的配准与一次5视图评分，不对每个query跑9个平移。9视图只用于正常fit/calibration的准备。原图预算未增，但编码计算增加，必须披露。

### 3. 如何尽量保留召回，以及不能保证什么

配准试图在分数形成前消除正常几何变化，因此希望无需大幅抬阈值即可恢复capsules排序和chewinggum校准。whole保留，不能简单用min(whole,crop)把所有crop特有异常压掉。orbit-max阈值本身可能更保守，故不能承诺保留69%或任何固定召回比例；**只用正常数据，在没有异常分布假设时不可能证明异常召回不降**。若配准未能稳定正常分数，不能以理论FPR界掩盖召回损失。

## 验证顺序与反证条件（未启动新推理）

1. **先CPU读取原RGB/已有maps（本轮缺失）**：检查上述重复FP及完整病例表的clean/shift输入、共同GT、W/H/L地图、keep变化；量化反射边界与裁块边界条带的响应质量占比。若不是边界热点，记录反证，不能事后只挑支持案例。
2. **仅正常的几何预检**：在fit图和9个自扰动上测配准误差、有效面积和回退率；配准95%误差须≤whole448下1像素、回退率≤5%作为预定工程准入条件。不合格则停止主方案，不能看测试异常来改template规则。参数冻结前这些界可讨论，但实跑后不追着test改。
3. 后续需新编码时另行安排：原HiFusion、仅配准、仅orbit校准、配准+orbit校准四臂；LoFusion作同几何对照，AD_P/W保持。先收齐正常分数并封存全部参数，再评价所有六类/三seed/四条件。新增六类按暴露审计留作确认，不能宣称都未见。
4. 正常稳定性指标：各arm同图shift score变化、95%尾部、地图对齐误差、配准/回退率；开发异常只用于冻结后报告。检测报告共同FPR ROC与真实normal-only operating point，定位维持PixelAP/AUPRO，含裁块外/回退区域缺陷召回。
5. 期望而非已达成：capsules低FPR排序恢复；chewinggum实测位移FPR下降且不靠大幅牺牲Recall；clean和其他四类不退化。最终是否接受须在新推理前与共同协议冻结数值门槛；本文件不授权GPU。失败停止，不据旧六类异常扫配准器、融合权重或阈值。

## 算力与交付状态

已完成的是分数诊断、源码审查、正常样本方法设计、内部几何恒等式CPU检查。主数据分析约1秒内完成；未有任何新方法效果结果。

后续初始估算：每类100张正常fit/cal ×9变换×5视图=4,500 encoder images；只做两个重点类为9,000视图，六类27,000视图，未计reference重建、测试集评价或Lo四视图控制。三seed可共享query编码，matching需逐seed；不能直接乘三倍编码，也不能把上述算术当GPU时长预测。真实运行前复用旧实测速率另估资源。

[诊断回执](receipt.json) 记录84项源输入哈希与输出CSV；旧288个操作点已精确复现。新增文件在ignored cache，本报告为本轮唯一阅读入口；独立机器附件用于复算。未更改旧参数、报告、热图或实验结论。
