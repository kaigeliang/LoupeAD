# 局部正常距离收缩校正

AB-011，COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE。用户授权小规模验证，只用正常训练/参考拟合，禁止test调参。A实现/执行，B baseline_audit在独立目录复核；基于8549103与未合并PR51，任务分支research/local-contraction，不改旧冻结结果或报告。

## 小试结果：未保住普通增强收益

**该固定方案失败：少误报来自以大量新增漏检为代价的工作点变化，不能采用。** 全部64正常与64异常来源×7条件均评估，没有根据303/272改参数。以下FP/FN均为次数，clean各64、六扰动各384，同源条件相关。

| 方法 | clean FP/FN | 六扰动FP/FN |
|---|---:|---:|
| official，同输入受控复现 | 1/19 | 11/95 |
| 普通增强 ordinary_top | 2/9 | 22/54 |
| 简单双层 raw_two_layer | 1/16 | 17/87 |
| **局部收缩校正，主候选** | **0/20** | **7/112** |
| 普通局部尺度归一化 local_density | 15/4 | 153/11 |
| 打乱收缩场 shuffle_contraction | 7/7 | 50/39 |
| 全局常数缩放 global_contraction | 2/9 | 22/54 |

六扰动相对ordinary，主候选移除16FP、又新增1FP（cashew050/combined），新增58FN、没有救回ordinary漏检。原41次ordinary对official救回只保留8次，其中当前评分格仍有GT支持的只有7次；不能写成无损保留。clean移除2FP却新增11FN。四项主门全部失败，未改用次要臂给主方案翻案。

分两类：capsules从14FP/17FN变为2/56，cashew从8/37变为5/56。七条件至少一次出错的正常来源11→6，异常来源13→27。控制两方法clean共同正确的62正常＋44异常来源后，六扰动仍从ordinary的12FP/4FN变为7FP/14FN，不能只把损失归因于clean原有难例。

主候选对official救回8/新增25FN，对双层救回3/新增28FN；其中同一个cashew070/rotate_minus属于有GT但评分格无GT支持的报警，单独列为非GT，非定位不可评估。该图评分集中于物体轮廓/表面及下缘背景，GT小区域在右上背景；不把混合位置称纯背景救回。ordinary本来已报警，因此这不是对ordinary的新增检出。

### 为什么失败

303和272七条件现在全部不报警，clean score/tau分别1.041→0.912、1.001→0.912，但这不等于识别了真假缺陷。

参考局部校正改变了整个距离分布。capsules的cal q95乘了3.261，新增39FN的图像分数增幅中位数仅2.756；cashew阈值乘了2.886，新增19FN分数增幅中位数仅2.668。相对阈值分别约降低15.5%和7.6%。两类控制q95尾部的cal图身份仍为005/001、019/017，公式无误。58个新增FN在新top1%内仍有GT格支持，属于仍保有缺陷局部证据但图像分数不够，不是把全部缺陷格删掉了。

该比率从正常参考学到的是正常邻域尺度，不是“假热点概率”。将其直接除到每个查询patch上，也会降低真实缺陷相对校准尾部的分数。全局常数缩放完全抵消且全部936决策与ordinary一致，排除了单一整体单位缩放解释；简单density和shuffle则明显增加误报，也没有达到目标。以上为这一个固定配方的证据，不能推断所有局部校准方法无效。

[完整指标与配对门](execution/attempt01/evaluation/summary.json)、[全部6272条query-arm记录](execution/attempt01/evaluation/rows.json)、[全部变化](execution/attempt01/evaluation/changes.json)、[阈值与逐组倍率拆分](interpretation.json)。A已查看[固定首批13案例](execution/attempt01/evaluation/visuals/manifest.json)及[272与唯一非GT补图](execution/attempt01/evaluation/visuals_supplement/page_000.jpg)，共6页15观察（8正常、7异常）；不是全部变化逐图目视审查。全部正常数值评价与视觉抽样分开。

停止此固定方案，保留ordinary_top作为强基线；不根据已曝光测试图降低校正强度、重新挑参考、混合原图分数或调阈值。原protected/SPACE负结果也不改判。

## 假设与方法

[上一轮诊断](../local_increment_frozen_eval_v1/README.md)显示：303/272相对K4参考的局部覆盖缺口原已存在，适配使目标相对cal尾部上移。校准图中虽有相近正常局部，但不得加入bank或用于拟合。此次检验能否只从K4正常参考学到外观相关的适配距离尺度，减轻误报且保留ordinary_top检出收益。

对于原bank中的每个token b，分别对另外3张原始正常参考的全部旋转计算最近距离D0(b,s)、Da(b,s)。排除b来源的全部旋转，c(b)=median_s[Da(b,s)/D0(b,s)]。查询在适配空间命中原bank token j，校正距离为d_adapt/c(j)，仍用原PCA keep和top1%图像均值。没有增加参考图、改变权重或重训。

两个最近邻可能不同，c估计的是跨来源正常距离尺度变化，不能称局部Jacobian或纯对应收缩率。所有适配/检索使用FP64；固定原bank顺序首次最小值，任何跨源距离≤1e-8立即STOP，不看query后更换floor/clip。分子沿用旧ordinary地图，核新全bank距离误差≤2e-5，只用新NN索引选择局部场。

局部尺度校正已有先例：[REB作者摘要](https://arxiv.org/abs/2308.12577)提出LDKNN；本地也已研究密度控制。本方案不宣称全球原创，新增可检验假说是适配前后相对尺度能否优于单纯适配后密度。不是将旧密度控制改名晋级。

## 冻结对照、数据和判定

主候选local_contraction；同时报告official、ordinary_top、原raw_two_layer。机制对照local_density为d_adapt/median_s Da；shuffle_contraction固定PCG64 seed0打乱同类c对应；global_contraction用全类median c，预期被q95完全抵消，作为数值等价自检。次要臂不替换失败主候选，不扫参数。

原两类capsules/cashew、K4/seed0，每类4正常来源拟合（含原8旋转），原20clean cal只取每臂linear q95并跨条件固定。cal不用于局部拟合或参考选择。128历史query含全部64正常×7条件，非独立确认或真实重拍；测试例303/272只在评价时解释，不能进入规则分支。先封存所有正常参考场，再仅用cal封存阈值，再完成query分数seal，最后开旧标签/GT网格评价。

主成功门：六扰动相对ordinary至少移除1FP，无新FP、无新FN，保留此前41次救回；clean不新增FP/FN。另报官方11FP目标、简单双层、全部旧命中变化、GT/nonGT支持、按来源worst及共同clean正确子集。0总差不等于0新错误。

## 预算、复现与证据

[协议](protocol.json)、[源码合同](contract.json)。0新encoder forward、0训练更新，仅缓存特征上的适配代数和全库检索；共享A6000预算1800秒/6GiB。独立新运行目录，不覆盖旧run；数值/身份/预算失败停止，不自动换公式或扩大实验。新校正分数是一次新方法的小试，不能称仅复述旧检测结果。

入口`source/preflight.py`只CPU合成行为检查；`source/run.py --root <新运行根>`生产及封存；`source/evaluate.py --root <新运行根>`只在seal后评价。新运行根须含本协议、合同及scripts/local_contraction三份源码。冻结源码9dd41ee，CPU8行为门通过，B预审PASS（contract6c35397c）。单次运行与评价均退出0。[成本回执](execution/attempt01/costs.json)：205.67秒，峰值GPU allocated932286464字节（889.10MiB），1952输入末尾重hash；936原ordinary地图重放最大误差1.37e-6。GPU已释放，共享测时不是部署推理延迟；编码/训练增量均0。[B独立审计PASS](audit/receipt.json)：299551项/40726276数值，3807输入末尾hash不变；全936记录、6552分数、14阈值、6272评价行、189组、36配对与1322变化重算一致。固定384参考跨源距离与758 query全库NN抽查通过，抽样无近tie；不是所有token全库最优性均独立穷举。CPU149.68秒，0 GPU/encoder/训练/新GT。技术PASS不改变四项科学门失败。

大数组/原缓存仅远端保留：`kliang-server:/data/disk1/home/kgliang033/runs/local_contraction_v1_20261104`；本地归档协议、源码、seal、逐图分数/指标、审计及示意图，不提交checkpoint/特征/拟合数组。生产源码合同保持，视觉补图只读已完成结果，原视觉脚本亦在远端保留。运行前预审修正了GT不可评估分类，正式生产只执行一次，无失败重试/结果后换参。

收尾核验：只合并了本轮重复preflight副本；原冻结证据、失败结果和大缓存保留。源码/文档`git diff --check`通过，两个原始nvidia-smi日志自带行尾空白，为保留原始字节单列排除，不称全文件零告警。任务交付状态与PR见TASKPLAN；未合并dev/main或修改报告。
