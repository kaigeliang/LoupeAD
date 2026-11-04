# 局部正常距离收缩校正

AB-011，PREPARING / NOT_RUN。用户授权小规模验证，只用正常训练/参考拟合，禁止test调参。A实现/执行，B baseline_audit在独立目录复核；基于8549103与未合并PR51，任务分支research/local-contraction，不改旧冻结结果或报告。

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

入口`source/preflight.py`只CPU合成行为检查；`source/run.py --root <新运行根>`生产及封存；`source/evaluate.py --root <新运行根>`只在seal后评价。新运行根须含本协议、合同及scripts/local_contraction三份源码。详细运行/科学结果尚未产生。
