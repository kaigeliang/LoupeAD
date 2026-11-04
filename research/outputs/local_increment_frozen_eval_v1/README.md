# 冻结局部增量模型：真实检测补评

状态PREPARING。用户明确授权在[原代理门停止](../local_increment_v1/README.md)后，用已冻结模型评价真实正常/异常图，不重新训练或调参。旧PROXY_COLLAPSE_STOP及原回执保持原字节；本轮为独立命名的诊断性推理，不把旧门改判PASS。

## 范围及固定对照

capsules/cashew、K4/seed0、原128历史query（64正常、64异常）×7条件，加每类20张clean正常cal；全部源与原BNM/AB008一致，没有按本轮分数筛图。7条件为clean、gamma1.18/.85、±12°、blurσ1及gamma1.18→blur1→+12°。这是已暴露开发数据上的同源配对诊断，不是独立确认或真实重拍。

8个末步checkpoint由原training.json、原training_seal和独立审计确认；本轮[协议](protocol.json)逐个固定SHA，读取前后核验。适配器eval并关闭参数梯度；新推理入口不含优化器、训练更新或代理生成。rank8、600历史更新、损失权重、层、参考bank、448输入、mask和读出规则均不改变。

主要候选继续为protected_max；protected_top固定次要输出，不依据结果重新选择主候选。13个预设输出全部保留：

- 官方AnomalyDINO受控复现（旧封存官方臂精确重放）、原特征max、简单双层、四旋转map_mean/score_mean。
- ordinary/protected/shuffled/synthetic四个既有适配器各自的top1%与max读出。

普通增强和候选使用相同架构/训练预算/正常来源；对照到同一读出才能判断增量保护的额外作用。rawdual严格沿旧sqrt(deep×mid)最大值、normal-max20补检OR官方报警，clean168分数与两类阈值逐值校验。官方列不是论文表格分数。

阈值仍由同20张clean cal按既定q95计算后跨条件固定；这是原先规定的正常校准，不是测试后调阈值。rawdual维持max20工作点。四旋转、原官方等已有预测只在身份和SHA完全一致时复用；新观测同一次forward提mid/deep，各臂共享原raw特征计算的观测图PCA keep。

## 评价目标与报告边界

评价程序沿原冻结数学：所有正常图、异常图、条件和臂都纳入；预测与阈值SEALED_PRE_GT后才读取已封存GT格缓存。报告：

1. clean及各扰动FP/FN；六扰动合计分母各384次正常/异常判断，并同时报64个正常/异常来源的worst-case，不能把重复条件当独立样本。
2. 相对各自clean新增错误及固定官方clean正确集受损；成对区分救回FN、新增FN、新增FP、消除FP，不只看净差。
3. 救回中的GT格支持、非GT位置、边界参与与无法评价GT；非GT不自动叫背景，格子相交不等于像素定位或因果支持。可视化复核范围如实记录。
4. 主候选对官方、同读出普通增强、简单双层及其余强对照；AUROC/完整ROC只作辅助，不用测试曲线挑部署阈值。

主门保持原定义：clean FP/FN不增，六扰动FP不增且FN下降、正常源worst-case不恶化、GT支持救回多于GT支持丢失；对强对照逐一检验，部分指标改善不概括为全面鲁棒收益。源图分层配对bootstrap2000次，历史暴露限制保留。即使本轮诊断阳性，旧代理门失败仍保留。

## 预算、预审及复现

新增4cal编码器资格+768扰动query=772图像forward，上限800 /1500秒GPU生产流程 /24GiB allocated；0优化更新。旧396 forward及230.91秒单列，合计仍在原3000/1800预算内。使用相同共享A6000及既有Python环境，不挤占或终止他人进程，不声称独占速度测试。

原core、原训练run/evaluate、原协议/失败/权重保持不变。新[推理入口](../../../scripts/local_increment/frozen_run.py)的整个预测和阈值段与原run逐字相同；新[评价入口](../../../scripts/local_increment/frozen_evaluate.py)的统计段与原evaluate逐字相同，仅来源契约接受用户明确授权的旧停止checkpoint。新增[B独立审核](pre_review.json)后冻结源码及contract再运行。

远端隔离根为`/data/disk1/home/kgliang033/runs/local_increment_frozen_eval_v1_20261104`，旧训练根为`/data/disk1/home/kgliang033/runs/local_increment_v1_20261104`。新根的source包含frozen_run/frozen_evaluate/frozen_launch与原core/acquisition_state依赖；执行frozen_launch.py --root新根，单次锁及外层timeout保护，不自动重试科学运行。正常数值/身份资格失败保留日志；本轮不能再因旧代理门失败阻止已获授权的真实检测。

CPU静态核验已完成：[预检](cpu_preflight.json)记录原科学算式完全一致、AST无训练调用、旧冻结字节不变。正式预测前fresh4cal与原mid/deep/raw误差≤2e−5；所有936观测须mask一致、原深层距离对原map≤2e−5，全部checkpoint输入前后hash相等。新的checkpoint receipt与qualification纳入预测seal，原training_seal状态始终保留PROXY_COLLAPSE_STOP。

本文件当前不代表已完成推理或有检测收益；结果和复现回执将在本入口补齐。
