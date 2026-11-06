# ContextMixture第一阶段小规模验证

固定设计已实现，**379张测试图分数已封存；图像级目标失败，精确像素评价与独立结果审计尚未完成**。用户2026-11-07只授权第一阶段，第二阶段和全量均未运行。当前操作进度只看[TASKPLAN](../../../TASKPLAN.md)。

范围：candle/pcb1（VisA）、capsule/carpet（经典MVTec AD），K4/seed0；全部251张正常test＋128张原预选异常，80张cal、16张正常reference。异常为原小试排序前32/类，有类型偏差；有历史暴露，非独立确认。固定架构/参数见[原设计](../reference_difference_design_v1/README.md)，执行授权与预算见[contract.json](contract.json)。旧spec/README原字节未改，新合同覆盖旧execution=false授权状态，不改变方法。

## 已封存的图像结果

[score seal](execution/attempt01/score_seal.json)绑定全部459条含cal分数、379张测试图索引、阈值、资产身份与正常尺度；本地mirror逐文件SHA已核。以下数字来自该seal，等待B独立结果审核：

| 方法 | 正常FP / 251 | 异常FN / 128 |
|---|---:|---:|
| AD_official | 51 | 18 |
| W_map_top1 | 54 | 14 |
| CropFusion_K（Hi） | 71 | 7 |
| LoFusion_K | 53 | 10 |
| **ContextMixture（主候选）** | **26** | **124** |
| UniformMixture | 36 | 121 |
| HardContext | 23 | 116 |
| DetailMin | 4 | 124 |
| PrototypeMean | 34 | 116 |
| LeakyPrior | 24 | 124 |
| LoDetail | 36 | 116 |
| ResidualOnly | 27 | 124 |

主候选仅检出4/128异常；candle、pcb1、carpet各32异常全部漏检。少FP不能写成真实改进，移除KL也未恢复检出。不会依据这些test结果改阈值、换主臂或启动第二阶段。Pixel AP/AUROC、完整配对变化、GT/背景/KL归因待固定评价器完成后补齐；当前不提前给未完成指标。

## 实现与资格

A实现与运行，B独立评价器实现（A复核）、27项独立CPU检查及pre-run复核；A集成34项CPU全部PASS，远端同源码34项亦PASS。[B pre-run](b_pre_run_review.json)、[CPU qualification](cpu_qualification.json)、[server CPU](cpu_qualification_server.json)。CPU只用合成数据，无预训练模型/真实GT读取。

- [官方一致性](execution/attempt01/official_qualification.json)：四类K4、每类2张normal cal，原官方runner与候选whole桥接路径，8pair距离/map/score最大误差0，共272forward。非整个27类重跑。
- [原生资格](execution/attempt01/native_qualification.json)：原RGB中心干预后context输入完全一致，prior变化上界0；Hi/Lo真实预训练stem CPU/GPU/batch最大误差2.1458e-6，小于2e-5。全部四类资格后才test。
- [缓存资格](execution/attempt01/baseline_cache_qualification.json)：官方/Hi/Lo来自完全同名单、同cal、同源码/权重/环境的原attempt03 seal；RGB/input bytes与fresh whole特征核验，不引用论文分数或把旧值称新推理。

冻结评分源码里程碑f8d3f5f；[source receipt](execution/attempt01/source_receipt.json)绑定实际文件字节与环境。仅reference拟合每类2个主尺度，LoDetail另按同公式拟合2个控制尺度；cal仅各臂linear q95，无训练/合成异常/额外正常fit。每类尺度和阈值在自己的不可变文件封存，test前反复核SHA。

## 预算与复现边界

[run receipt](execution/attempt01/run_receipt.json)：评分耗时1428.28秒，10259 full-DINO/1206 stem输入（含CPU/GPU资格），0训练；GPU张量峰值13.33GiB，reserved峰值16GiB。完整workflow有GNU timeout KILL 7200s，含CPU评价，cap15187 full-DINO/24GiB GPU/64GiB RAM/30GiB新盘。未借用阶段B额度。

`scores.shared_inference_seconds`包含17DINO＋stem＋8新head的共同流水，不能当单臂部署延迟；baseline复用缓存，没有本轮独立测速，不主张加速。像素评价用全原图FP64精确排序，不分箱、不裁掉正常像素。

远端唯一run：`kliang-server:/data/disk1/home/kgliang033/runs/context_mixture_stageA_v1_20261107/attempt01`；运行源码快照`projects/context-mixture-stageA-src-20261107`。本地归档metadata/seals/分数/阈值/拟合记录/回执；native高维数组和旧baseline maps保留远端，不入Git。seal后的可视化单独source执行，只做显示归因，不改冻结评分/评价代码和阈值。
