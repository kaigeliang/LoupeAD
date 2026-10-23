# 原图对称裁块小试（本地，不 push）

## 结论

**SMALL_DEVELOPMENT_PILOT_GO：预先固定的原图裁块+整图融合，在本次两类开发小试中同时改善检测和定位，通过原定联合门槛。** 这是继续验证的资格，不是十二类结论，也不是独立泛化确认。没有从消融中事后改选赢家。

范围固定为 capsules + cashew、K4、seed17、clean；完整310张测试图（200异常、110正常），每类50normal-fit + 50独立normal-threshold，共200校准正常图。8张reference另计，所有组互斥。旧两类属于已使用的development；没有读取新增六类或新增条件来选择方案。

## 方法与对照

原图四角2×2裁块，边长round(4/7原尺寸)、约25%重叠，每块resize448；reference和query对称裁块，reference保持8个旋转。crop bank包括全部参考patch，query采用已有整图foreground keep。四块距离图投回common448，重叠均值、应用shared keep、Gaussian sigma4；整图保持旧AD地图。

正常fit50的map top1% IQR对整图和裁块分别定标，固定等权融合，不搜索权重。每个arm再用相同448 top1%/max的P读出，独立threshold50的第49顺位、strict >。历史AD-P也保留为强对照。同读出整图用于排除读出单独变化；low-detail对照先把原图缩为448再恢复原尺寸，随后按完全相同裁块/参考/评分流程处理。

## 两类等权macro结果（%）

| 方法 | Recall↑ | FPR↓ | Image AUROC↑ | Pixel AP↑ | AUPRO@.05↑ |
|---|---:|---:|---:|---:|---:|
| 历史AD-P | 78.50 | 3.50 | 95.54 | 53.20 | 85.73 |
| 同读出整图 | 79.50 | 2.67 | 95.85 | 53.20 | 85.73 |
| 原图裁块+整图（主候选） | 82.50 | 0.83 | 97.18 | 58.13 | 90.47 |
| 缩小后裁块+整图（细节对照） | 87.00 | 3.67 | 97.05 | 58.57 | 89.17 |
| 仅原图裁块（消融） | 79.00 | 1.00 | 97.03 | 57.48 | 89.45 |

主候选相对历史AD-P：Recall +4.00pp，FPR −2.67pp，Image AUROC +1.63pp；Pixel AP +4.93pp，AUPRO@.05 +4.74pp。同读出整图对照也被主候选在上述所有主指标上超过，因此收益不只是换了读出规则。

- capsules：Recall 89%→92%，FPR 3/60→1/60；Pixel AP +5.49pp，AUPRO@.05 +5.43pp。
- cashew：Recall 68%→73%，FPR 1/50→0/50；Pixel AP +4.36pp，AUPRO@.05 +4.05pp。
- 合计：旧TP157/FN43/FP4，新TP165/FN35/FP1。救回12个旧FN，同时新增4个FN；移除3个旧FP、没有新增FP。并非每张图片都改善。
- 表中FPR是等类macro。合并micro为4/110=3.64%→1/110=0.91%，不可混用。
- common448小组件（面积≤196像素）any-hit macro为35.82%→49.37%。这是当前448几何上的诊断，不代表原图尺度小缺陷定义。

## 必须保留的限制与代价

1. **原图细节归因门槛未通过。** LowFusion也有明显收益，Pixel AP 58.57%略高于HiFusion58.13%；其Recall87%更高，但FPR3.67%也更高。当前支持“裁块+整图融合值得继续”，不支持“收益全部来自原始高分辨率细节”。可能包含物体在视野中的尺度、上下文、mask栅格化与融合影响。
2. 仍有局部回退：capsules Pixel AUROC下降约0.09pp；macro异常图背景pixel FPR从0.2329%升至0.2969%，normal pixel FPR从0.00109%升至0.00150%。定位覆盖增加不是无代价的。
3. 仅两类、一个参考seed、clean。阈值FPR受110张正常测试图的样本量限制。配对bootstrap相对历史AD-P：Recall差95%区间[+0.5,+8.0]pp，FPR[-6.33,0]pp；相对同读出整图Recall区间[-0.5,+6.5]pp。这些是条件development区间，没有选择修正，不能替代独立确认。
4. crop与whole共用既有foreground support，不能恢复已被whole mask排除的缺陷。原图裁块回投采用整数源窗口与四舍五入common448端点，单边存在约0.5像素栅格近似。whole保留原render，而crop先拼接后mask，故不能单凭本试验分离mask栅格化贡献。

## 算力评估与实耗

- 预估先由4张正常图片校验跨主机特征，再测正常裁块编码和同尺寸synthetic-bank检索成本。最大归一化特征误差3.904e-6<2e-5；旧native top一致，render最大差2.98e-8，旧P最大差1.106e-6。
- 预测主体约107.47秒，保守2倍214.94秒；预先上限一张A6000、30分钟，无自动扩大。
- 实际4592次新增448编码，GPU评分阶段 **111.86秒**；含正常预检和分数封存的两个成功进程墙钟约 **128.27秒（0.0356 A6000卡时）**。这是包含I/O的保守进程时长，不是纯GPU kernel时间。
- PyTorch peak allocated **0.635 GiB**；运行中nvidia-smi采样进程1208MiB（非峰值监控）。高/低两个crop bank各192MiB；逐query流式处理，无所有query特征大缓存。
- CPU独立评价19.41秒；数据/权重包231.1MiB，传输及核验约4分钟，另计网络时间；原始地图约1.14GiB留在TAI私有目录。
- 原Python3.9预检在vendor类型注解导入时失败，未做encoder forward；失败记录保留。随后使用已有Python3.12/torch2.6环境并通过parity，不改vendor、权重或现有环境。准备过的annotation兼容脚本未执行。
- DPM所在原服务器未受本轮GPU运行干预；本轮使用空闲TAI GPU0，已退出释放。未训练，未运行新增类、多seed或扰动扩展。

## 复核、文件与恢复

- [冻结协议](protocol.json)、[正常预检与估算](benchmark.json)、[运行上下文](execution_context.json)。
- [评分封存](score_receipt.json)、[独立评价回执](results/evaluation_receipt.json)、[结果摘要/区间](results/summary.json)、[逐类image指标](results/image_metrics.csv)、[逐类pixel指标](results/pixel_metrics.csv)、[错误转换](results/decision_transitions.csv)。
- [独立数值检查](review/independent_cpu_checks.json)、[评价器QA](review/evaluator_preseal_qa.json)、[本机独立image复算](review/image_metric_check.json)、[交付哈希核验](delivery_verification.json)。独立重算全部P分数最大差0；像素65536/131072 bins最大指标差7.90e-6，低于冻结0.001要求。评价前封存GT三文件hash与评价输入一致。
- 本机保存脚本、协议、所有image分数/索引/校准参数、结果和回执。完整原始热图及输入资产：`TAI:/mnt/data/kaigeliang/p3_native_crop_v1_20261023`。不是/tmp，不自动删除。`rawmaps.npy` SHA见score_receipt，可从`run.py`及封存assets复现；不要覆盖已封存结果。
- 复现实验Python：`/mnt/data/kaigeliang/miniconda3/envs/football-asr/bin/python`。正式执行源`run.py`，评价源`evaluate.py`；CPU评价前执行`verify_evaluation_inputs.py`。复跑应另建版本目录、先检查GPU归属并取得相应运行范围，不能直接覆盖本目录。
- 当前全部新增文件均在ignored cache；tracked worktree未变，无commit、push、PR更新、报告/Overleaf写入。

## 后续建议（未运行）

保留这版固定主候选和low-detail对照，下一轮优先在旧六类、三reference seeds上验证，并加入既有光照/位移条件，再判断是否进入十二类。不要根据本轮结果调融合权重或把LoFusion事后换为主候选；原图细节的独立价值需额外匹配mask/上下文的消融。本轮到小试结束，不自动扩GPU。
