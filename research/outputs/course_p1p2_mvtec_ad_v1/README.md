# P1/P2 第二基准：经典 MVTec AD

本轮先补齐课程基线的跨数据集覆盖，再讨论 P3 方法扩展。当前执行状态只维护在 [TASKPLAN](../../../TASKPLAN.md)；本页集中说明协议、复现和后续结果，准备完成不等于实验完成。

## 范围与比较边界

使用经典 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 全部 15 类、官方 train/test 和像素 mask。官方训练均为正常图，3,629 张；测试正常 467 张、异常 1,258 张；[计数来源为原论文 Table 1](https://link.springer.com/article/10.1007/s11263-020-01400-4/tables/1)。许可为 CC BY-NC-SA 4.0。MVTec AD 2 保持独立准备范围。

沿用 P1 配准/差分（含不配准对照）与正常 ConvAE；P2 为 AnomalyDINO K=1/2/4/8 × seeds=17/29/43，以及 AnomalyCLIP。共同 448 几何与作者 native 几何分开报告。共 29 配置/类、435 class-configurations、58,725 条 calibration/test 预测。完整机器配置见[执行协议](../../course/mvtec_ad_baselines/protocol.json)。

VisA 已有结果与 MVTec 的第二基准结果能检验方法排序和失败模式是否跨类别/数据集重复，但不会自动证明方法创新或独立泛化；两个基准的目标正常图预算不同，AnomalyCLIP 也使用相反来源的官方 prompt checkpoints。不能把这轮写成单一 checkpoint 的跨域迁移。未来 P3 仍需先冻结方法、超参数与对照，并另行记录开发/确认用途。

## 数据与正常图预算

[数据协议](../../course/mvtec_ad_v1/protocol.json)固定每类从官方 train/good 留出 20 calibration、10 AE validation，其余为 fit；全部类别使用同一规则。最小类别 toothbrush 有 60 张 train/good，因此剩余 30 张 fit，可以容纳最大 K=8。不能复用 VisA 的 100 calibration +64 validation 配额，也不能借用正常测试图。

分区与 reference 顺序由固定 seed、类别及相对路径散列决定，具体序列化由版本化 preparer 固定。三个 reference seeds 的 K8 集合必须不同，各 seed 内 K1⊂K2⊂K4⊂K8；references 只从 fit 选。总计 fit 3,179、validation 150、calibration 300。

图像与定位阈值都只用 calibration normals。α=.05、n=20 时 order statistic 为 ceil(21×.95)=20，以严格 `score > max(calibration)` 判异常。分辨率为 1/21≈4.76%；报告测试 FPR 及 Wilson 区间，不声称能可靠设定 1% FPR。AE checkpoint 仅用 10 张 held-out normal validation 的 MSE 选择。

数据准备器安全解包、核对官方计数和 mask、记录 encoded/decoded SHA256，并检查角色泄漏。完整性自检 `PASS` 与独立 review `VERIFIED` 分开；执行协议须同时绑定 manifest 和独立 review 的实际 SHA256，未绑定时拒绝正式运行。官方归档若触发重复图等异常，保留失败记录并检查来源，不删图或重抽来通过检查。

## 作者实现与权重来源

AnomalyDINO 使用固定源码版本和 DINOv2 ViT-S/14；遵循作者 MVTec `agnostic` 的类别 query-mask 策略：仅 capsule、hazelnut、pill、screw、toothbrush 开启，其余十类关闭，全部类均八角度参考增强。common/native 使用同一 mask policy，几何差异单独披露。[作者固定源码](https://github.com/dammsi/AnomalyDINO/blob/b9d1c2648e3a5247437d4d953d907a8f3d994457/src/utils.py#L97-L118)。

AnomalyCLIP 必须使用作者 `9_12_4_multiscale/epoch_15.pth`，SHA256 `94ce202da3e6486a864b904fdfed5057de75846c5834e446fd1d2fe7f97acb44`：它由 VisA 辅助数据训练，用于 MVTec。VisA 实验现有 `9_12_4_multiscale_visa` 权重由 MVTec 辅助数据训练，不能拿来作为目标零样本 MVTec 对照。辅助训练含相反数据集的异常图和 mask；“target zero-shot”不表示没有辅助异常监督。[作者 train.sh](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/train.sh)、[test.sh](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/test.sh)。

## 获取与运行

官方申请表已于 2026-10-25 提交并成功进入[官方下载页](https://www.mvtec.com/research-teaching/datasets/mvtec-ad/downloads)。表单个人信息不写入仓库。官网归档链接经重定向返回 404，因此允许从可校验公开副本获取原始归档；仅元数据相符不代表字节校验已通过。

原始归档预期 5,264,982,680 bytes，SHA256 `cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d`。哈希来自 [Anomalib 固定源码](https://github.com/open-edge-platform/anomalib/blob/dac2a62544d17f5cfef8152dc40f4ccafdc01df6/src/anomalib/data/datamodules/image/mvtecad.py)，源码文件 SHA256 `7c6fae68eb588a7d554065a93b3d4ba29fc3ef75d08c2371c81a67ca573f6a42`。[公开归档副本固定 revision](https://huggingface.co/datasets/micguida1/mvtech_anomaly_detection/tree/eb692b36147a3b3f12c561b879a062104c1f20b8) 的 LFS SHA256/size 与之相符；最终以完整下载后的本地 SHA256 为准。

```bash
python scripts/mvtec_ad/prepare_dataset.py \
  --archive data/mvtec_ad/downloads/mvtec_anomaly_detection.tar.xz \
  --data-root data/mvtec_ad/raw \
  --out research/course/mvtec_ad_v1/audit_run \
  --protocol research/course/mvtec_ad_v1/protocol.json
```

模型执行前先 CPU tests/preflight、独立数据复核、权重/源码校验和 normal-only parity。运行绑定固定 commit，使用独立 `runs/course_p1p2_mvtec_ad_v1/`，不改写 VisA 结果。共享 GPU 时保留并发 PID/归属，耗时标为 shared，不作为 isolated 效率证据。模型阶段预算上限 4 小时、单进程 allocated GPU memory 上限 6 GiB；CPU 指标阶段另计。失败即保留回执并停止，不自动扩大矩阵或调参重试。

实际归档已在本地与实验服务器分别通过完整 SHA256；[获取回执](../../course/mvtec_ad_v1/acquisition.json)保留固定来源。准备器[原始审计](../../course/mvtec_ad_v1/audit_run/audit.json)通过；独立代码随后重新核对完整 archive 的 6,644 个 payload、全部 raw 文件 SHA256、6,612 个 PNG 解码及 180 组有序 references，结果见[独立审核](../../course/mvtec_ad_v1/independent_review.json)和[接受回执](../../course/mvtec_ad_v1/review_receipt.json)。其中 1,213 张原图为灰度、4,141 张为 RGB，模型统一 RGB 转换；未发现 encoded/decoded exact duplicates。源组/近重复和 foundation pretraining overlap 仍未获独立认证。

数据审核脚本和原始 manifest 副本保留为机器可追溯材料；正式 runner 读取的[接受 manifest](../../course/mvtec_ad_v1/manifest.json)与审核原件字节完全相同。本地与服务器均通过 15 项数据测试、37 项 runner 测试；6 组 synthetic metric/provenance 自检见[CPU 回执](cpu_preparation_receipt.json)。准备阶段缺数据时的[拒绝执行回执](preflight_missing_data.json)保留，不能将其历史状态当作当前状态。

```bash
python scripts/mvtec_ad/run_pipeline.py --preflight --output /tmp/mvtec_preflight.json
python scripts/mvtec_ad/run_pipeline.py
```

第二条命令仅在已绑定且授权的协议中运行；会串行执行 RGB 缓存、四个 normal-only parity 阶段、P1/P2 全矩阵、评分冻结与 CPU 评价。启动需要至少 100 GiB 可用磁盘，运行中低于 20 GiB 则停止自有子进程。最终还需独立审核全部图像组，以及预先固定的 bottle/carpet/toothbrush ×7 配置 ×8 张测试图的像素指标子集，选择规则已在协议中于任何模型 forward 前冻结。

## 验收与结果

完成标准是 435 个 class-config 与 58,725 条预测齐全，嵌套 references/缓存身份正确，全部图像与定位指标完成，并独立检查阈值、代表性 FP/FN 和作者算子一致性。只在实际回执存在后添加成绩；不能用计划数量填充完成数量。

[独立结果审核脚本](../../../scripts/mvtec_ad/review_results.py)对全部预测的身份/数组做一次流式核验，独立重算 n=20 阈值、tied-score 图像指标、macro 和三 seed sample SD，并输出 FP/FN 索引。固定 21×8 像素子集以 exact 排序/region oracle 对照 histogram kernel，容差 .001 于正式结果访问前固定，失败不换样本。脚本在本地和正式服务器各通过 13 项 synthetic tests，并经另一 agent 复核，见[工具资格回执](result_audit_tool_receipt.json)；这不代表真实结果审核已经完成。

```bash
python scripts/mvtec_ad/review_results.py --root . \
  --out research/outputs/course_p1p2_mvtec_ad_v1/result_audit
```

仅在主流水线结束、全部分数冻结和评价齐全后执行。运行中的源码保持 `009a6ea`，结果审核工具从独立路径执行，不改变模型源码身份。
