# 当前状态与待办

文档更新：2026-10-25。本轮先补经典 MVTec AD 全 15 类 P1/P2 第二基准；EA研究线仍收尾暂停，历史GPU授权不作为EA本线自动重启依据。分工与执行规则见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| 经典 MVTec AD P1/P2 / 本线程，独立 agent 复核 | DATA_REVIEW_VERIFIED：原始归档及6,644个文件双重核验、5,354图/1,258mask和180组references通过；即将执行preflight/正常图资格，尚无全量模型结果 | [唯一入口](research/outputs/course_p1p2_mvtec_ad_v1/README.md)：15 类、435 class-config、58,725 预测；20 calibration +10 AE validation/类；数据/权重/协议审核后运行，优先于 P3 扩展 |
| 十二类 P1/P2 / 本线程补充交付 | BASELINE_CLOSEOUT_VERIFIED：348 class-config；52,258预测、32,436嵌套检查、42组oracle、20例模型视觉复核及isolated效率通过 | [执行入口](research/outputs/course_p1p2_visa12_v1/README.md)：补充QA已完成：78个class-config/624图isolated efficiency，分数差0；旧六类数值复用PASS，历史字节连续性仍UNKNOWN |
| B2 moving crop / 本线程 | COMPLETE / NO_GO：`ab25873`，12,554次forward、778.33秒、峰值2.51GiB；168项评价及684项独立图像/阈值复算通过，GPU已释放 | [研究入口](research/outputs/p3_crop_boundary_v1/README.md)：chewinggum/K4/3seed/4condition；七臂，最多12,740forward/1小时。v1 coverage NO_GO保留，v2只在clean-reference范围准入；按冻结联合门槛不晋级；不扫参、不扩矩阵，收益和召回/定位代价见结果 |
| P3逐图归因与参考来源 / 本线程 | COMPLETE：零forward/GPU；744项复算、1126份历史哈希、696次1NN parity通过 | [诊断入口](research/outputs/p3_crop_boundary_v1/README.md)：moving新增漏检非裁掉；定位诊断净下降89.2%来自OOB whole-only子集。R暂缓；后续单一回退对照见下行 |
| Moving→Static单一回退 / 本线程 | COMPLETE / MECHANISM_ONLY_NO_GO：回退local PRO5 +7.55pp，但相对MovingHi净增1次FN和1次FP；零forward/GPU | [结果入口](research/outputs/p3_crop_boundary_v1/README.md)：独立复算通过；停止候选，交付负结果与共享校准影响给论文审阅；不扫参、不扩类 |
| 正常子空间方向 / 本线程 | COMPLETE：PCA_NN有AUROC/FPR/PixelAP收益，但AUPRO保护失败；PCA99也未晋级 | [执行入口](research/outputs/course_p3_subspace_v1/README.md)：14040分数、900图像/组件与360原始重建审核通过；本版本不扩展，零新GPU/encoder |
| EA_split校准与后续读出研究 / 本线程 | CLOSEOUT_COMPLETE / EXPERIMENTS_PAUSED_BY_USER：已有收益、失败原因及适用边界已整理；保留EA50/EA203对照，未晋级后续修正 | [收尾与对照交接](research/outputs/course_p3_ea_closeout_v1/README.md)：暂不运行/排队新实验；历史待办不再生效；另一个方向按封存对照契约复用 |
| 十二类 P3 / A，B 复核 | 共同协议和数据审计已合入；来源/近重复组资格、候选和执行条件未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：接入[数据审计](research/course/visa12_v1/README.md)，完成候选及消融取舍；R/L/BNET 不因文档合入获得运行授权，BNET 仍为 DISCUSSION_ONLY / NOT_RUN |
| 课程到 CVPR：检索容量/重采样方向 / 独立任务 | 独立推进，PR #14 尚未合入；本线暂停不影响其授权与运行状态 | 以 [PR #14](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/14) 及[该分支 TASKPLAN](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/research/course-to-cvpr-roadmap/TASKPLAN.md) 为准；本次仅保留导航，不复制其易过期运行状态、不修改该分支 |
| MVTec AD 2 / B，A 复核 | PREPARATION_PLANNED | 按[接入清单](docs/TEAM_WORKFLOW.md#4-mvtec-ad-2接入准备)完成来源、manifest、loader 和正常图 CPU 检查；正式评价和官方提交未运行 |
| 课程论文初稿 / 既有写作任务 | 独立 `aiaa3201-paper-draft` 已有8页正文+1页参考文献编译初稿及未提交修改 | 本线程保留该副本；本次补充QA与研究结果通过PR交接给写作，不冒充已整合或正式提交 |
| Demo / 外部提交 / A+B | PENDING | 本地论文写作之外，Demo、Overleaf 同步及 Canvas/arXiv 提交另行安排；交付要求见[课程要求](docs/COURSE_REQUIREMENTS.md) |

原六类已用于开发；新增类中的 pcb1/macaroni1 有历史 pilot，不能将新增六类整体称为未见 holdout。基线旧流水线已结束；保护冻结源码/输出，不争用服务器资源，不重启 RHPM/RDR/DPM 等已停止版本。

既有写作任务及其自动跟进独立维护，本线程未修改自动化。基线矩阵及本次补充QA已完成；后续写作整合应引用本次结果并保留旧计时、模型视觉审阅与人工验收的区别。

## 分支与交接

2026-10-24 集成：PR #9→#10→#11→#12→#13已按依赖顺序合入dev；#14独立保留，main不变。审阅依据及检查限制见[机器回执](research/archive/pr9_13_merge_review.json)。

历史核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `main` | 稳定里程碑 `e46d168`；完整验收后另走 dev → main PR |
| `dev` | A 串行维护集成；包含十二类准备、基线实现/恢复修复与裁块交接，合入不等于实验完成 |
| `exp/mvtec-ad-p1p2` | [Draft PR #15](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/15)：从 `50e49c8` 独立准备经典 MVTec AD 第二基准；不修改独立 PR #14 或既有论文副本 |
| `exp/visa12-baselines` | 原矩阵已结束；冻结运行源码 `43b8a2d` 不变，结果由本次补充交付承接 |
| `exp/p3-ea-calibration` | [PR #13](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/13)，证据审阅及112项相关CPU测试通过；本PR与前序#9–#12均已合入dev；保留EA50/EA203及全部未晋级结果，暂停本线新实验 |
| `exp/p3-normal-subspace` | [PR #12](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/12)：已合入dev，基于PR #11；交付PCA受控筛选和EA_split四条件整体正向候选，单独冻结，旧结论不改写 |
| `exp/p3-static-fallback` | [PR #11](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/11)：单一回退对照及MECHANISM_ONLY_NO_GO交付，依赖PR #10/#9，已合入dev；不改冻结旧方法 |
| `exp/p3-attribution-reference` | [PR #10](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/10)：诊断交付；基于PR #9，已合入dev。原NO_GO保留，后续回退对照另分支交付，不改写作副本 |
| `exp/visa12-closeout-moving-crop` | [PR #9](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/9)：基线收尾与限定移动crop完整NO_GO交付，已合入dev；不改其他写作副本 |
| `research/crop-boundary-handoff` / `research/crop-boundary-b` / `research/crop-boundary-server-v2` | PR #5/#6/#8 已合入；保留冻结 commit、原交接及失败记录，负责人确认不用后再清理分支 |

本次文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付；已对照 #6/#8 消解状态冲突，保留论文写作授权与最新研究结论。审核通过 66 项 CPU 测试、1,280 项 compact 独立核算、369 份冻结证据及 25 份交付文件哈希检查；未重跑 GPU。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。
