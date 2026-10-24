# 当前状态与待办

文档更新：2026-10-24。本轮已实时核对 kgliang-server；用户授权完成基线交付、B2协议和该服务器GPU新实验。分工与执行规则见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。

## 当前工作

| 工作 / 负责人 | 已记录状态 | 下一步与唯一入口 |
|---|---|---|
| 十二类 P1/P2 / 本线程补充交付 | BASELINE_CLOSEOUT_VERIFIED：348 class-config；52,258预测、32,436嵌套检查、42组oracle、20例模型视觉复核及isolated效率通过 | [执行入口](research/outputs/course_p1p2_visa12_v1/README.md)：补充QA已完成：78个class-config/624图isolated efficiency，分数差0；旧六类数值复用PASS，历史字节连续性仍UNKNOWN |
| B2 moving crop / 本线程 | COMPLETE / NO_GO：`ab25873`，12,554次forward、778.33秒、峰值2.51GiB；168项评价及684项独立图像/阈值复算通过，GPU已释放 | [研究入口](research/outputs/p3_crop_boundary_v1/README.md)：chewinggum/K4/3seed/4condition；七臂，最多12,740forward/1小时。v1 coverage NO_GO保留，v2只在clean-reference范围准入；按冻结联合门槛不晋级；不扫参、不扩矩阵，收益和召回/定位代价见结果 |
| P3逐图归因与参考来源 / 本线程 | COMPLETE：零forward/GPU；744项复算、1126份历史哈希、696次1NN parity通过 | [诊断入口](research/outputs/p3_crop_boundary_v1/README.md)：moving新增漏检非裁掉；定位诊断净下降89.2%来自OOB whole-only子集。R暂缓；后续单一回退对照见下行 |
| Moving→Static单一回退 / 本线程 | COMPLETE / MECHANISM_ONLY_NO_GO：回退local PRO5 +7.55pp，但相对MovingHi净增1次FN和1次FP；零forward/GPU | [结果入口](research/outputs/p3_crop_boundary_v1/README.md)：独立复算通过；停止候选，交付负结果与共享校准影响给论文审阅；不扫参、不扩类 |
| 正常子空间方向 / 本线程 | COMPLETE：PCA_NN有AUROC/FPR/PixelAP收益，但AUPRO保护失败；PCA99也未晋级 | [执行入口](research/outputs/course_p3_subspace_v1/README.md)：14040分数、900图像/组件与360原始重建审核通过；本版本不扩展，零新GPU/encoder |
| 分类/定位解耦 / 本线程 | MACRO_SYSTEM_CANDIDATE：四条件整体筛选通过，clean Recall +3.11pp、PixelAP +4.46pp、联合TP +17；类别保护仍有缺口 | [本轮入口](research/outputs/course_p3_subspace_v1/README.md)：648项独立复算通过；23/72配置Recall下降，联合提升区间跨0；不称十二类或独立确认 |
| EA_split 校准扩量 / 本线程 | COMPLETE_VERIFIED / PARTIAL_GAIN：capsules四条件Recall +4.67–5.67pp；clean整体Recall+1.67pp、FP−5；bright误报及类别保护未通过 | [本轮入口](research/outputs/course_p3_ea_calibration_v1/README.md)：保留EA50默认候选；EA203不全面替换，不扩矩阵；GPU已释放，无排队/自动跟进 |
| EA203退化归因 / 本线程 | COMPLETE_DIAGNOSTIC：candle阈值下降叠加双专家亮度漂移；fryum新增正常尾部以AC高贡献为主；原图亮度简单校正缺少支持 | [诊断入口](research/outputs/course_p3_ea_calibration_v1/regression_diagnosis01/README.md)：15,462项复算、1,518正常图统计；诊断零GPU，不改EA203结果；已授权探针见下行 |
| fit50正常亮度探针 / 本线程 | COMPLETE_VERIFIED / LINEAR_CORRECTION_NO_GO：1200 forward、301秒；六类均未通过双方向/三seed门槛 | [探针入口](research/outputs/course_p3_brightness_probe_v1/README.md)：candle bright误差降约27%但dim增20–30%；保留原EA203，停止该线性校正；GPU已释放，无追加测试评价 |
| 跨类别读出机制诊断 / 本线程 | COMPLETE_DIAGNOSTIC：六类AC主导通道随增亮切换30–52%；四类正常高尾全由local主导，top1仍保留高响应 | [诊断入口](research/outputs/course_p3_ea_mechanism_v1/README.md)：优先冻结统一global/local联合正常校准假设；尚无新候选效果，零GPU、无类别补丁 |
| 全局/局部联合校准 / 本线程 | COMPLETE_VERIFIED / PARTIAL_GAIN_NOT_PROMOTED：bright FP90→72、Recall+0.833pp；capsules四条件下降，小缺陷逐图保护失败 | [实验入口](research/outputs/course_p3_joint_calibration_v1/README.md)：统一候选不晋级；相对EA203新增149次含小缺陷图像漏检（58原图），保留原EA203；零GPU，不调参/补丁 |
| 十二类 P3 / A，B 复核 | 共同协议和数据审计已合入；来源/近重复组资格、候选和执行条件未冻结 | [共同协议](docs/P3_VISA12_COMPARISON_PROTOCOL.md)：接入[数据审计](research/course/visa12_v1/README.md)，完成候选及消融取舍；R/L/BNET 不因文档合入获得运行授权，BNET 仍为 DISCUSSION_ONLY / NOT_RUN |
| MVTec AD 2 / B，A 复核 | PREPARATION_PLANNED | 按[接入清单](docs/TEAM_WORKFLOW.md#4-mvtec-ad-2接入准备)完成来源、manifest、loader 和正常图 CPU 检查；正式评价和官方提交未运行 |
| 课程论文初稿 / 既有写作任务 | 独立 `aiaa3201-paper-draft` 已有8页正文+1页参考文献编译初稿及未提交修改 | 本线程保留该副本；本次补充QA与研究结果通过PR交接给写作，不冒充已整合或正式提交 |
| Demo / 外部提交 / A+B | PENDING | 本地论文写作之外，Demo、Overleaf 同步及 Canvas/arXiv 提交另行安排；交付要求见[课程要求](docs/COURSE_REQUIREMENTS.md) |

原六类已用于开发；新增类中的 pcb1/macaroni1 有历史 pilot，不能将新增六类整体称为未见 holdout。基线旧流水线已结束；保护冻结源码/输出，不争用服务器资源，不重启 RHPM/RDR/DPM 等已停止版本。

既有写作任务及其自动跟进独立维护，本线程未修改自动化。基线矩阵及本次补充QA已完成；后续写作整合应引用本次结果并保留旧计时、模型视觉审阅与人工验收的区别。

## 分支与交接

2026-10-24 核验：PR #1–#6、#8 已合并；#6 / #8 的 merge commit 为 `e7ce0b8` / `ae8bd58`。#7 交付本页所用的文档整理，合并记录见 [PR #7](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/7)。操作前重新核对远端。

| 分支 | 用途与下一步 |
|---|---|
| `main` | 稳定里程碑 `e46d168`；完整验收后另走 dev → main PR |
| `dev` | A 串行维护集成；包含十二类准备、基线实现/恢复修复与裁块交接，合入不等于实验完成 |
| `exp/visa12-baselines` | 原矩阵已结束；冻结运行源码 `43b8a2d` 不变，结果由本次补充交付承接 |
| `exp/p3-ea-calibration` | [PR #13](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/13)，草稿已交付实测PARTIAL_GAIN；基于PR #12；203-normal校准完成且独立复核通过，保护历史EA结果，指向dev交接 |
| `exp/p3-normal-subspace` | [PR #12](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/12)：指向dev待审，基于PR #11；交付PCA受控筛选和EA_split四条件整体正向候选，单独冻结，旧结论不改写 |
| `exp/p3-static-fallback` | [PR #11](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/11)：单一回退对照及MECHANISM_ONLY_NO_GO交付，依赖PR #10/#9，指向dev待审；不改冻结旧方法 |
| `exp/p3-attribution-reference` | [PR #10](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/10)：诊断交付；基于PR #9，指向dev待审。原NO_GO保留，后续回退对照另分支交付，不改写作副本 |
| `exp/visa12-closeout-moving-crop` | [PR #9](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/9)：基线收尾与限定移动crop完整NO_GO交付，指向dev待审；不改其他写作副本 |
| `research/crop-boundary-handoff` / `research/crop-boundary-b` / `research/crop-boundary-server-v2` | PR #5/#6/#8 已合入；保留冻结 commit、原交接及失败记录，负责人确认不用后再清理分支 |

本次文档/研究目录整理通过独立 `docs/navigation-cleanup` 分支交付；已对照 #6/#8 消解状态冲突，保留论文写作授权与最新研究结论。审核通过 66 项 CPU 测试、1,280 项 compact 独立核算、369 份冻结证据及 25 份交付文件哈希检查；未重跑 GPU。完整归档与目录盘点见下方恢复记录。

## 已完成工作与历史恢复

已完成实验及负结果只查[结果索引](research/outputs/README.md)，每轮一个首读入口。PR #1/#2 的合入依据见[审查记录](research/archive/pr12_merge_review.json)，#3 见[数据核验](research/course/visa12_v1/review_receipt.json)。

PR #4/#5 的详细交接原文见[本次 Git 恢复记录](research/archive/20261023-doc-navigation/structure_recovery.json)中的 `TASKPLAN.md`；D050 原授权与最终检查点见[此前恢复记录](research/archive/20261023-doc-navigation/convergence_recovery.json)。历史授权不自动适用于新实验。
