# 远端计划原文快照

来源：origin/main `e46d1685ffc3f65456f687cf996ee1b4233f47a1` 的 TASKPLAN.md。下方原样保留；其中“无任何结果/等待算力”等状态只描述该分支当时视角，不覆盖本地D027或新服务器实况。当前执行见根目录TASKPLAN.md。

# TASKPLAN

更新：2026-10-22。截止：2026-12-11 23:59。进度展示：11/18、11/25。
**目前没有任何实验结果；下表中 DONE 只指文档/仓库工作。**

## Phase 1 · 课程必做

| ID | 任务 | 依赖 | 状态 | 验收产物 |
|---|---|---|---|---|
| R00 | 研究范围与证据规范 | 无 | DONE | README、AGENTS、scope |
| R01 | 创建远程仓库并推送 | 授权 CLI | DONE | GitHub 仓库 main |
| R02 | 核对课程原件并记录 SHA-256、类别键名映射 | 原始 PDF | TODO | COURSE_REQUIREMENTS 更新 |
| C00 | 算力：TA 在线额度 | 申请已发出 | PENDING（待批复） | 批复记录 |
| E1 | 数据 manifest、参考抽样种子、normal-only 阈值协议 | R02 | TODO | 配置 + 说明 |
| E2 | 统一评估：image AUROC/AP/FPR@normal-only 阈值；pixel AUROC/AP/AUPRO；效率计时与显存 | E1 | TODO | 评估代码 + 单元测试 |
| P1a | Part 1：配准/手工差分基线 | E2 | TODO | 6 类结果表 |
| P1b | Part 1：conv autoencoder（仅正常图训练） | E2 | TODO | 6 类结果表 |
| P2a | CPU smoke run：AnomalyDINO 少量类别/图片跑通 | E2 | TODO | 日志 |
| P2b | AnomalyDINO + DINOv2：6 类 × 1/2/4/8-shot × 3 次抽样，mean ± std | P2a、C00 | TODO | 结果表 + 配置 + 日志 |
| P2c | AnomalyCLIP zero-shot 对照 | E2、C00 | TODO | 结果表 |
| P2d | 基线失败分析：FP/FN 分类、按缺陷面积分组的 recall | P2b | TODO | failure_analysis.md |

## Gate P3（约 2026-11-11）：选定 Part 3 方向

依据 P2d 的真实数字决定，不再要求事先通过文献证据闸门。

- 若小缺陷漏检显著（按面积分组 recall/PRO 明显偏低）→ 主候选：小缺陷诊断与多尺度改进。
- 若结果主要随参考抽样大幅波动 → 备选：参考数量固定的 normal-only 参考选择。
- 两者都不明显 → 记录原因，选最可分析的一个，并保证有受控消融与失败分析。

在 `docs/DECISIONS.md` 新增决策条目记录选择与证据。

## Phase 2 · Part 3 扩展

| ID | 任务 | 依赖 | 状态 |
|---|---|---|---|
| X1 | 诊断：信号丢在 patch 分辨率还是打分/上采样/平滑/top-k 聚合 | Gate P3 | TODO |
| X2 | 改进：多尺度匹配融合 + 聚合方式改动（仅推理） | X1 | TODO |
| X3 | 公平对照：同成本下“参考图翻倍”；报告计算成本 | X2 | TODO |
| X4 | 消融 + 扩展至 VisA 全 12 类 + 效率 | X3 | TODO |
| D1 | 报告、Demo、公开仓库、Release | 全部 | TODO |

## 逐周时间表

| 周 | 目标 |
|---|---|
| 10/19–10/25 | 仓库计划更新；E1 数据与协议；开始 E2 评估代码 |
| 10/26–11/01 | E2 完成；Part 1 两个经典方法；AnomalyDINO CPU smoke run |
| 11/02–11/08 | （算力到位）AnomalyDINO 全部 shot × 种子基线；AnomalyCLIP 对照；P2d 失败分析 |
| 11/09–11/15 | **Gate P3（~11/11）**定方向；X1 诊断；准备第一次进度展示 |
| 11/16–11/22 | **11/18 进度展示 1**（Part 1/2 结果 + 方向）；X2 初步结果 |
| 11/23–11/29 | **11/25 进度展示 2**；X3 公平对照、消融 |
| 11/30–12/06 | X4 扩至 12 类、效率、≥20 个分类 FP/FN；报告初稿 |
| 12/07–12/11 | 定稿 CVPR 报告并上传 arXiv；公开仓库；`anomaly_demo.zip`；**12/11 23:59 提交** |

若算力批复延迟，P2b/P2c 顺延，Gate P3 相应推迟，但 11/18 展示至少带 Part 1 与 CPU 小规模结果。

## 更新规则

DONE 必须链接到已存在产物；实验 DONE 必须链接配置、日志和真实结果。
scope 改变在 `docs/DECISIONS.md` 记录理由。
