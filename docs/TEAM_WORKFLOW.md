# 两人协作、项目状态与 GitHub 管理

更新日期：2026-10-23（Asia/Shanghai）。适用仓库：[kaigeliang/aiaa3201-few-shot-anomaly-detection](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection)。

当前共同目标：先将 VisA 的正式评估从六类扩至十二类；MVTec AD 2 先完成数据接入准备。本文是两人协作和执行交接入口，不代表新增实验已经运行。

成员暂按以下角色登记，第二位成员接手时补充姓名和 GitHub 用户名：

- **A：Kaige，方法与实验负责人、集成人。**
- **B：新增成员，数据与基线负责人。**

这是本轮默认分工；角色可以在完整实验阶段结束后轮换。每项任务始终只有一位负责人，另一位承担复核。

## 新成员的 agent 从这里开始

成员 B 可将下面的任务说明交给自己的 agent；应在独立 clone 中工作，先同步最新 `origin/dev`。有仓库读取权限即可先研究和做本地准备，push/PR 需要成员自己的相应权限；服务器数据访问与 GPU 排期分别核实，姓名未补全不阻塞只读检查。

> 你负责本项目的成员 B 任务。先读根目录 AGENTS.md、本文、TASKPLAN.md 的最新检查点、docs/COURSE_REQUIREMENTS.md 和 research/course/protocol.json，再按需读各结果与复现入口。本文记录用户最新确定的“VisA 扩至十二类、MVTec AD 2 先接入准备”范围；历史文件中的六类限制描述旧实验，不应据此否认新目标，也不能把旧实验的 GPU 授权当作你可以占用当前 GPU 的许可。先从最新 origin/dev 建 data/visa12-protocol 分支，完成现有代码/数据位置盘点、十二类 manifest 与历史暴露审计、新协议和 CPU 检查，交付指向 dev 的 PR。既有六类冻结源码与产物保持；新增实现和协议放独立版本路径。测试标签不得用于选阈值或超参数。MVTec AD 2 接入准备使用独立 data/mvtec-ad2-prep 分支，可在等待复核时开展。遇到私人数据路径或服务器权限缺失，列明缺项并继续可完成的代码和协议工作，不虚构审计完成。正式 GPU 基线在协议复核、数据齐备和排期明确后开始；不接管或重启 A 的 DPM 任务，不直接 push dev，不修改现有 report/ 或 writing 草稿。

“读取本文”足以开始准备工作，但不能替代数据实际存在、权限可用、协议复核和 GPU 排期的检查。每完成一个可复核里程碑，按第 6 节推送自己的分支，并按第 8 节交接。

## 1. 项目状态：先区分已有证据与待执行工作

本表来自当前仓库的 README、TASKPLAN 和各结果入口。DPM 的运行状态是文档记录，本次没有登录服务器核对实时进程；不能据此宣称任务此刻仍在运行或已经结束。

| 工作 | 当前状态 | 下一步 / 证据入口 |
|---|---|---|
| VisA 六类 P1/P2 | DONE_VERIFIED（已有验收记录） | 保留结果；[报告结果包](../research/outputs/course_p1p2/REPORT_READY.md) |
| P3 读出、热点校正、跨模型融合 | 已完成，未达到各自全部目标 | 保留负结果与限制；[项目总览](../README.md) |
| P3 A–F 有限筛选 | DONE_VERIFIED | A 有检测/定位收益，但误报和成本仍有代价；[结论](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) |
| RHPM / RDR | COMPLETE_VERIFIED / NO_GO | 不因扩类重启已停止的搜索；[RHPM](../research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md)、[RDR](../research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md) |
| DPM（D050） | 仓库记录 RUNNING_S0；实时状态待负责人核对 | [执行计划](P3_DPM_EXECUTION.md)、[运行入口](../research/outputs/course_p3_dpm_v1/README.md)、[当前检查点](../TASKPLAN.md)；以退出和训练/评价回执判断完成 |
| VisA 十二类 | 本轮确定扩展目标；新协议/基线尚未完成 | B 负责协议、数据和新增六类基线，A 复核并负责 P3 扩展 |
| MVTec AD 2 | PREPARATION_PLANNED | B 做数据接入准备；尚未下载核验、实现适配或运行评价 |
| 最终报告 / Demo / 提交 | PENDING | A 整合方法与讨论，B 整理实验表图；最终交付单独验收 |

后续更新状态必须同时填写证据路径、源码 commit 和日期。`代码实现`、`预检通过`、`运行结束`、`结果核验`、`方法有效`、`已推送`是不同状态；NO_GO 也可以是完整、已核验的交付。

## 2. 两个人具体做什么

| 任务 | 负责人 | 复核人 | 交付物与完成条件 |
|---|---|---|---|
| 当前 DPM 收尾 | A | B | 全部预定 S0 配置、退出记录、资格评价和结论；后续阶段严格依 D050 门槛，不将未运行阶段写为完成 |
| VisA 十二类数据审计 | B | A | 官方 split、十二类数量、文件/图像/掩码检查、正常池分离、旧使用记录和内容哈希清单 |
| 十二类 P1/P2 基线扩展 | B | A | 新增六类 P1、AD 四 shot 三 seed、AC 对照；核验旧结果可复用后形成完整十二类表 |
| P3 候选及关键消融 | A | B | 冻结方法、配置、预算、停止条件；固定候选及必要对照的十二类结果、案例、成本和限制 |
| 指标与结果复核 | B 主做数据/独立复算；A 主做方法一致性 | 互相复核 | 同条件对照、逐类与 seed 指标、FP/FN、定位和效率；任何差异解释清楚 |
| MVTec AD 2 接入准备 | B | A | 来源/许可、文件清单、split 隔离、loader、正常样本 CPU smoke check、资源估算；不产生正式模型成绩 |
| GitHub 集成与项目状态 | A | B 审查 A 的 PR；A 审查 B 的 PR | 维护 dev，明确每个 PR 范围；本表及交接记录与实际回执一致 |
| 报告素材 | A：方法/贡献/失败讨论；B：协议/结果/图表 | 互相复核 | 来源可追溯；整合进 report/ 或 Overleaf 前单独安排写入，保留现有草稿 |

每个 PR 标明主要修改路径。两人需要改同一个公共文件时，先合入一人的小 PR，另一人同步 dev 后继续，避免同时大改 `TASKPLAN.md`、`docs/DECISIONS.md`、评估器或协议文件。

## 3. VisA 十二类：明确范围与顺序

### 3.1 类别与协议

- 原六类：`candle`、`capsules`、`cashew`、`chewinggum`、`fryum`、`pipe_fryum`。
- 新增六类：`macaroni1`、`macaroni2`、`pcb1`、`pcb2`、`pcb3`、`pcb4`。最终键名以官方 split 和实际 loader 核验为准。
- 在新协议目录 `research/course/visa12_v1/` 保存协议、manifest 和来源记录；该路径是约定，尚未创建。
- 以现有 [P1/P2 协议](../research/course/protocol.json) 为起点：AD 的 K=1/2/4/8、seeds=17/29/43、嵌套 reference 抽样、normal-only 校准及 common/native 几何分别保留。
- P1/P2 原协议的 100-normal 校准和 64-normal 验证，与 P3 的 50-fit/50-threshold 分别记录，不能混写成只有 K 张正常数据。新增类别先检查数量和互斥关系，再冻结协议；不足时显式记录协议变更，不静默借测试图。

### 3.2 执行顺序

1. **B：数据和协议 PR。** 清点十二类；审计参考、训练、验证、校准、测试及历史暴露；A 复核后固定 manifest。
2. **B：新增六类基线。** 补齐模板/ECC 与 no-alignment、normal-only AE、AD 四 shot 三 seed、AC 对照。只在权重、源码、配置、输入和指标口径可核验一致时复用旧六类；否则记录需要补跑的具体配置。
3. **A：P3 冻结协议 PR。** 基于当前研究结果确定候选和关键对照。DPM 是否进入扩展取决于原资格结论；不把 DPM 预定为胜出方法，不自动重跑全部历史失败路线。
4. **A 执行、B 复核：十二类 P3。** 先冻结分数再按固定规则评价。单独报告原六类、新增六类和十二类 macro 结果，保留类别/seed 明细和成本。
5. **共同验收。** 汇总必要矩阵、失败案例、停止条件、完整回执与局限，再进入外部数据集正式验证的方案设计。

建议新产物分开保存为 `research/outputs/course_p1p2_visa12_v1/` 和 `research/outputs/course_p3_visa12_v1/`；原始数组、特征和日志放相应 `runs/` / `cache/`，不覆写旧六类结果。这些是待建立的目录约定。

**数据使用边界：** 原六类已用于开发；新增六类中的 `pcb1`、`macaroni1` 也在历史 pilot 出现过。B 必须落实到样本 ID/哈希核对，不能把“新增类别”整体写成独立 holdout。未暴露部分先冻结用途；一旦用于选方法，就登记为 development。

## 4. MVTec AD 2：本轮只做接入准备

官方入口：[数据与许可/下载](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)。官方提供八种场景、正常训练/验证图，以及公开标注与隐藏标注的测试部分；隐藏部分的成绩需通过官方评价服务器取得。

B 在 `data/mvtec-ad2-prep` 分支完成以下清单，A 复核：

- [ ] 记录官方版本、许可、下载来源、获取日期、文件大小和可得校验信息；需要身份表单时由成员本人按真实信息完成。
- [ ] 清点是否已有合法本地副本；缺失数据按官方方式获取，数据根目录放在 Git 之外或已忽略目录。
- [ ] 建立 manifest：类别、split、样本 ID、图像尺寸、正常/异常标记的可用性、mask 可用性、文件哈希；公开与隐藏测试严格分开。
- [ ] 实现独立 loader/adapter，提供统一图像及可用 mask 接口；隐藏标注不得臆造，缺失标注不得按正常样本处理。
- [ ] 只用正常训练/验证图做 CPU 解码、尺寸、预处理和接口检查；此阶段不看测试缺陷案例来选方法、不计算模型测试成绩。
- [ ] 核对模型权重的辅助训练数据和目标数据重叠；记录 reference、适配、校准的预算如何映射，不能直接套用 VisA 数量而不检查可用样本。
- [ ] 提交接入说明、manifest 摘要、检查回执、磁盘/缓存与 GPU 工作量估算，列出缺失条件。

本阶段完成状态为 `READY_FOR_PROTOCOL_REVIEW`，不是“完成 MVTec AD 2 实验”。后续正式评价应先固定 VisA 方法及跨数据集适配规则，再另行排 GPU；官方服务器提交也另行安排。

## 5. GitHub 分支安排

### 5.1 已核实的状态与过渡安排

2026-10-23 使用 `git ls-remote --heads origin` 核实，GitHub 目前只有：

| 实际存在的分支 | SHA | 作用 |
|---|---|---|
| `main` | `e46d1685ffc3f65456f687cf996ee1b4233f47a1` | 当前默认分支，内容早于最新开发；不能当作最新实验版本 |
| `dev` | `5f5d832aa4d66450286282fd57e25a6c3e8b7de4` | 当前开发集成线、DPM 调度优化核验与 S0 检查点记录 |

当前本地也在 `dev`。编写本文期间，另一执行流程已将 DPM 改动提交并推送为 `5f5d832`；最终检查时已跟踪文件没有未提交差异，但仍有本文及受保护的未跟踪报告/写作目录。`TASKPLAN.md` 记录已有 DPM heartbeat 会完成核验并推送 dev；本次未核实其调度器实时状态。上述 SHA 是本文交付前快照，接手时仍须 fetch/核对远端。

**过渡例外：** 当前 DPM 由 A 原流程收尾，保留其既定 dev 推送职责。其他任务不得在该工作目录切分支、暂存全部文件或拉取覆盖；新任务另建 clone/worktree。A 在合并其他 PR 前协调 DPM 推送，保持 dev 单一写入人。DPM 收尾后，新工作统一走下面的短期分支流程。

### 5.2 待建立的任务分支

下表是命名安排，本文创建时尚未建立这些分支。长期只保留 main/dev；短期分支按任务建立，与[此前分支归档](BRANCH_ARCHIVE_20261022.md)兼容。

| 分支 | 负责人 | 基点与合入目标 | 修改范围 |
|---|---|---|---|
| `data/visa12-protocol` | B | 最新 `origin/dev` → `dev` | 十二类清单、数据审计、新协议、数据检查 |
| `exp/visa12-baselines` | B | 上一 PR 合入后的 `origin/dev` → `dev` | 新增六类基线 runner、汇总与回执 |
| `exp/visa12-p3` | A | 协议和必要基线合入后的 `origin/dev` → `dev` | 冻结 P3 候选、关键消融、十二类实验 |
| `data/mvtec-ad2-prep` | B | 最新 `origin/dev` → `dev` | AD 2 下载说明、manifest、loader、CPU 接入检查 |
| `docs/report-integration` | A | 已核验结果合入后的 `origin/dev` → `dev` | 后续获安排的报告整合；B 通过明确小提交提供表图 |

一人可以拥有多个任务分支，但每次只处理一个明确交付；两人不共同向同一个任务分支 push。B 可在等待 GPU 时做 AD 2 的 CPU 准备。

## 6. commit、push、PR 和合并规则

1. **自己的独立目录。** 新成员独立 clone，基于 dev 开始，不能直接在默认 main 开发。共享服务器上每人有自己的代码目录；运行使用固定 commit 的独立 checkout，不使用会被另一个人切换的代码目录。
2. **小提交、明确暂存。** 按协议、实现、结果三个逻辑阶段提交；使用 `git add <明确文件>`。当前共享工作区尤其禁止 `git add .` / `git add -A`，防止卷入别人的未提交文件。
3. **什么时候 push。** 可复核的小里程碑完成、停止工作或交接前，先检查 diff，再 push 自己的任务分支；未完成可以标记 WIP/开 Draft PR，但不得标记实验完成。
4. **推送什么。** 代码、配置、manifest、摘要表、适量图、运行和核验回执。完整数据集、模型权重、缓存、原始大型预测、第三方/课程 PDF、凭据不提交；已有 `.gitignore` 不代表所有新增后缀都安全，提交前仍逐文件检查。
5. **PR 指向 dev。** 写清改动目的、数据/实验范围、源码 SHA、输入/权重版本、必要检查、结果路径、未完成项及负结果。另一人复核；研究类 PR 既看实现，也看比较是否公平。GitHub 是否配置强制审查尚未核实，这里是团队约定。
6. **同步和冲突。** 已 push 的任务分支优先 `git fetch origin` 后 merge 最新 `origin/dev`；先保证工作目录干净。push 被拒绝就检查远端新提交并正常合并，不 force push，不用 reset/clean 清除他人工作。
7. **由 A 串行合入 dev。** 合并前确认没有另一条自动推送同时写 dev，目标分支已更新且必要检查通过。实验 PR 优先采用保留历史的 merge，保留冻结运行 commit；禁止改写该 commit。合入后核对 GitHub 的分支 SHA 与产物记录。
8. **main 只接稳定里程碑。** 从 dev 发起单独 PR，经双方复核后更新 main；不用 main 跑日常探索。最终十二类验收、报告交付分别设里程碑，不把 main 的旧状态误认为当前项目无结果。
9. **短期分支清理。** 仅在合入、远端状态和运行目录引用全部核实、负责人确认不再使用后清理。未完成的任务分支不因数量增加而删除；本次不删除任何分支。

新成员首次开始的命令示例（仅作为操作说明，未在本次执行）：

```sh
git clone https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection.git aiaa3201-member-b
cd aiaa3201-member-b
git fetch origin
git switch -c data/visa12-protocol origin/dev
```

每次提交前检查：

```sh
git status --short --branch
git diff
# 先用 git add 显式暂存本任务文件，再检查暂存内容
git diff --cached --stat
git diff --cached
```

首次推送协议分支：

```sh
git push -u origin data/visa12-protocol
git rev-parse HEAD
git ls-remote --heads origin data/visa12-protocol
```

最后两个 SHA 应相同才可登记“分支已推送”。push 不等于 PR 已合并；合并状态另查。

## 7. GPU、输出目录和轮流迭代

- 当前 DPM 保持原阶段边界，由 A 负责，其他人不杀进程、不重复启动、不修改其冻结源码或输出。
- 先由 B 完成十二类 CPU 数据审计和协议，接着排新增六类基线；A 同期做方法设计与结果分析。基线就绪后轮到 A 跑 P3，B 做结果复核和 AD 2 接入准备。
- 同一张卡默认同一时间只有一个主要实验负责人；启动前核对 GPU UUID/索引、PID、占用和所属任务。空闲显存不能自动视为整卡空闲。
- 每轮先登记卡数、预计 GPU 小时、矩阵、阶段边界、停止条件和输出目录；没有实测数据时先标记“待估算”，不编造时长。
- GPU 小时按占用卡数 × 实际运行小时记录，并注明卡型；不同卡型不直接等价。另记峰值显存、失败重跑成本和并发条件。预算优先保障共同基线及最终验证，不机械要求两人各消耗一半。
- 长任务在完整阶段边界交班，接手监控不等于重启实验。公平耗时对比单独安排无干扰窗口或披露并发。
- 代码 push 不能交接服务器大产物；交接中必须另写远端路径、manifest/hash、同步方式和恢复命令。

## 8. 每轮交接模板与最近待办

将交接记录放入对应任务的结果 README 或 PR 描述；只有负责人更新运行状态。不要把私钥、token、登录密码写入记录。

```text
任务 / 负责人 / 复核人：
更新时间（Asia/Shanghai）：
状态：PLANNED / READY / RUNNING / BLOCKED / COMPLETE_VERIFIED
方法结论（单列）：未评价 / GO / NO_GO / 有限收益及限制
分支 / 本地 commit / 远端 SHA / PR：
运行源码 SHA / 协议及数据 manifest hash：
服务器 / 独立代码目录 / GPU / PID 或作业号：
启动、监控和恢复命令：
已完成配置 / 仍缺配置 / 阶段门槛：
输出目录 / 核验回执 / 大产物同步位置：
预计与实际 GPU 小时 / 峰值显存：
已执行检查与结论：
下一步 / 谁接手 / 需先解决的事项：
```

最近待办按顺序执行：

1. A 填入 B 的姓名与 GitHub 用户名，确认 B 可正常 clone/push 私人仓库；权限由仓库拥有者配置，不共享个人凭据。
2. A 核实 DPM 实时进度及自动推送职责，保留原目录；B 独立 clone，从 `origin/dev` 建协议分支。
3. B 交付十二类数据审计和冻结协议 PR，A 复核；按配置规模与实测成本登记第一轮 GPU 时段。
4. B 补新增六类基线，A 收尾 DPM 并准备 P3 扩类协议；AD 2 接入准备穿插在 GPU 等待时间。
5. 每次结果合入 dev 后，负责人同步更新本文件的状态表与证据链接；原始实验沿革继续保留在 TASKPLAN/DECISIONS。

本文件只交付协作安排、接手说明与状态快照；用户已要求将文档提交并推送到 dev，实际提交 SHA 与远端结果以 Git 历史及推送核验为准。文档入库不代表已创建上述任务分支、启动十二类实验或准备好 AD 2 数据。后续完成相应动作后逐项更新，不能把本计划本身当作执行回执。
