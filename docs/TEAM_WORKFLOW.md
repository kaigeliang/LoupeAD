# 两人协作与交接

当前状态、分支、PR 和待办只维护 [TASKPLAN](../TASKPLAN.md)。新成员先读 [AGENTS](../AGENTS.md) 和[课程要求](COURSE_REQUIREMENTS.md)，在独立 clone/worktree 从最新 dev 开任务分支。A 为 Kaige（方法与集成），B 为新增成员（数据与基线，姓名/GitHub 用户名待本人补充）；每项任务一位负责人，另一位复核。

## 1. 文档职责

[README](../README.md) 是项目入口，[文档目录](README.md) 区分日常资料与历史附件；AGENTS 管执行边界，TASKPLAN 管进度，本页管分工/流程，[DECISIONS](DECISIONS.md) 管范围决策，[结果索引](../research/outputs/README.md) 管已完成实验。普通方案、执行、结论与复现写在同一任务入口，独立冻结或机器引用的协议才另拆文件。

## 2. 分工与验收

| 工作 | 负责人 / 复核 | 交付条件 |
|---|---|---|
| 十二类数据审计、P1/P2 基线 | B / A | 官方 split、角色预算、历史暴露和内容哈希；完整矩阵及旧结果可复用核验 |
| P3 候选、消融与实验 | A 统筹 / B 复核；B 承接本机裁块/边界/前景探索，A 复核 | 冻结方法、配置、预算与停止条件；同条件对照、类别/seed 明细、成本和限制 |
| 指标与结果 | B 主做独立复算，A 主做方法一致性；互相复核 | FP/FN、图像与定位指标、效率及差异说明 |
| AD 2 接入准备 | B / A | 下列接入清单；不产出正式模型成绩 |
| GitHub 集成 | A / B 审查 A 的 PR，A 审查 B 的 PR | A 串行集成 dev，核验推送与合并分别成立 |
| 报告素材 | A 方法/贡献/失败讨论，B 协议/结果/图表；互相复核 | 来源可追溯；本地写作依 TASKPLAN 已有授权，保留原稿；Overleaf 同步另行安排 |

角色可在完整阶段结束后轮换。同一公共文件先合入一人的修改，另一人同步后继续。

## 3. VisA 十二类：明确范围与顺序

- 原六类：`candle`、`capsules`、`cashew`、`chewinggum`、`fryum`、`pipe_fryum`；新增六类：`macaroni1`、`macaroni2`、`pcb1`、`pcb2`、`pcb3`、`pcb4`。键名和完整预算以[数据协议](../research/course/visa12_v1/README.md)为准。
- AD K=1/2/4/8、seeds=17/29/43，嵌套 reference 抽样，normal-only 校准，common/native 几何分别保留。P1/P2 的 100-normal 校准、64-normal AE 验证，与 P3 的 50-fit/50-threshold 分开披露；不足时显式改协议，不借测试图。
- 原六类已用于开发；pcb1/macaroni1 有历史 pilot。新增样本按 ID/哈希核查暴露，未暴露部分先冻结用途，一旦用于选方法即登记 development。
- 顺序：B 数据/协议 → B 新增六类基线 → A 固定 P3 候选/必要对照 → A 执行、B 复核 → 共同验收。A 可同期做方法研究，B 可在等待 GPU 时做 AD 2 CPU 准备；实际授权只看 TASKPLAN 和本轮回执。
- 旧结果仅在权重、源码、配置、输入和指标一致时复用；不一致则列明需补跑配置。十二类报告分别列原六类、新六类和十二类 macro。
- 新产物按实验版本保存，如 `course_p1p2_visa12_v1/`、后续 `course_p3_visa12_v1/`；原始数组/特征/日志进入相应 `runs/`、`cache/`，不覆写六类结果。普通实验按 [共享 GPU 调度规则](../AGENTS.md#共享服务器-gpu-调度用户授权2026-10-27)主动使用剩余算力；有并发的效率测量标为 shared，isolated 测量须满足其冻结独占条件。

## 4. MVTec AD 2：接入准备

官方[来源与许可](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)。B 在独立 `data/mvtec-ad2-prep` 分支准备，A 复核；任务进度只写 TASKPLAN：

1. 记录版本、许可、来源、获取日期、大小及校验信息；先查合法本地副本，缺失按官方方式获取，身份表单由本人如实填写。
2. 建 manifest：类别、split、ID、尺寸、正常/异常标记与 mask 可用性、文件哈希；公开/隐藏测试分开，缺标签不得当正常或臆造。
3. 独立 loader/adapter 只用正常 train/validation 做 CPU 解码、预处理及接口检查；不看测试缺陷来选方法，不计算模型测试成绩。
4. 核对权重辅助训练来源和数据重叠，说明 reference/适配/校准预算映射，不直接套 VisA 数量。
5. 交付 manifest 摘要、检查回执、缺项、磁盘/缓存及 GPU 工作量估算。验收为 `READY_FOR_PROTOCOL_REVIEW`；正式评价先固定 VisA 方法及跨数据集适配规则，再另排 GPU，官方提交另行安排。

## 5. Git 与 PR

- 长期保留 main/dev；新任务从最新 dev 开独立分支，PR 指向 dev。建议名：`exp/visa12-baselines`、`exp/visa12-p3`、`data/mvtec-ad2-prep`、`docs/report-integration`；实际存在的分支只记 TASKPLAN。
- 每人用独立代码目录和自己的任务分支；运行用固定 commit。A 可执行用户授权的 dev 维护推送，dev 始终单一写入人。
- 小里程碑、必要修复、交接就提交/push，不等整条研究线结束。先查 diff 和必要检查，只 `git add <明确路径>`；不提交数据、权重、大缓存、原始大型预测、第三方/课程 PDF 或凭据。部分完成写 WIP，不称实验完成。
- PR 写清问题、修改范围、源码/输入/权重身份、验证、结果入口、缺项和负结果；另一人复核实现及对照公平性。GitHub 是否强制审查尚未核实，这是团队约定。
- 已推分支先 fetch 后正常 merge，不 force push，不 reset/clean 清除工作。公共文件串行修改；A 确认远端最新及无人同时写 dev 后合入，研究 PR 保留冻结运行 commit。
- push 后用 `git rev-parse HEAD` 与 `git ls-remote origin refs/heads/<任务分支>` 核对 SHA；合并状态另查。main 只通过单独 dev → main PR 接受验收里程碑。
- 短期分支只有合入、远端/运行引用核实且负责人确认不用后才删除。2026-10-22 的归档 tags、原 tip 与回执见[归档清单](../research/archive/branches_20261022/archive_manifest.json)和[完成回执](../research/archive/branches_20261022/completion_receipt.json)；原说明可从[恢复记录](../research/archive/20261023-doc-navigation/structure_recovery.json)恢复。

## 6. GPU 与交接

- 启动前核对 GPU UUID/索引、PID、占用及所属任务；同卡默认一位主要实验负责人，空闲显存不是新实验授权。不杀他人进程，不重复启动，不改冻结源码/输出，不凭旧授权重启停止路线。
- 每轮登记卡型/卡数、预计 GPU 小时、矩阵、阶段边界、停止条件和产物目录。未实测写待估算；实际 GPU 小时、显存、失败重跑和并发另计。预算优先共同基线和最终验证，不机械均分。
- 在完整阶段边界交班；接手监控不等于重启。交接写入已有任务入口或 PR，包含负责人/复核人、源码及远端 SHA、数据/权重身份、路径、产物/回执、缺项、下一步、授权、成本和恢复命令；机器字段链接回执即可。
- push 不能交付服务器大产物；同步另附路径、manifest/hash 和方式。报告/Overleaf 写入、公开仓库和课程提交按 AGENTS 保护边界执行。

## 7. 当次整理与提交检查

每次改文档同时清掉本次产生的重复状态和过时待办；完成任务退到结果索引。先搜代码路径、Markdown 链接、manifest/hash，再决定整理范围：冻结或复现依赖保持路径和字节，历史身份由目录标明。可恢复归档记录原文、原/恢复路径、基准 commit 和 SHA256；小修订用 Git，不堆叠总结文档。

提交前核对当前状态单一来源、每轮单一入口、活动链接及锚点、恢复哈希、保护文件和 diff；不运行无关 GPU 实验。不清理不确定用途的数据、权重、他人内容或未合并分支。

## 轻量 CPU CI

`.github/workflows/cpu-checks.yml` 在指向 `dev` 的 PR及 `dev` 推送时运行，使用 GitHub 托管 Ubuntu/Python 3.11，10分钟上限、只读仓库权限。新提交取消同一 PR/分支的旧检查。实现遵循 [GitHub workflow 语法](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax)。

检查入口为 `bash scripts/ci/check.sh`；独立 Python 环境安装 `scripts/ci/requirements.txt` 后可本地复核。仅运行显式列出的 MVTec 合成合同、EA 校准及地图提取合成测试、ContextNormal与局部响应的既有回归测试（CUDA用例跳过），资料/链接验证，以及 #16 保存分数的独立审核。不会调用实验 runner、下载模型、连接服务器或使用 self-hosted GPU runner。临时审核回执自动清理，封存结果不覆盖。

Δ-Memory额外运行评价器、匹配及指标审计器的合成selftest，覆盖候选臂索引、配对bootstrap、输入拒绝及差分/Q算术；不运行真实检索或读取数据集。

固定正常上下文小试增加五臂评价器与独立审计器的CPU合成selftest，覆盖GT前身份门、配对统计及低FPR ties。编码器的11项PyTorch合成检查单独在已有PyTorch环境运行；当前轻量CI不安装PyTorch，不把绿色CI当成真实DINO前向验收。

这是有限的 CPU 回归与证据检查，不是全部模型测试、原 maps/GT 重建或科学有效性验收；NO_GO 结果可正常通过 CI。资料验证器缺失的可选本地报告/PDF/代码缓存会单独报告，不算已核验。首次配置不改变分支保护规则，绿色检查也不自动授权合并或实验。
