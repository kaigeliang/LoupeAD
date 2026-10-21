# Codex 接手任务：文献核验 → 机制诊断 → 研究方向决策

## 0. 仓库初始化（仅在尚未创建时执行）

目标账号：`kaigeliang`。
目标仓库名：`aiaa3201-few-shot-anomaly-detection`。
开发可见性：Private。不要创建到其他账号，也不要擅自改为 Public。

此初始化包生成时，ChatGPT 当前 GitHub 接口只能读；远程仓库未创建。
在具备授权的本地/开发环境中检查 `gh api user --jq .login`，确认账号正确后，
阅读并执行 `bash scripts/create_github_repo.sh`。
若仓库已存在，先检查内容，不能覆盖、删除或 force push；脚本会拒绝复用已存在仓库。
缺少授权/CLI 时准确记录阻塞，并继续本地文献任务，不索要或输出访问令牌。

建立后记录真实 URL、可见性、默认分支和提交 SHA，更新 TASKPLAN R01。
从 `dev` 创建 `research/literature-audit` 分支进行研究。

## 1. 阅读项目约束

依次阅读 `AGENTS.md`、`docs/RESEARCH_SCOPE.md`、`docs/COURSE_REQUIREMENTS.md`、
`docs/DECISIONS.md`、`research/papers.json`、`research/CLAIMS_TO_VERIFY.md`。

用户的最新决定：先分别读每个模型的文章与缺陷，再寻找可行方向。
不要将第一个模型的问题直接泛化到其他模型；不要默认做通用模块。
CAR-AD、一致性/TTA、背景抑制、多尺度、memory refinement 都不是已确定的方案。
前期聊天中的文献概述只作为待核验线索，不能作为论文证据引用。

## 2. 具体研究工作

A. 精读 AnomalyDINO、AnomalyCLIP、ReMP-AD 的正文、补充材料、失败图和消融。
用模板逐一填写；区分 motivation / addressed / residual。
特别补齐 ReMP-AD 的全文与补充材料，不将摘要中批评前作的话当成自己的剩余局限。

B. 检查三个官方实现。固定 commit，核对已有 masking、augmentation、多层/多尺度、
prompt/feature fusion、memory selection、map smoothing、score aggregation 等。
给出真实文件与函数位置；不存在则记录“在已审查范围未找到”，不要武断断言整个仓库没有。
检查 pretrained checkpoint 的辅助训练数据与监督，target reference、校准和适配预算。
此步只需静态审查，不要求下载大权重、完整数据或运行训练。

C. 做有目标的近期文献检索。由核心失败机制向最近邻工作扩展，优先 TokenCLIP、LogSAD、
SPDL、PatchCore，以及相关 calibration/TTA/memory 论文；这些是线索，不是穷尽名单。
记录检索日期、所读版本、纳入原因、关键相似处与差异。

D. 建立跨模型失败机制矩阵，分清证据和推测、原始数据集和 VisA、模型特有与可能共享。
分别研究 scope 中 A/B 两个诊断问题，也允许提出证据更强的其他方向。
明确共享模块的接口依赖、数据预算、成本和可迁移边界。

E. 最多提出三个候选方向。每个必须给出最近邻工作、最小干预、强简单基线、
可证伪条件、风险、所需数据和算力；不能只是“multi-scale + uncertainty”模块组合名称。
将原模型的 official setting 与 controlled comparison setting 分开规划。

F. 给出研究决策：一个主方向、一个备选；不合适的方向明确排除。
证据不足时，推荐最有区分力的下一诊断，不装作已验证方法有效。
本轮不启动全量实验，不实现新模型，不制作 Demo。

## 3. 输出文件（均写入 research/outputs/）

| 文件 | 内容 |
|---|---|
| `papers/anomalydino.md` | 核心阅读卡、证据和局限 |
| `papers/anomalyclip.md` | 核心阅读卡、监督预算和局限 |
| `papers/remp_ad.md` | 核心阅读卡；无法阅读部分显式标记 |
| `evidence_ledger.csv` | 每条结论的证据类型、位置、范围、核验状态 |
| `failure_matrix.csv` | 跨模型症状—机制—干预比较，引用 evidence ID |
| `code_audit.md` | 官方实现 commit、接口、已有机制、checkpoint 与许可 |
| `related_work_overlap.md` | 相邻工作及 novelty 重叠；可附 references.bib，禁止虚构元数据 |
| `search_log.md` | 检索日期、关键词、入口、版本、纳入/排除理由 |
| `comparison_protocol.md` | 监督/目标数据预算、分辨率、reference seeds、阈值、独立确认集 |
| `candidate_directions.md` | 最多三张候选方向卡与排序依据 |
| `pilot_protocol.md` | 不超过三个最小实验规格，含基线、观测量、反证和停止条件 |
| `RESEARCH_DECISION.md` | 中文结论、主方向/备选、边界与仍未解决的问题 |

使用 `research/templates/` 中的模板；未经运行的指标表保持空白，不放演示数值。
引用公开来源采用可打开的 URL + 版本 + 页码/图/表；代码使用固定 commit URL。
访问被阻塞时记录经过，不将不可访问内容写成已读。

## 4. 验收

- 三个核心模型分别审查，不能将一个模型的问题概括成全部模型共有。
- 主要结论可以追溯到证据 ID；未来推测明确标记。
- 有具体源码定位和已实现机制清单，不重复发明现成组件。
- 跨论文数字不混成一个不公平排行榜；zero/few-shot 的信息预算分开。
- 不强求通用；明确普通 masking/TTA/calibration 等是否已足以解释效果。
- 推荐方向可在 VisA 与课程约束内验证，且有失败时的退出方案。
- 提交文件并更新 TASKPLAN、DECISIONS；最终回复列 commit、实际产物、阻塞和下一步。

完成的是研究决策，不是证明我们已经拿到 SOTA 或完成课程项目。
