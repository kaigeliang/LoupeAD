# AIAA 3201 P2 · Few-Shot Industrial Visual Anomaly Detection

**当前阶段：文献核验与失败机制诊断。尚未确定新方法，也没有实验结果。**

实际私人仓库：[kaigeliang/aiaa3201-few-shot-anomaly-detection](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection)。
开发阶段采用私人仓库；课程最终交付要求公开代码，发布前单独审查许可证、数据和敏感信息。
2026-10-20已核验private、默认main和main/dev推送；初始化SHA为`7bbeea5ceedce229b6b5b0d9da122a88a7973391`。研究分支为`research/literature-audit`。

## 研究问题

先分别阅读 AnomalyDINO、AnomalyCLIP、ReMP-AD 的正文、补充材料和官方实现，区分：

- 作者提出该方法之前，已有方法有什么问题；
- 该方法已经解决或缓解了什么；
- 该方法仍然失败在哪里，证据来自什么设置；
- 哪些失败机制值得在 VisA 上验证，以及是否真的被不同模型共享。

**不从“我们要做一个通用模块”倒推研究动机。**
通用性应是解决共同机制后得到的实验结论，而不是预先写好的贡献。

## 从这里开始

| 文件 | 用途 |
|---|---|
| [AGENTS.md](AGENTS.md) | Codex/研究助手的工作约束与证据标准 |
| [TASKPLAN.md](TASKPLAN.md) | 当前任务、依赖和验收条件 |
| [研究范围](docs/RESEARCH_SCOPE.md) | 本轮要回答的问题、排除项、选题标准 |
| [Codex 任务书](docs/CODEX_START.md) | 可直接执行的文献研究与静态代码审查任务 |
| [课程约束](docs/COURSE_REQUIREMENTS.md) | 根据用户提供的 P2 原始任务书整理 |
| [决策记录](docs/DECISIONS.md) | 已决定、暂缓与尚未决定的事项 |
| [文献入口](research/papers.json) | 核心论文、官方代码入口及核验状态 |
| [待核验说法](research/CLAIMS_TO_VERIFY.md) | 前期讨论留下的检索线索，不是已证实结论 |

## 本轮必须交付

将结果写入 `research/outputs/`，不是只在聊天里口头汇报：

1. 三份核心模型阅读记录，以及证据定位完整的跨模型失败矩阵。
2. 官方实现审查：现成模块、训练信息、接口、权重和可复现性。
3. 最近邻相关工作的重叠检查，避免把已有 masking/TTA/fusion/propagation 换名。
4. 至多三个候选方向，分别列明反例、成本、可证伪的最小实验。
5. 一份研究决策：推荐一个主方向与一个备选，或解释证据为何仍不足。

详细输出契约见 `docs/CODEX_START.md`。本轮审查与设计已写入[研究决策](research/outputs/RESEARCH_DECISION.md)；主诊断C1、备选C2，全部pilot仍PLANNED。

## 建库

此包提供 `scripts/create_github_repo.sh`。它需要本机已有 `git`、`gh`，且 GitHub CLI
当前登录账号为 `kaigeliang`，并已配置 Git 提交身份。脚本创建私人仓库并推送 `main` 和 `dev`。
它不会覆盖已有远程仓库，不会强制推送，不会更改账号、全局 Git 身份或仓库可见性。

```bash
bash scripts/create_github_repo.sh
```

脚本的在线创建/推送需在具备授权的环境执行；本初始化包仅做了静态检查和隔离模拟测试，
该静态验证为历史记录；本次已执行真实建库与推送。

## 后续开发约定

`main` 保持可审查的稳定状态；`dev` 用于集成；研究工作使用 `research/literature-audit`
等独立分支。最终使用 tag/Release 固定交付版本，Release 不是名为 `releases/v1.0.0` 的文件夹。
禁止提交数据集、模型权重、令牌、账号配置和无权再分发的课程/论文 PDF。
本项目的 LICENSE 尚未决定；引用第三方代码前先检查原许可证，不默认套用 MIT。
