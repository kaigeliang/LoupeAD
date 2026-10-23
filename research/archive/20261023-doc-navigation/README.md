# 2026-10-23 文档入口整理前快照

七份活动入口原文按字节保留，映射与 SHA256 见 [manifest.json](manifest.json)。这是历史证据，不是当前任务指令；当前入口见 [项目 README](../../../README.md) 和 [TASKPLAN](../../../TASKPLAN.md)。

快照中的相对链接按 manifest 的 `original` 所在目录解释，不在快照内部改写链接，以保留原文哈希。`AGENTS.before.md` 只是旧文本，不作为目录级 agent 指令。

| 原文件 | 快照 |
|---|---|
| `AGENTS.md` | [AGENTS.before.md](AGENTS.before.md) |
| `README.md` | [README.before.md](README.before.md) |
| `TASKPLAN.md` | [TASKPLAN.before.md](TASKPLAN.before.md) |
| `docs/CODEX_START.md` | [CODEX_START.before.md](CODEX_START.before.md) |
| `docs/RESEARCH_SCOPE.md` | [RESEARCH_SCOPE.before.md](RESEARCH_SCOPE.before.md) |
| `docs/DECISIONS.md` | [DECISIONS.before.md](DECISIONS.before.md) |
| `docs/TEAM_WORKFLOW.md` | [TEAM_WORKFLOW.before.md](TEAM_WORKFLOW.before.md) |

恢复时先核对快照 SHA256，并检查目标文件是否已被后续任务更新；在独立分支复制选定快照到 manifest 的原路径，再复核 diff。不要覆盖正在运行任务的检查点。原 Git 版本也可由 manifest 的 baseline_commit 读取。

整理范围仅为导航、重复状态与历史叙述：冻结设计/协议、源代码、实验结果/回执、报告草稿未移动或修改。普通后续小修订利用 Git 历史；不重复为同一轮整理建立多份总结。
