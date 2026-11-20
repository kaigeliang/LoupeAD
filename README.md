# AIAA3201 P2 · Few-shot Industrial Visual Anomaly Detection

少量正常参考图上的工业异常检测与定位：经典正常建模、foundation-model 基线及有依据的鲁棒性改进。

## Collaborator starting points

The active collaboration branch is `dev`. The repository default `main` is an older course snapshot; switch to `dev` before using the links below. The repository is private, so collaborators need access.

- [Current paper source](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/docs/hifusion-paper-current/report/hifusion) — the designated manuscript, developed in a separate branch and [PR #57](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/57).
- [HiCrop method and collaboration guide](docs/HICROP_COLLABORATION.md) — model, research status, source locations and known execution dependencies.
- [Baseline comparison metrics](research/outputs/baseline_metrics_20261120/README.md) and [research results index](research/outputs/README.md).

The newest local/global candidate is a research prototype: its archived scripts depend on the original server environment. Its development results are not an independently reproduced or equal-compute SOTA claim.

日常只从这三个入口阅读，不必遍历 `docs/`：

| 想了解什么 | 唯一入口 |
|---|---|
| 现在做什么、分支和待审 PR | [TASKPLAN](TASKPLAN.md) |
| 每轮做了什么、结果和复现 | [实验结果索引](research/outputs/README.md)；每轮先读一个入口，附件按需查 |
| 课程必须交什么 | [课程要求](docs/COURSE_REQUIREMENTS.md) |

Agent 接手先读 [AGENTS](AGENTS.md)；当前采用**A主Agent统筹/技术审批＋B执行/复核＋用户关键人工审批**；权限、Git与交接见[TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)，B启动使用[B prompt](docs/AGENT_B_PROMPT.md)。按用途查文档见 [文档目录](docs/README.md)，范围变更及历史恢复见 [DECISIONS](docs/DECISIONS.md)。

[研究目录](research/README.md)说明各文件夹的用途；`research/course/`、`scripts/course/` 和 `tests/` 保存协议、实现与检查；`research/outputs/` 按实验版本保存结果。`docs/` 的日常资料与历史附件已在目录分组；复现依赖保留原路径，旧设计和执行说明不代表当前待办。`research/archive/` 仅供追溯。

`report/` 和 `research/outputs/writing_20261020/` 为受保护草稿。数据、权重、缓存及大型原始预测不提交 Git。资料检查使用 `python3 scripts/research/validate_course_review.py`，该命令不运行模型，也不证明方法有效。

[少样本工业缺陷检测：月度研究归档](research/outputs/month_20261120/README.md)
