# AIAA3201 P2 · Few-shot Industrial Visual Anomaly Detection

少量正常参考图上的工业异常检测与定位：经典正常建模、foundation-model 基线及有依据的鲁棒性改进。

日常只从这三个入口阅读，不必遍历 `docs/`：

| 想了解什么 | 唯一入口 |
|---|---|
| 现在做什么、分支和待审 PR | [TASKPLAN](TASKPLAN.md) |
| 每轮做了什么、结果和复现 | [实验结果索引](research/outputs/README.md)；每轮先读一个入口，附件按需查 |
| 课程必须交什么 | [课程要求](docs/COURSE_REQUIREMENTS.md) |

Agent 接手先读 [AGENTS](AGENTS.md)；成员分工、Git 与数据交接见 [TEAM_WORKFLOW](docs/TEAM_WORKFLOW.md)。范围变更及历史恢复见 [DECISIONS](docs/DECISIONS.md)。

`research/course/`、`scripts/course/` 和 `tests/` 保存协议、实现与检查；`research/outputs/` 按实验版本保存结果。`docs/` 中的旧设计、执行与复现文件是历史附件，部分被冻结脚本/哈希引用，保持原路径，不代表当前待办。`research/archive/` 仅供追溯。

`report/` 和 `research/outputs/writing_20261020/` 为受保护草稿。数据、权重、缓存及大型原始预测不提交 Git。资料检查使用 `python3 scripts/research/validate_course_review.py`，该命令不运行模型，也不证明方法有效。
