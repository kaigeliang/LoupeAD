# 研究目录

看[当前工作](../TASKPLAN.md)，查已完成实验看[结果索引](outputs/README.md)。本页说明文件夹用途；目录旧名称、旧 NOT_RUN 和历史授权不代表当前待办。

| 目录 / 文件 | 用途及保留原因 |
|---|---|
| `course/` | 正式基线/P3 的实现、协议与源码版本；旧模块服务复现，十二类版本独立保存 |
| [`course/visa12_v1/`](course/visa12_v1/README.md) | 十二类数据角色、manifest、历史暴露与审计 |
| `course/visa12_baselines/` | 新增六类独立 runner 支持及协议；运行情况看 TASKPLAN |
| `diagnostics/`、`diagnostics/spatial/` | 诊断适配器、空间几何和评价接口；十二类 runner 仍直接导入 adapters，不能当作废代码移走 |
| `p1/`、`p1/configs/` | 早期 AnomalyDINO 旋转诊断的环境与配置，**不是课程 Part 1 经典方法**；仍被脚本和来源回执引用 |
| [`outputs/`](outputs/README.md) | 结果、负结果、方案证据、资产准备与写作材料；总索引按用途分组，冻结原件保留原位 |
| `archive/` | 已归档历史及恢复清单：早期研究、分支归档、入口整理；旧指令只用于追溯 |
| `papers.json` | 文献来源 ID 清单，与 literature_review 和资料校验器一致 |

旧 `CLAIMS_TO_VERIFY.md` 把早期“等待 GPU”写成当前状态，已退出活动入口；四份没有实例内容、没有路径/哈希依赖的 `templates/` 模板也已归档到 Git。原文、基准 commit 和 SHA256 见[恢复清单](archive/20261023-doc-navigation/structure_recovery.json)，需要时在独立目录恢复，不新建一套长期模板副本。

<details>
<summary>逐目录检查及看似冗余材料的用途</summary>

完整[目录检查表](archive/20261023-doc-navigation/research_directory_audit.csv)覆盖整理时原工作区的每个 research 子目录，记录直接/递归文件数、Git 跟踪情况、大小、用途、处理决定及直接文件内容摘要。它是本地盘点，不是服务器运行状态或模型数值复算。

- `course_p3_hotspot_v1/audit/runtime/` 的 102 个哈希目录保存 103 个原始审计文件；每份内容 SHA256 均与目录名一致，是可恢复的内容寻址副本。
- `evaluation_parts/`、`diagnostic_parts/`、`execution_logs/` 保存逐配置核验、失败与恢复依据。AF 的 144 个本地评价分片、RHPM 的 72 个本地 component 分片未跟踪，仍留在原工作区，不卷入本次提交。
- 裁块研究 `evidence/` 中的重复评估/恢复材料由 publication_manifest 绑定，保留原件；DPM 的 identity/spectrum 失败目录保留原失败证据。
- `writing_20261020/` 是受保护的本地草稿来源，独立 worktree 未复制；`__pycache__/` 是本地生成物，本次不改共享工作区。

</details>
