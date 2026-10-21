# 当前决策记录

## 2026-10-21 · D018：先回到课程十篇推荐文献

用户要求“先阅读这些文献做一个 literature review，然后清理 repo 的旧内容和无用内容”。
本次以截图 Section 4 的十篇为范围，先理解方法与评估，再重新讨论诊断和改进。
通用插件目标保留；旧 C1/C2 主备顺序、三模型共同执行和五核心模型扩展均暂缓，不作为已确定研究结论。
新综述以原文重新核对，不把此前聊天或旧筛选笔记当证据。DINOv2 是 backbone，MVTec AD/AD 2 是数据集，不冒充独立 detector。

## 2026-10-21 · D019：可恢复清理与单一入口

清理前将所有研究、源码、报告及未提交修改快照到 repo 外 `project/_repo_backups/`。
旧决策、旧入口、三篇审查与候选主备、ReMP 搜索、扩模型筛选移入或复制到 `research/archive/20261021-before-course-review/`，逐文件记录哈希。
保留有效准备代码、数据、权重、源码 clones、环境和准备回执原路径。归档不是宣布历史证据错误，也不意味着以后永远不能复用。
重写 README/AGENTS/CODEX_START/RESEARCH_SCOPE/TASKPLAN 与当前文献注册表，避免多个互相冲突的“最新计划”。
report/ 与 writing_20261020/ 原样保留，旧写作改动的计划/决策内容也已保存到归档，不会丢失。
历史审查工具仅校验/写入历史归档；未来需要恢复时先重新授权范围和核验环境。

## 不变的约束

GPU 推理等用户新命令，不真实 encoder forward、不训练、不补训缺失权重、不扩大 confirmation。
不自动导出本地报告 PDF，不修改 Overleaf，不提交 Canvas/arXiv，不改仓库可见性/账号/权限，不 force push。

## 未决事项

插件具体问题与机制、是否共享、接口依赖、额外正常数据预算、最终比较模型、硬件、deadline、许可证。
本轮综述与清理不解决这些实验问题。全部模型效果 NOT_RUN。

历史 D001–D017 和原写作决定见 [归档决策](../research/archive/20261021-before-course-review/docs/DECISIONS.md)。
