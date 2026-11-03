# 研究辅助脚本

- `validate_course_review.py` 核验22篇文献的来源哈希、证据引用、历史归档与活动链接；本地缓存/报告缺失会单列，不代表模型复现。
- `check_defect_identifiability.py` 与 `audit_m2ad_metadata.py` 的范围、冻结配置和复现命令见[缺陷可观测性首轮检查](../../research/outputs/defect_observability_v1/README.md)。前者只核验局部成像模型的数学结构，后者只读取固定版本的公开元数据；均不进行真实缺陷性能评价。
- 研究审计、特征对照及正常排序诊断的协议、命令与结果统一从 [研究路线](../../docs/RESEARCH_SCOPE.md) 进入；测试保留在原位置，不因整理改变冻结源码或回执。

早期一次性 `screen_plugin_models.py`、`inspect_plugin_candidates.py`、`search_remp_weights.py` 及父目录的 `create_github_repo.sh` 已退出工作树。原文的 commit、路径、blob 和 SHA256 见[恢复记录](../../research/archive/20261025-repository-hygiene/recovery.json)；来源回执仍在原[历史归档](../../research/archive/20261021-before-course-review/README.md)，缓存原样保留。需要追溯时在独立目录恢复，不重写历史输出。
