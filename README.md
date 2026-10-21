# AIAA3201 P2 · Few-shot Industrial Visual Anomaly Detection

当前阶段：**22 篇综述与主备选择已完成；主方向最小诊断接口及合成CPU检查已补齐；主方向已改为特征层上采样（D025），真实诊断待GPU授权。**
现有准备资产保留；此前旋转主方向、三模型和五模型执行计划暂缓。没有运行真实模型推理或训练，没有算法效果结果。
通用改进插件仍是研究目标；当前主方向为特征层上采样，跟进 AnomalyDINO 提出的后续方向：在冻结 backbone 的 patch tokens 与最近邻打分之间加密特征，与计算量对齐的更高分辨率输入等对照比较，宿主为 AD 与 AC。原局部证据保留（后处理）方向降为对照与回退方案；备选参考增强准入暂缓。机制/收益与创新性均待诊断验证。
下一步：静态核对上采样器权重与许可证；GPU 授权后先跑开发子集原生运行（E0a，含 patch token 缓存），证据丢失定位（E1）只依赖它，最多3个工作日；Part 2 全量运行（E0）等 confirmation 解码规则和另8类校准清单两项数据闸门，与诊断并行。

私人仓库：[kaigeliang/aiaa3201-few-shot-anomaly-detection](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection)。

## 从这里阅读

| 入口 | 内容 |
|---|---|
| [统一文献综述](research/outputs/literature_review/README.md) | 基础概念、十篇基础阅读卡与整体脉络 |
| [十二篇扩展分析](research/outputs/literature_review/extended_review.md) | 补充模型、失败证据、跨路线比较、通用插件已有重叠 |
| [主备方向与最小诊断](research/outputs/literature_review/direction_selection.md) | 选择理由、近邻区别、信息预算、强简单控制和停止条件；未运行 |
| [CPU准备交接](research/outputs/spatial_cpu_prep/README.md) | 阶段缓存、七个固定控制、几何/指标/校准接口与合成检查 |
| [PR-Net重叠边界](research/outputs/literature_review/prnet_overlap.md) | 公开预览确认的重叠；本地未找到全文，按用户指示跳过精读 |
| [证据台账](research/outputs/literature_review/evidence_ledger.csv) | 主张类型、原文位置、适用范围与核验状态 |
| [来源与阅读范围](research/outputs/literature_review/source_manifest.json) | 作者、版本、首次公开时间、PDF SHA256、实际阅读页码 |
| [当前计划](TASKPLAN.md) | 本轮完成项、后续阶段及 GPU 闸门 |
| [课程要求](docs/COURSE_REQUIREMENTS.md) | VisA、三个 Part、shot/seeds、指标与最终交付 |
| [当前决策](docs/DECISIONS.md) | 本次范围调整与保留规则 |

## 仓库结构

- `research/outputs/literature_review/`：当前研究产物。
- `research/archive/20261021-before-course-review/`：旧决策、模型扩展、ReMP 检索与原计划，可恢复；不是当前执行入口。
- `research/outputs/p1_cpu_prep/`、`three_model_cpu_prep/`：已有准备回执，保留原路径以保证代码和哈希有效。
- `research/p1/`、`research/diagnostics/`、`scripts/p1/`、`scripts/diagnostics/`、`tests/`：已有 CPU 准备与诊断代码，暂不执行真实 encoder。
- `report/`、`research/outputs/writing_20261020/`：已有报告草稿及来源记录，保留原样；实验章节仍待完成。
- 本地 `data/`、`weights/`、`third_party/`、`papers_downloaded/`、`cache/`、`.venv/`：忽略提交的资产，未清除。

## 验证

```bash
python3 scripts/research/validate_course_review.py
python3 scripts/validate_research_audit.py  # 只校验已归档的旧审查资料
python3 scripts/diagnostics/preflight.py --preflight  # 只校验已有准备，不运行模型
```

本轮不启动真实图像/文本 encoder、GPU 推理、训练或排队作业；等待用户新的明确命令。
没有向 Overleaf 同步本轮文件，没有导出本地报告 PDF，没有提交 Canvas/arXiv。
历史建库脚本仅供追溯，现有仓库无需再次执行。禁止提交论文全文、课程 PDF、数据、权重和秘密。
