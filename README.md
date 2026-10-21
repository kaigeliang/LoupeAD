# AIAA3201 P2 · Few-shot Industrial Visual Anomaly Detection

当前阶段（D033）：**课程Part 1/Part 2六类基线及报告素材已完成验收。** Part3改进依据这些真实失败另定。

- Part1：正常模板选择/ECC差分及无配准对照，六类normal-only卷积AE。
- Part2：AnomalyDINO/DINOv2六类×1/2/4/8-shot×三随机参考选择，AnomalyCLIP对照；共同448与原生轨分列。
- 全部image/pixel指标、mean±SD、效率、图、固定扰动及20例已视觉审查FP/FN已齐全；45240预测哈希/指标和28080嵌套bank检查通过。
- 结果入口：[报告结果包](research/outputs/course_p1p2/REPORT_READY.md)、[结果解释](research/outputs/course_p1p2/RESULT_INTERPRETATION.md)、[方法与预算](research/outputs/course_p1p2/REPORT_METHODS.md)、[逐项验收](research/outputs/course_p1p2/REQUIREMENTS_AUDIT.md)、[复现命令](docs/COURSE_REPRODUCTION.md)。

共同448的AD K4 image AUROC95.58±1.06%、pixel AP48.59±0.42%；AC分别89.13%/31.26%。指标、不同训练预算、实测FPR和限制在结果包中完整披露。[跨模型共同诊断](docs/COMMON_DIAGNOSIS.md)继续服务于Part3；本次未声称ReMP完整推理或共享机制成立。旧报告源文件与历史实验保留原样。


已有pilot：**D027的AnomalyDINO五臂HPC最小验证已完成；D028结论是当前AnyUp query-only接法开发集NO_GO。**
四类K=4/seed17，96开发query+128正常校准；AUPRO@5%由原版88.11%降至AnyUp 75.00%，image AUROC由91.15%降至82.81%。同W score-map的Pixel AP更好，但image指标与误报仍有取舍；不自动扩大到AC或全量实验。
[完整结果与独立核验](research/outputs/ad_upsampling_d027/README.md)包含五臂指标、逐类诊断、源码/数据/权重与Slurm回执。GPU13249485与CPU13249486均COMPLETED/0:0；没有训练或confirmation解码。这是开发pilot点估计，不是独立确认、跨seed或通用收益结论。22篇综述与原有CPU准备保持，报告未同步/导出。

私人仓库：[kaigeliang/aiaa3201-few-shot-anomaly-detection](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection)。

## 从这里阅读

| 入口 | 内容 |
|---|---|
| [课程P1/P2结果](research/outputs/course_p1p2/README.md) | 冻结数据协议、真实执行回执、固定敏感性诊断与报告素材；完整验收已完成 |
| [统一文献综述](research/outputs/literature_review/README.md) | 基础概念、十篇基础阅读卡与整体脉络 |
| [十二篇扩展分析](research/outputs/literature_review/extended_review.md) | 补充模型、失败证据、跨路线比较、通用插件已有重叠 |
| [主备方向与最小诊断](research/outputs/literature_review/direction_selection.md) | 选择理由、近邻区别、信息预算、强简单控制和停止条件；AD首个pilot已运行 |
| [CPU准备交接](research/outputs/spatial_cpu_prep/README.md) | 阶段缓存、七个固定控制、几何/指标/校准接口与合成检查 |
| [PR-Net重叠边界](research/outputs/literature_review/prnet_overlap.md) | 公开预览确认的重叠；本地未找到全文，按用户指示跳过精读 |
| [证据台账](research/outputs/literature_review/evidence_ledger.csv) | 主张类型、原文位置、适用范围与核验状态 |
| [来源与阅读范围](research/outputs/literature_review/source_manifest.json) | 作者、版本、首次公开时间、PDF SHA256、实际阅读页码 |
| [当前计划](TASKPLAN.md) | 本轮完成项、后续阶段及 GPU 闸门 |
| [课程要求](docs/COURSE_REQUIREMENTS.md) | VisA、三个 Part、shot/seeds、指标与最终交付 |
| [当前决策](docs/DECISIONS.md) | 本次范围调整与保留规则 |

## 仓库结构

- `research/outputs/course_p1p2/`：课程P1/P2正式基线与报告素材；`research/course/`和`scripts/course/`为冻结协议与执行/评估代码。
- `research/outputs/literature_review/`：文献研究产物。
- `research/archive/20261021-before-course-review/`：旧决策、模型扩展、ReMP 检索与原计划，可恢复；不是当前执行入口。
- `research/outputs/p1_cpu_prep/`、`three_model_cpu_prep/`：已有准备回执，保留原路径以保证代码和哈希有效。
- `research/p1/`、`research/diagnostics/`、`scripts/p1/`、`scripts/diagnostics/`、`tests/`：已有准备与诊断代码，AD首个pilot已完成真实推理。
- `report/`、`research/outputs/writing_20261020/`：已有报告草稿及来源记录，保留原样；实验章节仍待完成。
- 本地 `data/`、`weights/`、`third_party/`、`papers_downloaded/`、`cache/`、`.venv/`：忽略提交的资产，未清除。

## 验证

```bash
python3 scripts/research/validate_course_review.py
python3 scripts/validate_research_audit.py  # 只校验已归档的旧审查资料
python3 scripts/diagnostics/preflight.py --preflight  # 只校验已有准备，不运行模型
```

用户已要求开始课程必做工作；实施范围与当前协议任务见D031/TASKPLAN，历史D027只描述已完成pilot。课程benchmark包含旧开发及旧reserved样本；身份记录和旧回执不变，不宣称独立Part3确认。发布和提交边界保留。
没有向 Overleaf 同步本轮文件，没有导出本地报告 PDF，没有提交 Canvas/arXiv。
历史建库脚本仅供追溯，现有仓库无需再次执行。禁止提交论文全文、课程 PDF、数据、权重和秘密。
