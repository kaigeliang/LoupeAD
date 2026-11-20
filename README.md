# AIAA 3201 P2 · Few-Shot Industrial Visual Anomaly Detection

**协作入口：** 当前研究、方法说明与实验结果在 [dev 分支](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/dev)；当前论文源稿在 [docs/hifusion-paper-current 分支](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/docs/hifusion-paper-current/report/hifusion)。本 main 分支保留课程项目的早期版本。

仓库：<https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection>（开发期 Private；
最终交付须公开，发布前单独审查许可证、数据和敏感信息）。
截止：**2026-12-11 23:59**（报告、公开代码与 Demo）。进度展示：11/18、11/25。

## 工作顺序（D006）

先完成课程要求的内容，拿到基线数字并看清失败在哪，再确定 Part 3 扩展。

1. **Phase 1 · 必做**
   - Part 1 经典方法：图像配准/手工差分；正常图训练的 convolutional autoencoder。
   - 统一 VisA 评估：image AUROC/AP/在 normal-only 阈值处的 FPR；pixel AUROC/AP/AUPRO；效率。
   - Part 2：AnomalyDINO + DINOv2 复现，6 个共同类别 × 1/2/4/8-shot × 3 次参考抽样；
     AnomalyCLIP zero-shot 对照。
2. **Phase 2 · Part 3 扩展（基线出来后再定）**
   - 主候选：小缺陷诊断——信号丢在 patch 分辨率还是打分/聚合阶段；
     多尺度匹配 + 聚合方式改动；按缺陷面积分组的 recall/PRO；
     与“参考图翻倍”的公平对照；计算成本。
   - 备选：只用正常图、参考数量固定的参考图选择。
   - 约 **11/11** 依据基线失败分析定方向（见 TASKPLAN 的 Gate P3）。

## 算力

已通过 TA 申请在线算力额度，**尚待批复**。当前工作机只有 CPU，
所以先在 CPU 上做小规模 smoke run（少量类别/图片），算力到位后再跑完整实验。

## 文件

| 文件 | 用途 |
|---|---|
| [TASKPLAN.md](TASKPLAN.md) | 任务、逐周时间表、验收条件 |
| [研究范围](docs/RESEARCH_SCOPE.md) | Phase 1/2 范围、诊断问题、公平性规则 |
| [课程约束](docs/COURSE_REQUIREMENTS.md) | P2 任务书摘记 |
| [决策记录](docs/DECISIONS.md) | 已决定与尚未决定的事项 |
| [AGENTS.md](AGENTS.md) | 研究助手工作约束与证据标准 |
| [文献入口](research/papers.json) | 核心论文与官方代码入口 |

## 最终交付（12/11）

- CVPR 格式报告，正文 6–8 页（不含参考文献），上传 arXiv。
- 公开 GitHub 仓库（README、依赖、数据准备、评估命令、代表性结果）。
- `anomaly_demo.zip`：Demo 视频与代表性输出（anomaly score、OK/NG、heatmap）。

## 开发约定

`main` 保持可审查的稳定状态；`dev` 集成；功能用独立分支。最终用 tag/Release 固定版本。
禁止提交数据集、模型权重、令牌、账号配置和无权再分发的课程/论文 PDF。
LICENSE 尚未决定；引用第三方代码前先检查原许可证。
