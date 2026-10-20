# P2 课程约束（任务书摘记）

来源：用户提供的 `AIAA3201_Project2_Few_Shot_Industrial_Visual_Anomaly_Detection_Spring2027.pdf`，6 页。
本文件按此前读取到的任务书内容整理；接手时应再次核对原 PDF 并记录 SHA-256。
不随包再分发完整课程 PDF。不以聊天中的“满分保证”或建议排期替代任务书。

## 项目与方法（原件 pp. 1, 3–4）

- 两人小组。输入少量正常参考图片，输出 image-level 异常判断和 pixel-level 定位。
- Part 1：经典正常建模 roadmap，包括图像配准/手工差分，以及正常图训练的 convolutional autoencoder。
- Part 2：明确列 AnomalyDINO 官方实现与 DINOv2，要求 1/2/4/8-shot、至少三个随机 reference selections。
- 同部分列 AnomalyCLIP 为 “Zero-Shot Alternative”，并要求讨论视觉检索与文本引导的比较。
  我们计划纳入它，但不把 Alternative 擅自改写为评分表中的独立强制条款。
- Part 3：识别具体失败模式并实现至少一项有依据的改进；backbone 通常保持冻结，
  明确研究小型 adapter 时可例外。
- 多尺度、背景抑制、合成异常、融合、memory efficiency、selective prediction 是建议方向，不是同时必须实现。

原件 p. 2 允许 technically sound alternative roadmap，但三个 Part 不可省略。
Part 3 主要指标未提高时，也要给受控消融和失败分析；省略会被评为 Incomplete。
本项目不是必须打败全部最新论文，更不是必须造一个通用模块。

## 数据和评估（原件 pp. 2, 5）

VisA 是唯一规定的数据集。课程共同子集写作：`candle`, `capsules`, `cashew`, `chewinggum`,
`fryum`, `pipe fryum`。实际加载器类别键名必须与官方数据核对并记录映射。
本组目标覆盖全部 12 类，先小范围诊断再完整评估，不为扩数据集而扩范围。

| 项目 | 要求 |
|---|---|
| Image-level | AUROC、AP、所选阈值处 FPR |
| Pixel-level | Pixel AUROC、Pixel AP、AUPRO，并声明 connected-region integration limit |
| Few-shot stability | 1/2/4/8-shot，每个至少三个随机参考选择，mean ± std |
| Efficiency | 特征提取时间、评分时间、GPU 峰值显存、memory-bank 大小 |
| Qualitative | input、GT mask、anomaly map、thresholded mask；至少 20 个分类整理的 FP/FN |
| Fairness | 相同划分/预处理/分辨率/评估代码；披露方法所需差异和全部 test-time refinements |

原件 p. 3 的阈值只基于正常训练/验证图片；p. 5 禁止用测试标签选阈值。
原始论文使用的辅助监督、target-normal calibration 数据和 reference-pool selection 成本
都要另外审查，不能因目标是 few-shot 而漏报其他已使用的数据。

## 最终交付（原件 p. 2）

- CVPR LaTeX PDF，正文 6–8 页，不含参考文献；abstract 末尾公开 GitHub 链接。
- Related Work 至少覆盖 Section 4 的推荐论文；所有使用的数据、模型、代码均正确引用。
- camera-ready report 上传 arXiv；Canvas 提交第一页注明 arXiv ID。
- 公共 GitHub：README、依赖、数据准备、权重、训练/评估命令、代表性结果。
- 可运行或录制的 Demo：输入产品图，输出 anomaly score、OK/NG、pixel heatmap；
  按原件将 Demo 视频和代表性输出打包为 `anomaly_demo.zip`。

## 待确认项

任务书标注 Spring 2027，与当前日期不同；最终截止日期未在该文件中明确给出。
本轮不能据此推测学期/截止日，也不能自设 21 天排期。
正式提交版本、arXiv 实际办理和截止日按本学期课程正式通知核对。

## 2026-10-20 原件回核

已取得并阅读全文6页，SHA256 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`。逐页要求、pipe_fryum键映射和学期/deadline边界见[原件审查](../research/outputs/course_source_audit.md)。原件未随仓分发。
