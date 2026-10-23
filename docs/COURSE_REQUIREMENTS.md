# P2 课程约束（任务书摘记）

来源：用户提供的 `AIAA3201_Project2_Few_Shot_Industrial_Visual_Anomaly_Detection_Spring2027.pdf`，6 页。
原件已于 2026-10-20 / 10-22 回核，SHA256 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`；来源记录见[原件审查](../research/outputs/course_source_audit.md)。本页整理既有核验，未重新读取 LMS。
不随包再分发完整课程 PDF。不以聊天中的“满分保证”或建议排期替代任务书。

## 项目与方法（原件 pp. 1, 3–4）

- 两人小组。输入少量正常参考图片，输出 image-level 异常判断和 pixel-level 定位。
- Part 1：经典正常建模 roadmap，包括图像配准/手工差分，以及正常图训练的 convolutional autoencoder。
- Part 2：明确列 AnomalyDINO 官方实现与 DINOv2，要求 1/2/4/8-shot、至少三个随机 reference selections。
- 同部分列 AnomalyCLIP 为 “Zero-Shot Alternative”，并要求讨论视觉检索与文本引导的比较。
  本组纳入该对照，但不把 Alternative 擅自改写为评分表中的独立强制条款。
- Part 3：识别具体失败模式并实现至少一项有依据的改进；backbone 通常保持冻结，
  明确研究小型 adapter 时可例外。
- 多尺度、背景抑制、合成异常、融合、memory efficiency、selective prediction 是建议方向，不是同时必须实现。

原件 p. 2 允许 technically sound alternative roadmap，但三个 Part 不可省略。
Part 3 主要指标未提高时，也要给受控消融和失败分析；省略会被评为 Incomplete。
本项目不是必须打败全部最新论文，更不是必须造一个通用模块。

## 数据和评估（原件 pp. 2, 5）

VisA 是唯一规定的数据集。课程共同子集写作：`candle`, `capsules`, `cashew`, `chewinggum`,
`fryum`, `pipe fryum`。实际加载器类别键名必须与官方数据核对并记录映射。
实际键名为 `pipe_fryum`。本组扩至十二类的范围和执行状态见 [TASKPLAN](../TASKPLAN.md)，不把小范围诊断当作全类覆盖。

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

## Part 3 的验收边界（原件 pp. 1–2, 4–5）

目标为 **Robustness & Reliable Decisions**：解释光照、视角、背景或产品变化下的具体失败，并至少实现一项有依据的改进。任务书没有规定 AUROC 必须增加多少；Recall +3pp、12/16 划分等是历史实验自定门槛，不是课程评分规则。

收益须同时披露检测代价；低 coverage 或普遍压低异常响应不能直接算成功。高分建议包括全部十二类与跨对象域鲁棒性；六类结果不能宣称完成这些范围。A–F 是建议路线，不要求六项全做；历史筛选与停止结论从[实验索引](../research/outputs/README.md)查阅，不因整理修改原门槛或负结果。

## 具体流程与日期来源

- Part 1/2 的方法流程和逐项要求见[原必做清单](REQUIRED_P1_P2.md)；其末尾 D030 缺口是历史快照，不是当前待办。实际实施预算由对应冻结协议决定。
- 原件 6 页于 2026-10-20 全文审读，2026-10-22 再提取全文并视觉核对 pp. 2/4/5（此前亦核对 pp. 3–5），哈希一致；原文审查及类别键映射见上方来源记录。
- 旧 main `e46d168` 的计划记录截止 **2026-12-11 23:59**、展示 **11/18 与 11/25**；这些日期尚未重新对照 LMS 正式通知，最终以课程通知为准。arXiv 实际办理流程仍待确认。
