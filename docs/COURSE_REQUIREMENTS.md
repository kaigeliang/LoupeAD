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

## 日期与算力（2026-10-22整合）

远端main的e46d168计划记录截止2026-12-11 23:59、展示11/18与11/25；本次未重新读取LMS正式日期通知。新增服务器已验证一张RTX A6000 48GB，不再将“只有CPU/等待额度”作为当前可用硬件状态。

## 待确认项

arXiv实际办理流程；提交日期最终以课程正式通知为准。原PDF哈希和pipe_fryum键映射已有回核，不重复列TODO。

## 2026-10-20 原件回核

已取得并阅读全文6页，SHA256 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`。逐页要求、pipe_fryum键映射和学期/deadline边界见[原件审查](../research/outputs/course_source_audit.md)。原件未随仓分发。

## 2026-10-22 本次回核

重新提取全文并视觉核对pp.3–5，SHA256与2026-10-20记录一致。Part 1/2逐项验收见[必做清单](REQUIRED_P1_P2.md)。

## 2026-10-22 D042：Part 3目标与提分要求再次回核

全文提取并实际查看p.2/4/5渲染，原件SHA256仍为 `78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`。

- p.1要求系统在光照、视角、背景或产品类别变化时保持可靠；p.4的Part 3标题为 **Robustness & Reliable Decisions**，目标是识别具体失败模式并实现至少一项有依据的改进，通常冻结backbone。
- p.2明确：主指标未提高时须分析原因、给受控消融与失败案例；忽略Part 3会被判Incomplete。任务书没有规定AUROC必须增加多少，也没有给我们之前的Recall+3pp、12/16划分等工程门槛赋予课程评分含义。
- A多尺度、B背景抑制、C合成缺陷、D提示/特征融合、E内存效率、F选择性预测为建议路线。用户现在要求六方向都有限尝试再比较；这是新增研究范围，不是原件要求六项全做。
- 鲁棒性/效率/可靠决策收益须同时披露检测代价。p.5必报的image/pixel指标、实际FPR、seed稳定性和效率继续适用；低coverage或全部压低异常响应不能直接算成功。
- p.2高分提示还建议全部12类与跨对象域鲁棒性；目前六类完成不能宣称这些已覆盖。

逐条来源及新的有限实验矩阵见[P3 A–F筛选方案](P3_AF_SCREENING_PLAN.md)。旧实验的预设门槛和负结果保持，不事后降低条件重写成成功。
