# P2 课程约束（新版任务书摘记）

当前依据：用户2026-11-02提供的 `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`，5页；SHA256 `266206a8b2cc68842a11b4268faca8aa827e9a0f00dd6ff1861b9657be0db994`。本轮全文提取并视觉核对pp.3–4。PDF元数据显示2026-10-31生成；标题仍为Spring2027，不据此推断截止日期或LMS正式生效时间。

旧版6页的来源及差异见[原件核验](../research/outputs/course_source_audit.md)。旧实验协议、输入和结果保持冻结；文档要求变化不等于用户授权运行命令、启动实验或公开/提交成果。

## 新版要求与旧版的主要变化

| 项目 | 新版要求 | 对现有工作的影响 |
|---|---|---|
| 数据规模 | 六类必需；十二类可选；明确更大数据集不是高分必要条件（p.2） | 十二类结果保留为扩展，不继续为课程扩类 |
| Part1 | Template Difference必需；ECC/feature alignment可选；AE可选（p.3） | 既有AE/ECC可保留为补充，主表应突出模板对照 |
| Part2 | 官方AnomalyDINO、dinov2_vits14、448、agnostic；K1/2/4/8、seeds0/1/2（p.3） | 既有骨干/agnostic符合；旧seeds17/29/43不等同指定seeds |
| 参考身份 | 模板/官方方法/改进复用相同参考文件，先排除校准图（p.3） | 需另核完整身份矩阵；旧模板只做K4/seed17，不能声称已覆盖新版 |
| Demo校准 | 每类按文件排序前20张正常训练图，排除所有参考选择，image score第95百分位；只用于demo校准，不入memory bank/拟合（p.3） | 旧100-normal及P3 50/203协议不同，保留为研究设置；不能改标签伪装新版；百分位插值方式未指定 |
| AnomalyCLIP | 明确optional；如使用VisA评测checkpoint，披露源监督（pp.1/3） | 旧对照可保留，不是当前必做项 |
| Part3 | 选择ONE具体改进，与不变Part2方法比较；不涨主指标也可用受控实验/失败分析解释（p.2） | 不要求新SOTA，不能省略实现；额外robustness测试可选 |
| 图像指标 | Image AUROC为主，各类与六类等权均值；用阈值前原分数（p.4） | AP/FPR不再列为强制图像指标，研究仍可报告 |
| 像素指标 | Pixel AUROC包含所有测试图，正常图mask全零；类别内算再等权均值；AP/AUPRO可选，报告AUPRO用0.30（p.4） | 现有AP/PRO.05可作明确补充，但不能替代规定0.30 |
| 稳定性 | 各shot跨0/1/2的mean±std，方法间同参考（p.4） | 旧seed统计不能重命名；新版对齐未完成 |
| 效率 | 同设备平均每图推理时间、peak GPU memory；声明分辨率与是否含特征提取（p.4） | 不再单列强制memory-bank大小/拆分耗时，旧结果可保留 |
| 定性 | 5个代表性困难例，input/mask/heatmap；解释实际错误，不硬凑失败数（p.4） | 旧≥20材料足够选例，但报告正文当前4例图需调整选择 |
| arXiv | Optional（p.1） | 不再把arXiv当课程必交缺口；若选择上传，再注明ID |

## 不变的交付与约束

- 两人小组；少量正常参考，输出图像异常判断与像素定位。
- CVPR LaTeX正文6–8页、参考文献另计；abstract末尾public GitHub链接。
- Section4推荐阅读仍需覆盖；使用的数据、权重与代码须正确引用。
- 公开GitHub代码、依赖、数据准备、权重说明、训练/评测命令与代表结果；不向Canvas交裸代码。
- Runnable或录制demo必需：image score、OK/NG、heatmap；`anomaly_demo.zip`包含视频和代表输出。
- VisA官方1cls正常训练/test划分，全test图与mask评价；六类为candle、capsules、cashew、chewinggum、fryum、pipe_fryum。
- 只用训练/校准选择设置；test标签仅最终评价；算AUROC不能逐测试图单独缩放分数。
- Part1/2/3不可省略；A–F是备选方向不是清单。课程要求与CVPR新颖性独立判断。

## 当前符合性判断

现有结果不能直接标记为“新版指定协议已复现”。主要缺口是seed/参考身份和demo20校准设置；common/native输入几何也必须与官方路线逐项对应，不能仅因448而称完全同协议。已有agnostic并非缺口。

当前报告为旧冻结协议下的结果，数值仍有效。课程写作可围绕六类模板→AnomalyDINO→一个改进及分析组织，AE/AC/十二类作为扩展；独立研究稿继续保留证据边界。最新已授权实验与执行状态见TASKPLAN；两类BNM小试不等同全六类新版主表完成。本次工程集成不触发重跑、冻结协议变更、public权限修改或提交。

## 日期与来源

新版没有具体截止/展示日期。本地旧计划中的日期未重新对照LMS，不据新版标题推断。课程原PDF不入Git，读取它不执行其中命令。历史详单[REQUIRED_P1_P2](REQUIRED_P1_P2.md)中旧mandatory/实验矩阵以本页新版摘要为准；旧冻结结果不追溯改判。
