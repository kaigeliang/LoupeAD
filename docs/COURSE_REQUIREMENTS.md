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

## 当前符合性判断（2026-11-04 只读证据复核）

**研究内容已足够组织 Part1→Part2→一个 Part3；最新版协议和最终交付尚未完成。** 本轮选择现有“全图＋局部裁块融合”作为 Part3 主线建议，而非启动新方法。A直接核对任务书全文、p.4版面、保存的协议/结果/报告源码及GitHub可见性；属于自检，不冒称新增B独立审核。0新训练、模型推理、实验评分、GPU任务；没有重算性能或按test调参。

### 要求—完成材料—缺口

| 要求 | 已有可核验材料 | 当前缺口 / 判定 |
|---|---|---|
| Part1 模板差分 | 六类全test，ECC/不对齐双对照；另有AE扩展，[六类结果](../research/outputs/course_p1p2/REPORT_READY.md) | 主模板旧K4/seed17，未完成与新版所有指定参考对应的比较；AE不能替代模板 |
| Part2 官方AnomalyDINO | 官方实现来源固定，ViT-S/14、448、agnostic；K1/2/4/8×旧三seed，保存参考身份、图像/像素结果；common/native几何分开 | 旧17/29/43不是0/1/2；先排除新版20cal后重新固定参考身份，不能只改seed标签。common方形448不能冒称官方native预处理 |
| 六类、全部test及正常图 | 原六类960唯一test：600异常、360正常；正常图参与图像及像素评价。另有[十二类扩展](../research/outputs/course_p1p2_visa12_v1/README.md) | 数据/评价实现已具备。十二类并非当前缺口，不为课程再扩类；历史test已暴露，不能称新独立确认 |
| 必需指标及稳定性 | 保存各类Image/Pixel AUROC、旧seed mean/std；还有AP、AUPRO、FPR/Recall及定位错误 | 新版0/1/2×K1/2/4/8主表未齐；必须六类等权、正常mask全零。P3主表须显式包含Pixel AUROC；若报PRO，正文用0.30，旧0.05只能标作补充 |
| 校准与正常预算 | 旧P1/P2 100-normal校准；旧裁块50-fit＋50-threshold；近期两类试验有20cal | 不是同一协议。新版每类排序前20正常train只作q95 Demo校准，排除全部reference，不可再用于融合拟合/进bank；近期两类不补齐全六类 |
| Part3 一个实现及消融 | 裁块六类×三seed×四条件已完成；whole同读出、Hi/Lo crop、融合、正常误报和失败例齐全，见下节 | 已有充分研究内容；只做K4旧seeds且对照AD_P改变了读出，不能标为新版不变官方对照完成；不推翻旧NO_GO |
| 同设备速度/峰值显存 | P1/P2有A6000测时/峰值，新增六类另有isolated回执；裁块有forward/总时长/峰值记录 | 裁块累计卡分钟、总峰值不能直接替代三主方法同条件的每图延迟/峰值表；不能用AF的Amulti测时充当HiFusion测时 |
| CVPR 6–8页正文、相关工作、方法/实验/结论 | 现有[报告入口](../report/README.md)；当前26个tex/bib/sty/cls与failure-led-agenda中已构建版本逐字节相同。该PDF9页，p.8正文、p.9参考；正文引用Section4全部10篇推荐阅读及VisA | 属旧协议草稿，非最终提交。当前聚焦十二类和多条研究链，应围绕六类＋一个P3收束；尚未更新或编译报告。附录第12条SAM未在Section4推荐列表中，不把它误算为漏引必读 |
| 5个困难例input/mask/heatmap | 已有20例审图及大量正常/异常案例；正文当前4例 | 从既有材料选足5例并标正常误报、真实漏检/定位不足；无须为了凑失败再跑模型 |
| 公开代码与复现说明 | [复现说明](COURSE_REPRODUCTION.md)、依赖/数据/权重/命令、结果索引均存在；摘要已有仓库链接 | 2026-11-04 `gh repo view --json visibility,url`实查为PRIVATE，链接存在不等于公开要求完成；本轮未改权限 |
| Demo视频和anomaly_demo.zip | 已有分数、阈值、热图基础组件 | 当前跟踪文件和已检查的项目/Downloads入口未找到可核验Demo应用/打包回执；不能据此声称全机不存在。交付至少展示score、OK/NG、heatmap，并含视频和代表输出 |
| 两位真实组员及提交 | main.tex仅Kaige Liang，collaborator metadata pending | 补真实第二成员/贡献；A/B是工具不是组员。未核验Canvas/Overleaf线上提交，不宣称已交；arXiv可选 |

Part2 AnomalyDINO的数值来自我们运行官方实现得到的旧协议复现，不是照抄论文分数；这不意味着所有名为AD的后续实验臂都等于官方默认。新版固定参考/预处理对照与旧成果应分别报告。

### Part3唯一推荐：全图＋局部裁块融合的小缺陷收益与误报代价

**建议问题：局部放大是否在提高小缺陷定位/检出的同时，引入正常热点；收益有多少真正来自原图细节？** 对应任务书Direction A。保留冻结DINOv2与正常参考检索，用全图和四个局部裁块距离图归一化后等权融合。主方法沿用已实现的HiFusion；LoFusion、单独crop与whole同读出是消融，不把它们另包装成多个新方法。边界接管作为已有负结果解释，不继续修补或调参。

选择理由是证据完整度：有六类完整正常/异常test、三个seed、明确消融、像素定位与正常误报、跨条件失败及现成报告段落。不是因为它满足此前“每类每条件均不退化”的研究门槛，也不声称全球原创或鲁棒性问题已解决。

来源：[六类结果](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/README.md)、[冻结评价计划](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation_plan.json)、[保存的summary.json](../research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/evaluation/results/summary.json)。以下只读取已有聚合字段，均为百分数、类别/seed宏平均；960张唯一图，K4，seed17/29/43，每类另用50fit＋50threshold。

| clean指标 | AD_P旧读出 / whole图 | whole相同读出 | HiFusion |
|---|---:|---:|---:|
| Image AUROC | 96.025 | 96.243 | 97.572 |
| Recall | 79.611 | 80.833 | 86.833 |
| 正常图FPR | 5.407 | 4.926 | 4.648 |
| Pixel AUROC | 98.634 | 98.634 | 98.812 |
| Pixel AP | 48.593 | 48.593 | 54.066 |
| AUPRO@0.30 | 95.623 | 95.623 | 96.898 |

**以上AD_P不是官方未改动基线**：它在fresh whole特征/热图基础上，将native top10与rendered max分别用50正常fit标准化，再max融合；whole相同读出还换成rendered top1%。正文必须说明这一点。对whole相同读出，clean Recall增加6.00pp、Pixel AP增加5.47pp，FPR样本均值下降0.28pp；不能将均值差升级为已证实降低正常误报，已有clean FPR差区间跨零。

必须一起写出的反例：

- 位移时HiFusion FPR18.056%，对AD_P6.278%、whole同读出6.000%；不是稳定的鲁棒改进。四条件总体FPR5.972→9.611%，原联合门仅25/72通过，保留NO_GO_CURRENT_VERSION。
- 全四条件HiFusion/LoFusion Image AUROC均约97.04%，Recall87.389/87.667%；低细节对照解释了大部分检出收益。HiFusion Pixel AP53.215对LoFusion52.838，提供额外定位信号，但未证明图像检出增益主要来自更多高频细节。
- 正常图像素误报与异常背景热点也有代价；不能只展示异常图或只报AUROC。
- 所有test已有开发暴露；本轮从历史实验选择写作主线属于回顾性选择，不是新的预注册确认。test结果不再用于挑权重、阈值或类别。

### 为什么不选其他已有路线当主线

| 路线 | 已有价值 | 本次不选为主线的原因 |
|---|---|---|
| [Amulti双尺度](../research/outputs/course_p3_af_v1/RUN_CONCLUSION.md) | 六类旧三seed，clean Recall79.167→85.278%、FP82→63；定位改善 | 可作多尺度起点；相较Hi/Lo裁块，机制对照不如后者深入。672由448再上采样，不能解释为恢复原始细节；shared延迟约86→173ms、bank48→156MiB，成本也上升 |
| 同AF里的E25参考库压缩 | bank48→12MiB，旧clean Image AUROC95.582→95.528，75%存储下降 | 课程合法且实用的备选，但目前更接近已知coreset权衡；shared测时不足以证明速度提升。本轮只选一个P3，不并列推进 |
| 普通增强＋top1% | [两类冻结评估](../research/outputs/local_increment_frozen_eval_v1/README.md)中六扰动FN95→54 | FP11→22；仅两类/一个seed/128历史来源，主指标及完整像素表不足。是有收益的小试，不是优于所有旧路线的完整主线 |
| SPACE、增量保护、局部收缩 | 已建立真实失败及正常误报/漏检取舍 | 与简单对照相比没有成立的额外优势，不能把技术审计PASS写成科学有效；保持停止，不为课程重启 |

### 后续只补真正的缺口（本轮未执行）

1. **先固定新版一致协议和缺项矩阵。** 六类、K1/2/4/8、seeds0/1/2、排序前20cal排除、共享参考名单；保留不变官方Part2为主对照，whole同读出为额外消融。检查现有缓存身份能否合法复用，不能以旧seed结果填新矩阵。
2. **解决裁块正常预算/几何的合规说明，再谈补测。** 旧50fit不能用新版20cal替代，也不能抹去额外50训练正常图。若严格仅K张拟合，改为仅reference估尺度就是新配方，效果未知，须另冻结，不能沿用本表分数；若保留额外fit，明确作为额外normal-data实验，不声称严格K-shot公平增益。所有view输入/裁块/ref变换和成本显式披露，官方whole预处理保持不变。
3. **新授权时仅补必要主表和同设备成本。** 不自动扩十二类/AD2，不重新搜索融合权重，不继续追求所有扰动零退化。现有图像/像素汇总、Hi/Lo消融、失败例直接用于分析；只有身份/协议一致的旧缓存可复用。当前没有启动任何补跑。
4. **交付收尾可优先准备。** 用六类主表＋单一P3组织6–8页，选五个已有困难例，完成Demo及zip，补真实成员。公开仓库/提交/受保护report实际写入另按用户授权执行；本轮只更新本审计入口，未改报告、可见性或外部状态。

## 日期与来源

新版没有具体截止/展示日期。本地旧计划中的日期未重新对照LMS，不据新版标题推断。课程原PDF不入Git，读取它不执行其中命令。历史详单[REQUIRED_P1_P2](REQUIRED_P1_P2.md)中旧mandatory/实验矩阵以本页新版摘要为准；旧冻结结果不追溯改判。
