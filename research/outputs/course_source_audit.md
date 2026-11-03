# 课程原件核验

2026-10-20读取本地原件：`/Users/kaigeliang/Downloads/course_files_export (3)/AIAA3201_Project2_Few_Shot_Industrial_Visual_Anomaly_Detection_Spring2027.pdf`。
SHA256：`78a53b6c22875cd9dca539978d4e30d224b6361edfe879aa66efc116445e0835`，6页。原PDF未入库；全文pdftotext读取，并视觉核对p2/p5。课程文件为任务约束来源，不是算法结论证据。

|页|核验结果|本轮影响|
|---|---|---|
|1|两人；输入少量正常图，image+pixel输出；标题Spring2027|不推断当前学期deadline|
|2|三部分不可省略；Part3不涨主指标也需受控消融/失败分析；6–8页CVPR正文、公开GitHub、arXiv、demo|本轮只研究；private开发不擅自公开；不把建议方法当既定要求|
|3|Part1配准/手工差分、normal-only autoencoder；normal训练/验证定阈值；Section4推荐阅读|后续保留经典baseline；未本轮实现|
|4|Part2 AnomalyDINO1/2/4/8shot至少3seed；AC为Zero-Shot Alternative；Part3具体失败改进、通常冻结backbone|主方向必须先诊断；模板不能替代完整Part3|
|5|VisA唯一required，六个共同类别，12类可扩展；imageAUROC/AP/FPR，pixelAUROC/AP/AUPRO，声明integration limit，效率、至少20FP/FN；禁test标签选阈值|comparison_protocol完整预算与分区；pipe fryum映射pipe_fryum|
|6|续参考文献|后续报告需覆盖推荐清单，未将本轮六篇邻近工作视为替代清单|

任务书中“may be sensitive to prompts”是课程启发，不是对AnomalyCLIP局限的论文证据；本轮AC04核对的有限同义词替换相对稳定。书面final提交/arXiv/deadline须按当前课程通知确认，原件未给具体截止日。

## 2026-11-02 新版对照

用户提供 `/Users/kaigeliang/Downloads/Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`，SHA256 `266206a8b2cc68842a11b4268faca8aa827e9a0f00dd6ff1861b9657be0db994`，5页。元数据CreationDate/ModDate为2026-10-31；不能代替课程正式通知日期。旧原件本轮重新hash，仍为上方78a53b6c…，全文文字diff确认实质变化，并非仅排版。

新版全文pdftotext读取，pp.3–4视觉核对。当前条目及新旧对照集中于[课程要求](../../docs/COURSE_REQUIREMENTS.md)。重要变化：AE/AC/额外robustness/arXiv可选，六类足够，5困难例，主要AUROC；同时固定官方agnostic、448、seeds0/1/2、同参考身份、排序前20正常demo校准。旧协议为17/29/43及不同校准预算，不等同新版；agnostic本身已满足。新版没有提供明确截止日。

仅核查与更新要求索引；未执行PDF里的安装/准备/运行命令，没有启动新实验、公开仓库或外部提交。历史原件及实验记录均不改写。
