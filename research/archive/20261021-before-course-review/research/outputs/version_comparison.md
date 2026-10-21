# 核心文稿与实现版本分离

访问2026-10-20；所有成功PDF SHA/页数见source_manifest。

## AnomalyDINO

会议CVF正文11页和独立supp11页为主要证据；arXiv v3（2025-03-13）22页亦取得。首次公开2024-05-23由arXiv history核验。两种文稿按相同§3/App B/C定位，未将byte hash相等作为前提，也未声明已做全文逐字符一致性证明。代码固定2025-12-17 commit，动态torch.hub DINOv2依赖需另freeze。

## AnomalyCLIP（AC06）

|项|arXiv v8,2024-03-16|arXiv v12,2026-01-01|固定代码|
|---|---|---|---|
|辅助监督|相对目标的另一AD数据集test partition图+mask|同一跨数据集原则|train.py、dataset.py默认mode=test|
|local feature说明|A.1 p15:6/12/18/24多层|A.1 p15:top layer|test.sh layer24；parser支持多层|
|local loss lambda|A.1 p15写1|A.1 p15写4|train.py lam4|
|text refinement|旧附录D p18描述附加learnable tokens，泛称concatenation along channel|§3.3 pp5–6细化prefix替换/逐层处理|AnomalyCLIP.py243–249保留prefix/suffix插入textual_context|

这是明确的描述版本差异，不从中推导数值变化。README2025-04-13公告说修复多层相同local输出并更新局部特征/text adaptation说明，作者声称不影响性能；本轮没运行历史/当前配对复现，不能独立保证该说法。
OpenReview原PDF和论坛都403验证页；v8标注Published as ICLR2024 conference paper，仍称“会议时期作者版本”，不冒充已核对camera-ready字节。后续复现明确用固定2025代码+来源匹配checkpoint+v12设置，不把历史多层说明与最新数值组合。

## ReMP-AD

CVF ICCV2025 accepted正文10页+supp3页成功取得。HTML/web抓取403与本地公开PDF可访问是不同访问结果；不能继续写全文BLOCKED。首次公开准确日未核验；代码2025-08-16不是论文首次公开日。paper称MLP，官方model.py4–19为每层linear projection；此为术语/实现细节差别，不虚构额外非线性网络。

## Robustness线索

arXiv2510.13643当前v2（2026-08-08，首次2025-10-15）是DistanceProbe+PatchShift+FeaturePurifier；不能用旧聊天“labelled calibration”概括当前文稿。v1未作全文差分，因此不声称旧版从未有其他设定（RW08）。
