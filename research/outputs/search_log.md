# 检索、获取与版本记录

执行日期2026-10-20（Asia/Shanghai）；检索截止同日。技术依据限原论文、出版社/作者公开文稿和官方源码；搜索结果与第三方索引只用于找入口。缓存不入Git。

|轮次|检索词/入口|处理与范围|
|---|---|---|
|S01|arXiv2405.14529、2310.18961；CVF ReMP-AD标题|核作者/年份/版本；AD首次2024-05-23，AC2023-10-29。ReMP exact first-public date仍未知|
|S02|ReMP-AD ICCV2025 supplementary pdf|web CVF HTML/PDF403；本机标准公开HTTP PDF成功，正文10页+supp3页；未绕过登录或权限|
|S03|TokenCLIP LogSAD anomaly detection arxiv|确认TokenCLIP v4 2026-02-27；LogSAD v1 2025-03-24；全文及附录下载|
|S04|Semantic-Preserving Dense Localization DINO；同标题 Appendix E / normal memory Table|出版社HTML429/403、PDF403；公开mdpi-res article_deploy PDF成功30页。不要把检索摘要当全文|
|S05|few shot anomaly detection normal reference selection calibration test time adaptation 2026|筛掉video/time-series、带目标异常监督方法；normal-only vs auxiliary supervision区分|
|S06|few-shot anomaly detection reference selection 2026 normal memory|发现2608.22082 contamination work；从arXiv取v1全文，核对同bank容量与未完整heldout边界|
|S07|2510.13643 robustness/calibration lead|landing当前v2 2026-08-08；读取全文后修正旧线索为PS+FP adversarial defense；没有使用旧聊天结论|
|S08|PatchCore CVPR2022 official paper/supp|CVF正文与supp成功；读取coreset、aggregation、remaining errors，与候选C2/C3重叠|
|S09|OpenReview buC4E91xZE / arXiv2310.18961v8|OpenReview403验证页，不绕过；arXiv v8下载两次超时，最后标准HTTP Range续传成功并经pdftotext解析。与v12比较A.1、text token机制，见version_comparison.md|
|S10|本地课程原件定位|在Downloads/course_files_export (3)找到原始6页PDF；哈希与页码见course_source_audit.md|

## 本地获取证据

成功PDF均有SHA256/页数/URL，见 `source_manifest.json`（包括核心会议正文、supp、AC v8/v12以及六篇邻近工作）。无损原件留本地 `papers_downloaded/`，未加入Git。`fetch_manifest.json`本地保留最初失败HTTP记录；后来SPDL和AC v8成功路径由source manifest补齐。
未获得OpenReview camera-ready二进制，不把v8标成与其字节相同；ReMP first-public日期仍待官方时间戳。

## 源码获取与检查

三个官方URL以README/论文交叉核对后只clone，无执行。固定commits见code_manifest。AnomalyCLIP clone附带prompt权重，非额外预训练backbone下载；未加载。没有数据集下载、训练、模型前向或GPU启动。

## 阅读深度

核心模型：方法与实验正文、附录限制/消融、有关图表和源码路径审查；不是只核标题摘要。相关六篇：全文取得，重点精读与候选相关方法/预算/失败节，未对其全部代码作静态审查或独立复现。SPDL新增框架官方代码未找到，复现实验所依赖AA-CLIP和AC URL不能冒充SPDL官方实现。

没有宣称穷尽2026所有论文；未取得全文的近期calibration条目仅保留线索，不为其填“VERIFIED method”。
