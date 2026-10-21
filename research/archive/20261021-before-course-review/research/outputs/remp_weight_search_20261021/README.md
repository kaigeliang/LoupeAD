# ReMP-AD 官方投影权重扩展检索 · 2026-10-21

结论：**在本次有界公开检索中，仍未找到可核验为作者发布、可下载的 trained projection checkpoint。ReMP-AD 整体推理保持 BLOCKED。** 不把检索无结果等同于证明作者从未发布、私下没有或未来不会发布。

本次实际模型下载0、真实encoder forward0、GPU作业0、训练更新0、给作者发消息0。原有OpenAI CLIP backbone不是缺失的投影权重。

## 要找的具体文件

固定官方源码 `d3fbc46adfd91406859b90dece65c221343096c7`，`config/visa.yaml`：target VisA、辅助训练MVTec、`checkpoint_path: ./result/visa/epoch_3.pth`。`test.py`要读取顶层key `trainable_linearlayer`，四层 `Linear(1024,768)` 的权重/偏置。需要的是这一辅助训练后的投影，不是CLIP backbone、其他模型prompt或任意同名epoch文件。

`run_visa.sh`会先执行train.py；本轮未执行。只接受有官方来源链的已训练文件；找到之后再做下载哈希和CPU `weights_only` / strict结构验证，不启动GPU。

## 检索结果与限制

|证据ID|公开入口|实际检查与结果|
|---|---|---|
|RWS01|[官方仓库](https://github.com/cshcma/ReMP-AD)、owner profile、repo列表、完整main tree、branches/tags/releases/issues|owner没有主页地址；只有该公开repo。当前main仍是上述固定commit；没有release/tag/issue，没有发现checkpoint文件或下载入口。|
|RWS02|[Guanglei Yang主页](https://ygjwd12345.github.io/)、[Projects](https://ygjwd12345.github.io/projects/)、[Publications](https://ygjwd12345.github.io/publications/)、[HIT主页](https://homepage.hit.edu.cn/yangguanglei?lang=en)|个人站的Projects仍显示Coming soon，Publications最新栏目为2023。无ReMP-AD下载入口。HIT页可取得基本资料，不能据此声称覆盖其所有未公开成果。|
|RWS03|[Wangmeng Zuo主页](https://homepage.hit.edu.cn/wangmengzuo)、[Debin Zhao主页](https://homepage.hit.edu.cn/zhaodebin?lang=en)、[Yanli Ji主页](https://yan-liji.github.io/)|不仅检查静态壳：按HIT公开渲染脚本读取Zuo/Zhao公开页面正文；正文未检出ReMP-AD或相关下载地址。Ji主页与公开selected publications无目标入口。没有将无关同名学者的主页或模型当成作者资产。|
|RWS04|[Hugging Face models](https://huggingface.co/models?search=ReMP-AD)、[datasets](https://huggingface.co/datasets?search=ReMP-AD)、[Spaces](https://huggingface.co/spaces?search=ReMP-AD)|直接请求公开API，分别检索ReMP-AD / ReMP_AD / ReMPAD / cshcma / Hongchi / ReMP。前三种精确名称变体在三类目录均返回0；cshcma查询也为0，同名公开profile返回404。宽泛词有其他结果，但没有目标名称候选或与官方作者页建立来源链的checkpoint。不能据此排除私有、未索引或完全不同命名的资产。|
|RWS05|[CVF论文页](https://openaccess.thecvf.com/content/ICCV2025/html/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.html)、[正文PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf)、[补充PDF](https://openaccess.thecvf.com/content/ICCV2025/supplemental/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_ICCV_2025_supplemental.pdf)|普通HTTPS获取均成功。正文10页、补充3页，与上轮固定SHA完全相同。全文文本、URL annotations、embedded files均检查；正文唯一文字URL是原GitHub，补充无URL，两个PDF均0附件。论文页只列pdf/supp，没有权重包或额外下载入口。|
|RWS06|[ICCV accepted papers](https://iccv.thecvf.com/Conferences/2025/AcceptedPapers)、作者主页链接的IIL实验室站点|会议列表的ReMP-AD条目没有额外Project Page。作者站链接的 `http://en.iil.ac.cn/default.aspx` 返回HTTP502，同主机HTTPS另报SSL UNEXPECTED_EOF，记为访问阻塞，不当成已读或没有权重。|

未能从已核验入口识别第一作者Hongchi Ma的独立个人主页；官方repo owner的blog为空。不将同名的材料/腐蚀研究者或HF账号默认归为该作者。

另外检查了个人主页明确链接的 `ygjwd12345` / `Yan-LiJI` 公开GitHub repo列表，未出现ReMP命名repo。没有扫描与论文无关的全部模型或下载第三方未经作者核验的checkpoint。

## 论文与补充材料核验

- 正文SHA256：`0e18a938fe560f4b7d28662c3fa8748496518f56b3f0eea9cb1b73d4f8d848c3`。
- 补充SHA256：`bb2b74469fba142744817195699918ef2d0cfdde8883706a61d190b4d9fb097d`。
- `pdftotext -layout`检查全文文字URL；`pdfinfo -url`无URL annotation；`pdfdetach -list`均报告0 embedded files。无附件并不单独证明没有下载地址，因此同时检查文字和论文HTML的链接。
- web工具对CVF有403；标准HTTPS直接访问相同官方公开URL成功，且与既有本地固定字节SHA一致。没有使用镜像替代作者来源或绕过账户权限。

## 回执与下一步

`source_checks.json`：按URL记录时间、HTTP状态、内容SHA、目录结果数、候选链接与GitHub响应；原页面/PDF/宽泛目录响应仅在ignored `cache/`内，不提交第三方全文。

`dynamic_homepage_checks.json`：HIT主页公开正文读取，具体endpoint由公开base.js/getCLOB得出，POST仅用于页面读取，不执行更新操作。

`pdf_link_audit.json`：正文和补充的页数、SHA、文字URL、annotations与附件检查。

`search_log.json`：web检索词、排除的同名/第三方线索与访问限制。`evidence_ledger.csv`区分公开观察、访问阻塞和缺失权重状态；没有算法实验结论。

实际阻塞仍是官方已训练投影文件及其MVTec→VisA来源。获取途径若仍缺失，下一条可行路径是经用户明确授权向作者索取；本轮没有联系作者，也不会为补齐缺口自行训练。GPU推理继续等待新命令。
