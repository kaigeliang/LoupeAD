# 通用改进插件：扩展模型池筛选 · 2026-10-21

**建议从原来三个对象扩展为9个候选方法：5个核心验证对象 +4个有条件扩展。** 核心是现有AnomalyDINO、AnomalyCLIP，新增APRIL-GAN、PatchCore-K、SubspaceAD。ReMP-AD保留审查记录和权重阻塞，不让它成为全部研究的前置条件。两个WinCLIP实现仅代表同一个方法家族，不重复计数。

这是源码/权重入口与实验设计筛选，不是运行完成或新算法有效性结论。新增模型未下载完整权重、未加载、未提取特征、未训练、未进行GPU推理。本轮只缓存选定固定源码与论文材料，查资产元数据/访问状态；GPU仍需用户新命令。

## 为什么扩模型，但不只按数量追求分数

课程原件p2对高分明确建议覆盖VisA全部12类、研究跨类别鲁棒性，强调公平比较、受控消融、失败分析和可视化；没有规定“达到N个模型即高分”。通用插件需要跨方法验证，因此扩模型有意义，但同一CLIP模型换名字/seed不能代替独立方法覆盖。

更强的证据应是：**一个有机制依据、冻结参数的插件，在不同正常建模方式和backbone上测试，保留所有失败/损害结果，同时报告成本和目标数据预算。** 不能只把论文原始分数抄成排行榜，也不能每模型用开发异常重新调一套参数后称即插即用。

## 核心5模型建议（PLANNED，并非5个都已准备）

|对象|新增验证价值|代码/权重实际状态|进入实验前仍需处理|
|---|---|---|---|
|AnomalyDINO|DINOv2特征 + 正常patch最近邻，现有开发对象|既有CPU资产/旋转追踪准备完成|等GPU命令与CUDA真实输出验证|
|AnomalyCLIP|学习文本prompt + 独立global/local路径，现有开发对象|既有官方MVTec-trained prompt/CLIP已CPU加载|等GPU命令；校准32张normal时另记预算|
|APRIL-GAN（MS01）|CLIP多层线性映射 + few-shot检索融合；与纯prompt路径不同|官方固定repo直接含`mvtec_pretrained.pth`，12,597,583字节；Git blob `a057cec6c2ba5996baa0160a51e155908156813f`；匿名HEAD可访问，尚未完整下载/CPU加载|以MVTec-trained文件测VisA；官方few-shot有cohort minmax，保留原值并单列固定校准轨；参考采样用冻结IDs时披露变体|
|PatchCore-K（MS02）|ImageNet CNN（建议WideResNet50）+局部特征/coreset，检验是否只对DINO/CLIP生效|作者官方repo与公开pretrained backbone路径可见；无需另找辅助异常训练的AD头|官方runner仅内置MVTec loader，需接VisA；只用同K正常图的few-shot版本明确叫PatchCore-K，不冒充论文全训练集设置；CPU环境兼容性/权重SHA待准备|
|SubspaceAD（MS03）|正常子空间PCA重建残差；检验插件是否依赖最近邻bank|CVPR2026官方代码；不需要额外AD训练头，官方DINOv2-registers-G backbone公开非gated|原版672px、30参考增强/图、DINOv2-G；HF权重约4.55GB，不能按现有S/14成本估计。PCA拟合是正常数据统计适配，记K/增强/耗时；现在未拟合。若先用S/14，只能叫controlled variant，层索引也必须重新预注册|

APRIL-GAN与PatchCore是较快增加异质性的候选；SubspaceAD增加较新的非检索模型检验，但原版资源较重。三者先完成后续CPU资产/接口准备才算可运行；本轮未执行这些准备步骤。

## 有条件扩展4模型

|对象|价值|为何当前不计入已就绪核心|
|---|---|---|
|AdaptCLIP（MS04）|AAAI2026；视觉/文本/prompt-query三个adapter，多分支和正常参考残差，适合作为较新强对照|作者repo链接的HF确有MVTec-trained 7,520,074字节checkpoint、LFS SHA可见；但是`gated=auto`，对固定revision文件匿名HEAD返回401 `GatedRepo`。需要合法账户访问，不能把“页面可见”写成“权重可下载”。未接受条款/绕过限制/自行训练|
|WinCLIP/WinCLIP+（MS05）|窗口级CLIP特征与正常参考匹配，无辅助AD训练头；可补不经prompt训练的CLIP路线|已核对Anomalib维护实现和AnomalyCLIP作者复现；二者都不能称WinCLIP原论文作者官方实现。应选一个固定实现并标注来源。Anomalib默认ViT-B-16-plus-240 / laion400m_e31，不复用当前OpenAI ViT-L权重冒充相同backbone|
|MuSc（MS06）|无辅助AD训练，利用未标注图像间mutual scoring和RsCIN；检验cohort依赖边界|原生依赖同一测试集合/图像池，和独立query few-shot不是相同信息预算。若纳入，单列transductive/批量测试轨并冻结cohort；不能读未开放confirmation充当normal reference|
|AA-CLIP（MS07）|CVPR2025异常感知文本/图像adapter；适合检验较新CLIP适配模型|已核对官方repo/README/测试加载器：需要text/image adapter checkpoint；本轮没有找到可直接取用的官方训练后文件。README的Drive链接分别是数据与附录，不是权重。相关issues存在索取权重请求，不能拿请求者评论当作者发布|

ReMP-AD仍为`BLOCKED_MISSING_TRAINED_PROJECTION`，不计入已可执行模型数。PromptAD（CVPR2024）需要目标正常样本上的prompt训练，不符合当前不自行训练边界，因此未作为当前优先对象；不能和WACV2024同名PromptAD混淆。

## 插件的验证设计建议

1. **开发方法与迁移方法分开**：先用已准备的AD/AC定位共同问题；确定插件与超参数后冻结，在APRIL-GAN/PatchCore-K/SubspaceAD上测试。静态看过接口不等于使用过迁移模型的结果；一旦根据这些结果改插件，该轮就不再是未参与开发的方法迁移验证，要另设确认。
2. **同一个插件，而非每模型一套算法**：各模型仅适配数据格式、几何和已有score方向。可共享的最小接口先定义为native map、pre/post map、global/image score及几何；features/reference信息是可选能力。如果插件实际必须访问bank，就不能直接声称对原生zero-shot AC通用，额外加入K normal应另命名/记预算。
3. **原版与插件成对比较**：同模型同权重、同图、同K/seed、同分辨率与官方阶段顺序；只切换插件。正式共同几何/算力控制轨另列。不能用DINOv2-G 672对S/14 448的差异支持插件收益。
4. **先小后全**：后续受限推理仍复用96开发query/既有校准与参考清单；本轮不扩大数据读取。机制成立后再考虑正式12类、1/2/4/8-shot、至少3 reference seeds、正常-only校准及独立确认，均需后续计划/算力授权。
5. **报告完整迁移分布**：逐模型/逐类的AUROC、AP、pixel AP/AUPRO、正常FPR/异常FNR、tiny组件与参考seed方差；报告无改善/负收益、运行时间/显存/额外前向。一个方法多个seed不是多个模型。
6. **强简单基线与退出条件**：no-rotation、max/top1%、关闭平滑、固定融合、normal-only尺度校准应作为对照。若它们已经解释收益，不包装成通用新插件。跨五方法实验仍只是有边界的迁移证据，不是对所有模型的普遍证明。

## 接入与已有工作重叠

本轮不预设改法。AdaptCLIP已经具有global/local视觉适配、学习文本和对齐参考残差/上下文融合；“加adapter”“融合CLIP与正常reference”不是自动的新意。SubspaceAD已有多层平均、PCA、增强、top1%聚合；PatchCore已有局部聚合与coreset；WinCLIP已有窗口/多尺度聚合；APRIL已有线性映射与检索/文本融合。未来创新必须是诊断支持的具体机制，并与这些已有模块区分。

不把AdaptCLIP标题中的“universal”当我们跨baseline插件通用性的同义词：前者主要指跨目标域零/少样本泛化；本项目要额外检验同一插件能否跨不同检测方法接入。

## 证据与完成边界

- `source_screening.json`：8个代码仓库（对应7个新增方法家族/候选），固定commit、license、README SHA、资产路径；全是静态筛选，不是运行验证。
- `code_sources.json`：本轮实际检查的固定源码文件及SHA/URL；原源码只缓存在ignored cache，不随本仓重发。
- `paper_sources.json`：新取SubspaceAD会议版、AdaptCLIP会议版和APRIL原论文；全文文件已取得，本轮按方法/监督/实验设置定向阅读，**不是三篇全部失败机制/补充材料审查完成**。SubspaceAD会议版与arXiv/README数字不完全一致，因此本轮不抄数字拼榜。
- `adaptclip_hf_metadata.json`/`adaptclip_access_probe.json`：官方来源链明确，但访问gated；文件存在、可访问、CPU严格加载和实际推理是四种不同状态。
- `subspace_backbone_metadata.json`：官方非gated backbone元数据；`aprilgan_access_probe.json`：固定官方checkpoint匿名HEAD。
- `candidates.json`、`evidence_ledger.csv`：逐模型推荐及其证据边界；`search_log.json`：检索范围、评分要求与不执行边界。

未实现新增模型adapter、未运行真实模型、未训练、未启动/排队GPU；旧已准备模型的资产/门禁不改变。下一步建议先准备APRIL-GAN与PatchCore-K，再准备SubspaceAD原版或明确命名的资源受控变体。AdaptCLIP访问条件解决后可成为第6个核心对象，而不是现在虚报已具备。
