# PR-Net 重叠审查：已确认边界与全文缺口

核查：2026-10-21。作者 Zijian Li, Wenhui Chen, Ze Luo；*PR-Net: Pyramid refinement network for unsupervised industrial defect localization*，Applied Soft Computing 203 Part D，116334；DOI [10.1016/j.asoc.2026.116334](https://doi.org/10.1016/j.asoc.2026.116334)。出版商目录标 November 2026，这是卷期日期，不据此推断首次上线日期；后者未独立确认。

**阅读状态：PARTIAL_PRIMARY_PREVIEW；本地未找到全文后，按用户新指示跳过全文审读。** 全文方法、公式、消融表、补充与源码尚未取得，不能称全文审读完成。本篇不计入22篇已记录的原文审读。

## 已能确认的重叠

出版商公开预览说明：MLAM调整PyramidFlow内部多尺度潜在特征；SRM利用正常残差统计作经验门控；EAR用固定Laplacian细化边界。来源为[出版商预览](https://www.sciencedirect.com/science/article/pii/S1568494626017825)的Introduction、Overall framework与摘要；这里只核验设计描述，未复现实验。

| 证据ID | 与当前候选的关系 | 可以作出的判断 |
|---|---|---|
| PN-P01 | SRM与我们拟议的正常统计选择有直接概念交集 | 不能声称“正常校准改善异常图”是新贡献 |
| PN-P02 | EAR与保护细节/边界的目标重叠 | 不能声称“免训练边界细化”本身新颖，须纳入经典Laplacian强控制 |
| PN-P03 | MLAM修改内部特征，而当前诊断只消费既有maps | 接口依赖存在区别；不代表map-only天然更好或新颖 |

我们当前补齐的是**诊断工具与固定控制**，没有实现自适应插件。新增 `laplacian_fixed` 是传统控制，增益固定0.25、不clip、不做query minmax；不是PR-Net EAR复现，不能用它代替正式PR-Net对比。

## 仍不能确认的细节

- 正常模板、residual定义、统计估计与门控的确切公式；是否存在与我们残差保留结构等价的操作。
- EAR的核、系数、尺度对齐、边界、归一化与截断顺序；哪些超参数依赖验证数据。
- 正常训练量、统计拟合/阈值选择是否分离、完整训练设置和few-shot适用性。
- 组件消融、负结果、方差、计时与显存；是否真的有跨检测器而非仅跨数据集的验证。
- 官方源码、任务权重和补充材料是否在全文中另有入口。有限公开检索未找到，不等于证明不存在。

因此，**宽泛重叠已经确认；精确算法重叠尚未排除，新颖性审查没有通过。** 即使最终不等价，也还需真实诊断证明损害存在、胜过无平滑/固定混合/Laplacian等控制，并在冻结规则后验证迁移。当前不得写“提出首个通用插件”。

## 访问与检索回执

[prnet_access.json](prnet_access.json)记录核查范围：出版商公开检索预览可读；直接页面/摘要入口403；Chrome页面显示ERR_CONNECTION_CLOSED；终端出版商PDF、Elsevier API、Crossref与OpenAlex请求发生TLS EOF。Scholar/OpenAlex查询返回同一DOI，未提供另一个可用PDF；Downloads、papers_downloaded和课程tmp/literature共105份PDF的首页未命中（2份提取失败），不声称搜索了全机器每个文件。没有购买、借用他人认证、绕过访问控制或发信联系作者。

用户回复“你看看有没有保存没有的话就跳过这个”。因此全文精读按新授权跳过，缺口保留；未排除精确重叠，不能因此宣布新颖性通过。CPU接口与合成验证独立完成。
