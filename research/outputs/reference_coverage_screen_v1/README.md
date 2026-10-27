# 跨参考一致性筛选与反向覆盖筛查

**状态：FROZEN / NOT_RUN。** 动机来自少量已曝光漏检中出现内缘缺口；仅靠查询patch到参考库的最近邻可能不能表达“正常特征缺席”。这是待证伪假设，不是对病例原因的结论。

| 最近工作/控制 | 已有内容与本轮差别 |
|---|---|
| [AnomalyDINO](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf) | 对查询patch找最近正常参考；本轮的反向距离从参考patch到查询集合。双向距离是标准集合匹配，不声称本身新颖。 |
| [UniVAD](https://github.com/FantasticGNU/UniVAD) | 官方方法已结合组件聚类、组件内匹配和图关系；本轮不使用组件标注/SAM/图，而测试跨参考近邻一致性来筛选“常见参考token”。尚未穷尽查重，不声称新颖性成立。 |
| [FOCT](https://openreview.net/pdf?id=Uu8wjUFvkZ) | 官方索引内容描述前景感知和在线条件传输；本轮为固定参考的直接检索，无查询流在线更新。尚未完整核验FOCT全文和实现。 |
| 无筛选反向、等数量随机筛选 | 相同参考和查询，后者直接检验一致性筛选而非仅减少token数的作用；原K4和四视角TTA作为强基线。 |

[协议](protocol.json)冻结四类、K4/3种子、32正常校准和96个已曝光开发查询。每个参考只用0°编码及自身PCA保留token，按其余三个参考中最近距离选前半；将所选参考token反向匹配到当前查询PCA保留token，四组各top1%后取中位数。参考PCA mask不保证语义前景；未对齐和多样性可能令反向距离产生误报。[运行器](../../../scripts/p1/run_reference_coverage_screen.py)固定271编码、零训练和48次FAISS检查。预检会读取48个开发GT mask字节进行哈希，但不解码或用于评分；仅分数封存后读取已有开发标签。无确认数据参与。

反向参考得分没有经过验证的查询坐标映射，故本轮仅图像级；不声称pixel AP、小缺陷定位或独立确认。固定门槛通过也只支持进一步开发对照与查重，不证明新技术贡献。
