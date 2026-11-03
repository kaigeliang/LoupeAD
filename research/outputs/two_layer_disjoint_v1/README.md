# 简单双层补检：与128图互斥的余集验证

用户明确选择与原128张完全不重叠的剩余样本，并披露历史暴露。**COHORT_DISJOINT_HISTORICALLY_EXPOSED_VALIDATION**：这是固定规则的互斥扩展验证，不是全项目从未暴露的独立confirmation。状态：协议/实现冻结准备，未运行。

## 范围与固定规则

- 取capsules/cashew全部official test减原pilot：capsules28正常＋68异常，cashew18正常＋68异常，合计182唯一query（46正常/136异常），3组参考共546判断。按全部差集选取，不按分数或缺陷大小选图。新旧文件与解码RGB精确hash不得重叠；拍摄来源与近重复独立性未认证。
- 使用原K4参考银行、DINOv2-ViT-S/14、[5,11]层与448几何。原校准20正常/类不改、不新增、不重新拟合；直接继承上轮六组官方q95和双层max20的实际数值。
- 唯一候选是原始双层几何均值补检：s=max sqrt(D×max(2×independent_mean−D,0))。保留旧FP32平均再FP64恢复mid的舍入路径。最终报警=原官方报警 OR s>旧补检阈值。原dense pixel map不变；不重跑失败的C2PR或新增对照扫描。
- 计划186新forward：182query＋4个原cal anchor；后者只验证冻结模型/地图/报警一致性，不进入新样本评价。上限190forward、1800秒、8GiB allocated GPU，零训练。共享调度允许，实际启动读取GPU/进程快照，不声称isolated速度收益。
- [历史暴露审查](exposure_review.json)证明这182图曾进入旧课程基线/失败分析。本轮新分数是在方法选定后一次性计算，但不能据此抹去全项目历史暴露。用户已明确接受此边界。

## 判据与背景热点归因

主要检查减少FN且新增FP=0，逐类/seed及唯一原图均报告。OR不撤销原报警，因此零新增FN是结构性质，不是独立学习成果。按原图联合三seed做2000次分层配对bootstrap；46正常原图的重复seed不能当成138独立正常样本，经验零新增FP不是总体保证。

所有预测先封存，再读GT。每次新增报警均保存原图、GT、原官方地图、补检证据图、**全部超过补检门槛的格子**和argmax位置。分类分两步：

1. 任何触发格与GT投影面积相交，标`GT_GRID_SUPPORTED`；另报最高峰中心是否在native GT内、GT相交格最高分和面积。它是空间支持，不是ViT感受野或因果保证。
2. 若所有触发格都不碰GT，不能自动叫背景。查看所有触发位置后，分别标`BACKGROUND_ONLY`、`OBJECT_NON_GT`、`MIXED_NON_GT`或`AMBIGUOUS_NON_GT`。PCA keep不是产品语义mask；最高峰在背景但另有GT支持时，单列“背景峰＋缺陷支持”，不算纯背景救回。

新增正常FP同样全量列表/可视化。不因发现背景救回而删除样本、修改mask/阈值或新增过滤器。若有新增FP或无救回，固定配方NO_GO；二分类门通过时仍需单列背景及非GT救回，不能将它们全部写作真正定位缺陷。

## 复现与保护

[机器协议](protocol.json)绑定runner/evaluator、父预测/特征/银行、固定阈值与暴露审查。`validate_two_layer_rescue.py prepare`只做名单/RGB/资产hash（不解码GT）；`infer`运行并封存；`evaluate_two_layer_validation.py`在seal之后评价和出图。旧实验、协议、mask、银行、阈值和报告不变。最终补充独立审计、实际成本、正常误报及逐次背景分类；本轮不扩到CoinDefect或AD2，不做提交/Overleaf改动。
