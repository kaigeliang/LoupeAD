# 简单双层补检：与128图互斥的余集验证

用户明确选择与原128张完全不重叠的剩余样本，并披露历史暴露。**COHORT_DISJOINT_HISTORICALLY_EXPOSED_VALIDATION**：这是固定规则的互斥扩展验证，不是全项目从未暴露的独立confirmation。状态：**COMPLETE_VERIFIED / PASS_BINARY_COUNTS_ONLY**，独立数值审计和8/8变化图AI目视检查完成。

## 实测结果与边界

固定双层补检在本余集达到“减少漏检、观察到零新增正常误报”的二分类目标；不是全面定位成功或未见数据泛化证明。官方列是本轮复现的AnomalyDINO受控实现，并非论文表格分数。保持原阈值、不按结果筛图。

| 判断范围 | 官方FN | 补检FN | 官方FP | 补检FP | 救回 |
|---|---:|---:|---:|---:|---:|
| capsules：68异常/28正常 ×3参考 | 23 | 23 | 4 | 4 | 0 |
| cashew：68异常/18正常 ×3参考 | 79 | 71 | 3 | 3 | 8 |
| 合计：408异常/138正常判断 | 102 | 94 | 7 | 7 | 8 |

召回率75.00%→76.96%（+1.96pp），正常FPR均5.07%；减少原漏检的7.84%。8次救回涉及6张异常原图（009、044、050、060、076、088，均cashew）；capsules没有收益。至少一组参考下漏检的原图44→42；另外4张虽在部分参考下救回，其他参考下仍漏检。三组参考不等于独立样本扩增。按类别/标签分层、原图三seed联合2000次bootstrap，召回增益95%区间[+0.49,+3.92]pp，条件于当前固定参考和校准；不能抵消历史开发暴露。新增FP的经验bootstrap为[0,0]，不是总体误报风险上界。

**正常图全部评价**：46张正常原图，138次参考条件判断，新增FP=0；原有7次FP涉及5张，全部保持。明细：capsules Normal/363(s2)、423(s2)、518(s1,s2)；cashew Normal/213(s2)、367(s0,s2)。新增正常FP列表为空，没有漏掉或移除这些正常图。

**空间支持与背景热点分开报告**：

| cashew异常图 / seed | 触发格 / GT相交格 | 最高峰native中心在GT | 实际可支持的解释 |
|---|---|---|---|
| 009 / 0,1,2 | 每次1/1 | 否 | 格子与缺陷相交且跨产品右边界；峰邻近边界，不硬判背景 |
| 044 / 0 | 1/0 | 否 | **背景峰／边界热点救回**：唯一触发格跨产品左上边缘，峰落外侧纹理背景；真正GT在另一处，无触发支持 |
| 050 / 2 | 1/1 | 否 | 产品表面、GT相邻格；仅格子相交支持 |
| 060 / 2 | 2/2 | 是 | 产品表面缺陷处有触发支持 |
| 076 / 2 | 1/1 | 否 | 产品表面、GT相邻格；仅格子相交支持 |
| 088 / 0 | 1/1 | 是 | 产品表面缺陷处有触发支持 |

共7次/5张具GT格子支持；其中仅2次最高峰native中心位于GT。1次/1张无GT支持，单列为`MIXED_NON_GT`（背景峰、跨产品边界的格子），不宣称严格纯背景格，也不计作成功定位缺陷。严格`BACKGROUND_ONLY`为0次；“背景峰＋另有GT支持”为0次。这里的目视分类是AI逐张复核8张卡片，不是正式人工标注，也不证明神经网络响应的因果来源。050(s2)仅超阈值约0.000149、076(s2)约0.000498，不能据本次结果宣称阈值鲁棒。

本轮足以保留该简单规则作为有小幅检出收益的候选/对照；尚不足作为原创方法成立的证据，也不能称已解决背景热点或普遍减少漏检。原dense pixel map未改变，没有新增分割质量收益主张。本轮不继续调参或追加测试选择。

证据入口：[全部546判断](results/evaluation/per_image.csv)、[逐组计数与区间](results/evaluation/summary.json)、[8次变化图与位置筛选](review/index.html)、[空间归因表](review/attribution.csv)、[AI实际目视记录](visual_review.json)。冻结评价回执的`COMPLETE_PENDING_VISUAL_CLASSIFICATION`原值保留，后续视觉完成状态由独立review回执补充。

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

[机器协议](protocol.json)绑定runner/evaluator、父预测/特征/银行、固定阈值与暴露审查。`validate_two_layer_rescue.py prepare`只做名单/RGB/资产hash（不解码GT）；`infer`运行并封存；`evaluate_two_layer_validation.py`在seal之后评价和出图。旧实验、协议、mask、银行、阈值和报告不变。独立审计和视觉回执另列如下；本轮不扩到CoinDefect或AD2，不做提交/Overleaf改动。

运行冻结commit为`125a0a2d0fb41abfb4fe571de97a0d2350b29068`；该版本README为启动前说明，后续结果只更新本入口，冻结源码/协议保持原字节。[启动前复核](pre_review.json)保留当时文件身份。独立任务[PR #42](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/42)依赖#41，增量基准`74da346`，不代表已合并。

服务器运行目录为`/data/disk1/home/kgliang033/runs/two_layer_disjoint_v1_20261103`；完整feature、预测grid与anchor grid留在该目录，Git仅交付紧凑证据与诊断图。使用父实验绑定的Python/模型资产环境，在全新的运行目录执行：

```bash
python source/validate_two_layer_rescue.py prepare --protocol protocol.json --run results
python source/validate_two_layer_rescue.py infer --protocol protocol.json --run results
# 仅在prediction_seal.json成功生成后：
python source/evaluate_two_layer_validation.py --protocol protocol.json --run results
python audit_source/audit_two_layer_validation.py --protocol protocol.json --run results --output audit --seconds 900
```

实际完整变化图须先目视复核，按`visual_review.json`接口记录判据与卡片哈希，才运行本地展示脚本；不能用自动GT交集伪造视觉复核：

```bash
python scripts/research/render_two_layer_review.py \
  --root research/outputs/two_layer_disjoint_v1 \
  --output research/outputs/two_layer_disjoint_v1/review
```

## 运行与验证

- [预测seal](results/prediction_seal.json)：186次forward（182新query＋4旧cal anchor）、GT解码0、训练更新0；所有546预测封存后才解码136个异常GT。没有新增校准/阈值拟合。
- [旧图一致性](results/parity.json)：4原图×3参考共12组，特征和两层地图最大误差均0，报警一致。旧阈值文件SHA保持`4e421d683d7aa06ed197c46e067e21799294e264048a808d53242cd0c9712ad0`。
- 推理全流程1309.15秒（21.82分钟，CPU精确FAISS占主要耗时）；A6000，PyTorch峰值allocated 129,336,320 bytes（123.34MiB）。这是共享调度下整批运行记录，非isolated latency基准，也不表明候选更快。结束后GPU快照1MiB/0%，本任务GPU进程已退出。见[运行日志](logs/inference.log)与[结束快照](logs/gpu_after.csv)。
- [CPU回归日志](logs/cpu_checks.log)：141通过、7个GPU相关跳过；runner自测5项，初版独立审计器自测50项。GitHub初版CPU检查[run 41612175885](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/actions/runs/41612175885)通过。实际独立审计与修正版自测另按下方回执披露。
- [视觉回执](visual_review.json)：实际逐张查看全部8张变化卡片，覆盖6原图/9触发格；其后[展示回执](review/receipt.json)核对全部卡片哈希和覆盖，HTML八个链接均可解析。无新增正常FP，因此该变化卡片集合内没有正常图；全部46正常的分数/判定保留在546行CSV。

- [独立审计通过回执](audit_corrected/receipt.json)：33,397项检查、6,712项数值比较，68.51秒；分数/阈值/统计差0。384个预先指定token-layer FP64全银行距离最大误差4.486e−7（门2e−5）；723,072格GT正支持判断零flip。与producer不同实现的native面积积分，单格最大差9.50e−8。
- [首轮审计失败](audit/failure.json)与[诊断](audit/area_diagnostic.json)完整保留：初版错误地将单格1e−6的面积容差用于多格面积总和，cashew095三个seed最大累计差1.156e−6。修正仅在审计器按参与GT支持的格数传播误差，同时新增全部保存面积的严格cv2重放及逐格独立GT正支持核验；所有阈值/分数/距离门和科学结果不改。修正版自测55项通过。原审计源码可从`9b01fe5`恢复；两次审计的源码快照和日志因绑定失败/通过回执保留，不是待清理调试副本。
- [收尾回执](completion_receipt.json)绑定原协议、冻结源代码、所有紧凑产物和检查日志。移除本任务多余的根目录cohort副本（与`results/cohort.json`逐字节相同）及已保存的`/tmp` CPU日志；没有移除失败证据。旧BNM/C2PR结果与报告相对父提交保持零diff。完整新预测/特征留在原服务器run路径，不将大缓存加入Git。
