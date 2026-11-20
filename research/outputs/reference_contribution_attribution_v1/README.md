# Reference Contribution Attribution Audit v1

[Notion 计划](https://app.notion.com/p/4137f2177a278142b237c16775bf4ac8)；用户先要求实现，随后明确授权封存核验和历史 GT CPU 归因。当前 **COMPLETE / 独立算术复核通过 / 未达继续调查门**；下文记录实现阶段及本次结果。

## 已实现

- [资格、运行及输出](../../../scripts/reference_attribution/run.py)：先验证 attempt02 预测、calibration、image/pixel seal 的固定哈希及链接、459唯一身份、20cal q95、逐图 maps hash/shape、Full/LOO/margin 数学一致性和分数；任一失败即停止。之后逐图使用封存输出，不重新检索或评分。两种阈值的交换事件逐条对照已封存 paired changes。保留正常对照和全部救回/新增FP/丢失TP事件的 JSON casebook（含两投影和来源摘要，不读取RGB）。
- [数学与几何](../../../scripts/reference_attribution/core.py)：官方短边448整数resize、右/下裁整块，面积与 nearest 两种固定投影；zero/partial/majority 的 cell 及 keep 计数、bin 内来源份额与来源内 bin 份额分开。GT外称 non-GT；GT投影是网格覆盖代理，不等于 DINO receptive field 或背景。面积法在缩放后按14×14均值，nearest法在缩放和裁剪后采样至grid；GT在哈希验证后按历史口径 `>0` 二值化。normal不混入异常 non-GT。
- 图像级来源占比、top1% share/entropy、margin分布、LOO Δ、地图稳定性和阈值变化；按类别/错误组汇总、图像级组内重采样与同图 Full→LOO 配对 bootstrap（2000次，seed 20261109），另给相关性与两投影配对差异。top非keep零填充不作来源/热点解释，空样本保留并标null。图像分数区域贡献用 Full/LOO 各自top集合的带符号差分，跨区域可加；不把整区域平均 influence 当作 score 的加法贡献。
- [运行契约模板](execution_contract.template.json)默认关闭；源码、输入、输出和预算绑定，拒绝未明确授权的真实运行。只读查看服务器后，459图maps约12 MiB、可用盘约15 GiB（2026-11-09快照）；拟议上限6线程、1800秒、8 GiB RSS和2 GiB输出，未实测可行性，超限停止、不自动重试。

## 验证与边界

实现阶段本地 10 项合成测试通过：459条虚构封存链和篡改拒绝、独立合成执行流、未授权门禁、几何/裁剪、单像素面积与nearest区别、空keep/tie、source代数和signed区域分解、bootstrap可复现。执行流测试使用mock资格模块；封存链由单独测试，不能称为真实端到端。独立agent静态复审后修正最近邻口径、异常GT >0、空top、正常对照和指标完整性；上述为实施前状态；实际授权后的封存核验、GT归因与局限见下方attempt01。

本次获授权后执行的命令（绑定独立执行契约）：

```bash
python -m scripts.reference_attribution.run --run /data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02 --output /data/disk1/home/kgliang033/runs/reference_contribution_attribution_v1_20261109/attempt01 --execution-contract research/outputs/reference_contribution_attribution_v1/execution_contract.attempt01.json
```

历史开发集的来源属性只作描述性证据；不训练、不改变阈值、不挑选参考、不证明因果或独立泛化。0新模型前向、0训练、0 GPU、0新RGB。项目真实数据、封存产物和冻结脚本不改动。

## attempt01：结果与判断

用户明确授权封存核验及历史 GT CPU 归因；见[执行契约](execution_contract.attempt01.json)。运行69.13秒，459图（80cal、379test），128异常mask逐个hash并解码，251正常单列；0新encoder、GPU、训练或RGB。先核 RIA 四类来源、20cal阈值、所有预测和地图封存，再访问GT；逐项输出及 SHA 见[运行回执](attempt01/source_attribution_audit.json)。复核原有3032配对记录，生成164条来源×阈值案例记录，涉及86张不同图像，全部保存在[casebook](attempt01/source_attribution_casebook/all_exchange_cases.json)。

**判断：未达到预声明的继续调查门；没有独立证据支持超出已知 margin / winner 关系的额外来源机制。** 不是证明差异完全由这些变量解释，也不是缺陷因果结论。三个有FN的类别均表现出 TP 热点与GT重叠比例高于 FN；但两种固定投影的绝对比例差异很大、FN只有6/8/4张，且没有充分排除原分数、阈值和margin等解释。nearest是二值采样，partial组天然为空，不能将不同投影partial组作直接对照。

下表是每张异常图 Full-K4 top1% 格中与GT有任何重叠的比例，再在组内对图像等权平均。area 与 nearest 是不同网格代理，绝对值不是精确定位或 receptive-field 占比；见[逐组汇总](top_overlap_summary.json)。

| 类别 | TP / FN 图数 | area TP / FN | nearest TP / FN |
|---|---:|---:|---:|
| candle | 26 / 6 | 42.66% / 24.24% | 10.84% / 9.09% |
| pcb1 | 24 / 8 | 39.74% / 25.96% | 11.86% / 4.81% |
| capsule | 28 / 4 | 56.43% / 35.00% | 21.79% / 17.50% |
| carpet | 32 / 0 | 98.13% / — | 72.50% / — |

FP相对TN的 top1%最大source share 均值差分别为 candle +0.024、pcb1 +0.019、capsule +0.041、carpet +0.047；图像级分组bootstrap 95%区间均包含0，且在历史开发集上不可称统计确认。来源share与删除后Δscore的 Spearman 按类来源为0.56–0.94，本身符合硬minimum的数学耦合。面积majority bin 内 candle/pcb1 的有效单图格数中位数只有2；单格会机械地产生100%来源集中度，不应过度解释。详细[图像组](attempt01/source_attribution_error_groups.csv)、[bootstrap](attempt01/bootstrap.json)、[相关](attempt01/correlations.json)、[逐图网格](attempt01/source_attribution_patch_summary.csv)、[投影敏感性](attempt01/projection_sensitivity.csv)和[正常对照](attempt01/normal_control.csv)均保留。

[独立只读复核](independent_review.json)：9个输出hash及输入与契约seal一致，164条case与原paired表完全匹配、无遗漏或重复；3072异常投影行、1004正常对照行，全部379张test的top有效。此复核未独立重跑GT投影。历史test、单seed、GT格投影、类别内source身份与小FN样本限制保留；不后选参考、不引出新门控算法。
