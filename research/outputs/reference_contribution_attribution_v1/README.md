# Reference Contribution Attribution Audit v1

[Notion 计划](https://app.notion.com/p/4137f2177a278142b237c16775bf4ac8)；用户本轮要求“看看notion的更新开始实现下一步吧”，覆盖实现、只读资产核对和合成测试。计划明确真实 GT 解码、远端归因须另行授权。本版 **IMPLEMENTED_SYNTHETIC_TESTED / REAL_QUALIFICATION_NOT_RUN / ATTRIBUTION_NOT_RUN**，无科学结论。

## 已实现

- [资格、运行及输出](../../../scripts/reference_attribution/run.py)：先验证 attempt02 预测、calibration、image/pixel seal 的固定哈希及链接、459唯一身份、20cal q95、逐图 maps hash/shape、Full/LOO/margin 数学一致性和分数；任一失败即停止。之后逐图使用封存输出，不重新检索或评分。两种阈值的交换事件逐条对照已封存 paired changes。保留正常对照和全部救回/新增FP/丢失TP事件的 JSON casebook（含两投影和来源摘要，不读取RGB）。
- [数学与几何](../../../scripts/reference_attribution/core.py)：官方短边448整数resize、右/下裁整块，面积与 nearest 两种固定投影；zero/partial/majority 的 cell 及 keep 计数、bin 内来源份额与来源内 bin 份额分开。GT外称 non-GT；GT投影是网格覆盖代理，不等于 DINO receptive field 或背景。面积法在缩放后按14×14均值，nearest法在缩放和裁剪后采样至grid；GT在哈希验证后按历史口径 `>0` 二值化。normal不混入异常 non-GT。
- 图像级来源占比、top1% share/entropy、margin分布、LOO Δ、地图稳定性和阈值变化；按类别/错误组汇总、图像级组内重采样与同图 Full→LOO 配对 bootstrap（2000次，seed 20261109），另给相关性与两投影配对差异。top非keep零填充不作来源/热点解释，空样本保留并标null。图像分数区域贡献用 Full/LOO 各自top集合的带符号差分，跨区域可加；不把整区域平均 influence 当作 score 的加法贡献。
- [运行契约模板](execution_contract.template.json)默认关闭；源码、输入、输出和预算绑定，拒绝未明确授权的真实运行。只读查看服务器后，459图maps约12 MiB、可用盘约15 GiB（2026-11-09快照）；拟议上限6线程、1800秒、8 GiB RSS和2 GiB输出，未实测可行性，超限停止、不自动重试。

## 验证与边界

本地 10 项合成测试通过：459条虚构封存链和篡改拒绝、独立合成执行流、未授权门禁、几何/裁剪、单像素面积与nearest区别、空keep/tie、source代数和signed区域分解、bootstrap可复现。执行流测试使用mock资格模块；封存链由单独测试，不能称为真实端到端。独立agent静态复审后修正最近邻口径、异常GT >0、空top、正常对照和指标完整性；未读取历史GT或远端运行归因，未验证实际所有资产的完整性与hash。

拟执行的命令（必须先得到明确的真实分析授权，生成单独绑定的执行契约）：

```bash
python -m scripts.reference_attribution.run --run /data/disk1/home/kgliang033/runs/reference_influence_audit_v1_20261109/attempt02 --output /data/disk1/home/kgliang033/runs/reference_contribution_attribution_v1_20261109/attempt01 --execution-contract /PATH/TO/authorized-contract.json
```

历史开发集的来源属性只作描述性证据；不训练、不改变阈值、不挑选参考、不证明因果或独立泛化。0新模型前向、0训练、0 GPU、0新RGB。项目真实数据、封存产物和冻结脚本不改动。
