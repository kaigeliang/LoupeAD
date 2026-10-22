# P3 第三轮设计证据（D039）

状态：`READ_ONLY_DIAGNOSTIC_COMPLETE / NEW_CANDIDATES_NOT_RUN`。

方案见 [P3_CROSS_MODEL_PLAN.md](../../../docs/P3_CROSS_MODEL_PLAN.md)。这里只重聚合 D035/D037 已冻结预测，未生成新的融合分数、拟合候选阈值、运行 forward、训练或使用 GPU。

## 可复现交叉统计

从仓库根目录执行：

```sh
python3 scripts/course/summarize_p3_crossmodel_opportunity.py
```

可选 `--root /absolute/repo` 和 `--output /tmp/crossmodel_overlap.json`。脚本核对四份来源文件 SHA 与设计基准提交 `4ef7cb34da37211871f37ba8ed2e8b8c851a3934` 的 Git blob，核对 960 图、600 anomaly/360 normal、六类及全部配置原有分数/决策一致性。默认输出已存在且内容一致时只核验，不覆盖不同内容。

[crossmodel_overlap.json](crossmodel_overlap.json) 包含来源/脚本 SHA、逐类 AC-P 与 AD P/B1/B2/B4 交叉统计、旧 GT component 诊断、三个参考 seed 的观察模式。读取这份文件不需要新地图、mask 解码或模型推理。

| AC-P 的已有判断 | AD-P s17 | AD-P s29 | AD-P s43 |
|---|---:|---:|---:|
| AC FN 中 AD 已检出 | 106 | 69 | 89 |
| AC TP 中 AD 漏检 | 34 | 72 | 57 |
| AC TN 中 AD 误报 | 22 | 13 | 20 |
| AC FP 中 AD 判正常 | 11 | 12 | 11 |

这是已暴露开发图上的**描述性互补机会**，不能当成候选的预期净收益。GT 组件只解释旧预测，不得进入 runtime 路由；两个模型命中同一 GT component 不代表预测区域相交。三 seed 观察模式不是新集成算法或独立数据。

## 证据核验与设计边界

- D035/D037 的 6240 对记录、37440 个原有 arm score/decision 逐值一致。
- 四配置原图共 8312 个原始分辨率 GT component 行匹配，2078 个独特组件的几何一致。
- 脚本重跑产生字节完全相同的 JSON；没有使用候选结果选权重、温度或阈值。
- [design_receipt.json](design_receipt.json) 记录计划/脚本/输出、论文来源哈希、D037 的 207 个 artifact 与 18 个 code/document 保护哈希核验，以及本地原报告/写作保护检查。
- 旧计划和回执保持历史原样。本轮新主张只有“值得固定验证的 soft OR 假设”，效果保持 `UNVERIFIED`。当前工作在 `dev`，不改 `main`。

两轮指标均来自冻结文件，方案工程门槛从未舍入基线差值判断。完整的误报/漏检、强对照、数据预算、费用、稳健性和停止条件以方案为准。
