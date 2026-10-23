# CPU equal-FPR analyzer 独立代码复核

日期：2026-10-23。状态：核心数值逻辑复核通过；未读取或计算真实新指标。

审查源码：`analyze.py`，审查时 SHA256 为 `4fcd0204518b9322ab592389cde516f4c5241906462260f32824bf4c58e66161`。若后续源文件变化，应以最终冻结回执和必要增量复核为准。

## 核验范围

- 静态读取全部分析实现与 `analysis_plan.json`，没有调用 `load_inputs()` 或 `run()`。
- 使用现有本地 `/Users/kaigeliang/course/y3/cv/lab/lab6/.venv/bin/python` 执行独立合成检查，不安装依赖、不使用 GPU、不读取新真实结果。
- 合成正常数分别为 2、7、50、60，异常数为 3、11、100、100；同时覆盖连续分数、重复整数分数、原阈值恰在观测分数上或位于分数之间、bootstrap 零权重与重复权重。
- 4,800 次 fixed-FPR bootstrap 检查：通过显式复制采样图像重新枚举可行阈值，再独立计算 deterministic 最大 Recall 与折叠竖直段后的插值值，和批量 `weighted_roc` 比较。
- 1,200 次 tighten-only bootstrap 检查：显式复制图像，重新计算 baseline FP 预算，调用点估计收紧规则；与批量允许 `threshold>=original` 的顶点枚举最大 TP 比较。
- 总计 **6,000 次独立合成检查通过**，绝对差界 1e-12。原程序自身的自测由主分析另行记录。

## 主要结论

1. **确定性 ROC 与有限样本预算相符。** 原程序保持 tied scores 为整体，最大 TP 下取最小 FP 的 canonical 顶点；strict `>` 的 `nextafter` 阈值能复现该顶点计数。1/2/5/10% 预算在不同正常数量下按整数 FP 限制。
2. **批量 bootstrap ROC 相符。** 左、右端点对重复 FPR 坐标向上折叠，包括因零采样权重额外产生的竖直段；合成显式重复样本计算与批量实现一致。
3. **bootstrap 收紧规则无放宽。** `threshold>=original` 确保候选原本判负的图片不会新增为正。允许顶点中取最大 TP，和负样本边界 `max(original,boundary)` 的点估计 Recall 一致；每次 bootstrap 重新使用同次采样下的 baseline FP 预算。
4. **原图配对正确。** 每个 class 只生成一份、按 normal / anomaly 分层的 ID 权重表；所有 seed、condition、method 共享。实现断言排序后的 IDs 与 labels 相同。分层固定了每轮正常与异常数量，分母使用原数量正确。
5. **normal-only 校准 rank 正确。** n=50、alpha=1/2/5/10% 对应 rank51/50/49/46；rank51 使用 +infinity。5% 从独立 `normal_threshold` 图像重算，并和原参数精确相等；同一阈值固定跨 condition。
6. **原结果保护明确。** 新分析不导入 torch / CUDA；源 score receipt 与各组紧凑产物通过 SHA 链核验，旧 288 operating points 复算后检查，新输出完成后再复核输入 SHA。是否实际全部通过应以新运行回执为准。
7. **统计边界合理。** percentile CI 固定 references / calibration，仅重采样原始测试 IDs；它不是完整 few-shot 训练不确定性，也没有多重比较或选择修正。相关限制已在方案声明。

## 说明性修改建议（不阻塞数值运行）

`roc_at` 的插值是**先取每个 FPR 的最高可达 TPR，再连接相邻上端点**。这可解释为两个可达阈值的随机混合期望；它不是 ROC convex hull，但也不应简单称“保留全部原始 ROC 顶点的 ordinary linear interpolation”。后者在某些 FPR 竖直段之前可能连到该段的低端点，结果不同。建议方案和报告使用“相邻可达上端点的线性混合”，明确方法；确定性 ≤cap 结果仍为主结论。

定位图及 Pixel AP 本轮不发生变化；本分析只能说明 image-level threshold tradeoff。类/条件均值、最差 seed、72-cell 负结果应完整交付，不应将诊断阈值替换为部署阈值。

复核结论：没有发现阻止按冻结范围进行 CPU 分析的数值问题。此结论不等于真实效果已通过，也不授权 GPU、阈值部署、候选切换、commit 或 push。
