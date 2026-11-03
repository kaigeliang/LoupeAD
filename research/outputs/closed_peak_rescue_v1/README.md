# C2PR：双层闭合峰补检小试

用户授权：针对局部缺陷响应与正常热点重叠的问题，提出新方法并小规模验证是否减少FN且不增加正常FP。状态：实现/协议准备，尚未运行。方法是本项目的新候选组合，不宣称全球原创。

## 固定假设与方法

异常小区域可能在中层、深层同位置形成紧凑峰，而长条沟纹／大片正常高响应未必在两层均有闭合峰。假设待验证，正常暗点也可能同样满足；此前正常/异常图分析不证明这项假设。

已有官方深层距离图D和独立中层距离图M不改编码、参考或最近邻。M由保存的独立平均图恢复为2×mean−D。每层在中心外Chebyshev半径2的16格环上取最大值，C_l=max(d_l(center)−max_ring(d_l),0)。候选证据E=sqrt(C_D×C_M)，图像补检分数max(E)。完整grid环且原keep内中心有资格；环本身不要求keep，旧地图非keep已置0，因此这是masked-score闭合峰，不能解释成经过验证的正常上下文。逐witness保留ring_kept/16。

补检门槛固定为该类该参考组20张正常校准图分数的最大值，严格大于才触发。最终=原官方q95报警 OR 补检报警。它保证不撤销原TP，但不保证新正常零误报；cal20只设阈值，不入memory或拟合。原官方dense pixel map保持；新增补检witness另作GT后验定位检查，不把一个响应点伪装成新分割图。

## 预定对照与门槛

| 臂 | 唯一区别 |
|---|---|
| official | 原top1%＋cal20线性q95 |
| c2pr（唯一候选） | 双层同位置闭合峰几何均值的最大值 |
| deep_closed | 单层闭合峰最大值 |
| deep_max | 原深层距离最大值 |
| raw_two_layer | 原两层距离几何均值最大值，不减环带 |
| shifted_closed | 中层闭合图固定半幅循环移位，破坏位置对应 |
| deep_tophat | 深层5×5 white top-hat最大值 |

全部六个补检统计使用同样max20阈值和OR；raw两臂保留全部keep，其他臂排除外2格。tophat是erosion+dilation，实际支持半径4、边界reflect；不是与半径2闭环完全同空间支持。shift也移动mask/边界零值，是破坏性对照，不是纯对齐因果试验。两层共用backbone/参考，不是统计独立投票。

主门：相对官方至少救回1次FN，新增FP=0、新增FN=0，逐类/seed均保留。失败即停止固定配方，不追加半径、阈值、权重或方法扫描。通过只称历史development上的经验性通过，不能声称总体FPR保证。另与全部简单对照比较，若无独有有效救回或不优于简单对照，不把效果归于新机制。报告384次判断及128唯一原图、每组FP/FN、救回/新增身份、2000次按原图保留三seed的描述性bootstrap；不择优重命名对照为候选。

## 来源、先例与限制

- 上轮[逐图分析](../per_image_failure_v1/README.md)支持问题定位，不支持当前公式。当前128图均已暴露，是可证伪开发screen，不是独立确认；40 cal来源固定，未新增正常/异常图，K4参考不变。
- [既有scope §5.2.5](../../../docs/RESEARCH_SCOPE.md#525-局部高响应与已命中小缺陷保护)的环带对比度没有统一方向，多分支支持也不统一指向缺陷。因此闭峰/双层是待检验设计，不能从图册推导有效性。
- 更近的旧`local_contrast_screen_v1`已测试9×9去3×3环的kept median局部对比＋top1%，有负结果；本轮改变为ring MAX严格闭峰、双层同位乘积、normal-max20补检。它是旧局部对比路线下不同算子和读出组合，不是全新范式，旧结论保持。旧科学冻结`949042c`，来源工作树HEAD `5a85e377fbbe95eb1133d3bf09b8d2c39121b219`；协议和README身份写入本轮机器协议。
- 普通white top-hat已有标准定义，见[SciPy官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.white_tophat.html)；我们把它作为强简单对照而非原创模块。多层融合也有既有方法，本轮不作全面原创性检索或论文首创主张。
- 本轮主判据为用户关心的FP/FN；课程Image AUROC主表要求不变。本轮没有新模型、训练或端到端速度实验。

## 冻结与复现

[机器协议](protocol.json)绑定原预测、主分析空间诊断和本轮源码。`scripts/research/closed_peak_rescue.py selftest`做合成行为检查；`predict --protocol <协议> --run <新目录>`只读旧预测，封存504统计；`evaluate`仅在seal之后读标签/原GT面积诊断。CPU预算900秒，zero encoder/NN，旧源码/预测/回执保持。独立复核后归档实际结果，不改报告/Overleaf/提交。
