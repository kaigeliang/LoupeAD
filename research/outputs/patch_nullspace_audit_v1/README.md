# DINO patch 投影盲区核查

本轮由当前聊天的 Terra 子 agent 实现、审查并核对输入身份。研究问题是：当前冻结 DINO 的输入投影丢弃了哪些方向，能否在严格相同参考匹配下提取其中的互补证据。零空间理论已有先例，不主张首创；数学成立不代表真实缺陷受益。

## 已完成的 CPU 数学审计

实际读取现有冻结 checkpoint（SHA256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`），其 patch 卷积权重展平后为 **384×588**，float64 数值秩 **384**，零空间维数 **204**。float32 阈值敏感性分析亦得到有效秩384。

[预冻结协议](protocol.json)、[原始审计](math/math_audit.json)、[判定](math/gate.json)和[执行记录](math/execution.json)均保留。全部预定数学条件通过：投影正交/幂等、W乘零空间近零、float32单patch卷积与同精度展平线性映射一致。归一化零空间泄漏约为 float64 2.06e-16、float32 3.87e-8。

运行仅在 `kliang-server/kgliang033` 的 CPU；自测加真实权重审计共6.59秒，两个CPU线程，0次完整模型前向、0张图像、0次训练。远端独立目录为 `/data/disk1/home/kgliang033/runs/terra_patch_nullspace_cpu_20261027_v1`。本审计只测试预处理后向量的线性映射与单patch卷积，不证明原始图片经过resize/clipping后仍不变，也不证明完整encoder的不变性、真实缺陷检测或亚patch定位。

## 已完成的正常图固定锚点诊断

[正常协议](normal_protocol.json)在真实像素评分前冻结；[合成CLI合同](normal/normal_contract.json)验证非方形图几何、正常白名单及哈希/重复/越界/标签/角色污染拒绝。真实检查读取223张正常图（64 fit、64 cal、48 query、47不同reference），528个既有匹配和816个原图/扰动记录；0次新模型前向、0训练，CPU实际12.43秒。此前32张校准图按路径SHA拆16/16；额外旧normal-fit32张不参与。三个seed共享图像，不能当独立数据。

每臂以自己16张cal的最大值为阈值。下表是48张正常query的固定最高分块越界数，取三个参照seed均值，**不是整图检测误报率**：

| 残差信号 | 原图 | ×1.05亮度 | 一像素xy位移 |
|---|---:|---:|---:|
| null204 | 3.00 | 3.00 | 3.67 |
| 随机204 | 3.67 | 3.67 | 3.67 |
| 行空间204 | 4.00 | 3.67 | 3.67 |
| 完整RGB588 | 4.00 | 3.67 | 4.00 |

[原始摘要](normal/summary.json)、[汇总](normal/aggregate.json)、[独立保存标量审核](normal/independent_audit.json)保留。审核复算816行、144汇总组，最大差2.22e-16；223份图像哈希记录与冻结清单一致，但未独立解码、重投影或重检索。四个预处理parity样本最大差0。

本阶段未见明显正常失稳，也未建立超过随机/RGB的检测优势。选点由原DINO最高距离决定，无法覆盖DINO完全未注意的位置；因此不能由此支持或否定“盲区缺陷补偿”。

## 全网格开发筛查（准备中）

为避免上述选点偏差，下一固定版本将补算47张identity-K4 reference、128张calibration normals、96张已暴露development query，共271次图像编码，0训练，仅kliang-server。辅助分支覆盖全部原生patch，比较null、等维random/rowspace、完整RGB、同参考错位null；配相同normal fit/cal预算，与既有四旋转TTA分数做预定融合。该阶段允许已暴露异常RGB参与冻结后评价，不读GT mask；旧四旋转bank/费用及新辅助mask差异须披露。

当前未运行全网格筛查，无真实缺陷收益结论；CPU数学和正常诊断不等于检测器晋级。不修改旧失败门槛，不依据异常标签选权重、投影或阈值。

## 来源与复现

[Liu等，Approximate Nullspace Augmented Finetuning for Robust Vision Transformers](https://arxiv.org/html/2403.10476v2) §3.1–3.2已有patch投影零空间与后续不变性论述；其方法用于近似encoder零空间增强及鲁棒性finetuning。正常残差、纹理互补也已有工作；本候选仍须证明优于相同维数随机投影、行空间、完整RGB和既有强基线。

数学入口为 [audit_patch_nullspace.py](../../../scripts/research/audit_patch_nullspace.py)；读取CPU checkpoint并绑定SHA256，使用 `--self-test` 或 `--checkpoint PATH --expected-sha256 SHA --output NEW_JSON`。正常探针入口为 [probe_patch_nullspace_normals.py](../../../scripts/research/probe_patch_nullspace_normals.py)，准备/代码完成与实际执行分开记录。本轮不修改报告、Overleaf、主分支及其他任务记录。
