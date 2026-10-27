# DINO patch 投影盲区核查

本轮由当前聊天的 Terra 子 agent 实现、审查并核对输入身份。研究问题是：当前冻结 DINO 的输入投影丢弃了哪些方向，能否在严格相同参考匹配下提取其中的互补证据。零空间理论已有先例，不主张首创；数学成立不代表真实缺陷受益。

## 已完成的 CPU 数学审计

实际读取现有冻结 checkpoint（SHA256 `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`），其 patch 卷积权重展平后为 **384×588**，float64 数值秩 **384**，零空间维数 **204**。float32 阈值敏感性分析亦得到有效秩384。

[预冻结协议](protocol.json)、[原始审计](math/math_audit.json)、[判定](math/gate.json)和[执行记录](math/execution.json)均保留。全部预定数学条件通过：投影正交/幂等、W乘零空间近零、float32单patch卷积与同精度展平线性映射一致。归一化零空间泄漏约为 float64 2.06e-16、float32 3.87e-8。

运行仅在 `kliang-server/kgliang033` 的 CPU；自测加真实权重审计共6.59秒，两个CPU线程，0次完整模型前向、0张图像、0次训练。远端独立目录为 `/data/disk1/home/kgliang033/runs/terra_patch_nullspace_cpu_20261027_v1`。本审计只测试预处理后向量的线性映射与单patch卷积，不证明原始图片经过resize/clipping后仍不变，也不证明完整encoder的不变性、真实缺陷检测或亚patch定位。

## 下一阶段与公平性

正常图固定最高分块的CPU探针正在冻结前准备。优先复用既有identity-K4最近邻索引，仅在正常路径白名单中读取对应像素；旧32张校准正常图按路径SHA排序拆16张fit、16张阈值校准，另12张正常query留作诊断，三个seed共享图像。额外原normal-fit32张不参与，历史数据仅为development。

比较204维null、等维随机、等维行空间以及完整RGB残差；相同匹配、归一化与正常阈值预算。温和亮度和一像素平移只检查固定参照的分数敏感性，不测重新检索或整图误报。源文件身份、几何、预处理和合同自测须通过后才运行。当前没有真实缺陷改善结果，不自动扩大到GPU矩阵。

## 来源与复现

[Liu等，Approximate Nullspace Augmented Finetuning for Robust Vision Transformers](https://arxiv.org/html/2403.10476v2) §3.1–3.2已有patch投影零空间与后续不变性论述；其方法用于近似encoder零空间增强及鲁棒性finetuning。正常残差、纹理互补也已有工作；本候选仍须证明优于相同维数随机投影、行空间、完整RGB和既有强基线。

数学入口为 [audit_patch_nullspace.py](../../../scripts/research/audit_patch_nullspace.py)；读取CPU checkpoint并绑定SHA256，使用 `--self-test` 或 `--checkpoint PATH --expected-sha256 SHA --output NEW_JSON`。正常探针入口为 [probe_patch_nullspace_normals.py](../../../scripts/research/probe_patch_nullspace_normals.py)，准备/代码完成与实际执行分开记录。本轮不修改报告、Overleaf、主分支及其他任务记录。
