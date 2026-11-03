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

## 全网格开发筛查：完成，固定方案停止

[冻结协议 v1.1](fullgrid_protocol_v1_1.json)、[执行记录](fullgrid/execution.json)、[原始回执](fullgrid/receipt.json)和[独立审核](fullgrid/independent_audit.json)保留。工程审核通过，科学筛查为 **SCREEN_CRITERIA_NOT_MET**：零空间存在，但本轮“同匹配残差＋固定max融合”未建立检测收益，不继续调参或扩类。这不证明所有零空间方法均无效。

capsules、cashew、macaroni1、pcb1共96张已暴露development query（48正常、48异常），三个参考seed共享这些图像。另有47张不同identity-K4 reference和128张normal fit/cal，共271次新图像前向，0训练、0 GT mask读取。每类原32张cal按路径SHA拆为16 fit（中位数/IQR归一化）与16 cal（每臂最大值阈值，严格大于）；异常标签不用于拟合或选择，全部分数封存后才计算表现。这里只是开发筛查，无独立确认或像素定位结论。

辅助分支覆盖原生全patch网格，使用canonical CPU FAISS的同一DINO匹配，比较null204、random204、rowspace204、完整RGB588和同参考图半网格错位null。各辅助臂共用重新计算的、按路径固定随机种子的原视图PCA前景mask；该mask可能不同于旧TTA缓存。TTA沿用八角度reference bank与四旋转query分数及其既有成本；新辅助臂只用相同K4源图的identity bank。各分数用自己的正常fit归一化，再固定取 `max(z_TTA,z_aux)`，不利用异常结果挑权重。

下表为四类宏平均AUROC/AP、三个seed均值的48张正常FP及48张异常FN：

| 固定臂 | AUROC | AP | FP/48 | FN/48 |
|---|---:|---:|---:|---:|
| 只旋转TTA | 92.36% | 92.40% | 6.67 | 9.33 |
| TTA＋null204 | 90.22% | 91.14% | 3.67 | 12.33 |
| TTA＋random204 | 90.97% | 91.79% | 4.33 | 12.33 |
| TTA＋rowspace204 | 91.26% | 91.94% | 3.67 | 12.67 |
| TTA＋RGB588 | 91.44% | 92.05% | 4.33 | 12.33 |
| TTA＋错位null | 91.90% | 92.07% | 4.00 | 11.67 |
| 仅null204 | 66.96% | 71.89% | 1.00 | 38.00 |

主方案相对只旋转AUROC下降2.14pp、AP下降1.26pp；平均少3个FP、同时多3个FN，总错误仍为16/96。三个seed均无AUROC收益，且排序低于random、rowspace、RGB和错位对照。预先冻结的排序收益路径和实际错误收益路径均未通过。这里统一改用16张阈值cal，因此FP/FN不能直接与旧Luna使用32张cal的表格混比；AUROC不依赖该阈值。

独立审核复算672组保存网格、4704条分数、84组指标、576条错误迁移及96个标签，网格池化/归一化/融合差为0，指标最大差2.22e-16。生产回执中的12组、共384个FAISS/GPU样本pair索引一致，距离差最大4.77e-7；8个旧normal锚点标量差最大2.78e-17；4个预处理parity样本差0。审核范围是保存数组与元数据，不是独立重解码、重跑DINO、PCA、检索或RGB投影；抽样一致也不证明全局无并列近邻。

实际仅在 `kliang-server/kgliang033` 的共享RTX A6000运行，外层总耗时209.49秒（runner 202.20秒），包括CPU检索、投影与压缩，不是每臂推理延迟。Torch峰值分配126,975,488字节；其他进程的常驻510MiB始终保留，结束后自己的GPU内存已释放。原始网格40,772,365字节留在服务器和仓库外本地镜像，[artifact manifest](fullgrid/artifact_manifest.json)绑定SHA256；数据、权重及网格二进制不入Git。

首次版本在模型加载前因checkpoint符号链接两侧路径比较不一致失败，0次模型前向；[原协议](fullgrid_protocol.json)、[失败执行](fullgrid_attempt01/execution.json)与日志原样保留。修复只将比较右侧同样解析符号链接，未改变科学设置；旧源码可从commit `3cee9ef` 的 `scripts/research/screen_patch_nullspace_complement.py`恢复。成功冻结源码SHA256为 `b6255118731259237f9be1d239959ca0300c6bf4cbc2f43ffd0d24fa4366dc2d`。

## 来源与复现

[Liu等，Approximate Nullspace Augmented Finetuning for Robust Vision Transformers](https://arxiv.org/html/2403.10476v2) §3.1–3.2已有patch投影零空间与后续不变性论述；其方法用于近似encoder零空间增强及鲁棒性finetuning。正常残差、纹理互补也已有工作；本候选仍须证明优于相同维数随机投影、行空间、完整RGB和既有强基线。

数学入口为 [audit_patch_nullspace.py](../../../scripts/research/audit_patch_nullspace.py)；读取CPU checkpoint并绑定SHA256，使用 `--self-test` 或 `--checkpoint PATH --expected-sha256 SHA --output NEW_JSON`。正常探针入口为 [probe_patch_nullspace_normals.py](../../../scripts/research/probe_patch_nullspace_normals.py)，准备/代码完成与实际执行分开记录。全网格入口为 [screen_patch_nullspace_complement.py](../../../scripts/research/screen_patch_nullspace_complement.py)，保存结果复算入口为 [audit_patch_nullspace_screen.py](../../../scripts/research/audit_patch_nullspace_screen.py)；各脚本 `--help` 给出输入契约，冻结协议绑定代码和依赖身份。本轮不修改报告、Overleaf、主分支及其他任务记录。
