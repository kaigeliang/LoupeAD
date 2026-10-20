# <Paper name>

## 0. 阅读状态
- Metadata / main text / supplement / failure figures / code：分别标记 NOT_READ / READ / BLOCKED。
- 作者、题名、venue、首次公开时间、版本日期、访问日期：
- 官方论文、补充材料、代码 URL；所读版本/commit：
- 无法核验内容及原因：

## 1. 任务和信息预算
- Zero/few/full-shot；auxiliary supervision；target-normal/target-anomaly 数据：
- 训练/适配参数；backbone 冻结与否；checkpoint 来源：
- 数据集、类别、reference sampling、分辨率、指标：

## 2. 方法流程
输入 → 表征 → reference/prompt → scoring → refinement → aggregation → threshold。
定位关键公式、模块和代码，不把方法目标当实证结果。

## 3. Motivation / Addressed / Residual
| 项目 | 内容 | Evidence ID | 原文位置 | 适用设置 | 局限/反证 |
|---|---|---|---|---|---|

## 4. 失败案例与消融
- 原图/figure/table 及观察：
- 作者解释与我们的解释分开：
- 在 VisA 的证据？缺陷尺度/类别？是否有相反案例？

## 5. 官方实现核对
- Repo + commit + file:function:lines：
- 已有增强/多尺度/masking/融合/压缩/后处理：
- 可导出的中间张量与潜在干预接口：
- Runtime/weights/licensing/reproducibility blockers：

## 6. 对本项目的意义
- 已解决的问题，不应重复做：
- 值得验证的问题：
- 不应推广到哪些模型/设置：
- 最小反证或诊断：
