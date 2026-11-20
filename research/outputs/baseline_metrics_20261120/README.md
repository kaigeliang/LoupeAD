# 基线及同协议比较结果快照

从本机 `outputs/hicrop_global_local_20261120` 复制已完成的汇总、逐类/seed 指标、单元结果和原验证回执；SHA256.json 标识本次快照，不是独立重跑。未上传模型权重、数据、逐图预测或特征缓存。

- `gate/metrics`：课程参考的 GATE-AD 与 HiCrop 对照。
- `anomalydino/metrics`：AnomalyDINO 与 HiCrop 比较。
- `flow/visa`、`flow/mvtec`：使用 Flownomaly 参考和评价协议的比较；结果表包含我们的预测，不将其全部称为作者模型原始结果。
- `public/`、`public_mvtec/`：VerdictAD 公开参考或作者评估协议下的比较，其中包含作者已发布判断输出与我们的模型结果；不是独立重新推理的作者完整模型。

来源实验持续进行；本目录是复制时点的已验证指标，不自动包含后续结果。具体 shot、seed、数据身份、不同协议及限制以每组表格和 verified.json 为准。完整协议和早期基线结果见 `../month_20261120/strong_baselines_20261118/` 与 `../month_20261120/hicrop_global_local_20261120/`。
