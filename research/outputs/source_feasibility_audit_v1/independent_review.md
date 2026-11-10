# Phase 0 独立只读复核

结果：**元数据与角色计数一致；物理来源资格 BLOCKED**。独立 reviewer 对新生成的五项回执和 A4/seed 原冻结 manifest 逐行复核：

- 715个 view key 唯一，逐条 dataset/class/image/angle/grid、feature path、feature SHA 与原 image SHA 一致；包括128 base reference、256 replacement candidate、80 calibration、251 historical normal query。
- 每个参考文件恰有0至315度八个角；四类每个文件角色互斥，grid相同，单来源替换路径组合数4×8=32；重复 query/source 的 bank 不是独立样本。
- 379个不同 image 文件 SHA 分组无重复；251正常 query 文件集合与历史 B2 封存中 normal 标签集合一致。该结果仅用于核对已有 normal 角色，没有访问新增 GT。
- 本次独立复核没有独立 SSH 重哈希715特征或379原图，没有解码、评分、前向、训练或 GPU；没有验证物理对象、scene、采集批次或近重复。因此不能把本报告扩写为物理独立或 Phase 1 授权。

该审阅是另一 agent 的只读结果记录；没有单独保留复核脚本或服务器原始复核运行日志。
