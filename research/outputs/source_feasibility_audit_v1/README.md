# Source-Level Mechanism Feasibility — Phase 0

状态：**资产文件盘点完成 / 文件字节与历史缓存证据核验完成 / Phase 1 BLOCKED**。用户要求按 Notion 第29节启动 Phase 0，范围限定已有四类正常数据和已封存缓存的非解码盘点、SHA、来源资格；0新图像解码、GT读取、encoder/GPU、训练或检测评分。没有改变原数据用途；表中的 normal query 仍是此前暴露的 historical normal test，不是独立确认。

## 可核验资产

| 类别 | base seed0 参考文件 | seed1/2 替换候选文件 | 正常 calibration 文件 | 历史正常 query 文件 | 参考/替换 grid | 单 source 8视图 patch 数 | 文件级单源替换上限 |
|---|---:|---:|---:|---:|---|---:|---:|
| VisA candle | 4 | 8 | 20 | 100 | 32×35 | 8,960 | 32 |
| VisA pcb1 | 4 | 8 | 20 | 100 | 32×41 | 10,496 | 32 |
| MVTec capsule | 4 | 8 | 20 | 23 | 32×32 | 8,192 | 32 |
| MVTec carpet | 4 | 8 | 20 | 28 | 32×32 | 8,192 | 32 |

上限是 4×8 个文件身份的组合；同一 query 和 source 被反复使用，32 不是独立样本数。每个参考文件8个固定角度，共384 reference视图；80 calibration与251 normal query 各一原始视图，合计 **715 个已有特征视图、379 个正常图像文件身份**。每类源间网格一致，在 manifest 所述 8角数据下 patch count 一致；近重复、物理对象和采集批次未资格化，也未评估足够达到何种统计精度。

当前服务器逐字节 SHA 与冻结清单一致：**715/715 特征 NPZ、379/379 正常图像文件**。第一次本轮将 pcb1 原图错误地套用了 candle 的数据根，124个路径访问失败；随即依据 seed manifest 的正确 pcb1 根重新检查了 pcb1 全部132张正常文件，132/132 匹配。最初124次失败的具体路径保存在 [重复审计回执](duplicate_group_audit.json)，不是特征或数据损坏。检查仅逐字节读取文件、未解码图像/特征；范围仅所列路径，不宣称整个服务器无其他缓存。

379个清单文件的原图 SHA 两两不同，排除该范围内编码字节完全相同；不能排除重编码副本、同一物体多次采集、连续帧或近重复。物理对象ID、采集批次和 scene 均未提供可核验映射，写为 UNKNOWN。原图文件路径、image SHA、每角 key、特征路径/SHA、grid 和历史角色见 [source provenance manifest](source_provenance_manifest.csv)；A4 的预处理 input SHA 在表中逐视图列出，新seed manifest 本身未列该字段，故标记 not_recorded_in_manifest，而非声称缺失原始文件。

## 缓存和身份的实际证据

[feature cache compatibility](feature_cache_compatibility.json)区分当前字节核验与历史证明：A.4 独立历史审计覆盖587份四层数组的 shape、float32、finite 和 L12 逐字节一致；新seed参考256份历史独立审计覆盖 L9/L12，四类各一旧参考资格 L9/L12误差0，新参考没有逐视图独立官方缓存。当前不解码 NPZ、不重跑预处理或 encoder，不能把旧资格冒称本轮逐张数组重检。A4和新增提取合同绑定相同权重 SHA；历史正式 seed scorer 逐图使用 RIA map 中 keep，而非 feature NPZ 中 keep，既往独立核查记录160个 calibration maps 的 keep 与 RIA一致，四类各一 seed0 校准的 L9/L12 map/score 与B2一致。不存在“80张每层均做新旧逐元素重算”的证据。

[role split](role_split_manifest.json)只是历史文件身份候选：seed0 base、seed1/2 replacement candidates、原normal test query和原calibration；路径和SHA互斥不证明 source 层互斥，也不授权角色变更。已盘点的manifest、已记录的服务器路径与论文来源为限定范围，不是扫描全数据集/服务器。MVTec 官方论文将 carpet 视为纹理类、capsule 是对象类并描述不同采集情形；这类类别级描述并不提供上述单图物体/scene分组。[作者论文](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/05_research_teaching/datasets/mvtec_ad.pdf)。

## Phase 1 决策

**BLOCKED，不进入 Phase 1。** 需要可核验的物理对象/scene/采集批次与近重复组；各角色跨组互斥；为每类设定可解释的最小独立来源数及期望精度；并对数据资产和CPU预算做执行前预检。此处 source 数的合格值为 UNKNOWN，并非0，也不能用文件数12冒充；实际估计依赖这些缺失信息。[source_count_feasibility](source_count_feasibility.json)。可进一步检查现有公开作者采集说明、非标签provenance或用户持有的采集记录；不足时如实暂停，不以现有 test 结果选来源、阈值或替代方案。

[独立复核](independent_review.md)覆盖清单逻辑与已记录范围，不代表独立重跑前向或独立执行本轮服务器逐文件哈希。结果是文件/身份资格，不是对方法的 NO-GO 或检测性能结论。
