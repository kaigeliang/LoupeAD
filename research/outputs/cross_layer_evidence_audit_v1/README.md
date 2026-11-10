# Cross-Layer Evidence Audit v1 — Stage A

[Notion 计划](https://app.notion.com/p/4137f2177a27811ea1a3f1b8274b8080)。用户要求查看最新计划并开始实现；本轮完成只读资产盘点、资格门和多层 tap 的合成测试。状态 **ASSET_INVENTORY_COMPLETE / EXTRACTOR_NOT_QUALIFIED / NO_NEW_FORWARD**。这不是逐层表征或模型效果实验。

目标为四类 K4 seed0：128个参考旋转视图（16个原文件×8）、80张正常 calibration 和379张历史 test，共587个不同 view。实际逐一核对目标 L12 NPZ 的 SHA、dtype、内容有限性、记录的输入hash和shape；独立地按原始尺寸、短边448和右下裁剪验证全部grid。目标清单和 contract 的 SHA 绑定 RIA 封存；权重、AnomalyDINO wrapper、DINOv2 transformer 字节与历史冻结值一致。RGB的原图 SHA 是历史期望值，本轮未重读原图，input SHA 是缓存与清单一致，不是重新执行预处理。

| 数据/角色 | candle | pcb1 | capsule | carpet |
| --- | ---: | ---: | ---: | ---: |
| 参考旋转视图 | 32 | 32 | 32 | 32 |
| calibration | 20 | 20 | 20 | 20 |
| test | 132 | 132 | 55 | 60 |

已检查的587个目标缓存只有 `features/grid/input_sha256`，没有 L3/L6/L9；[待资格确认清单](stagea_attempt02/missing_layer_assets.csv)有1761个 layer-view 条目。若未发现可资格复用的其他缓存，单次 forward 同时读取四层，目标清单需最多587个 view forward，不是1761次。另做 smoke 或重试若不复用其结果，会额外增加次数。按现有实际网格、384维float32计算，保存3个新增层的原始tensor payload为 3,095,396,352 bytes（2.883 GiB），不包含元数据、压缩与临时副本；L12若另行保存还需额外空间。

历史 crosslayer 文件仅31个 pcb1 图像 ID 重合（1cal、30test、0参考视图），仅 L6/L12 且存前已逐行L2；现存文件/身份及grid核查通过，L12与当前final行L2后最大误差 8.94e-8。这并不证明未L2中层tensor可按本计划直接复用，也不排除其他未搜索目录有合格缓存。历史归因或检测结果不能当作本次跨层互补实验。

## 实现与验证

- [资产检查器](../../../scripts/cross_layer_audit/inspect_assets.py)与[完整manifest](stagea_attempt02/layer_asset_manifest.json)：按固定身份逐文件检查；第一次只读attempt01保留，补上RIA绑定与独立尺寸门后使用attempt02。
- [tap原语](../../../scripts/cross_layer_audit/taps.py)：L3/L6/L9/L12 对应零基 `[2,5,8,11]`。官方 `get_intermediate_layers(..., norm=True)` 使用模型输出 LayerNorm 并排除 CLS/register；后续1NN前的逐行L2是另一步。无明确调用授权时拒绝，检查eval、冻结参数、ViT-S结构、14步长、无register、网格和float32，置于 `torch.inference_mode()`。
- 七项合成测试通过，覆盖零基索引、矩形网格、未授权拒绝、训练态/寄存器拒绝、显式L12容差、尺寸与封存篡改。独立只读复核见 [independent_review.json](independent_review.json)，未独立复跑模型或远端全部缓存。
- 既有459图 Full-K4 cache score/parity 回执最大误差0，是历史缓存评分资格，不是本轮新提取的逐元素L12对齐。当前 [extractor_qualification.json](stagea_attempt02/extractor_qualification.json) 明确 NOT_QUALIFIED；真实模型 forward、逐元素容差和性能均未验证。

本轮0 encoder forward、0 GPU、0训练、0新增RGB/GT解码。四类首张正常cal的[smoke候选](smoke_proposal.json)仅供制定方案，真实提取执行器、预先冻结的 L12 容差及GPU预算尚未完成，时间/显存无法在没有实际测量时给出。Stage B/C、完整提取与研究结论均 NOT RUN；历史test不得用于挑层或融合权重。
