# Cross-Layer Independent Confirmation v1：设计与资格准备

状态：**DRAFT / 仅协议设计与只读元数据资格准备 / 没有新测试评价**。用户要求查看 Notion 更新并开始下一步；[第20.4节](https://app.notion.com/p/4137f2177a27811ea1a3f1b8274b8080)要求单独立项、保持既有 B3 负结果，并在新的独立数据上先冻结 L9 对 L12、相同图像读出、独立校准角色和评估门槛。这里的[机器可读草案](protocol.draft.json)是可复核提案，**不是已冻结实验协议，也不是确认集或 GPU 执行授权**。

## 已核实的候选边界

- VisA 12 类与经典 MVTec AD 15 类此前已用于项目评价；改变 K4 reference seed 后仍是相同测试图，只能衡量 reference 选择敏感性，不增加独立样本。[VisA 历史执行](../course_p1p2_visa12_v1/README.md)；[MVTec 历史执行](../course_p1p2_mvtec_ad_v1/README.md)。
- MPDD 六类、458 test（176 正常、282 异常）此前已完成项目预测及 GT 评价；旧 exposure audit 的“此前未识别”是该次运行之前、有限检索范围内的历史结论，不再代表现状。[最终回执](../modern_confirmation_v1/mpdd_execution_status.json)；[结果](../modern_confirmation_v1/README.md)。MPDD 不能充当本项目未曝光确认集。
- **MVTec AD 2 仅为优先资格候选**。当前任务记录仅指向接入准备，项目曝光、完整性、分组与资格仍待核查。[任务记录](../../../TASKPLAN.md)。本次对服务器四个明确路径作存在性检查均未命中；独立审阅另作有限范围项目/运行目录名称检索无命中。两者都不是全服务器穷尽搜索，也不能证明数据不存在或测试未曝光。
- [作者数据页](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)说明共有八个场景、normal-only train/validation；公开测试部分有标签，私有部分只能在官方服务器评价，并采用 CC BY-NC-SA 4.0。此处候选仅为 TESTpub；不访问私有标签、不提交 benchmark。[作者论文第3节](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/company/research/datasets/MVTecAD2_arXiv_preprint_2503.21622v1.pdf)指出同一场景可在不同光照下采集；这些视图不能当作独立样本或随机拆至不同角色。若不能可靠解析原始 scene/acquisition group，则资格停止，不能以文件名或像素数冒充独立性。

## 拟议协议：仅在资格和授权后实施

预先保留全部八个官方类别，不根据结果挑类别。使用相同 DINOv2 ViT-S/14、A.4 权重与预处理身份；固定 L9 和 L12 两臂，不做融合或训练。先按可靠来源信息把 train normal 划为物理 source/重复组，每组仅取规范化 POSIX 相对路径字典序最小的一张作为代表；将这些代表排序后前20组、每组1张用于 calibration，剩余组以 `SHA256(UTF-8 JSON [seed,dataset,category,group_id])` 排序，JSON 使用 `ensure_ascii=false` 和紧凑分隔符，哈希相同时以 group_id 排序，前4个不同组作为 K4，每源8个固定旋转。每类不足24个合格且彼此独立的组则停止。两个层共享 reference、calibration、test 和 query keep mask，并各自以同一20张正常 calibration 算线性 q95；calibration 必须与 reference/test 来源及近重复组不重叠。

两臂均逐行 L2、同类别全 reference patch 的跨位置精确 1NN、half-squared L2、同 native-grid top-1% image score；L12官方 score/map parity 是前置门。keep mask、灰度图输入处理、原图/resize/crop几何、哈希和来源需用正常图独立资格化；缺少 scene 分组、数据不足、无法复现读出或任何身份冲突立即停止，不按测试 GT 选择 fallback。完整正常分数、阈值、test 分数/地图和身份 SHA 先封存，再读取本轮 GT；先前 B1–B3 的结果暴露持续披露。

主分析拟用 seed 0；seed 1/2 是预指定参考身份敏感性，同一测试场景的多个 seed 不是独立样本。用可信、与标签无关的 provenance 先识别同一物理场景及其状态的重复光照视图；每个场景仅保留规范化相对路径字典序最小的 TESTpub 视图，选择在任何预测/GT前固定。封存后检查同组已有标签一致；若一组出现正常与异常的混合标签或物理状态无法区分，停止并修正资格，不按标签重选视图。每场景只有一个代表、一份标签、每层一个分数和报警。资格处理人员应尽量对标签及可能泄漏标签的路径盲化并固定选择；字典序可能偏向某种光照，因此结论仅覆盖所选视图。无法凭非标签 provenance 验证 scene/物理状态时停止，不把视图数当独立场景数。

拟议推进门（尚未冻结）：

1. 八类全体在任何结果前固定，均报告；只对 post-seal 标签计数达到 **正常≥20 且异常≥20 个独立场景**的类别计算逐类比例门。资格仅由固定的类别和标签分母定义，不使用 L12 FN 数或 L9 结果筛类。少于3个合格类别、总体缺少某一标签、总体 L12 FN 为零，或组身份/标签冲突时为 `INCONCLUSIVE` 或 `STOP`，不能 PASS。
2. 合格类别中至少 `ceil(2 × 合格类别数 / 3)` 类的净 FN 改善（救回原 FN 减去丢失原 TP）为正；合格类别合计净改善至少3个异常场景。某类原 FN 为零时不可能贡献正救回，但不得删除该类。
3. **所有类别**合计的新增正常 FP 不超过移除数；每个正常独立场景≥20的类别，无论异常数量多少，L9 相对 L12 的 FPR 增量不超过 **+5个百分点**；每个异常独立场景≥20的类别，无论正常数量多少，recall 下降不超过 **10个百分点**。其余类别完整报告并纳入总体 FP 约束。
4. 报告每类及总计的原 FN 救回、原 TP 丢失、新增/移除正常 FP、image AUROC/AP、Recall/FPR；均值为类等权，计数为场景总数。按类别和二值标签分层，以 scene 为单位对两层成对 bootstrap 2,000次、seed `20261109`；CI 为不确定性描述，空标签层明确不可计算。
5. 像素 AUROC/AP 和 AUPRO@0.30 为次要结果：native map 用固定线性插值至原图并 Gaussian sigma=4，对原 GT 连续评分，逐类及类别等权 macro；不设二值 pixel 阈值，不可事后替代图像主门。区域/patch/不同光照或同图不同 seed 不当独立样本。

上述数值是本次提出的可审查候选，并非声称已有统计功效或独立验证；数据量不满足时不放宽门槛追求 PASS。原 B3 的 equal-fusion 负结果、Stage D 新架构门和原回执不受本设计覆盖。

## 本次已做与后续资格

已读取项目历史回执及官方数据说明，完成候选角色边界的桌面核查；独立 reviewer 复核暴露和设计，指出并促成上述 scene 单位、无 outcome 筛类、分组抽样和权限修正。本次未访问候选数据目录或候选 test 元数据/哈希。没有下载 AD 2，没有打开其测试图片或 mask，没有新的 encoder forward、GPU、训练、检测评分或官方提交。

目前缺少已资格化的数据根目录、八类完整文件/场景清单、物理来源和项目曝光核验，故无法准确填出 forward 数、存储与运行预算；旧 587 次和旧 GPU 耗时不能套用。先完成合法来源/使用许可、有限范围暴露搜索；候选确认 test 元数据/哈希访问也须取得相应授权，再进行非解码元数据和 scene/重复组审计，列出精确角色及哈希；仅在这些条件齐备后制定明确的 encoder/CPU 执行合同、真实资源预检及人工授权边界。若无可核验的新独立数据，保留 `DRAFT` 或降级为外部开发验证，不称未暴露确认。
