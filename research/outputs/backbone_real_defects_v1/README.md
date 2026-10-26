# DINOv2 / DINOv3 真实缺陷受控对照

本轮回答：相同检测器下，替换 frozen backbone 是否改善实际误报、漏检和小缺陷定位？这是 `OUR_EXPERIMENT`，使用已暴露 development 数据。更好的基础模型本身不是方法创新，也不能替代课程规定的 DINOv2 基线。当前进度、申请状态与 PR 只维护在 [TASKPLAN](../../../TASKPLAN.md)。

本PR归档的是已完成的V2对照及未执行的V3准备代码，**完整双模型比较尚未完成**；合并不构成实验成功或恢复运行。

## 冻结范围

机器协议：[protocol.json](protocol.json)。按现有共同六类顺序取前三类，使用全部既有 test-role 图：candle 200、capsules 160、cashew 150，共510图（210正常、300异常）。不把这批已开发数据称为独立测试。K4、seed17/29/43，每类12张互异 reference；另有100张独立正常校准图/类，零适配图、零训练。正常参照、校准、查询的 ID 和内容哈希分别核验。

固定 common448、八角旋转、原 AnomalyDINO cosine1NN、PCA10 query mask、top1%图像分数、sigma4。原实现的 PCA 符号判断和形态学处理保持原样。主比较为 PCA10；同次特征另算不遮罩的 raw head，仅用于区分特征改善与背景规则变化，不能用来挽救主门槛失败。各模型/头/类/seed用100张正常校准的第96顺序统计量分别固定图像阈值及 map-max 像素阈值，严格 `>` 判定。

模型均为小型 ViT、384维 frozen patches：DINOv2-S/14 对 DINOv3-S/16。后者官方 HF revision 与权重 SHA 已锁定。448输入对应32×32和28×28 patch；top1%分别10和7个 token，K4 bank分别32768和25088个 token。预训练数据、训练预算、registers、RoPE等也不同；这是完整 backbone 替换实验，不是单个架构因素的因果消融。V3使用官方 Facebook HF权重和 Transformers4.56.2，本地读取，不允许匿名镜像替换或自动换更大模型。

小缺陷按原始 GT 的8连通组件定义：原图面积折算到448后≤196；将预测图双线性映回原尺寸测覆盖。联合命中要求图像报警且组件覆盖≥10%。另报448最近邻缩放后消失的组件，保留这些组件的原图评价。标准像素指标仍在448执行，AUPRO限值0.05/0.30，65536bins并核对双倍bins误差≤0.2pp。

推进门槛在新输出前写入协议：主头 macro FPR不增，image recall、PixelAP、AUPRO0.05不降，small joint recall至少+3pp，每类不低于−2pp，至少2/3 seed提高，raw small joint不降。全部通过仅表示值得继续验证。任何失败保留 `NO_GO_FIXED_BACKBONE_REPLACEMENT`，不自动扫模型、分辨率、阈值或遮罩参数。

## 运行与复算

已完成的证据：[CPU preflight](preflight.json)、[输入manifest](manifest.json)、[V2启动回执](launch_dinov2.json)、[V2推理回执](dinov2_receipt.json)、[保存产物CPU复核](dinov2_artifact_audit.json)。源码冻结`2fd880a`，V2共1098forward、181.39秒，其中encoder段30.65秒、1NN段50.52秒；峰值allocated269.29MiB/reserved288MiB。三类各一张查询与历史特征逐元素最大差为0，CPU/GPU cosine最大差7.16e−7；811文件哈希、4860组score/map-max、18组正常阈值复核通过，分数与map-max重算差0。该复核由同一agent以单独公式完成，不是独立人审。这里只完成对照臂，不构成两模型结果或方法有效证据；尚未读GT做本轮指标。

2026-10-27集成时只读核验服务器811份V2文件、receipt及manifest哈希，全部匹配；未见V3目录或推理回执，见[当前资产检查](integration_artifact_check.json)。本次未重算全部map或指标、未加载模型，也不改写原V2验收回执。

[V3环境回执](environment_dinov3.json)只确认隔离依赖和CPU接口；未加载权重、未forward。初次CPU探针误以为library默认register数为4，实际为0；改用明确S16目标配置检查通过。冻结推理代码本就检查实际加载配置为4，未为此修改实验源码。获权后仍须核验官方config与完整加载信息，不把环境准备称为V3模型验收。

入口：[run_backbone_real_defects.py](../../../scripts/research/run_backbone_real_defects.py)。阶段 `prepare` 仅做 CPU身份/解码/角色检查；`infer` 不读取GT内容；`evaluate` 必须先验证两个模型的完整回执与预测哈希才读取GT。每次输出目录不可覆盖、不可自动恢复失败运行。

本轮服务器根目录 `/data/disk1/home/kgliang033/runs/backbone_real_defects_20261026_v1`，其中 `source/` 为冻结源码，`artifacts/` 为 manifest、评分网格和运行回执。资产根 `/data/disk1/home/kgliang033/projects/aiaa3201`；数据为 `data/visa_course/raw`。仅使用kliang-server的A6000，用户明确允许共享占用卡，不操作其他进程。每模型最多1098次forward/1800秒，两模型共2196次/3600秒，零训练；共享时序不能声称isolated效率。源文件/权重/输入变化或数值parity失败立即停止并保留失败回执。

```bash
# 在本轮 source/ 内；全路径避免误用其他工作副本
PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
ASSETS=/data/disk1/home/kgliang033/projects/aiaa3201
RUN=/data/disk1/home/kgliang033/runs/backbone_real_defects_20261026_v1/artifacts
$PY scripts/research/run_backbone_real_defects.py prepare --output "$RUN" --data "$ASSETS/data/visa_course/raw"
$PY scripts/research/run_backbone_real_defects.py infer --model dinov2 --assets "$ASSETS" --output "$RUN" --data "$ASSETS/data/visa_course/raw"
# V3需要已获授权的官方 config.json/model.safetensors 目录和固定Transformers依赖
export PYTHONPATH=/data/disk1/home/kgliang033/runs/backbone_real_defects_20261026_v1/deps
$PY scripts/research/run_backbone_real_defects.py infer --model dinov3 --weights /absolute/path/to/authorized_official_hf_snapshot --assets "$ASSETS" --output "$RUN" --data "$ASSETS/data/visa_course/raw"
$PY scripts/research/run_backbone_real_defects.py evaluate --output "$RUN" --data "$ASSETS/data/visa_course/raw"
$PY scripts/research/verify_backbone_artifacts.py --run "$RUN" --model dinov3
```

V2每类首张查询与历史 common448 特征逐元素比较，另做 GPU cosine 与 NumPy精确计算比较（容差2e−5）；推理后验证权重不变。保留逐seed/class/head分数、正常阈值、逐图FP/FN和原图组件覆盖。本轮按用户明确指令归档V2对照和准备代码，尚无双臂结果可供科学验收；同一agent的测试/公式复核不能冒充独立审查。

本轮验证另运行3项既有正常顺序阈值/像素ranking oracle/零FPR完美定位回归测试，全部通过。已移除本轮一次性测试副本及pytest缓存；保留运行源码、网格、日志和回执。复核器为两臂可复用入口，原有基线/报告/其他worktree未作清理。

来源阅读范围：官方 [DINOv3 model card](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)、[官方实现说明](https://github.com/facebookresearch/dinov3)、HF公开模型metadata（读取2026-10-26）；仅用于模型身份与接口核验，不表示复现论文指标或全文审读。旧 ContextNormal/局部注意力、RHPM/RDR/DPM和其他负结果不在本轮修改范围内。
