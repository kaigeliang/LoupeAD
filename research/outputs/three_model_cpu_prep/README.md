# 三模型共同诊断 · CPU 准备（2026-10-21）

目标：研究能接入 AnomalyDINO、AnomalyCLIP、ReMP-AD 的通用改进插件。**共享机制、插件设计及效果尚未验证，没有实现新检测算法。** 本轮仅资产/代码/接口准备；真实图像与文本 encoder forward、GPU 推理、训练均为 0。

旧 C1 主方向 / C2 备选的串行执行顺序已被用户新授权覆盖；原有论文证据保留。现在三个模型纳入共同的逐阶段诊断；AnomalyDINO 旋转检查是模型特有分支，不作为通用性的证据。

## 当前准备状态

|模型|数据|权重与 CPU 加载|代码 / 接口|剩余条件|
|---|---|---|---|---|
|AnomalyDINO|原 P1 冻结清单|DINOv2-S/14 已严格加载|原 P1 追踪器 + 统一导出桥接|新 GPU 命令、CUDA 环境与真实输出接入验证|
|AnomalyCLIP|同一批 query / 校准图|OpenAI CLIP + 官方 MVTec-trained prompt 已严格加载|global、native、prepost、post 评分导出与受锁定 encoder 接线|新 GPU 命令、CUDA 环境与真实输出接入验证|
|ReMP-AD|同一批 query / 校准 / reference IDs|OpenAI CLIP 严格加载；**trained linear projection 未找到**|检索来源、CTB/GPR、VPK/LPK、region、融合路径的合成检查与接线|官方训练后投影权重 + 新 GPU 命令与 CUDA 验证|

`weights_receipt.json`、`data_receipt.json`、`asset_manifest.json`、`preparation_receipt.json` 是准备证据，不能当 VisA 实验结果。CUDA 兼容性和真实特征的一致性尚未验证。

## 官方权重来源与阻塞

两个新增模型共用 OpenAI ViT-L/14@336px backbone，下载 934,088,680 字节：

- [官方 CLIP 文件](https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt)，SHA256 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`，与两个固定官方实现中的 URL 哈希一致。TorchScript 只读取 state，不执行 graph。
- AnomalyCLIP prompt：[固定官方文件](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/checkpoints/9_12_4_multiscale_visa/epoch_15.pth)。[train.sh](https://github.com/zqhang/AnomalyCLIP/blob/3911738c0867544f545a076ad78f3f11d9ecbfdf/train.sh) 明确将 `_visa` 目录对应到 `--dataset mvtec`；不因目录名含 visa 就选成 VisA 辅助训练。checkpoint 使用 `weights_only=True`，prompt 所有 keys 严格匹配；固定 prefix/suffix buffers 与 CLIP token weights 比对一致。来源仍依赖官方脚本，未独立重建作者训练样本历史。
- ReMP-AD：[官方仓库](https://github.com/cshcma/ReMP-AD)、README、main 完整 tree、branches、tags、releases、全部 issues 已检查。当前一个 main 分支，没有 release/tag/issue；检查范围内没有 `.pth/.pt/.ckpt/.safetensors` 或 checkpoint 下载链接。官方 config 要求 `./result/visa/epoch_3.pth`，包含 `trainable_linearlayer`，是 MVTec 辅助训练后用于 VisA 的投影。搜索记录保留在 `official_source_search.json`；未找到不等于证明作者任何渠道都没有。

**ReMP-AD 整体模型保持 BLOCKED**：不运行 `run_visa.sh`（会先训练），不自行训练、不用随机投影替代、不借用 AnomalyCLIP prompt 冒充它的权重，也不自动发消息联系作者。期待文件路径只是接口约定，不代表文件存在。

## 共同数据与信息预算

复用 P1 manifest SHA `669199226a7def345f3f43b8a0b1e15b1240a9262c31bf59c143d6b17b324b88`：pcb1 / macaroni1 / capsules / cashew，每类 12 normal +12 anomaly，共 96 开发 query；每类 32 独立正常校准，共 128；K1/4，seeds17/29/43，嵌套无放回参考，跨 seed 共47张参考原图。

未新增图片或解包范围；271张既有图片只做 CPU preprocessing。2066张 confirmation 仍只保留元数据，没有访问图片/解码 mask。`data/visa_three_model/` 用相对 symlink 复用原文件，`meta.json` 只列96开发图，`calibration_meta.json` 另列校准，reference 精确 IDs 单列。没有全 train pool，也没有允许官方 ReMP 有放回 sampler 使用的 train key。

AnomalyCLIP official scoring 消费 0 张目标 reference；AD/ReMP 使用同一 K 图。32 正常校准是另一个预算轨；不把三者都称相同监督或严格总预算 K-shot。有标签开发图永不回到独立确认集。AnomalyCLIP / ReMP 都有辅助异常监督，不能叫整个系统 training-free。

## 联合诊断计划（尚未推理）

1. **逐模型原生路径**：同一 sample ID，保留 official geometry/weights/scoring。AD 小边448保比例裁14倍数；AC/ReMP 518方形。不能把不同 token 数叫等算力。当前统一的是样本与记录接口，不是静默改成同一预处理。未来等几何/等成本轨需单独配置，不能污染原生基线。
2. **逐阶段导出与同图定位**：原生分数 → 空间处理/融合 → 最终整图路径。开发 GT 只在 scorer 导出后按 sample ID 接入；连通域在原图保持同一 ID，再按各模型真实变换计算 cell occupancy。不能把 DINO 裁剪图直接拉伸到 CLIP 方形，也不能用类别 AUROC 差证明同图信号丢失。
3. **简单基线离线检查**：native max、top1%、pre/post max、固定 global/local 融合；阈值/尺度仅用独立正常校准。AC/AD 的 Gaussian 不参与 official image score，不能把关闭 Gaussian 后 image score 改变称正确复现。ReMP 官方无同样 Gaussian；先插值 logits 再 softmax，保留原顺序。
4. **模型特有分支**：AD A0/A1 旋转与 match 来源；AC global/local 分歧；ReMP CTB/GPR reference 贡献、region 前后与多分支融合。ReMP 对同 query 需要两次图像编码，不能复用一条不同 attention 的 feature 冒充另一条。
5. **通用性判据**：先在至少两模型找到同图、同阶段、受控干预支持的机制，再讨论公共接口上的插件；最终必须在三者上测试收益、正常 FP 损害、效率与接入预算，第三模型无收益也须披露。仅共享 FN/小缺陷表象不够。若 max/top1%/no-rotation 等已足够，记录简单基线或 no-go，不虚构插件创新。

ReMP official image score 含每类 query cohort 的 map-max minmax，再与 global 各0.5融合。接口先导出 global / raw map-max；整类收齐后才能计算 official，记录 cohort IDs/hash。常数 cohort 原代码除0，接口显式报 undefined，不伪造复现值。normal-only 固定尺度作为单独 controlled baseline，不能替换后仍叫 official。对同一图更换 cohort 的敏感性可从缓存分数离线审查。

## 接口与验证

`research/diagnostics/interface.py`：统一 `DiagnosticRecord`，保留 model、sample_id、geometry、official/辅助 image scores、逐阶段 maps、可选来源与 metadata；JSON + 无 pickle 的 NPZ 导出。无 reference 的 AC 不伪造 match 来源。

`adapters.py`：只接收已经编码的 tensors，调用固定官方 score 函数；`extractors.py` 提供未来真实编码接线，默认 context 锁定，限次数与 wallclock，不提供自动执行入口。未来还需在指定 CUDA 环境验证 dtype、attention 与数值一致性。ReMP task 权重缺失时真实路径拒绝运行。

CPU 检查覆盖：AC 官方 score/map 对齐与 sigma 不影响 global；ReMP ICTR 在 K1/2/4 下对齐、NN 来源/CTB/GPR、完整合成融合路径、cohort 依赖及常数拒绝；官方 dataset IDs/图像预处理一致；跨模型导出、GT 隔离、无 torch 的 preflight、encoder 闸门。合成测试中的随机 projection 只作用于合成 features，未用于真实图像或检测结论。

加载入口 `loaders.py` 只读取本地CPU权重；AC加载后冻结全部参数并配置官方DAPM。ReMP加载器在没有已核验task SHA时直接拒绝，不因同名文件出现就接受随机权重。

额外注意：AC 官方 Dataset.obj_list 硬编码12类，当前4类诊断使用 manifest 类别清单，不能直接使用原 test.py 的12类指标循环。当前投影结构检查不替代 ReMP 已训练权重。完整 pixel AP/AUPRO 报表仍需在正式评估前接入，不能仅凭 stage panels 声称定位提升。

依赖在原本机 `.venv` 内补齐，版本锁 `research/diagnostics/requirements-macos-arm64.lock.txt`；未改官方源码。CPU 导入遇到 `thop` 缺失已按需补齐；ReMP 有绝对 `open_clip` 导入，使用固定本地包名，拒绝外部同名包碰撞。未安装 horovod 或构建训练环境。Linux CUDA 依赖输入单列，尚未安装/验证。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/diagnostics/preflight.py --preflight
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/diagnostics/validate_cpu.py
```

实际验证：新增接口17项、P1回归16项分别通过；设置 OMP/BLAS 单线程后，同进程33项也通过。最初无该线程限制的合并进程发生原生segfault，`combined_process_failure.log`保留；具体底层原因未证明。默认验证入口采用分进程、受限线程设置；未来模型进程也应隔离，通过JSON/NPZ对齐结果，避免依赖进程内混用。此CPU配置不能替代真实CUDA验证。

GPU 推理继续等用户新命令。当前没有 GPU runner 自动启动、作业排队、真实特征缓存、检测指标或插件效果。
