# VisA12 强基线复评

2026-11-18 14:05 CST：顺序为 DictAS → FoundAD → GATE-AD → CMAD；只在资源许可且不终止现有作业时启动。固定 K=4 后 K=1/2/8、seed0/1/2、现有参考/校准/测试身份。产生 heatmap 的方法需共同 448 GT/指标及逐图分数、逐类逐种子结果；自带额外训练信息和 image score 口径须披露。VisA 测试已被开发使用，不是独立确认。不得将未运行或外文论文结果标成项目复评。

## DictAS — CPU 官方入口烟测已通过，GPU 正式队列等待

作者 [代码与权重说明](https://github.com/xiaozhen228/DictAS) commit `6d417b07240f230b85b62d209497319dd5a84472`；VisA 目标用作者的 MVTec 辅助训练模型 `train_mvtec.pth`（SHA256 `6ece22e1fc22b6e953f8e614eb79e728644991c3642c4ada7d585fd590491b18`），OpenAI ViT-L/14-336 权重 SHA256 `3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02`。两者存在服务器。原始 CPU 烟测失败：作者模型把一个 attention 张量硬编码到 CUDA；日志 `dictas_smoke.log`。在隔离源码副本中仅将该张量改为 `x.device` 后，candle K4 seed0 第一张正常图、冻结四张参考，用作者 `test()` 主循环和无标签测试 dataset 驱动的对照通过，raw 336 map 与文本分数最大误差 0；不是全测试集等价。

kliang-server `cv_dictas_gpu_20261118` 和 `cv_dictas_eval_20261118` 已建立**等待队列**，不是正式推理已启动：先等既有四格 K8 生产封存，再执行原作者 CUDA 前向 smoke、CPU/GPU 误差检查（2e-5）及 K4→K1→K2→K8 预测；评测器按 K 独立等待所有类完整封存。失败即终止并保留日志；需检查而非假定 GPU 路径通过。[协议](dictas/PROTOCOL.md)、[原 GPU 运行器](dictas/run_gpu.py)、[CPU 兼容烟测](dictas/run_cpu.py)、[公共评价器](dictas/evaluate.py)。服务端位置 `~/projects/related_baselines_setup_20261117/strong_baselines_20261118/`，对应 `dictas_gpu_pipeline.log`、`dictas_eval.log`；量化评估尚未开始。

## FoundAD — 官方训练依赖待准备

[作者仓库](https://github.com/ymxlzgy/FoundAD)，commit `89ca4dc3709ae517b47eba880a615cb032bcd7aa`。作者提供 VisA 1/2/4-shot 已训练 projector，但其目标域参考身份未核实；不能作为相同清单模型使用。计划各 seed 使用 12 类各 K 个参考联合训练，不是每类独立训练，K4 每个 seed 合计 48 张目标正常图。作者要求 DINOv3 权重及使用权，需检查现有访问与依赖；尚未启动训练、尚无结果。

## GATE-AD — 官方配置待准备

[作者仓库](https://github.com/gthpapadopoulos/GATE-AD)，commit `c57de8189a39eb013b1dabc578b4c997f8babe36`。作者 VisA 配置 DINOv3-B/16、512、末 8 层均值、每类别 2000 epochs、top1% image score；需要 DINOv3 权重及 torch-geometric。目标域参考身份应通过专用 split CSV 精确固定。尚未启动训练、尚无结果。

## CMAD — 官方代码已获取，权重待核验

[作者仓库](https://github.com/Kerio99/CMAD)，commit `c2b8fe7e060a642a247beaec24f1582c54d02cdf`。需找到排除 RGB 目标模态的权重并核实作者模型训练模态及下载可用性。尚未启动、尚无结果。

## CLIP-FSAC IJCAI 2024 — 作者指向的代码需谨慎

[原论文](https://www.ijcai.org/proceedings/2024/0203.pdf)是双阶段图文 adapter 和合成异常的分类方法；不等于后续 CLIP-FSAC++。论文作者个人网页列出的原版“Code”实际链接到 `Jay-zzcoder/clip-fsac-pp`，即 ++ 仓库，当前未证实其中包含 IJCAI 2024 的原版训练实现，不将其当原版复评。需继续核查源码和作者公开仓库；目前仅可保留论文分类数字、标明不同参考身份及训练。

2026-11-18 14:22 CST：DictAS 原代码 CUDA smoke 通过；与已通过作者 test 循环对照的 CPU 设备兼容版同图比较，map 最大差 6.91e-6、文本分数差 7.75e-7，均低于 2e-5。**K4 正式生产已启动**，candle、capsules 已完成，cashew 进行中；GPU pipeline `cv_dictas_gpu_20261118`，评测等待器 `cv_dictas_eval_20261118`。权重/源码校验通过；截至该时刻没有完整 K4 指标。上述“等待队列”是 14:05 的旧快照。

DINOv3 官方模型为 gated；当前本机缓存账号对 `facebook/dinov3-vitb16-pretrain-lvd1689m` 的受控文件 HEAD 返回 403。TAI 机器的认证令牌存在，但直连 Hugging Face 时 SSL EOF，无法据此断言该账号是否获权。两个服务器当前未发现本地 DINOv3-B 目标权重，未以替代骨干冒充官方设置；FoundAD 与 GATE-AD 仍在准备和访问核验，未启动。CMAD 作者 `test_few.sh` 要求 `prototype_list.pt`，代码对 RGB 目标仅选择深度源模态的 prototype；仓库未附该文件，文档也没有直接权重下载入口，目前没有可核验的预训练模型。CLIP-FSAC 原版作者网页“Code”链接指向的是 `clip-fsac-pp`，不构成原版实现存在的证据。

2026-11-18 14:36 CST：DictAS K4 的 12×3 配置已封存并完成统一 448 指标评价，文件状态仍为 `COMPLETE_SELF_CHECK_REQUIRED`，36 单元双 bins 最大差 4.59e-5、0 个超 0.001。Pixel AP **39.33 ± 1.03%**、Pixel AUROC **98.71 ± 0.01%**、AUPRO@.30 **91.16 ± 0.27%**；图像 AUROC **91.48 ± 1.31%** 使用作者将整类测试图的文本概率和地图峰值分别 min-max 后 0.2/0.8 融合，是 transductive 口径，不等同普通逐图部署。模型使用 MVTec 辅助训练权重、OpenAI CLIP-L 336，并非与 HiFusion 同架构。

同 36 个类别/seed 身份，DictAS − 无额外 fit HiFusion Pixel AP 为 **−8.49 pp**；每类先平均三个 seed 后、重采 12 类的 10,000 次配对 bootstrap 95% 区间 **[−12.14, −4.89] pp**，12 类中 1 类差值为正。这是条件于现有测试集与参考的描述性区间，未代表外部泛化。两方均用相同 448 GT 和双 bins 方法，DictAS 分数固定范围 [0,1.0001]、HiFusion 使用 [0,2.0001]，数值仍有分箱近似；HiFusion 对照读取四格评价中的原始全容量 Hi，图像 score 与旧结果逐值核验。逐类/seed [配对表](dictas/k4_paired_hifusion.csv)、[原始指标](dictas/k4_results.json)。DictAS K1 正在生产，K2/8 按原队列继续；K4 的每张原始 336 热图、文本分数和评价后平滑 map-max 保存在服务器该方法目录，不因后续实验覆盖。

补充权重核验：通过本机网络分别使用 Mac 本地及 TAI 缓存凭据对 Meta 官方 Hugging Face DINOv3-B 模型文件发出认证 HEAD，均返回 403；不推断原因是申请未提交、待审核、被拒或令牌范围不足。FoundAD/GATE-AD 原作者 DINOv3 配置仍缺有效权重。已生成 12 个 K×seed 的 [同参考视图脚本](foundad/prepare_views.py)，FoundAD K4 每 seed 联合训练的 48 张目标正常参考与各类校准/测试严格排除重叠；服务器 `normal_reference_views/complete.json` 为身份准备完成，**不是训练结果**。

CLIP-FSAC 原版附加核查：作者网页所链接的 `clip-fsac-pp` commit `88694118cf716c0385eb53471ada9ce24c72491f` 中，`train.py` 的 `from adapter import ImageHead, TextHead` 被注释，实际导入 `adapter_plus`，仓库中没有 `adapter.py`。这一证据支持其公开当前运行路径是 ++，不能据此复评 IJCAI 2024 的双阶段原版。原论文作为分类文献参照保留，不编造同参考结果。

FoundAD 作者 [VisA 4-shot 发布包](https://www.campar.in.tum.de/public_datasets/2025_foundad/visa_4shot.zip) 已只读获取并检查，SHA256 `f1d269eb3eaecd42380c6632445de07df9c8ec918491a35f255398c212548bae`；其中仅有 projector 权重与 `params.yaml`，训练数据路径占位，未列出参考图身份，因此不能称与课程参考一致。该 checkpoint 参数记录 `epochs: 4000`，当前仓库默认 `epochs: 2000`；它们是不同的作者发布证据，正式训练前需冻结选用设置并解释差异，不能根据测试成绩选择。DINOv3-B 的获权问题仍独立存在。

CMAD 代码 `get_closest_prototype` 对 RGB 测试显式只选深度模态 prototype；`prototye_aggregate.py` 从辅助数据模型 checkpoint 生成 `prototype_list.pt`，但仓库与公开 releases 均未提供该文件，训练/测试还依赖逐层预提取特征路径，当前未发现作者权重或本地 MVTec3D/Eyecandies。不能用未经训练 prototype 或 RGB 辅助权重冒充官方未见目标模态模型。

2026-11-18 15:08 CST：DictAS K=1、2、4 的预测、统一评价及与原 HiFusion 配对已完成；K=8 预测进行到 pcb1，评价等待完整封存。K1/2/4 的 Pixel AP 分别为 32.18±1.02、35.74±1.76、39.33±1.03%；三者双 bins 复核均无超线。服务器每 K 的 `dictas_kK_metrics/paired_hifusion.csv` 保留 36 个匹配类/seed 的指标及对应配对区间，原始热图及逐图分数在 `dictas_kK/` 下。所有档位仍待独立复核；不是论文作者数字。K8 的 GPU 和评价 tmux 保留运行。

## DictAS 四档完成（2026-11-18 15:33 CST）

全 VisA12 的 144 个 class×seed×K 单元、四档图像与像素评价、逐类种子配对、作者测试归一化逐图分数均完成。每档均完成 36 单元双 bins 检查、没有超过 0.001；仍为自检结果，不等于完整作者路径独立重放。表中百分数是 12 类等权后、seed0/1/2 均值±样本标准差；作者图像 AUROC 使用整类测试无标签 min/max，是 transductive，不能描述成严格单图、无目标测试信息的设置。

| K | Image AUROC（transductive） | Pixel AUROC | Pixel AP | AUPRO@0.30 | Pixel AP：DictAS−HiFusion |
|---:|---:|---:|---:|---:|---:|
| 1 | 86.59±1.07 | 97.99±0.07 | 32.18±1.02 | 88.78±0.43 | −12.09 pp |
| 2 | 88.69±3.14 | 98.36±0.09 | 35.74±1.76 | 89.74±0.96 | −10.29 pp |
| 4 | 91.48±1.31 | 98.71±0.01 | 39.33±1.03 | 91.16±0.27 | −8.49 pp |
| 8 | 92.68±0.35 | 98.87±0.01 | 40.65±0.95 | 91.88±0.28 | −8.34 pp |

预测阶段总 wall time：K1 427 秒、K2 449 秒、K4 800 秒、K8 1,670 秒，按各 K 的所有类／三种子联合执行，包括每类共享查询特征和参考建库，不是孤立单模型每图延迟；每类拆分见 [完整回执](dictas/receipts/)。各档逐类／种子比较、配对类别 bootstrap 和 36 单元指标也在回执目录。服务端 `dictas_kK/` 保存每张图的 3 seed 原始 336 float32 map 和文本分数，`dictas_kK_metrics/` 保存每图平滑地图峰值、作者完整测试集归一化图像分数及封存状态。

TAI 的 FoundAD/GATE-AD 目标参考身份也已按 course manifest 建立 12 套视图，12 类 K4 每个 seed 共 48 张目标参考；单独目录 `/mnt/data/kaigeliang/strong_baselines_20261118/normal_reference_views/` 的测试查询标签为明确的占位 normal，仅用于无标签导出，绝不能用它算最终性能。TAI 通过本机 wheelhouse 在私有 vendor 目录安装 Hydra/OmegaConf/Transformers/torch-geometric；作者 `Trainer` 和 GATE `run_one` **导入通过**，不是训练通过。官方 DINOv3 权重仍未获访问，本机和 TAI 缓存凭据均对 gated 模型文件返回 403，故两方法尚未启动。原生两项官方训练的 K1/2/4/8 仍待执行。

TAI 环境补充：已在 `/mnt/data/kaigeliang/strong_baselines_20261118/source/` 准备官方 DINOv3 代码 `6876159a11b4df116f30f667f8c9888617df0751`。本地 PyTorch Hub 使用 `pretrained=False` 的 B/16 构造检查通过（85,669,632 参数；**随机权重，仅架构检查，不是推理或结果**）。FoundAD ImageFolder 和 GATE-AD 自带 `get_train_normals` 已对全部 144 类×seed×K 的参考身份做集合核对，通过；FoundAD 每档样本总数为 12K。TAI 网络直接安装依赖时发生 TLS EOF，已通过本机下载公开 wheels、复制并用 `uv --no-index --target` 安装到专有 vendor 目录；两作者入口的 import 检查通过。完整训练与测试仍受 DINOv3 授权权重缺失阻塞。

## 2026-11-18 DINOv3 权重与训练启动

本机 HF ViT-B/16 safetensors SHA256 `9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b`，已复制 TAI 同 hash。依照 Hugging Face 官方转换脚本逆向映射到 Meta Hub，保存为独立候选 `.pth`，严格加载全部参数；在 1 张正常图 224 FP32 CPU 上比较完整 CLS、register、patch 最终特征，最大误差 3.815e-6（`/mnt/data/kaigeliang/strong_baselines_20261118/dinov3_parity.json`）。这是单图输出对照，不声称覆盖多分辨率或中间层。

FoundAD 官方 Trainer 在同一组 12 类各4张参考图上跑通一轮，正式 `visa_k4_s0` 2000 epochs 已启动；TAI tmux `cv_foundad_k4_s0_20261118`，日志 `foundad_k4_s0.log`。依照当前作者仓库配置 2000 epochs；作者发布 VisA 4shot projector 的 params 记录 4000，不能把这两项混同。每 K×seed 是一套跨类联合训练，后续待机队列 `cv_foundad_queue_20261118`（K4、1、2、8；seed0/1/2），仅前一单元成功封存才继续，有可用磁盘 100GiB 底线。官方训练每100 step存 checkpoint，预计耗时较长。

GATE-AD 使用原作者训练流程、官方 DINOv3 中间8层和配置，对 candle K4 seed0 跑通一轮且核实四个训练文件身份，正式 candle K4 seed0 2000 epochs 已启动，tmux `cv_gate_k4_s0_20261118`；剩余类别与 K×seed 队列 `cv_gate_queue_20261118` 等待首单元封存后继续。为避免以占位标签评价，隔离入口在官方训练返回后保存模型并停止，不读查询标签或计算分数；需要另行实现并核验原生逐图分数/热图导出及统一指标，当前没有 baseline 测试结果。两个作业共享 TAI GPU3，不能把共享占用下的速度当独占测量。

进一步在同一 224 正常图上对照 HF 与 Meta 的末8层、每层归一化后 patch token，逐层最大差均低于 1e-4，最大 8.393e-5；最终完整 token 最大差仍为 3.815e-6。回执 `dinov3_parity.json`，对照脚本 `dinov3_conversion/parity_layers.py`。

## 2026-11-18 19:17：切换为仅 seed 0

应要求停止旧的 FoundAD 和 GATE 训练调度器，保留原 FoundAD K4 seed0 进程 PID 2051067；新调度器 `cv_foundad_seed0_20261118` 和 `cv_gate_seed0_20261118` 均只处理 K=4/1/2/8、seed0，优先跳过已封存单元。GATE 的12个 K4 seed0 模型均已由新队列跳过，已启动 candle K1 seed0。原正在运行的 macaroni2 K4 seed1 被终止，没有产生完整 checkpoint；原日志保留，之前其他 seed1 的七个完整模型不变。原 seed0 FoundAD 继续运行并在封存后交由新队列接续。两套脚本和日志分别以 `_seed0` 命名。当前没有已建立的后续评分/评价队列：仍须独立准备和核验原生热图导出与统一指标，不得将训练完成视为评价完成。

GATE-AD seed 0 的四档 48 个单元现已完成统一评测。Pixel AP 依次为 34.97%、36.98%、38.98%、39.74%。评价口径、运行目录、逐类指标与封存回执见 [GATE-AD 结果](gatead/README.md)。
