# 原图裁块、位移误报与边界保护：研究结果及 B 接手入口

2026-10-23。`OUR_EXPERIMENT`：已有六类 development 数据上的研究链；有局部正向信号，**尚未得到检测和定位一起稳定提高的可晋级方法**。本入口承接参考稳定性/小缺陷研究，覆盖此前本地探索，具体当前任务与分支只维护在 [TASKPLAN](../../../TASKPLAN.md)。

用户已授权发布此前本地研究，并把 TAI 数据复制到 B 可使用的 kgliangserver。Git 保存代码、冻结协议、逐图分数、小型结果、失败记录、审计回执和代表图；原图及大型地图另存服务器。`evidence/` 是原件的逐字节快照，其中 LOCAL_ONLY、未 push、旧绝对路径及早期 NOT_RUN 属于历史记录，不能覆盖后续回执。它们是复现附件，不是并列的当前状态入口。[发布清单](publication_manifest.json)列出每个原路径、大小、SHA256 和未入 Git 项。

## 1. 先理解结果与局限

原六类 `candle/capsules/cashew/chewinggum/fryum/pipe_fryum`，K=4、seed=17/29/43，clean、dim_070、bright_130、shift_12_m8。每类50 normal-fit和50 normal-threshold另计，不能宣传为仅使用4张正常图。960张不同测试图反复用于各条件/seed，重复判断不是独立样本；这些图已用于方法开发，不能重标为独立确认集。

| 阶段 | 已核验内容 | 结论边界 / 冻结附件 |
|---|---|---|
| 参考支持 R2、共同偏移 Q | CPU 有限筛选，未达到停止门槛要求 | 不复活失败方案；[历史总览](evidence/README.md)、[筛选结果](evidence/screen_v1/summary.json)、[文献阅读记录](evidence/literature_review.md) |
| 两类裁块 pilot | 局部检出/定位收益，低细节裁块也有收益 | 不能据两类外推；[pilot](evidence/crop_v1/README.md) |
| 六类×三seed×四条件 | AD_P→HiFusion：Recall79.319→87.389%，FPR5.972→9.611%，AUROC95.444→97.045%；同读出whole的PixelAP48.100→53.215、AUPRO@.05 80.496→84.873 | 原版联合门槛仅25/72通过，NO_GO；光照/位移误报不稳定；[完整结果](evidence/crop6_v1/README.md) |
| 相同误报率比较 | 5%确定性FPR上限：AD82.542→HF87.764%召回，实际FPR4.019→3.648%；53胜10平9负，capsules位移−20.33pp | 使用测试标签的ROC诊断，不能部署该阈值。LoFusion87.861%略高于HF，不能声称高频细节是检出提升原因；[完整分析](evidence/crop6_fpr_analysis_v1/README.md) |
| 位移机制诊断 | capsules既有排序退化又有边界热点；chewinggum更多是正常分数漂移和物体支持区域热点 | 因果未完全隔离；[诊断](evidence/crop6_shift_diagnosis_v1/README.md) |
| 原图/热图及全图配准 | capsules稳定新增FP的9次判断中8次峰值在外14px、7次在反射条带；chewinggum正常峰值不在画布外14px。20个seed17稳定新增FP全部由top1%而非max主导 | 删除max不是充分修复。统一median正常模板+全图phase correlation未过≤1px/≤5%回退门槛；[CPU预检](evidence/crop6_shift_cpu_preflight_v1/README.md) |
| 边界whole接管 / 正常前景定位 | capsules图像级正向信号；chewinggum质心相对位移几何稳定 | 两类均有边缘定位损失；[最新完整结果](evidence/crop6_boundary_foreground_v1/README.md) |

相同FPR诊断不能掩盖部署困难：仅用clean正常阈值50图，把HF的alpha从5%降到2%，相对原AD的召回增益只剩1.319pp；位移FPR仍9.056%，高于AD的6.278%。更严格阈值会吃掉召回，不是已经解决误报。

### 最新两类结果：必须保留强 whole 对照

均为三seed均值，位移条件。新方法正常校准后固定阈值；没有按测试标签选边界宽度。

| 类别 / 指标 | HiFusion | 新边界接管 | whole同读出 |
|---|---:|---:|---:|
| capsules Recall (%) | 87.33 | 83.67 | 81.67 |
| capsules FPR (%) | 16.67 | 3.33 | 5.00 |
| chewinggum Recall (%) | 99.33 | 95.67 | 95.33 |
| chewinggum FPR (%) | 64.67 | 12.00 | 9.33 |

capsules相对AD_P保留约63.3%的原召回增益；但新seed召回92/91/68%，参考不稳定仍在。边缘GT像素召回8.14→5.39%，any-hit33.33→29.17%；`Anomaly/062.JPG` seed17位移时，图像仍检出但边缘GT从命中变成零命中。**没有直接清零边界不等于边缘缺陷被保护。**

chewinggum正常25-fit/25内部validation质心等变误差p95=0.206px、max=0.380px、拒绝0%，只是几何准入。边界接管未明显优于whole，边缘像素召回82.95→76.63%、any-hit93.86→89.04%。clean拟合的对比度拒绝规则在dim测试150/150图全部回退whole；该条件的“edge”队列因此变成整图，不能与其他条件的前景边界队列直接比较。

接管公式 `M=(1−0.5g)W/IQR_W+0.5gH/IQR_H`。capsules的g在画布外14px为0、14–28px过渡、内部为1；chewinggum在估计前景边界两侧采用同一宽度。新图处处至少保留0.5倍标准化whole，但whole本身也会漏检。最新仅诊断边缘像素Recall/any-hit，**没有重跑完整PixelAP/AUPRO**。

## 2. 大文件在哪里，B 怎么取

目标服务器是用户所说 kgliangserver，本机 SSH 别名 `kliang-server`，已验证登录用户 `kgliang033`，B的既有baseline目录也在同一账户下。交接根目录：

```text
/data/disk1/home/kgliang033/shared/aiaa3201/p3_crop_handoff_20261023/
  p3_native_crop6_v1_20261023/       # 六类全量：18组rawmaps、RGB、GT、scores、协议与源代码
  p3_native_crop_v1_20261023/        # 早期两类pilot原始产物
  p3_shift_cpu_preflight_20261023/   # 534原图+48地图切片bundle，clean keep及热点统计
```

全量文件身份见 [私有数据清单](private_assets_manifest.json)，迁移状态和逐文件SHA256验收见 [传输回执](private_transfer_receipt.json)。这是私有研究缓存，**不上传GitHub、不删除TAI原件、不改服务器权限**。用户已确认B也使用`kgliang033`；本次已验证同一账户可读并在该账户执行CPU复算，无需TAI权限，也无需修改服务器访问权限。不要传播密码/私钥。

- 在该服务器分析：直接读取此目录，不必下载全部34.65 GB（十进制）。六类全量在此，继续扩类CPU比较也不依赖TAI。
- 在自己的电脑查看两类案例：下载约156 MB的`p3_shift_cpu_preflight_20261023/bundle.tar.gz`，其中有534原图及48组W/H/L地图切片。SHA256为`3fcf120a07c38950965f080be99017870996ab2a07ef51a44441a6b3a8100f03`。这不是两类全量测试热图，完整重算需三seed rawmaps。
- 六类全量热图已覆盖四条件和fit/threshold/test；GT是`evaluation/masks.npz`，精确索引和源码也在同目录。原图按`assets/rgb/<image ID>`取。
- **shift PCA keep未保存，仍然缺失**；不能用地图非零区域冒充。移动输入裁块再编码的结果也不存在，复制数据不等于产生新推理。

下载例（将`kliang-server`替换为B已有SSH别名；不要复制别人的SSH私钥）：

```sh
mkdir -p cache/crop_download
scp kliang-server:/data/disk1/home/kgliang033/shared/aiaa3201/p3_crop_handoff_20261023/p3_shift_cpu_preflight_20261023/bundle.tar.gz cache/crop_download/
# 核对上面的SHA256后，在新的独立目录解包；不要覆盖冻结输出。
shasum -a 256 cache/crop_download/bundle.tar.gz
mkdir cache/crop_download/data
tar -xzf cache/crop_download/bundle.tar.gz -C cache/crop_download/data
```

公开VisA重新下载只能恢复对应数据图，不能生成本实验的冻结热图，因此这里交付的是服务器副本及其哈希，不能只给一个数据集官网链接代替缓存。

## 3. 无 GPU 复现：先校验，再在临时副本运行

[handoff.py](handoff.py)仅使用标准库校验/准备，不启动模型。`evidence/`不可直接执行会写输出的历史脚本；它们有固定路径和结果哈希。prepare复制到新的ignored cache，允许在副本重放，不改原件。新路径已存在时拒绝覆盖。

基础依赖：Python3、NumPy、SciPy、Pillow；独立指标审计另需scikit-learn，几何绘图另需matplotlib；冻结crop几何模块使用OpenCV。使用独立环境，别修改正在跑baseline的环境。结果原运行版本见各回执，新环境复算须披露版本差异。

```sh
python3 research/outputs/p3_crop_boundary_v1/handoff.py verify
python3 research/outputs/p3_crop_boundary_v1/handoff.py prepare --workspace cache/crop_replay_b
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_replay_b/crop6_boundary_foreground_v1/audit.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_replay_b/crop6_fpr_analysis_v1/analyze.py --self-test
# 完整等FPR/normal-only/配对bootstrap分析：只读取Git中的compact scores。
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_replay_b/crop6_fpr_analysis_v1/analyze.py
```

本次从交付副本重放：边界指标审计7,728项、FPR合成/显式bootstrap检查1,260项通过；完整FPR分析的15份结果与原件逐字节一致。目标服务器正常前景复算450行分类/拒绝结果一致，最大数值差5.69e-14（依赖版本不同）。完整等FPR原轮另有独立16,390数值核验。详见[发布验证](publication_validation.json)。

在kgliangserver准备带原图/热图的CPU副本（与上面的目录名区分）：

```sh
ASSETS=/data/disk1/home/kgliang033/shared/aiaa3201/p3_crop_handoff_20261023
python3 research/outputs/p3_crop_boundary_v1/handoff.py verify-assets --assets-root "$ASSETS" --profile boundary
python3 research/outputs/p3_crop_boundary_v1/handoff.py prepare --workspace cache/crop_maps_b --assets-root "$ASSETS"
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_maps_b/crop6_boundary_foreground_v1/chewinggum.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_maps_b/crop6_boundary_foreground_v1/capsules.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_maps_b/crop6_boundary_foreground_v1/chewinggum_maps.py
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 cache/crop_maps_b/crop6_boundary_foreground_v1/audit.py
```

prepare仅在副本中替换两份地图CPU脚本的输入/输出Path常量，记录原/新代码SHA，不改变算法；新回执属于重放，不能覆盖原冻结回执。原图与切片用只读用途的符号链接接入，勿修改链接目标。原脚本的GPU producer仍保留以追溯，但**上述命令不调用它们；不要直接运行历史run.py**。旧reference/screen执行脚本也依赖当时缓存，本交接不声称重新完成其encoder/特征生成。

## 4. B 的研究工作包与停止条件

B负责继续这条方向的CPU探索；A复核方法、证据和预算并串行集成。既有十二类baseline的独立运行保持，不切其分支、不修改源码/输出、不重启/占GPU。MVTec AD 2仍只做接入准备。

1. **先复核可交接性。** 读AGENTS、TASKPLAN、本入口；校验Git附件和服务器缓存，重放7,728项指标审计及FPR分析。把环境版本、数据身份、失败例062和未保存keep写入复核结果。
2. **capsules：研究检测读出与定位地图的关系。** 可先基于冻结图比较新检测分数+原定位地图，但必须同时统计端到端定位：image漏检后地图是否被隐藏、缺陷区域/边缘的召回、false-positive pixel负担。不能用“旧图未改”宣布定位保住；不能扫14/28宽度或根据异常GT选择权重。先写正常样本规则与可证伪门槛，再计算新结果。
3. **chewinggum：保留正常前景几何模块，重新审查质量门槛的光照稳定性。** 仅用normal-fit和预定光照/位移变换设计相对/归一化质量统计及独立normal内部验证；不在已见异常上追分。验证绝对位置和相对等变性区别、目标未被裁掉、缺陷暗区不会被mask删除。当前边界whole接管不晋级。
4. **真正的前景坐标裁块是待验证假设。** CPU先检查crop坐标、有效覆盖、正常参考/查询的对称处理、fallback与预算。平移已有热图不能模拟重新裁图再编码。需要新特征时，提交冻结协议、同条件whole/Hi/Lo对照、估算GPU小时和停止条件，等待用户新授权。
5. **固定共同报告口径。** clean/亮/暗/位移逐类逐seed；image AUROC/AP、Recall/FPR；PixelAP/AUPRO、边缘缺陷及端到端召回；正常校准阈值和预算、耗时、失败/回退率。新增像素方案要补完整定位评价，不能只报误报下降。保留强whole与低细节Lo对照，并按原图ID做配对分析。

若误报下降主要来自退回whole、召回/边缘定位损失、seed不稳定或低细节对照已解释收益，就如实保留负结果，不改原门槛。旧六类继续作为development；任何“未见确认”先核对样本历史与十二类共同协议。现阶段不重启DPM/RHPM/RDR，不自动扩十二类P3或AD2正式评价。

## 5. 分支、推送与简洁维护

发布分支由TASKPLAN登记；它未合入dev时，B必须显式取得该分支内容，不能只pull dev后误以为已有交接包。B在独立clone/worktree，从交接分支创建自己的`research/crop-boundary-b`，同步dev用正常merge；不要在运行中的baseline目录切分支，不直接push dev，不force push。

可复核小里程碑完成就显式暂存本任务代码/协议/摘要/回执，push自己的分支并开指向dev的PR，由A复核集成。大数组留服务器，用manifest/hash交接。负结果保留；临时调试和重复状态不塞入Git。后续普通进展与方案写本入口的对应章节，实际状态只改TASKPLAN；不要为每次讨论新建一份README。原冻结附件不为改链接或清理而重写；它们的旧绝对链接按publication_manifest的原路径解释，代表图从本入口进入：

- [capsules位移热点](evidence/crop6_shift_cpu_preflight_v1/plots/capsules_402.png)、[chewinggum位移热点](evidence/crop6_shift_cpu_preflight_v1/plots/chewinggum_377.png)
- [正常前景定位验证图](evidence/crop6_boundary_foreground_v1/chewinggum_localization.png)、[相同FPR比较](evidence/crop6_fpr_analysis_v1/plots/equal_fpr_recall_overview.png)
