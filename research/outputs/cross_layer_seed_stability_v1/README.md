# Cross-Layer Reference Seed Stability v1

状态：**GPU 四类资格及256视图提取完成 / seed 1、2 评价完成 / 独立结果复核通过**。用户要求继续在已曝光数据上测试；先固定原四类、原 K4 协议的 reference seeds 1 和 2，比较 L9、L12 的同一读出和各层各类正常 q95。原 379 test（251 normal / 128 anomaly）均已暴露；这只评价 reference 身份敏感性，不是独立图片、独立确认或类别泛化。Stage D 不通过和 B3 结果保持。

## 参考身份与资产

[冻结选择清单](../../course/crop_fusion_v2/selection_manifest.json) 的四类 seed0 与原参考、20 张 calibration 完全一致。每个新 seed、每类各4个 reference 来源，均不与该类 20 cal 重叠；两 seed 和 seed0 的参考来源不重合。原 379 test 与 80 calibration 的 A.4 四层特征可复用；32 张新增正常 reference 各8角共 **256 个新视图**，与 A.4 587 个视图无身份重合。32 张正常 reference 图的文件 SHA、解码与尺寸已检查，编码文件 SHA 均不同；没有据此声称物理采集独立。[逐视图 CPU 清单](reference_preflight.json)的两层 L9/L12 float32 原始 payload 为 **880,803,840 bytes（840 MiB）**，不含压缩容器/临时文件。

在 A.4 的旧最终层目录按 key 检查无匹配；服务器 runs 根按 `key.npz` 名扫描 12,798 目录也为0/256，且独立 review 做了有限范围台账核查。该搜索未覆盖其他目录、异名容器，`os.walk` 未收集目录访问错误，不能称全服务器穷尽。[搜索回执](cache_filename_search.json)。

## CPU 资格失败与保留边界

对一张已资格化 candle 正常 calibration 图先做一次 CPU encoder 前向，原预定 L12 `atol=2e-5, rtol=0` 未通过并停止；该次比较函数抛错前未记录具体误差，L9 未进入比较。[失败回执](cpu_probe_failure.json)。随后用同图进行一次单独的有界 CPU 前向诊断，检查输入 SHA、权重 SHA、A.4 缓存 SHA、grid，然后记录两层误差：[诊断回执](cpu_probe_diagnostic.json)。

| 层 | 最大绝对误差 | 平均绝对误差 | 超过 2e-5 的元素 |
|---|---:|---:|---:|
| L12 | 4.5371e-4 | 1.2948e-5 | 18.41% |
| L9 | 1.3733e-3 | 1.9575e-5 | 32.27% |

`2e-5` 是原 L12 资格门；L9 的同数值仅作为本次诊断描述，不能称旧 L9 也有独立预注册门。以上为单张图、两个 CPU forward，0 GPU、0 GT；stdout 在工具中观察后转录，未另存原始 stdout 或新特征，独立复核仅核对脚本、身份和转录，不能独立重算数值。原因及对下游检测分数的影响均未知；不放宽容差，也不把这张图结果外推为所有图必然失败。

## 历史：授权前的具体执行

[默认禁用合同](execution_contract.template.json)和[执行器](../../../scripts/cross_layer_audit/seed_extract.py)已准备。若明确授权 GPU：先在当前共享 A6000 上，对四类各一个**已有缓存、45° reference**做共4次新 forward；L9 和 L12 均与 A.4 对应特征逐元素 `atol=2e-5, rtol=0` 后才执行256个新参考视图。合计上限 **260 次 GPU encoder forward**；先前四个资格结果是额外验证，不替换256个新 seed reference。任何失败停止、不自动重试，保留 STARTED/COMMITTED ledger 和资格失败数值；新 attempt 须另行授权。

候选预算为 7,200 秒、PyTorch GPU 8 GiB、RAM 16 GiB、输出 12 GiB、batch1；wall/RAM/disk 是检查点式软限，单次操作可能暂时越过；PyTorch allocated/reserved 不代表全卡或驱动使用。此前 A.4 预算只作为可审议的上限，不是本轮实测吞吐。启动前须重验当前设备、共享压力、空闲空间、代码及合同 SHA。四图资格只覆盖四类各一张45°旧参考；256个新参考没有历史逐图官方 L12 缓存，不能声称逐图官方 parity。完整新参考文件和资格结果须独立复核后，再冻结并运行两个 seed 的 L9/L12 CPU 匹配、校准与测试评价；不会重复 RGB 测试前向或训练。

服务器 Python 环境下执行器合同、ledger 和 taps 的 **14 项 CPU 合成测试通过**；本机缺少 torch，相关 taps 测试未通过，不将其写成本机环境通过。独立 reviewer 对最终执行器进行静态复核，已修正 A.4 权重/合同/参考清单绑定、运行计时和资格失败回执，未在审核中运行 GPU 或 encoder。以上为授权前状态：模板 `execution_permitted=false` 保留；用户之后明确授权，实际运行使用独立的授权合同。


## 已授权运行与结果

用户授权后，四类各1个45°已缓存参考资格均通过，L9/L12逐元素最大误差均为0；随后完成256个新参考视图，总计260次 GPU forward，ledger 全部 COMMITTED。新参考无逐图官方缓存，不能声称256视图均有官方 parity。共享 A6000 上 wall 249.61秒，PyTorch allocated 峰122.13 MiB、reserved 峰152 MiB，并非整卡占用。独立复核256文件 SHA、grid、dtype和有限值，以及四个资格比较；未重新执行 encoder。回执见 [提取目录](attempt01/)。

使用相同379历史test及80正常cal，分别对 seed 1/2 和各类各层计算独立 q95，先封存预测再使用历史 GT；无新测试 RGB encoder、训练或 GPU 评分。评分 wall 2034.43秒，评价 wall 844.92秒。每个 seed 的测试图像相同，不能把三个 seed 当成独立测试样本。

| seed | L12 FP/FN | L9 FP/FN | L9 救回/丢失 TP | L9 新增/移除 FP | L12 / L9 宏平均 Pixel AP |
|---|---:|---:|---:|---:|---:|
| 0（既有 B2） | 51 / 18 | 45 / 11 | 10 / 3 | 13 / 19 | 40.49% / 43.58% |
| 1 | 70 / 21 | 55 / 28 | 4 / 11 | 15 / 30 | 42.08% / 42.53% |
| 2 | 55 / 11 | 77 / 10 | 8 / 7 | 36 / 14 | 41.80% / 44.62% |

seed 1 的 candle L9 FP/FN 从21/0变10/5，capsule 从3/18变0/23；seed 2 的 candle 从15/2变31/0，capsule 从9/1变4/8。pcb1 的 L9 Pixel AP 在 seed 1 从22.02%降至15.69%，seed 2 从20.99%降至18.90%。L9 的漏检及误报交换对参考选择和类别敏感，不能称稳定全面优于 L12；Pixel AP 的宏平均改善也不代表每类均改善。数据已曝光，这些是开发诊断而非独立确认，Stage D 新架构门的原决定不变。

[图像指标](scoring_attempt01/image_metrics.json)、[像素指标](scoring_attempt01/pixel_metrics.json)、[配对逐图结果](scoring_attempt01/paired.csv)、[bootstrap](scoring_attempt01/bootstrap.json)、[评价封存](scoring_attempt01/evaluation_seal.json)。每类 seed 内 bootstrap 是成对图像重采样，跨 seed 不能当作独立样本。[独立评价复核](scoring_attempt01/evaluation_independent_review.json)重算1516逐图层记录、16组图像指标及8组各2000次 bootstrap，全部一致；像素只检查封存及源码 SHA，未独立重排像素。
