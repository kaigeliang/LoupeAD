# Cross-Layer Reference Seed Stability v1

状态：**CPU 预检完成 / GPU 提取合同禁用 / 新 seed 检测评价未运行**。用户要求继续在已曝光数据上测试；先固定原四类、原 K4 协议的 reference seeds 1 和 2，比较 L9、L12 的同一读出和各层各类正常 q95。原 379 test（251 normal / 128 anomaly）均已暴露；这只评价 reference 身份敏感性，不是独立图片、独立确认或类别泛化。Stage D 不通过和 B3 结果保持。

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

## 待授权的具体执行

[默认禁用合同](execution_contract.template.json)和[执行器](../../../scripts/cross_layer_audit/seed_extract.py)已准备。若明确授权 GPU：先在当前共享 A6000 上，对四类各一个**已有缓存、45° reference**做共4次新 forward；L9 和 L12 均与 A.4 对应特征逐元素 `atol=2e-5, rtol=0` 后才执行256个新参考视图。合计上限 **260 次 GPU encoder forward**；先前四个资格结果是额外验证，不替换256个新 seed reference。任何失败停止、不自动重试，保留 STARTED/COMMITTED ledger 和资格失败数值；新 attempt 须另行授权。

候选预算为 7,200 秒、PyTorch GPU 8 GiB、RAM 16 GiB、输出 12 GiB、batch1；wall/RAM/disk 是检查点式软限，单次操作可能暂时越过；PyTorch allocated/reserved 不代表全卡或驱动使用。此前 A.4 预算只作为可审议的上限，不是本轮实测吞吐。启动前须重验当前设备、共享压力、空闲空间、代码及合同 SHA。四图资格只覆盖四类各一张45°旧参考；256个新参考没有历史逐图官方 L12 缓存，不能声称逐图官方 parity。完整新参考文件和资格结果须独立复核后，再冻结并运行两个 seed 的 L9/L12 CPU 匹配、校准与测试评价；不会重复 RGB 测试前向或训练。

服务器 Python 环境下执行器合同、ledger 和 taps 的 **14 项 CPU 合成测试通过**；本机缺少 torch，相关 taps 测试未通过，不将其写成本机环境通过。独立 reviewer 对最终执行器进行静态复核，已修正 A.4 权重/合同/参考清单绑定、运行计时和资格失败回执，未在审核中运行 GPU 或 encoder。GPU 尚未启动，本合同 `execution_permitted=false`。
