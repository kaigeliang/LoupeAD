# 固定正常上下文编码：机制与检测小试

## 正式修正后的五臂结果

**COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**。冻结`e8aef34`的完整重跑已完成；数值修复成功，但本配方不晋级。两类K4、三参考组，同128张历史development query及40正常cal，所有新臂重建bank/query，阈值与原容差保持。

| 方法 | Image AUROC % | Pixel AP % | 正常FP /192 | 异常FN /192 | shared ms/图 |
|---|---:|---:|---:|---:|---:|
| official | 96.1751 | 46.8427 | 4 | 51 | 170.08 |
| independent_mean | 97.1191 | 47.4587 | 15 | 31 | 182.69 |
| self_only | 49.4141 | 1.7440 | 23 | 170 | 187.96 |
| shuffled_value | 56.8522 | 1.4954 | 17 | 148 | 626.24 |
| normal_context | 72.1191 | 2.8642 | 31 | 103 | 621.16 |

192是64个原始来源×3参考组的重复判断，不是192张独立图；指标按类别等权再跨参考组汇总。q95阈值只由cal20确定，不保证总体5%误报率。PixelAP为包含正常全零mask的native直方图估计，敏感度检查无flag；独立指标审计不重建全部native像素指标。

相对official，候选AUROC−24.056pp、召回−27.083pp、正常FPR+14.063pp、PixelAP−43.978pp，四条预设保护线全失败。低FPR诊断召回21.354%对84.896%，调整区间差[−76.04,−42.01]pp；AUROC调整区间差[−34.13,−14.71]pp。正常K/V比self_only和shuffled_value的AUROC更好，但相对打乱对照的低FPR召回区间跨零，不能称为鲁棒性提升。误报净增27、漏检净增52；不通过追调阈值改变本轮结论。

六组joint重排raw差均0；1,752特征、504预测封存，12,096个FP64全bank token距离、2,520图像分数及1,008继承基线map/score对通过独立审核。预测44,019检查、指标19,696检查PASS。共享A6000完整计时含标准mask encoder，新方法621.16ms对170.08ms，耗时约为官方3.65倍；峰值0.6645对0.2365GiB。trace/建库成本未混入每图计时。

本轮2,068forward；历史1,067保守等价另计，累计3,135。12项编码器CPU检查通过；原失败、诊断与冻结源码均保留。完整数组留在服务器，仓库保存compact metadata及结果；清理仅移除传输产生的空目录。

证据：[结果](fp64_run/evaluation/summary.json)、[配对区间](fp64_run/evaluation/paired_bootstrap.json)、[逐图结果](fp64_run/evaluation/per_image.csv)、[预测审核](fp64_run/audit_predictions/receipt.json)、[指标审核](fp64_run/audit_metrics/receipt.json)、[效率](fp64_run/efficiency.json)、[保护线判定](fp64_result_review.json)、[完整流水线](fp64_run/pipeline_status.json)。当前正式复现入口为`run_normal_context_fp64.py`，使用[fp64_protocol.json](fp64_protocol.json)，依次prepare/infer→audit predictions→benchmark→evaluate→audit metrics；命令参数同下文旧流水线，仅替换producer及新RUN/protocol。


历史前两轮状态：**ENGINEERING_INCOMPLETE / DETECTION_NOT_EVALUATED**。固定正常上下文编码已实现并实际运行；修正版在joint K/V permutation零效应检查停止，尚不能判断检测增益。原始及修正运行均已退出，GPU已释放。后续固定输入数值诊断已完成并独立复算：误差首先产生于FP32 SDPA的K/V行顺序敏感性；原检测轮不自动重启，原容差与失败结论保持。独立分支`research/normal-context` / [PR #38](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/38)依赖PR #37，旧BNM、Δ与其他停止结论保持。

## 历史两轮：实际结果与未完成项

| 检查 | 实际结果 | 能支持的结论 |
|---|---|---|
| 合成编码器/评价器/审计器测试 | 11项 / 42项 / 47项加4拒绝测试通过；冻结cf618db的GitHub CPU检查392通过 | 代码接口和合成算术通过，不能替代真实前向 |
| 修正后标准参考重放 | 6组、24张参考raw特征与父BNM缓存逐值相等，最大差异0 | 恢复标准默认SDPA调度后解决了首次reference parity失败 |
| 正常K/V与bank | 六组全部完成，606次前向后封存 | 仅参考阶段完整；不等于预测审计通过 |
| 远处扰动局部特征检查 | 同一capsules正常图在seeds0/1参考组的三新臂，中心raw向量两种比较差异均0 | 只支持已保存的合成局部性；mask仍依赖标准整图编码器，不能称最终检测鲁棒 |
| Joint K/V重排 | capsules seed1 raw最大差异0.00021409988403320312，超过冻结0.0002 | 工程门失败；原失败轮未保存完整差分向量，后续同输入重放定位见下节 |
| 五臂检测评价、正常FP/FN、像素指标、bootstrap | **NOT_RUN**，仅生成168/504份未最终封存的query/cal预测 | 没有完整方法分数、误报/漏检或收益结论；不是科学NO_GO |
| 独立预测审计 / 独立效率 / 指标审计 | **NOT_RUN** | 无真实匹配审计或速度收益结论 |

修正版在1052次前向预留、infer阶段174.27秒后停止；加首次失败4次，总1056/2200次。两次infer耗时分别7.89与174.27秒，完整流水线分别18.81与184.39秒；这些是失败运行耗时，不是每图效率。最后一次前向已有比较值，ledger预留在调用前写入，成本仍统一按reservation口径。保留996份特征、6份context、6份bank、168份预测及8份中心probe；大数组仍在服务器，仅compact回执与8份小向量复制到仓库。未进入GT解码阶段。剩余1144次预算理论上容纳原计划尾部，但当前阻塞是已失败的冻结数值门，不是单纯预算不足；跳过该检查或更改误差定义不能把原轮改为通过。上述部分结果不能拼接为完整五臂评价。

证据入口：[收尾回执](closeout.json)、[修正版失败](backend_run/failure.json)、[流水线记录](backend_run/pipeline_status.json)、[前向ledger](backend_run/forward_ledger.jsonl)、[全部服务器文件身份](backend_inventory.json)、[独立机制复核](mechanism_review.json)、[独立失败范围复核](failure_review.json)。

源码中joint重排对K、V使用完全相同的逐层row permutation，未发现错配；normal_context不读取value-only permutation。最初只能将浮点运算顺序差异列为候选原因；下方固定输入诊断现已将最早分歧定位到FP32 SDPA。没有继续分解SDPA内部的矩阵乘法、softmax和归约kernel，不能宣称某个具体kernel存在bug。[PyTorch 2.5.1数值说明](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/numerical_accuracy.rst)支持浮点顺序可能影响结果这一背景，具体归因依据本轮控制实验。

## 固定输入数值定位

**COMPLETE_VERIFIED / FP32_SDPA_ORDER_SENSITIVITY_LOCALIZED**。用户另行授权后，冻结`1cb8fb7`及[诊断协议](diagnostic_protocol.json)，仅重放同一正常图`capsules/013.JPG`与seed1参考030–033的旧K/V缓存；不读取GT或计算检测指标。

| 计算路径 | 两种K/V顺序的最终raw最大差异 |
|---|---:|
| 原FP32编码器 | 0.00021409988403320312 |
| 仅SDPA用FP64，输出转回FP32后执行原投影/残差/MLP | 0 |
| 整个Transformer block及最终norm用FP64 | 3.2951419370874646e−13 |

原顺序输出与历史clean特征逐值一致；原/置换顺序各自重复一次均差0；两条逐层FP32 trace与对应未改编码器均逐值一致。权重、输入、prepared tokens及两份K/V缓存前后hash不变。因此这里的差异可归因到受控的计算顺序与精度，未观察到自身重复运行漂移。

最早分歧在**第1层SDPA**：input、norm1与Q差异均0，attention_compute差异1.0371208190917969e−5。误差随后非单调传播：第1层norm2差异2.13623e−4、该block输出回落到1.19209e−6；第11层输出2.19822e−4；最终raw为原失败值，最大位置为0-based token1468（32×48网格row30/col28）、channel253。不能把中间的max比值解释为同一元素的因果放大系数。

只提升SDPA精度时，内部重排仍有约1e−14量级差异；转回FP32及后续投影消除了可观察输出差异。第8层castback曾留下3.638e−12，projection后归零；全部12个block输出和final均逐值相等。表中0不是比全FP64“更准确”的证据，而是此输入上后续FP32舍入合并了差异。

原FP32两序最终特征的RMS差约6.08668e−6，整体relative L2约2.46732e−6；FP64单位化后的最大token L2差1.650885e−5、最大坐标差3.587443e−6。这些是特征数值变化，不是image score变化、误报率或性能等价证明。

定位所得的最小**修正方向（已在正式轮采用）**是仅提升外部K/V SDPA内部精度、随即转回FP32，保留标准参考capture及其余结构；本次已验证它在该失败输入上消除order gap。新精度也会改变canonical特征（本图raw最大变化1.71661e−4），正式采用时须新冻结并一致重算候选及V-only对照的bank/query，本轮已执行，不能混用旧partial特征。该数值诊断当时未测完整检测与开销，后续正式重跑见首节；trace包含保存张量等开销，不能作为效率比较。

证据：[诊断结果](diagnostic_run/diagnostic_summary.json)、[FP32逐层差分](diagnostic_run/layers_fp32_order.json)、[独立保存张量审核](numerical_diagnosis_review.json)、[诊断收尾](diagnostic_closeout.json)。独立CPU审核复算84文件/877张量、13终端比较和432逐层比较，31,661检查通过；冻结代码13项CPU synthetic检查及CI394通过。执行10次完整forward+1次独立prepare，诊断总41.59秒、进程46.53秒、峰值1.860GiB；加旧轮为1066完整forward预留+1prepare，保守1067/2200。零GT解码、零NN检索、零参考重新提取。

本次新增可复用入口：

```sh
python scripts/research/diagnose_normal_context.py --selftest
python scripts/research/diagnose_normal_context.py --protocol "$DIAGNOSTIC_PROTOCOL" --output "$NEW_DIAGNOSTIC_RUN"
```

`NEW_DIAGNOSTIC_RUN`必须是协议指定且尚不存在的独立目录；诊断与原检测流水线分开。完整逐层张量按[artifact清单](diagnostic_run/artifacts.jsonl)保留在服务器，仓库只保存compact结果。两轮原失败、旧closeout、冻结源码/协议/数组原样保留；临时独立审计文件已清理，审计源码嵌入回执；诊断源码、完整张量与结果继续保留。

## 初次执行与后端修正

原冻结`a9b913c`在第一组4张正常参考的标准前向复现门停止：最大raw差异0.0002002716064453125，超过既定0.0002。尚未生成候选bank、query/cal预测或读取GT；不是方法检测负结果。[原失败](initial_failure/failure.json)、[4次前向ledger](initial_failure/forward_ledger.jsonl)及原运行日志保留，旧producer、协议和服务器目录不变。

代码审查确认原BNM未覆盖PyTorch SDPA默认调度，而初次producer全局关闭flash/memory-efficient后端，影响了标准模型路径。最小修正让standard capture、manual replay、official probe和mask encoder恢复默认调度，仅在conditioned `encode`中局部启用MATH；不放宽容差，不换样本或方法。修正后的24张参考已独立复算为零差异；未profile具体kernel，不能把原失败归因到某个已识别kernel。

修正单独冻结`run_normal_context_backend.py`及`backend_protocol.json`。保留两个producer是冻结证据保护的明确例外，原文件不作为当前运行入口。新运行上限2196加原失败4次，总上限仍2200，原计划总2072次；实际两轮合计1056次。修正版启动前校验了原失败文件和ledger。GPU阶段仍是infer≤3600秒、benchmark另≤900秒。

## 固定问题与方法

OUR_HYPOTHESIS / 本轮未获支持（正式检测已完成，固定配方NO_GO）：用K张正常参考的固定上下文替代待测图的token间交互，能否在排除无关query上下文影响后保留缺陷区分能力？本轮只检查实现和clean检测资格，不把结构保证直接称为部署鲁棒性。

1. 标准冻结DINOv2-S/14读取每组K4原始正常参考的0°图，保存全部12层`norm1→qkv`产生的patch K/V；标准前向中的CLS仍参与参考表征生成，但不进入外部上下文行。
2. 新编码从patch embedding与原位置编码开始。每层query只读取该层固定K/V，不读取自身或其他query的K/V；保留原projection、LayerScale、残差、逐token LayerNorm/MLP。去除query CLS反馈。
3. 正常bank与query都经同一条件编码器，最终LayerNorm、L2归一、完整bank squared-L2/2最近邻。Bank仍为同K4×8原RGB旋转；上下文只使用这K4原图，不额外扩正常来源。
4. `self_only`每个token只读自身V；`shuffled_value`用固定逐层置换只打乱V与K的配对。共同重排K/V属于零效应实现检查，不能充当机制消融。

五臂固定为`official / independent_mean / self_only / shuffled_value / normal_context`。前两臂直接继承已通过官方重放的原始预测；新三臂重新编码，所有方法复用原始官方PCA foreground mask、top1%读出与native插值/高斯后处理。因mask仍依赖整图，逐patch特征的局部性不等于最终masked score/map不变。独立计时包含新三臂为计算mask所需的标准encoder。

## 数据、检查与停止条件

使用BNM已封存的capsules/cashew、K4、seeds0/1/2、每类32正常+32异常query以及20正常demo校准。共128原始测试图、40校准图、24不同正常参考来源；所有query均为历史暴露的development。相同参考/校准/query身份跨方法配对，旋转不算新来源。cal20不用于上下文、拟合、选择或调参，只定q95 demo阈值，无out-of-sample 5%误报保证。

每class×seed以字典序首张query正常图的固定中心patch做合成probe：中心9×9 token岛保持输入不变，岛外RGB等价值×0.85；另做中心2像素暗线及组合条件。四种编码器均记录原始中心向量。局部不变性是实现核验，暗线响应是合成敏感度，不是实际缺陷性能证据。

所有预测与K/V、bank、feature身份先封存；独立FP64抽token全bank匹配、全部image scores、父预测一致性通过后，评价器才解码真实GT。正常图全零mask参与native Pixel AUROC/AP。报告q95阈值下FP/FN、召回、Image AUROC、PixelAP和低FPR ROC召回；后者是query标签下的诊断，不是可部署阈值。正常query参与的像素operating point同样只作oracle。

主候选相对官方若宏平均AUROC下降超过1pp、召回下降超过3.125pp、正常FPR增加超过3.125pp或PixelAP下降超过1pp，停止固定配方。容差为本轮预先设置的描述性保护线，不是等效性检验。通过保护线只获得clean资格；还需与self-only及打乱控制比较才能讨论正常上下文的价值。AUROC提升不是主目标；合成不变性不能独自晋级为鲁棒性收益。不扫层数、权重、阈值或扩大样本，不自动启动后续扰动矩阵。

当前方案见[fp64_protocol.json](fp64_protocol.json)；历史后端修正见[backend_protocol.json](backend_protocol.json)，原[protocol.json](protocol.json)保持冻结。三项AUROC对比与三项低FPR召回对比分别使用配对source bootstrap及各自Bonferroni区间，不声称六项共同FWER控制；三参考组不是独立随机抽样的稳健性证据。

## 成本与复现

原计划1860次预测/探针前向，加208次独立计时前向；总上限2200，预测GPU阶段3600秒、计时900秒、峰值20GiB。历史后端版本在预测阶段中止；当前FP64正式轮已取得独立计时，见首节。GPU阶段总耗时不作为每图延迟。使用共享A6000，保留他人进程。计时使用seed0、每类固定2正常+2异常、3重复及每方法/类1次排除warmup，包含RGB解码、特征提取、PCA mask、同一GPU完整匹配和native map，准备建库成本单列。没有训练或速度收益承诺。

原冻结运行的复现顺序如下（保留失败，不代表当前版本通过准入；不可覆盖已有RUN，后续恢复需另冻结）：

```sh
python scripts/research/test_normal_context_encoder.py
python scripts/research/evaluate_normal_context.py --selftest
python scripts/research/audit_normal_context.py --selftest
python scripts/research/run_normal_context_backend.py prepare --protocol "$PROTOCOL" --run "$RUN"
python scripts/research/run_normal_context_backend.py infer --protocol "$PROTOCOL" --run "$RUN"
python scripts/research/audit_normal_context.py --run-root "$RUN" --stage predictions --output "$RUN/audit_predictions"
python scripts/research/run_normal_context_backend.py benchmark --protocol "$PROTOCOL" --run "$RUN"
python scripts/research/evaluate_normal_context.py --run-root "$RUN" --protocol "$PROTOCOL" --output "$RUN/evaluation"
python scripts/research/audit_normal_context.py --run-root "$RUN" --stage metrics --output "$RUN/audit_metrics"
```

编码器合成测试需要PyTorch；其余CPU评价/指标selftest使用已有CI依赖。服务器大数组只保留run根及hash manifest，不进入Git。失败日志和冻结源码不可覆盖；工程失败与科学负结果分别报告。

## 原创性边界

[ADPretrain](https://arxiv.org/html/2511.05245v1)已有normal K/V及可学习projector，[PL-SCEA](https://arxiv.org/html/2609.03655v1)已有冻结attention修改；旧[局部隔离检查](../locality_intervention_v1/README.md)也已有全层隔离正控制。本候选关注“全层固定外部normal K/V＋bank/query对称编码”的具体算子及正常上下文相对self-only的作用。有限查新未发现精确同构，不保证全球首创，也不以未验证假设宣称贡献成立。
