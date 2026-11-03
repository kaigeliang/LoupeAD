# 缺陷可观测性：首轮结构与数据资格检查

本轮来源：2026-10-29 用户同意开始“预测当前成像条件的缺陷盲区，再选择补充光照”的研究。工作分支 `research/defect-observability`，基于 `dev` 的 `d2e45b0d6a3f134485abb6eb0478766e2cfa5a96`。这是独立研究准备，不改课程报告，不重启既有 NO_GO 路线。

当前执行状态只查 [TASKPLAN](../../../TASKPLAN.md)。本入口集中保存问题、冻结检查范围、结果及复现；[sources.json](sources.json)记录外部证据的版本和阅读范围。

## 1. 原假设与首轮边界

`OUR_HYPOTHESIS / UNVERIFIED`：仅用正常物体的成像信息和明确的物理扰动族，预测哪些缺陷尚不能与成像干扰区分；选择能增加区分能力的真实光照，改善相同采集预算、相同实际误报率下的真实缺陷召回。

原建议使用两张或三张照片，并将 nuisance-projected defect information 作为候选准则。启动前数学复核发现该具体实现可能与经典 photometric stereo 的法向估计信息完全等价，而且两张图像的可辨识性取决于未知量。因此本轮先运行 **Stage 0：结构检查和数据资格审计**；不能跳过前提直接训练或搜索一个能出正结果的配置。

本轮不读取真实图像/像素 GT，不训练，不运行 encoder/GPU，不做真实缺陷评价；公开 manifest 中的 split、路径和标签字段仅用于结构盘点，曝光范围由数据回执记录。数值检查是已写明模型下的数学核验，不是缺陷检测性能实验，更不是物理实物验证。

## 2. 可复算的数学问题

限定为无遮挡、无饱和的 Lambertian 局部表面，已知光照方向与正常法向。设单位正常法向为 `n`，其二维正交切平面基为 `T`，反射率为 `rho`；观测模型为 `y = diag(g) L (rho n) + noise`。独立标定的 gain/offset 不从待检像素拟合，其剩余误差显式进入协方差。本轮直接核验 GLS 曲率；将它称为 Fisher 信息时，须假设加性 Gaussian 噪声，且给定协方差不依赖待估参数。没有拟合或验证真实传感器噪声模型。

局部反射率变化的 Jacobian 为 `q = diag(g) L n`，二维法向变化的 Jacobian 为 `B = rho diag(g) L T`。用总协方差白化后记为 `q_w, B_w`。候选“剔除反射率干扰后的缺陷信息”是：

```text
I_defect = B_w.T (I - P_qw) B_w
```

而经典联合估计 `(反射率, 切平面法向)` 的 Fisher 信息，消去反射率后的 Schur complement 为：

```text
I_normal = B_w.T B_w
         - B_w.T q_w (q_w.T q_w)^(-1) q_w.T B_w
```

两式在这些假设下是同一矩阵。增加共享 offset 时以多列 nuisance 矩阵替换 `q_w`，结论同样成立。最大化最小特征值只改称“缺陷可辨识性”，不能建立新的目标函数。该推导是 `OUR_HYPOTHESIS` 的结构反证，不应归因成 LIPIDS 作者声称了本研究的所有结论。

同时检查以下可辨识性边界：

- 每张照片独立未知的 gain 或 offset，且无额外上下文约束时，单像素 nuisance 可以张成整个观测空间，投影后的缺陷信息为零。
- 已独立标定曝光但反射率未知时，两张图的二维法向信息秩至多为一；因此不能覆盖所有局部法向扰动。
- 三张光照在非退化几何下可能足够；加入另一个独立未知的共享 offset 后一般还需更多观测。照片数量本身不能替代秩检查。
- 同一方向或共面退化光组必须保留为负对照。不得删除这些情况以提高成功率。

数值配置及容差独立冻结于 [protocol.json](protocol.json)。脚本分别用正交投影和 Fisher Schur complement 计算，并以非线性归一化法向模型的中心差分核对 Jacobian。单元测试不算正式 preflight 结果。

## 3. 预先规定的判定

1. 数学实现通过有限差分、秩边界及两种公式一致性检查，记为 `ENGINEERING_VERIFIED`。
2. 若两准则确实等价，当前准则记为 `NO_GO_AS_DISTINCT_CRITERION`；这只否定当前具体的新颖性主张，不否定所有主动成像研究。不得用更多模拟、调参或改名把此状态转成 GO。
3. 若公开数据的数值光源标定、物理实物身份和划分资格未建立，真实验证记为 `PREREQUISITES_UNVERIFIED / NOT_RUN`；不得把文件夹 ID 当成已确认的实物 ID。
4. 将来的真实候选需要新的、可检验且区别于上述等价式的机制，或明确独立的数据贡献。该候选必须另立版本；本轮不自动扩大到非 Lambertian 模型、更多参数或大模型训练。

## 4. 数据资格与下一阶段的必要条件

候选数据为作者官方 M²AD。Stage 0 仅核验固定 revision 的公开文件目录与小体积 manifest，保存下载大小、SHA256、读取字段、逻辑样本身份、normal train 数量和 light/view 栈结构。原始下载缓存放在仓库外，仓内仅留汇总回执。

正常与异常文件夹同号是否为同一件实物、光源方向/强度是否数值公开、mask 是否表达各光照下独立可见性，必须分别核实。`detectable` 不参与样本选择、标签构造或评价。文档中的第三方 EyeCandies 示例也不能作为 M²AD 标定资产。

若将来通过上述资格，再将未见实物和缺陷形态保留为确认集；所有挑方法的样本登记 development。真实比较至少包含开发集最佳固定光组、均匀/随机光组、光度立体信息准则及对应既有方法；相同采集预算，并用正常校准集校准整个选光与检测流程。报告实际 FPR 及区间、组件召回、新增漏检和全部采集/标定成本。仅胜随机、无法胜最佳固定光组，或收益只存在于合成数据时，停止该具体版本。

## 5. 本轮结果与复现

冻结源码提交：`6ba25a3`；正式运行后未修改脚本或协议。协议 SHA256 为 `6182195d8e6ced400b15c81048894c6a8e83115be806540420b1a7933ccf9e5c`。

| 项目 | 实际结果与证据边界 |
|---|---|
| 数学实现 | `ENGINEERING_VERIFIED`：6种预定几何×3种 nuisance 模式×2种 offset 设置，共36个条件；两公式一致性、108组有限差分及秩检查均通过。它们不是36次独立真实实验 |
| 数值差异 | 两公式最大绝对差 `2.8990143619012088e-12`；Jacobian 中心差分最大绝对差 `2.8463453816129913e-09`。见[汇总](run/summary.json)、[逐条件数值](run/cases.csv)及[源码/协议/输出哈希](run/provenance.json) |
| 科学判定 | `NO_GO_AS_DISTINCT_CRITERION`：当前局部模型中的候选准则等价于标准 PS 的 nuisance-marginalized 信息，未建立不同方法或检测收益。只停止当前具体准则，不否定整个主动成像问题 |
| M²AD结构 | 固定 HF revision `05abc5d03167354a7ef98541236b5c0bd00abadf`；ZIP 1,100,022 bytes，SHA256匹配LFS。998个逻辑目录样本、119,760行；train 299 Good，test 200 Good＋499 NG；所有逻辑样本均列有12×10完整栈。仅为 manifest 内容，图像文件未校验 |
| M²AD资格 | 逻辑 train/test 交集为零；物理实物是否独立及数值光源标定仍 `UNVERIFIED`，不能据此冻结实物独立确认集。详见[数据回执](data_audit.json)；论文所述999个样本与当前发布版998个逻辑样本的口径差异保留，不擅自补齐 |
| 真实实验 | `NOT_RUN`：真实图像与mask文件下载0、encoder forward 0、训练0、GPU使用0。没有真实召回、FPR、缺陷可见性或采集收益结论 |

已标定曝光模式下的二维法向信息秩如下；反射率始终作为 nuisance。这里“完整秩2”仅代表局部结构可辨识，不代表噪声下实际检出。

| 几何 | 不含共享offset | 含共享offset |
|---|---:|---:|
| regular2 | 1 | 0 |
| regular3 | 2 | 1 |
| regular4 | 2 | 2 |
| degenerate3 | 1 | 1 |
| tilted3 | 2 | 1 |
| tilted4 | 2 | 2 |

所有独立未知 per-light gain/offset 条件的法向信息秩均为0。共享offset只有与反射率列独立时才消耗额外维度；例如固定极角的光组可能使两者共线，不能概括成“凡是offset未知就一定至少四张”。

从仓库根目录复现，`--out` 必须为新路径：

```bash
python scripts/research/check_defect_identifiability.py \
  --protocol research/outputs/defect_observability_v1/protocol.json \
  --out /tmp/defect-identifiability-new-run

python scripts/research/audit_m2ad_metadata.py \
  --cache-dir /tmp/m2ad-public-metadata-cache \
  --out /tmp/m2ad-new-audit.json

python -m pytest -q -p no:cacheprovider \
  tests/test_defect_identifiability.py tests/test_m2ad_metadata.py
```

正式数值运行使用Python3.11.15/NumPy1.26.4，完整环境信息见 provenance。外部元数据缓存只保存固定来源，不参与真实图像选择；脚本拒绝覆盖已存在结果。

## 6. 工程检查与限制

首次元数据解析在生成结果前失败：`ValueError: unexpected M2AD image path: 'Bird/NG/scratch_1_000/A000_I01.png'`。原因是初版只允许数字目录名；在输出任何回执前修正为保留完整安全目录名，并加入 `scratch_1_000` 回归。该异常保留在工具会话记录；当时未捕获独立日志文件，不虚构日志路径。没有依据检测结果修改样本或方案。

冻结数值脚本的联合设计秩检查使用原测量尺度，而 nuisance 检查先白化；本轮固定协方差下两者一致，不能将其数值阈值稳定性外推到任意病态协方差。数值秩歧义会导致验证失败，不可解释为发现了新准则。

代码验证：[verification.json](verification.json)记录干净CPU环境的完整检查，160项pytest通过、7项既有CUDA用例跳过，其中本任务新增19项。资料/链接校验、既有rank自检及保存分数审核通过。首次复用含torch的研究环境运行完整CI时，6项既有测试因`CPU helper imported torch`失败；随后使用仓库声明依赖创建独立临时CPU环境通过，未改弱测试或修改既有冻结源码。首次失败仅有工具输出，完整成功日志保存在仓外并记录哈希。

[独立实现审核](independent_audit.json)已通过：另一agent未导入producer，用GLS正规方程、独立秩计算和全per-light nuisance的解析零值，复算全部36条件及公开metadata结构，并核对冻结提交、源码/协议/结果/下载哈希。信息矩阵最大差约`3.07e-12`；该审核没有重新执行producer的108组有限差分，也没有检验真实缺陷。

来源审核、数据结构检查与数学审核由不同 agent 完成，属于同一 AI 协作过程，不能称为独立人工验收。此前研究/报告文件保持原样；原始元数据和来源缓存作为复现输入保留在仓库外。独立审核临时脚本及本任务临时CPU环境已清理。
