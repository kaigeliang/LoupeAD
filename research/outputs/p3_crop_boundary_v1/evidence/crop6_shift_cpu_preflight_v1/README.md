# 位移热点核验与正常样本配准 CPU 预检

2026-10-23 · OUR_EXPERIMENT / VERIFIED · COMPLETE_LOCAL_ONLY。

**当前“统一正常模板＋全图平移配准”未通过 CPU 准入，不建议直接进入 GPU 实验。** 热点已获得原图/既有热图证据，capsules 与 chewinggum 的空间失败模式不同。此结论针对本次固定实现，不代表所有配准方法不可行。未更改旧模型、分数、参数和封存报告；无新encoder forward、无GPU、无commit/push。

## 取回与核验范围

- 从原私有TAI实验目录读取既有产物，6个class×seed的完整rawmaps先在服务器CPU核对原score receipt SHA；只导出所需切片，未重新推理。
- 本地取得两类534张原始RGB（包括参考/fit/cal/test，保留原JPEG字节），与原assets_inventory逐一核对SHA。配准程序实际只读取K=4正常reference和每类50张normal_fit，**未用normal_threshold或测试图拟合/选择参数**。
- 热点量化覆盖全部110张正常测试图×3seed×clean/shift，共660组地图，每组W/H/L及由冻结尺度重建的HiFusion。HiFusion读出已与封存score核对，误差<1e-5。
- 本地可视化保留全部20张“三seed一致新增FP”正常图（capsules3、chewinggum17），另加每类2张始终正常的按ID排序对照。合计24张、seed17、clean/shift的48组原精度W/H/L地图，HiFusion按原公式重建。不是把三seed完整巨型热图全部下载；全seed热点统计已同时取回。
- 取得clean前景keep；**shift PCA keep未单独保存**，无法直接取回。本轮没有借重新编码补它，也未把平滑图非零区域冒充精确keep。尚不能量化shift mask的独立因果贡献。
- 包大小155,802,045字节，SHA256 `3fcf120a07c38950965f080be99017870996ab2a07ef51a44441a6b3a8100f03`。原件留服务器，本地解包后全部哈希匹配。

## 热点结果：证据与不能推出的结论

预定空间统计区域为448画布：外缘14px；新反射条带左12px/下8px；四crop内部边界x/y≈192、256各±14px。条带面积不同，不能直接拿各区域的响应总量作无面积校正的强弱比较；区域也可重叠。统计用最终融合地图，不是未保存的逐crop feature。

| HiFusion最高响应位置 | clean | shift |
|---|---:|---:|
| capsules全部正常图，外缘14px（180次） | 1/180=0.56% | 80/180=44.44% |
| capsules稳定新增FP，外缘14px（9次） | 0/9 | 8/9=88.89% |
| capsules稳定新增FP，新反射条带（9次） | 0/9 | 7/9=77.78% |
| chewinggum全部正常图，外缘14px（150次） | 0/150 | 0/150 |
| chewinggum稳定新增FP，新反射条带（51次） | 0/51 | 0/51 |

这里9/51等是同一图跨三个seed的重复判断，不能当9/51张独立原图。

**capsules：图像左边缘的局部响应放大得到直接支持。** `062/286/402.JPG` 三张原图的clean/shift W/H/L/HF图均已观察，shift crop出现明显左侧热点，且HF最高点大量进入反射条带。此现象支持优先审查原图边界/补边与crop交互。它仍不是“反射填充是唯一原因”的证明：没有改填充方式的反事实，也没有shift keep；某些whole图亦出现边缘响应。

**chewinggum：热点围绕物体支持区域左侧、下侧及其外侧，不是画面反射边界。** 三seed全部正常图没有最高点落在画面外缘14px；已观察全部24案例联系图及`377/400/084`详细对照，Hi/Lo都有条带式响应增强。内部crop边界14px条带的平均质量占比约43.80%→43.35%，最高点落条带比例50.00%→19.33%，没有支持“新增热点集中在内部裁块接缝”的简单解释。位置/采样相位与foreground支持的交互仍需区分。

“物体边缘”只作热图形态描述，不能冒充精确GT边界：用RGB亮度>128得到的辅助白色物体mask，其±14px边界带只覆盖17个seed17稳定FP中的5个最高点，另一些响应在物体更外侧。该阈值仅用于事后可视化核查，**没有进入配准或新方法**。精确PCA边界归因仍缺证据。

**读出归因修正：不是一个坏像素的max独自驱动。** 取回的20张稳定新增FP在seed17的shift下，**20/20最终分数均由标准化top1%读出胜出**，并非max分支。因此删max不能直接消除这些误报；热点形成的高响应区域已经影响到top1%均值。不能由此推广为其余seed都一样，本地组件复算范围明确为seed17。

| seed17稳定FP | clean z_top / z_max中位数 | shift z_top / z_max中位数 |
|---|---:|---:|
| capsules，3图 | −0.006 / 0.983 | 7.585 / 4.939 |
| chewinggum，17图 | −0.216 / −0.309 | 3.174 / 1.548 |

[热点完整汇总](hotspot_summary.csv)、[全seed逐图空间统计](data/hotspot_metrics.csv)、[读出分解](readout_components.csv)。峰值和区域响应质量只是定位诊断，尚未将top1%具体像素完全作因果分解，不能将峰值统计等同于全部报警贡献。

## 只用正常fit的配准预检

方案在真实配准前记录到 [registration_plan.json](registration_plan.json)，源码SHA绑定。固定实现：448灰度、Gaussian sigma2、Hann窗、FFT归一化phase correlation、3点亚像素峰值；每seed四张正常reference对首张anchor做整数平移，按有效区域median成template。对每类50张normal-fit原图生成九个预定平移（x∈−12/0/12，y∈−8/0/8）；先在原图做整数位移和reflect101，再缩至448。

量化 **估计位移的相对等变误差**：

`e = max_abs(t_hat(shift(x)) − t_hat(x) − known_shift)`，单位whole448像素。

这不要求不同正常图之间存在已知真位移；也不证明绝对配准正确。95%误差≤1px和回退率≤5%沿用前轮准入门槛。具体回退条件本轮预先固定：PSR低于clean-fit的5%分位数，或估计平移使画布有效面积损失超过5%。回退率为这套保守规则的结果，不应解释成不可避免的信息损失。

| 类别 | seed | 非零位移检查数 | 误差median | 误差p95 | 回退率 | 准入 |
|---|---:|---:|---:|---:|---:|---|
| capsules | 17 | 400 | 0.063 | 108.11 | 92.75% | FAIL |
| capsules | 29 | 400 | 0.057 | 105.99 | 89.75% | FAIL |
| capsules | 43 | 400 | 0.064 | 96.14 | 88.25% | FAIL |
| chewinggum | 17 | 400 | 0.109 | 6.92 | 52.75% | FAIL |
| chewinggum | 29 | 400 | 0.129 | 5.95 | 52.75% | FAIL |
| chewinggum | 43 | 400 | 0.126 | 7.77 | 51.25% | FAIL |

含identity共2700行，去掉identity为2400次检查，底层仅100张正常fit原图，跨扰动与seed相关。置信度下限也由fit产生，本轮是开发预检，不是独立泛化测试。normal_threshold50全程未参与注册计算。

**大部分时候小误差，少数时候突然跳到别处，是主要问题。** 只看median会误判成功。capsules的正常图胶囊排列并不是同一模板的整体平移，median template有大量重影；相似局部物体可能对应多个相关峰。chewinggum虽然主体较规则，但背景纹理、大小/形状变化和template处理也会令全图相关峰不稳定。照片支持这些机制解释，但还没有把各因素做独立因果消融。

正控制：直接用该图自身clean版本作为模板，已知平移的p95误差只有capsules **0.036px**、chewinggum **0.015px**；合成数组的九种平移也全部<1px。因此不能把cross-image失败简单当作平移符号或实现完全失效。该控制借用了测试时不存在的同图clean版本，**不能当可部署方案**。

正常fit失败案例：capsules `493.JPG` 已知(+12,−8)，估计相对误差191.93px；chewinggum `118.JPG` 已知(+12,+8)，相对误差198.64px。没有根据这些失败再改窗口、模板、阈值重试“刷过”准入。

## 本轮决策

- **停止当前全图模板配准版本，不提交GPU运行。** 不放宽1px/5%门槛、不把回退到whole后的原baseline表现称作crop提升。
- capsules下一步宜优先验证画布边界/有效像素与响应读出的处理，不能直接裁掉边缘，否则可能丢失真实边缘缺陷；需要保留whole兜底并单列边缘异常召回。
- chewinggum可以另立normal-only前景轮廓/质心定位方案，减少背景纹理对配准的影响，但本轮未实现、未验证；不要据这组已见测试图调整规则。其高响应仍需检查keep/patch相位，不把“物体边缘有热点”等同于已找到唯一原因。
- 按原图分组的扰动校准仍可作为后续独立对照，不能修复capsules的排序退化，也不保证召回保留。原方案的数学条件没有被本次全图模板满足。

## 文件与复现

- [取回脚本](export.py)：远端仅CPU读取/校验冻结源，私有临时目录输出；[导出回执](data/export_receipt.json)。
- [配准程序](preflight.py)、[正常fit逐图结果](registration_cells.csv)、[配准回执](registration_receipt.json)。本地Python：`/Users/kaigeliang/course/y3/cv/lab/lab6/.venv/bin/python`；仅NumPy/SciPy/Pillow，未导入torch。
- [热点绘图](plot_hotspots.py)、[组件核查](finish_analysis.py)、[24例联系图](plots/all_cases_contact.png)、[正常配准失败图](plots/registration_failures.png)。每张详细图的同一arm在clean/shift共享色限；联系图逐图归一，只判断形状位置，不比较强弱。
- [capsules 402详细图](plots/capsules_402.png)、[chewinggum 377详细图](plots/chewinggum_377.png)。24组详细图均在plots目录。

CPU配准约52.56秒；其余导出/传输/校验/绘图另计。原实验未改，结果均在ignored cache；无commit、push。报告是本轮唯一阅读入口，冻结机器协议/数据附件单独保留用于复算。
