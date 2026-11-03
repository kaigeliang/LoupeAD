# 现代检测器对照与独立确认 v1

状态：**MODERN_MATRIX_COMPLETE_VERIFIED / MPDD_PRIMARY_AND_MECHANISM_COMPLETE**。协议冻结commit `c6062ae`，随后完成22组历史配对回放（零新forward）及MPDD新增643次前向（零训练）。没有用缺少独立数据的事实把旧数据重标为holdout。

## 冻结与复现

- [协议](protocol.json)：主检验AD common448 K1→4、3seed；次检验common/native各3seed的全部相邻K对，共18组，加AC common448→native518。全部15类、1725原图、1888原区域；保存阈值，any-hit/严格>50%，always/gated；零与反向符号区分。
- [启动回执](launch.json)绑定实际执行源码与协议hash；[完整结果](result.json)含390类配置detail来源哈希、22组×15类指标和正常/异常/区域四状态。
- 执行：`python3 scripts/research/audit_modern_confirmation.py`，需要只读kliang-server；不导入模型、不拟合阈值、不修改旧实验文件。

## 主检验和反证

AD K1→4的seed17/29/43在always-output下，any-hit净+183/+351/+275，>50%净+192/+331/+273；全部18组相邻K次检验的两项净变化也为正，gated同样为正。不能把模板对照的符号反转推广为现代检索器的普遍现象。主检验仍有any-hit损失33/21/20、>50%损失17/15/14，但均被新增成功超过；正常FP净增加4/5/17，不能称免费收益。

AC几何对照always-output any-hit净+12、>50%净−40；gated净−16/−47。AUROC91.29→91.55、PixelAP34.18→34.54、PRO.05 62.55→63.15，FPR4.077→1.006、recall67.13→65.68（百分制）。normal新FP0/消除12，异常新报警50/丢失80。地图、几何与独立校准阈值一同变化，非等实测FPR；不能把它叫作单独分辨率的因果作用。

以上MVTec数据早已评价；本轮只是在计算新配对区域结果前冻结分析，不构成新独立样本。AD参考增长与AC几何变化也不是同一种干预。

## 独立确认的数据门历史（现已完成，结果见下文）

按[MPDD作者仓库](https://github.com/stepanje/MPDD)指定全官方队列，预定AD common448 agnostic K1→4、seeds0/1/2、前20正常校准、剩余正常哈希排序嵌套参考；不训练，最多3000query/100reference forward、60 GPU分钟。必须先获得可核验原件、冻结hash manifest、查train/test重复与项目暴露，预测封存前不读test masks。

[数据访问回执](data_access.json)：作者SharePoint链接在Mac两种正常请求和kliang-server均403；范围明确的服务器副本搜索无合格MPDD命中。未完成内容/暴露资格，未运行正常smoke或正式推理。GPU资源只读检查有余量，不是算力不足；未终止或干预其他用户510MiB驻留进程。访问失败不是检测负结果。

当时的具体依赖（现已解决）：全量合法MPDD官方原件（train、test/validation和像素mask）或可访问的作者下载链接。取得后沿用冻结协议完成资格、正常smoke和有界推理；不得根据已知现代矩阵结果换数据集或调标准。

## 写作

现代支持与反证均进入[英文研究稿](../../../report/analysis.tex)的现代对照节，完整22行矩阵入附录。MPDD独立队列现已进入正文，支持与反证均保留。当前支持“操作依赖的异质性”，不支持“现代检测器普遍符号反转”或“新预测规则已验证”。


## 403根因更正（同日后续核查）

[请求对照回执](access_diagnosis.json)推翻了“需换作者链接才能继续”的阻塞判断：Python默认urllib没有CookieJar，分享链接302后丢失匿名授权Cookie，onedrive.aspx返回403；仅换浏览器UA会转微软登录；**保留Cookie后，两种UA都返回200 OneDrive**。Mac与kliang-server复现一致，页面标记anonymous guest，REST接口已经列出全部六类。无需登录、账号、修改权限或改VPN。此前`data_access.json`保留为历史失败记录，不删改。

最小修复：`urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))`，后续分享解析、目录查询与文件下载使用同一个opener/session。当时访问阻塞解除但全量资格与推理尚未完成；现已完成，见下文结果与执行回执。不能继续将此次403归因于作者或链接失效。

已在服务器读取`bracket_black/train/good/000.png`的64字节并确认PNG签名；原目录列出289文件。可复用修复客户端为`scripts/research/mpdd_source.py`（`--probe-normal`只读正常样本头，不解码图像或GT）。直接文件URL一次超时，REST文件端点成功；不将单次超时再误判为权限故障。

## 下载与执行启动记录（已完成）

用户已明确授权“下载然后做实验”。官方全量清单为1628文件、1,824,764,281字节。下载及后续实验已在服务器独立目录`/data/disk1/home/kgliang033/runs/mpdd_confirmation_v1`启动；原403回执仍保留。启动时尚未取得最终实验结果；现已完成，以下结果节与完成回执为准。

可复现入口：`scripts/research/download_mpdd.py`保留Cookie并按大小/SHA256断点续传；`mpdd_confirmation.py`先完整核验原件并仅解码RGB做重复组排除，再执行冻结正常校准和推理；`evaluate_mpdd.py`只有核验prediction seal后才解码GT。`run_mpdd_confirmation.py`串联各阶段，任何失败停止，不自动重跑推理。代码快照、协议及权重哈希随运行封存，所有大数据/地图留服务器，不进Git。

服务器回执：`data/inventory.json`、`data/download_manifest.json`、`qualification.json`、`normal_smoke.json`、`prediction_seal.json`、`evaluation.json`；按阶段产生，文件不存在代表未完成。`pipeline_status.json`与`download.log`用于实时状态，不能当作研究结论。

[初始启动代码封存](mpdd_pipeline_launch.json)、[项目暴露范围核查](mpdd_exposure_audit.json)、[最终执行核验](mpdd_execution_status.json)。旧下载PID与进度属于历史，当前主实验和补充分析均已完成。

## 阈值/响应补充分析（结果前冻结）

用户授权沿参考扩充机制继续。原主协议与运行源码保持不变；[补充协议](mpdd_mechanism_protocol.json)在MPDD预测前单独冻结，增加地图/阈值2×2交叉、20次配对leave-one-normal-out校准敏感度，以及旧地图空间集中度对低余量基线的风险预测比较。不得把新地图或GT区域的响应下降当作事前预测器，不拟合、不调阈值、不筛种子；未通过预设门槛即记录无新增预测价值。[启动封存](mpdd_mechanism_launch.json)。

下载基础设施因四路过慢调整为12路断点续传，旧日志和初始启动记录保留在服务器`acquisition/`，原科学代码目录未改；[续传回执](mpdd_acquisition_resume.json)。此调整发生在任何模型推理之前，不重启已执行的实验。

## 完成结果：MPDD与机制分析

状态：**COMPLETE_PRIMARY_AND_MECHANISM_VERIFIED / NO_ADDED_PREDICTIVE_VALUE_ESTABLISHED**。完整1628文件，888训练正常、458测试（176正常/282异常）、508原区域；RGB重复组0。578 query+65 reference forwards，零训练，GPU约106秒。见[核验回执](mpdd_execution_status.json)、[主结果](mpdd_evaluation.json)、[补充结果](mpdd_mechanism_result.json)。

| Seed | ΔAUROC(pp) | always any | always >50% | gated any | gated >50% | 正常新FP/移除 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | +8.21 | +13 | +30 | -1 | +23 | 7/23 |
| 1 | +8.60 | +53 | +40 | +25 | +19 | 7/4 |
| 2 | +9.18 | +52 | +47 | +35 | +40 | 11/5 |

**机制而非恒等式**：seed0充分覆盖成功数的地图/阈值2×2为111（旧/旧）、66（新/旧）、272（旧/新）、141（新/新）；对应正常图报警30/2/115/14。只下调旧地图阈值与联合更新不是同一正常成本。主队列充分覆盖净增在任何单个正常校准样本删去时仍为正，范围27–42/39–55/41–51。

**具体失败敏感性**：13个名义充分覆盖丢失出现次数只有2个对所有校准删一保持。metal_plate/seed1去掉正常校准011后，K4地图阈值0.32813→0.29602，地图不变，区域净−8→+7；但正常正像素1837→8612、带正地图正常图7→12，图像报警仍11/26。[完整正常成本审计](mpdd_normal_cost_audit.json)是结果后的成本披露，不冒称预注册，也不建议按GT表现丢弃校准样本。

**预测检验未通过**：只有metal_plate/seed1满足至少5丢失/5保留（8/25），集中度AUROC0.80，对照map/image低余量0.72/0.73；其余无足够事件，不能据一个小单元宣称泛化。既定三类/三seed门槛未过，不追加特征搜索。

**设计结论**：扩库与校准联合验收；记录正常校准影响范围；图像与空间误报成本分开；可事前测量阈值敏感性，但尚不能据此预测真实缺陷损失。不是新的安全参考选择方法，也未证明CVPR创新充分。


MVTec校准与空间代价的完整缓存复核已完成（零新推理/训练）：[审计结论与22对照全表](MVTEC_CALIBRATION_AUDIT.md)。直接先例核查后，结论为NO_NEW_DESIGN_LAW_ESTABLISHED；不把已知校准现象包装成新设计规律。
