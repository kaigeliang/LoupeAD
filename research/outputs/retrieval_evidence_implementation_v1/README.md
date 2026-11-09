# 检索条件证据解码器：实现与CPU资格

**IMPLEMENTED / CPU_QUALIFIED / REAL_EXPERIMENT_NOT_RUN。** AB-016，用户最新指令“开始实现吧”。已实现核心架构、八个对照头、正常来源/代理、训练/proxy验证及完整12臂预测封存和GT评价调度；完成必要CPU资格。不启动backbone提取、辅助图像读取、训练、GPU、新训练检测臂评价或全量。冻结[原设计](../retrieval_evidence_design_v1/README.md)及其协议/审查保持原字节，当前状态只维护[TASKPLAN](../../../TASKPLAN.md)。

任务分支`research/retrieval-evidence-implementation`基于`2ab28f290d1d94ea56849acaeb8f4b37eaef66aa`，依赖未合并研究链；不合并dev/main、不修改报告。[实现契约](implementation_contract.json)（SHA1ab92131）允许metadata/CPU资格，拒绝encoder/training/target_scoring/GPU；原12核心源码和10输入保持不变。新增调度/评价/测试4模块及3依赖另由[未来实验模板](experiment_template.json)绑定：16源码＋13输入，`execution_permitted=false`且所有实验权限为false，不覆盖旧契约或授权真实执行。未来必须另建显式run contract，绑定此模板SHA及实际辅助来源SHA。

## 实际实现

代码入口在[scripts/retrieval_evidence](../../../scripts/retrieval_evidence/)。

| 模块 | 实现内容 |
|---|---|
| [core.py](../../../scripts/retrieval_evidence/core.py) | 3×3查询/参考非线性比较器、四来源集合解码、八头信息消融、paired BCE/概率正则、FP64原距离上的有界修正；输入detach，最后层zero-init |
| [retrieval.py](../../../scripts/retrieval_evidence/retrieval.py) | 原全bank FAISS 1NN单独保留；每来源全8角度/全部空间token取top4，跨第4名tie重查并按angle/token排序；无ref keep。越界邻域valid-mask，无环绕；错配在整图kept-cell×rank上半移后才抽minibatch |
| [data.py](../../../scripts/retrieval_evidence/data.py) | 23类×12候选的元数据选择，排除新20cal和旧cal/validation/normal_threshold、同字节/解码hash冲突；1query+4+4原始来源拆分、val仅query、确定性paste/erase/gamma/scratch代理及标签/对称hard-normal采样 |
| [features.py](../../../scripts/retrieval_evidence/features.py) | 受权限和来源资格阻断的官方本地骨干cache builder、2622视图固定计划、逐源输入/特征hash与proxy记录、normal-only FeatureRepository；未运行或加载backbone权重 |
| [training.py](../../../scripts/retrieval_evidence/training.py) | 8头各2000更新/固定最后checkpoint；所有头同episode/采样顺序，zero-positive在输出和optimizer之前停止；当前入口先拒绝，不发生优化更新 |
| [validation.py](../../../scripts/retrieval_evidence/validation.py) | 69个val原图×5视图，source-exclusive双bank概率一致性、normal尾部与cell-micro proxy AUROC；只诊断、禁止选checkpoint，非真实缺陷指标 |
| [evaluation.py](../../../scripts/retrieval_evidence/evaluation.py) | exact native格—GT像素正面积支持定义、row-major tie、成对新增/移除FP和救回/丢失异常、逐类GT支持救回≥全部新漏检；纯函数，无GT文件读取 |
| [runtime.py](../../../scripts/retrieval_evidence/runtime.py) | 冻结输入/源码权限门、首尾hash、独立CPU期限/RAM/线程限制，以及未来必须共享时钟/forward/update的WorkflowBudget（当前不能启用） |
| [experiment.py](../../../scripts/retrieval_evidence/experiment.py) | 完整aux encoding→8头last2000＋proxy-val→587 mid提取/资格或已资格复用→80cal→379test→封存→GT评价；独立执行契约限定scope/模板/源SHA，退出恢复CPU契约；CPU6/OpenCV1/指定GPU及资源快照，所有阶段共享预算，失败保留、不自动重试 |
| [sealed_evaluation.py](../../../scripts/retrieval_evidence/sealed_evaluation.py) | 先核五份JSON＋459数组的完整seal/角色/20cal/分数及checkpoint，再GT开封；正常mask强制全零，精确Pixel AP/AUROC、4连通组件等权AUPRO@.30、图像指标、11组成对变化与2000次原图bootstrap；不从GT外自动推断背景 |

完整调度已实现并经合成数据验证，但**真实12臂端到端运行未完成**：276辅助图尚未取得资格、完整四类mid未提取、训练和真实评价均未执行；实际时长/显存可行性未测。旧指标不变，不因代码齐备就声称方法有效。

## 实现时明确的接线

- `H=T+FFN(LN(T)), T=Q−Attn(LN(Q),LN(R),LN(R))`；关系的第一96维为`sum(valid_query_H)/n_valid`，只归一一次，确保查询另外8格实际参与。
- query-only同时擦除参考features、distances及真实参考valid mask；distance-only同时擦除所有查询/参考features和边界元数据。保留的固定relative fixture不依赖bank，防止信息消融旁路。
- distance-only显式读取原`d0`及16个匹配距离，`logd0`占关系pool的第0维。B发现原距离FP64与head FP32混合会报错，现仅该辅助标量cast，最终原距离仍保留FP64。
- FAISS轻微负数仅在辅助log输入处clip到0，原base不变；低于−2e-5拒绝。`z=0`不改原格图精度或keep。pair仅regularizer，不保证reference依赖、语义识别或真实缺陷保护。
- scratch val采用any-positive occupancy，训练paste/erase采用≥0.5占比；mask标操作覆盖区域，可能合法正常或changed_pixels=0，原样记录而不按结果重采样。

## 验证与证据

已完成A最终31项合成CPU整合回归（Linux，0.915秒/exit0）、B14项独立核心检查及B先前4项调度保护门检查。B编写的评价器有7项toy，A已独立审读数学/角色/封存语义并将这些测试纳入31项；不把B自己的测试冒称A另写的独立oracle。[B核心审核](b_review/implementation_review.json)、[新增调度最终审核](b_review/experiment_review.json)、[评价器交付](b_review/sealed_evaluation_delivery.json)及[A集成审核](a_integration_review.json)分别绑定实际范围。调度最后模板SHA门由B静态增量复核、A最终整合测试，不说B四项重跑了最后源码。

1. A的[行为测试](../../../scripts/retrieval_evidence/test_core.py)覆盖八头恒等、非零输出下信息消融、每个非中心查询邻居可影响输出、输入冻结/source排列、全空间tie/矩形边界/整图shuffle、来源/代理/sampler、GT支持及zero-positive/权限前置。
2. B在独立/tmp脚本测试，不重复A的真实缓存重放。源码与契约绑定、FP64、梯度hook、GT面积brute oracle等单列，不冒称重复全量像素审计。
3. CPU官方资格为**8个正常cal×最多8格实际head forward＋全459原官方NN/zero-correction代数重放**；全587特征首尾SHA、四类各20cal q95和native/rendered读出检查。不声称完整head在459图推理，也不是新增方法性能结果或fresh encoder复现。
4. 本地macOS的FAISS/OpenMP179及退出挂起记录保留；A初次16断言虽打印OK但进程未正常退出，终止自有进程后不计为PASS。B在本地也遇环境错误；最终测试使用已有`aiaa3201-p1p2` Linux环境，没有安装/改环境。

官方资格[实际回执](cpu_validation/official_identity/qualification.json)为`CACHED_OFFICIAL_IDENTITY_PASS`：459条native/rendered最大误差均0、四类20cal阈值完全一致、587特征首尾hash不变、8normal probes共64格actualhead输出0。评分资格内部545.48秒，含进程启动/18unit/metadata的[外层工作流](cpu_validation/cpu_workflow_receipt.json)557.48秒，低于1800秒；不是新方法推理速度。B仅做[JSON/身份回执独立复核](b_review/qualification_receipt_review.json)，没有重复原特征重放。[资格复用说明](qualification_reuse.json)记录新增4模块后原12源码逐字节不变，因此不重复459NN；补充模块单独31toy及模板绑定。

PRO按每图4连通GT组件等权，所有正常及异常背景像素等权作负例，精确weighted ROC线性截断FPR=.30后归一；ties定义已固定，未实测大图排序成本。bootstrap只给FP/FN/macro FPR/Recall区间，Image AUROC/AP和pixel指标是点估计，不能称全指标都有CI。共享head-only计时包含gather/H2D/forward/D2H、不含encoder/NN；缓存官方不是同设备fresh单方法速度对照。

## 数据和对照资格

辅助276正常来源仅生成`METADATA_CANDIDATE_NOT_IMAGE_QUALIFIED`名单；207fit/69proxy-val。元数据没有capture/near-duplicate-group证据，当前文件bytes也未重新核验。不能把旧byte/decoded hash无冲突当near-duplicate资格；`FeatureRepository`/encoder/training均在使用前拒绝未资格来源，当前契约也直接拒绝这些操作。

原587whole缓存只有`features/grid/input_sha256`，无mid。此前BNM/dual仅capsules/cashew，crosslayer旧缓存也不能覆盖当前四类全部cohort。[B静态审查](b_review/static_pre_review.json)列明重合限制。新简单对照明确采用层[5,11]、各自L2/独立全bankNN后逐格0.5均值、native top1%、各自20cal q95；不能偷换成旧几何均值max＋OR。预留587次mid提取仍属于未来预算，没有启动。

未来模板显式记录旧结果key别名`AD_official_native→AD_official`、`CropFusion_K_Hi→CropFusion_K`。Hi/Lo保留真实原尺寸平滑map的top1%读出，不伪造native格；官方/simple/八头用native格读出。各自20cal q95，GT支持按实际参与读出的native格或pixel计算，不混用粒度。

## CPU入口与执行边界

```bash
python -m unittest scripts.retrieval_evidence.test_core -v
python -m unittest scripts.retrieval_evidence.test_core scripts.retrieval_evidence.test_sealed_evaluation scripts.retrieval_evidence.test_experiment -v
python -m scripts.retrieval_evidence metadata --output /fresh/path/auxiliary_candidates.json
python -m scripts.retrieval_evidence qualify-cache --output /fresh/path/official_identity
```

使用现有包含torch/numpy/faiss/scipy/sklearn/OpenCV的环境。真实缓存资格只能在pinned路径存在的服务器运行，禁止静默换文件。资格CPU最多6线程、OpenCV1、16GiB RAM；外层1800秒包含unit、metadata及cache资格，失败不自动重试。元数据文件和资格输出必须fresh，保护旧结果/报告。

未来需先形成真实辅助来源资格与显式执行契约，复用或按预算补齐mid缓存/深浅一致性。调度入口为`python -m scripts.retrieval_evidence.experiment --contract /path/to/approved_run.json`；当前模板会在任何模型/图像操作前拒绝。新的运行指令须覆盖额外276正常及冻结预算；当前代码实现/CPU PASS都不代表训练、方法效果、全球原创性、鲁棒性或完整27类验证通过。原课程报告/旧实验/数据/权重不动；本轮传输临时包与pycache归档后精确清理，四份实际CPU source快照和CPU结果留服务器复现。
