# 渐进判定可行性

本轮用户授权：在固定正常上下文 NO_GO 后，验证“判定确定即可停止”的新方向。冻结 `728124e6215ed096f9b678287683a77f7f76d435`；**COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**。两阶段运行及独立结果审计完成，固定配方没有速度收益，不扩展或扫参。旧方法及结果保持。

## 实测结果

32张历史开发图（16正常、16异常），每臂3遍，共576次检索计时；额外审计/预热调用不进入计时。所有守约臂与官方判定一致，正常误报0/16、异常漏检3/16。仅返回二分类，未宣称精确分数、AUROC或热图保持。

| 策略 | 平均检索与判定 ms | P95 ms | 提前停止/32 | 判定不一致 | FP / FN |
|---|---:|---:|---:|---:|---:|
| 完整batched GPU | 3.045 | 4.371 | 0 | 0 | 0 / 3 |
| 原CPU FAISS | 972.511 | 1887.771 | 0 | 0 | 0 / 3 |
| 单组近似，无保护 | 23.573 | 32.071 | 32 | 1 | 0 / 2 |
| 仅上界早退＋回退 | 24.493 | 31.576 | 17 | 0 | 0 / 3 |
| 等patch预算轮转 | 41.348 | 81.833 | 19 | 0 | 0 / 3 |
| 候选：区间引导调度 | 48.283 | 99.157 | 19 | 0 | 0 / 3 |

候选虽然平均仅计算全搜索42.93%的距离对（含回退），检索判定耗时却为完整batched GPU的15.86倍，并比简单upper-only更慢。全部16正常图可提前停止，但候选正常图均值23.79ms，对完整GPU2.96ms；异常图72.77ms，对3.13ms。GPU调度、FP64界限和多组小矩阵计算的合计成本超过省下的距离计算；尚未对候选内部各子项单独profile，不能把差额定量归给某个算子。

19个提前停止全部是官方判为正常的图：16真正常＋3原有漏检；13个官方报警全部回退。对这些报警，最后整图下界仅为阈值的1.2%–10.6%，无法从下界确定报警。引导调度相对upper-only只多提前停止2张，轮转也达到相同19张；未证明复杂优先级的价值。单组近似多检出1张异常，但违反判定保持契约，且仍慢于完整GPU，不能据此改选候选或宣称检测收益。

## 官方流程耗时与可优化空间

同A6000、2CPU线程、8张相同开发图×3遍，另2预热，共26forward。以下是逐组件同步的共享设备测量，非连续吞吐或独占测量：

| 组件 | 平均 ms |
|---|---:|
| RGB解码 | 9.632 |
| 输入预处理 | 33.297 |
| DINO encoder | 13.267 |
| PCA前景掩码 | 17.456 |
| 完整GPU最近邻 | 3.304 |
| 原生尺寸热图后处理 | 74.564 |
| 分类流程观察总耗时 | 79.569 |
| 含热图观察总耗时 | 154.221 |

搜索仅占分类约4.15%；即使消除全部搜索，按本次拆分也只有约1.043倍空间，达不到预设1.2倍。官方原CPU FAISS在同8图的cached search约1167.6ms；GPU后端带来的红利与新算法分开，不能把候选相比CPU的优势当作渐进机制收益。

按冻结公式，在相同8图上以profile公共开销加各臂cached整段判定时间：完整GPU **78.739ms**，upper-only **100.695ms**，轮转 **114.141ms**，候选 **118.674ms**。候选预测speedup **0.6635倍**，即耗时约1.51倍；这些是**投影估算，不是候选端到端实测**。未通过初筛，因此没有继续集成完整推理或扩展类别。

一次性索引构建capsules0.712s、cashew0.269s，未计入稳态检索。screen中各臂共享驻留候选索引，peak字段不能解释为各方法独立显存对比。官方profile另有干净的model＋单类bank峰值。

## 证据与运行成本

原始结果：[screen.json](screen.json)、[profile.json](profile.json)、[pipeline状态](pipeline_status.json)；执行前独立复核：[pre_review.json](pre_review.json)。每步patch上下界、26份新profile地图/掩码、两类完整索引数组保存在协议指定服务器run；compact结果在本入口，原BNM大特征/库按父协议只读复用。

[独立结果审计](audit/receipt.json)通过6,609项检查、1,235个数值比较，最大差2.274e−13；241步区间/134,266个patch区间均覆盖原官方距离，26份新profile地图/掩码/分数及forward ledger复核通过。2个bank完整半径直接重算最大差1.11e−16。零区间违规、零判定不一致和早退比例三项通过；≥1.2×速度与优于upper-only两项失败。结果核验通过不等于方法有效。

两阶段进程总227.07秒（profile44.83秒，cached screen182.24秒）；screen内部记录178.98秒。新encoder共26次，远低于32上限；screen零新encoder、零GT mask解码、零模型训练。没有追加重跑。结束GPU快照1MiB/0%，自己的GPU进程均已结束。

[同步核验](transfer_receipt.json)确认8份compact产物与服务器SHA一致、冻结生产源码未变。CPU合成区间86项、profile4项及审计器12项/4项拒绝通过；完整CPU检查141 passed、7 skipped及后续自检通过，见[cpu_checks.log](cpu_checks.log)。首次在已安装Torch的环境合并运行旧测试，6项CPU边界检查因其他测试预先导入Torch失败；保留[cpu_checks_initial.log](cpu_checks_initial.log)，仅把该边界测试拆到独立Python进程后通过，没有修改冻结实验源码或放宽断言。新审计器selftest接入轻量CI。

## 固定问题与预算

保持原 DINOv2-S/14、448 几何、完整 K4×8 rotation 正常库、PCA 前景及 full-grid top1% 聚合。复用 BNM 两类 capsules/cashew、seed0 历史开发特征；每类按文件名取8正常＋8异常，共32图。每类20正常校准分数原样复用，q95 linear、strict > 阈值；校准不进入聚类或memory。不存在新测试/独立确认。

候选仅返回二分类判定。完整分数、AUROC、精确热图不属于提前停止的输出契约。正常误报与异常漏检均评价。cached 检索计时与完整图像流程分开；不能拿省略热图的流程同包含热图的历史170ms直接比速。

reference-only固定64组、10轮Kmeans、seed20261103、4096训练向量；全部库成员保留并计算FP64覆盖半径。每patch先查最近中心所属组，利用全库距离下界、已查成员距离上界构造整图区间。最多4轮，每轮优先128个可能影响top1%的patch，其余完整回退。对照：完整batched Torch、原CPU FAISS、一次近似分组、仅上界正常早退、等128 patch预算轮转推进。无测试驱动参数搜索。

原CPU FAISS整图调用与子集Torch运算不保证逐值相同。norm≤1.001、无TF32/降精度、常规FP32归约假设下，单路径距离guard=2e−4；FP32候选跨官方路径须双倍guard。FP64球界外扩1e−10。所有保存阶段区间再对官方patch值逐项审计，审计真值不进入调度器。此为条件数值保护与实测审计，**不是形式化CUDA认证**。

## 执行及停止

- CPU合成检查覆盖直接FP64 oracle、strict ties、背景零值/full-grid k、回退和重复成员。
- GPU cached screen最多900秒/4GiB，零encoder；每图每臂3遍，按图/遍轮换顺序，审计运行作为不计时预热。计入候选边界、调度、fallback，分开记录一次性索引成本和所有持久GPU内存。
- 两阶段外层进程合计硬上限1200秒，包含模型加载与输入核验。官方profile最多32次forward/300秒：两类各2正常＋2异常、3遍及每类1预热，预计26forward。拆分decode、prepare、encoder、mask、matching、score、map。共享GPU状态留档。
- 零区间违规、零判定不一致是硬门。只有候选比简单upper-only更快、至少25%早退且预测同输出端到端≥1.2×，才值得集成实测；预测值不得当作实际提速。失败保存并结束固定配方，无自动扫参。

## 相关工作边界

球界/branch-and-bound已见Omohundro1989 *Five Balltree Construction Algorithms* pp5–6；阈值下的距离上界早退已见Bay & Schwabacher2003 *Mining Distance-Based Outliers in Near Linear Time with Randomization and a Simple Pruning Rule* §2/4/6。本轮仅探索固定AnomalyDINO聚合的patch/组联合调度与数值审计；不主张首次距离剪枝或已经成立的研究原创性。

原始文献：[Omohundro作者PDF](https://steveomohundro.com/wp-content/uploads/2009/03/omohundro89_five_balltree_construction_algorithms.pdf)、[ORCA NASA论文](https://ntrs.nasa.gov/api/citations/20030022754/downloads/20030022754.pdf?attachment=true)。复核范围为对应算法段，非全文审读。

## 复现入口

冻结参数见 `protocol.json`；代码 `scripts/research/progressive_decision.py`、`run_progressive_decision.py`、`profile_progressive_baseline.py`。服务器只读复用协议绑定的BNM输入，全部新输出进入独立run根；原始大数组/trace留服务器，compact回执和结果同步本入口。

运行入口分别为 `profile_progressive_baseline.py --protocol <protocol.json> --run <protocol.run_root>` 与 `run_progressive_decision.py --protocol <protocol.json> --run <protocol.run_root>`；外层冻结运行记录 `pipeline.py` 使用1200秒剩余预算依次调用。原run不覆盖；重新复现需另存仅更换run_root的协议并保留其哈希。独立CPU核验：`audit_progressive_decision.py --run-root <run> --protocol <protocol.json> --output <新审计目录>`。前两模块的合成检查分别用 `--selftest` 和直接运行 `progressive_decision.py`，审计器亦支持 `--selftest`。
