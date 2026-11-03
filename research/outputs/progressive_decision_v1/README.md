# 渐进判定可行性

本轮用户授权：在固定正常上下文 NO_GO 后，验证“判定确定即可停止”的新方向。当前 PLANNED；不是已有提速或原创性结论。不重启旧方法，不更改旧结果。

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
