# ContextNormal 小规模机制检查

状态：COMPLETE / NO_ADDED_VALUE_ESTABLISHED_FOR_CURRENT_CONTEXT_ROUTE。用户2026-10-25授权的有限机制验证已完成；不调参数，不改骨干，零训练/新encoder/GPU。当前ContextNormal路线不晋级、不扩实验。结果是小样本development诊断，不证明Context普遍无用；严格“纯正常周围→异常中心”机制仍因适用样本不足而INCONCLUSIVE。

## 结果与证据

`OUR_EXPERIMENT / VERIFIED_WITHIN_SCOPE`：冻结8正常+8异常，每图一个点，64个参照均在隐藏分数/方法且遮住中心3×3后作结构评价，先以提交`c2ef7f9`封存再揭示。正常位置与对应异常图采用相同tile/row/col，但不同图像并非真实配准对。视觉评价由同一Codex完成，不是独立人工gold。

| 固定诊断 | ContextNormal | CenterNormal |
|---|---:|---:|
| 全16点局部AUROC | 0.859375 | 0.968750 |
| 两个Context参照均adequate的12点（7正常/5异常） | 1.000 | 1.000 |
| 32个参照：adequate / questionable / wrong | 27 / 5 / 0 | 15 / 6 / 11 |
| 原局部门槛支持：8正常 / 8异常 | 6 / 0 | 7 / 1 |

结构匹配更合理没有转化成额外区分收益。成对bootstrap局部AUROC差值Context−Center为−0.109375，95% percentile区间[−0.375, 0.03125]，不能据此宣称总体显著优劣。Context在一个缺陷点上阻止了正常支持，同时比Center多拒绝一个正常点；这不是整图误报/漏检改善。全部点、原距离、参照与条件子集均保留于[evaluation.json](evaluation.json)，图见[local_distances.png](local_distances.png)。

两个具体限制：正常0964点的Context中心距离0.776高于本轮全部异常点，且环/中心精确边界位置仍存疑；正常0648点的Context距离0.540越过原阈值，而Center距离0.005。粗结构相似不能认证中心token对应正确，也不能据此断言骨干损坏。

**假设适用范围：** 8个异常图只有020.JPG存在中心GT>0、外环GT=0的完整网格候选（2个）；其余7图分别检查全部完整网格后均无此候选。本轮按预定回退规则保留，不换例；所选环GT覆盖6.5%–28.8%。因此纯正常context机制不能从这批点得到充分因果检验。DINO的环特征本身也可能通过attention看到中心。GT选点只用于诊断，不能作为部署策略或阈值拟合依据。

CPU匹配150.86秒、峰RSS139,517,952 bytes；66份H数组file/payload哈希、16个RGB及64个H视图像素哈希通过。64个返回参照用另一FP64数值路径复算，最大误差3.71e−7；未独立重跑全库最近邻。另用像素积分图复算GT中心/环覆盖及选点，用秩和公式核对AUROC，见[verification.json](verification.json)。这是同任务检查。2026-10-27集成时从本地保留材料复核7份Git记录身份，并重新执行评价、GT像素选点及秩和审核；评价结果一致。该复算仍不等于独立人工科学验收。

证据入口：[选样](selection.json)、[揭示前视觉记录](visual_annotations.json)、[匿名映射](blind_key.json)、[CPU回执](result/receipt.json)、[匹配记录](result/matches.json)、[选点](result/points.json)、[执行日志](run.log)。

问题：在新的逐图诊断样本中，结构对应是否可靠？对应可靠时，现有中心特征能否区分正常位置与真实缺陷？上下文检索是否比直接中心检索提供额外信息？

## 固定范围

- candle、clean；按固定SHA排序取8正常+8异常，排除前25组合和之前88例视觉atlas出现的query身份。所有来源仍为已暴露development，不是独立确认集。
- 一个异常图选一个完整邻域内的GT中心；优先外环GT为空的候选，再取中心GT占比最大者；并报告无干净外环的情况。对应正常图使用同一个tile/row/col。GT定位是诊断oracle，不是可部署检测器。
- 复用冻结DINOv2 H缓存及原50张normal-fit参照；ContextNormal和CenterNormal均调用原CPU检索代码，原阈值仅作描述，不拟合新阈值。正常图参与点位评估，不能由此计算整图检测性能。
- 在看本轮距离前，遮住中心3×3 token，以随机匿名顺序查看两个Context和两个Center参照；按外部结构给出adequate / questionable / wrong，以及原因。评分隐藏，不称独立人工盲审；这是同一Codex模型的遮分视觉检查，ViT特征自身仍可注意到中心。
- 检查16个中心、64个参照。至少4正常+4异常具有两个adequate上下文参照，才解释该条件子集的区分能力。预先选定的全部16例仍须披露；不能换样本或把条件子集当无偏性能。

## 判断边界

固定点位的距离排序AUROC仅为描述性诊断，比较Context中心距离与直接Center距离；报告每个样本、固定阈值支持及两者成对差异，不扫参。按8个位置配对作2000次bootstrap（seed=20261025）描述AUROC差值不确定性；不把小样本置信区间当正式泛化结论。若可靠对应不足，结论为对应验证INCONCLUSIVE；若对应可靠但上下文仍未提供优于直接中心检索的信号，则不再优先推进当前ContextNormal机制。即使本轮结果正向，也只支持另行设计独立开发验证，不构成方法GO或CVPR主张。

CPU匹配上限：1200秒、最多2个BLAS线程、峰RSS目标2GiB；新GPU/encoder预算0。失败保留日志，不自动扩预算或换样本。原始RGB、mask、特征不入Git，保存本地任务证据目录；机器选样/协议及结果通过本入口交付。

## 复现与交付位置

2026-10-26授权清理已退役下列kliang-server正常/测试H缓存；原路径仅标识历史来源。以下本机图证仍保留，本轮CPU数值复核使用其原始mask和封存匹配记录；全库匹配复现需重新准备已删除的H数组。Git中的协议、选择、视觉标注和数值回执保持原字节。

协议/runner在运行前提交`726eaab`；原core来自`33077a45fd029124fe433cc69385ac1b2fd76254:scripts/research/context_normal_core.py`（`research/rank-error-bridge`，另一个研究PR的冻结来源），字节哈希写入selection。本分支从dev创建，没有复制或修改该冻结源码；可用`git show <commit>:<path>`导出到仓库外再运行，不能静默替换成后来版本。

- 本机完整图证：`/Users/kaigeliang/course/y3/cv/outputs/contextnormal_mechanism_20261025/review.html`。保留16张遮分图、16张揭示图及2张GT核对图；原始数据不提交Git。
- 远端原始CPU运行：`kliang-server:/data/disk1/home/kgliang033/runs/context_normal_mechanism_20261025_v1/`，含冻结runner/core/selection、日志、result。
- 原正常缓存：`/data/disk1/home/kgliang033/runs/cvpr_feature_controls_normal_v1_20261024/export`；测试缓存：`/data/disk1/home/kgliang033/runs/context_normal_test_export_20261025_v1/export`。raw来自同主机项目`data/visa_course/raw`。mask内容在本轮哈希封存，未声称重新追溯其全部上游转换链。

数值复核使用`python scripts/research/evaluate_context_mechanism.py --root <完整证据目录>`及`audit_context_mechanism.py --root <目录>`。可视化使用`render_context_mechanism.py --root <目录>`（有封存视觉记录后才可加`--reveal`）与`package_context_mechanism.py --root <目录>`；依赖NumPy/Pillow，汇总图另需Matplotlib，字体路径目前为macOS Arial。

CPU matcher入口为`check_context_normal_mechanism.py --selection <selection.json> --core <冻结core.py> --raw <raw根> --normal-export <正常export根> --test-export <测试export根> --output <新目录>`。固定2个BLAS线程、外层timeout1200秒，拒绝覆盖已有matches。不得把复现命令视为新一轮扩跑授权。
