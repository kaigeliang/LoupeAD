# 下一轮方向：定向文献与机制审查（本地，不推送）

日期：2026-10-23。范围为候选审查，不是新方法效果报告；未启动 GPU、模型 forward、参考检索或新测试评价。旧实验事实来自当前工作树冻结结论。只写此文件，不修改 tracked 文件。用户最新要求探索性负结果保留本地，覆盖旧文档中的默认里程碑 push 规则。

## 结论和优先序

**按现在能低成本证伪的顺序：①有真实 mask 的 query common-mode 正常图诊断；②参考局部密度/来源支持的 CPU 诊断；③原图对称裁块的独立 GPU 候选。按改善定位的信息来源强弱，③最直接，①最弱。** 不能把实验便宜当作更容易获得正结果；三项目前均为 OUR_HYPOTHESIS / UNVERIFIED。

| 方向 | 与失败路线的区别 | 关键证伪 | 正常预算 | 计算需求 |
|---|---|---|---|---|
| C：每张图减去可靠前景上的低尾公共水平 | 与 D037 固定空间正常背景模板不同；不改 DINO/NN，不选曝光状态，不加区域 max | 正常亮度偏移是否近似公共加性项；稀疏异常保留但弥漫异常消失；仅降低 FP 同时增加 FN 不算升级 | 沿用 K4 与原 50 fit / 50 threshold；query 自统计不增加跨图样本，但增加单样本自适应假设 | 有 native map+keep 即 CPU；不需新编码。只有 post-map 时不应冒充 native foreground |
| N：参考邻域尺度、支持与 hubness | 从正常 bank 几何解释 1NN 分数尺度，不是 RDR H/L 特征差分或 RHPM 曝光选配 | 来源排除后局部尺度是否稳定；与普通 top2、仅改 scalar 阈值/校准、打乱密度权重比较；不能压低稀有真异常 | K4 原图仍是 K4；8 rotations 不是32个独立来源。若用50fit扩bank，明确额外正常检索预算，另作方法 | 只有距离图不够；需 bank/query features 和 NN 索引。缓存齐全可分块 CPU；全 bank 两两距离代价大，先固定抽样 |
| L：原始 RGB 双侧裁块+整图上下文 | 在缩小之前读新细节，参考/query对称；不锁定跨尺度同一 NN，不以旧热图选 crop | 相同裁块/forward数的“先降448再恢复尺寸”细节剥夺控制；直接原图672；仅插值/平滑；背景误报及大缺陷完整性 | 同一批 K4原图裁块不是更多独立shot，但视图/feature/bank数必须报告；同50+50正常池 | 新 crop forward，需以后明确 GPU 预算；C块+整图约1+C次编码，NN/bank增长另计，未测速不给GPU小时承诺 |

## 1. C：common-mode 的数学结论与失效边界

令固定支持集 F（例如已缓存 PCA keep）中 n 个 native 距离按升序为 a_(1)…a_(n)，m=max(1,floor(n/2))。固定候选：

```text
b_F(a) = mean(a_(1), ..., a_(m))
C_F(a)(u) = a(u) - b_F(a), u ∈ F
```

建议首先把此量作为诊断与 image readout 候选，先保留原始定位图，从而不误称有新增空间信息。若同时输出校正地图，则背景如何定义、负值如何处理、top1%分母、最终插值/平滑均须先固定。

**可证明的性质（OUR_MATHEMATICAL_OBSERVATION）：** 对固定 F、任意常数 c，b_F(a+c)=b_F(a)+c，因此 C_F(a+c)=C_F(a)。同图内任意两个前景位置差值保持：C_F(a)(u)-C_F(a)(v)=a(u)-a(v)。这是严格的加性公共项消除，而非真实光照不变性证明。

**可证明的限制：** 对固定支持集、无 clipping 且所有评价像素都同减标量时，同图像素排序和 per-image Pixel AP 完全不变；跨图 pooled Pixel AP、共同阈值、image score可改变。如果只前景减标量而背景留0，会改变前景/背景排序；这时不能声称全图 per-image AP 必然不变，也不能把变化归为新增定位信息。最直接反例是异常仅产生全图 +δ：C_F(a+δ)=C_F(a)，异常被完整消除，故不存在不加假设的“缺陷保留”定理。

“只看最低一半”也不保证只看正常：其含义是**假设正常像素足够多且低分量仍由正常结构主导**，而非已经知道一半区域正常。即使异常面积<50%，若它改变特征全局上下文、发生于原本低分区域、使低尾正常排名改变，b也可能变。低尾均值对低侧污染/背景泄漏敏感；“robust”只能相对高侧少量污染，不是双侧任意污染鲁棒。

### 实现审查：不能把 a>0 无条件当 foreground

- `scripts/course/run_p3_af.py:164–168` 已显式保存 feature NPZ 的 `keep` uint8。优先读取相同图像/条件/448几何的对应 keep 并核验manifest/hash；无需新forward。
- 同脚本 `312–317` 的 AD native 距离是 `where(keep, clamp_min(1-max_similarity,0),0)`；`scripts/course/run_baselines.py:213–214` 同样先 mask 后导出。零值兼有被 mask 背景和合法零距离前景。因此 a>0 是 positive-support proxy，不是 mask 的无损恢复。
- 在原始 native 数值严格为正且能证明没有合法前景零值的具体缓存上，proxy可与keep相同，但必须逐图核验；不能凭理论假设。插值/高斯 post-map 的正值可扩散到背景，小正数进入低尾，proxy更不能解释为物体前景。
- 如果支持集跟随 a>0 变化，平移前后集合不同，前面的平移不变证明不再成立。对真实亮度扰动，PCA keep 也可能改变；这应单独统计mask面积/重合，而非隐去。
- 空支持集、样本太少、非有限数、原始map类型错误应显式报错或采用预定fallback，不静默减0。clip负值是另一个非线性算子，改变排序 ties，不应混入第一版。

### 最小正常图预检与控制

只用原50fit的 clean/bright/dim/shift配对地图，在原方法F、固定clean F与条件自身F下分别报告：公共水平变化 Δb、剩余分布变化、top1%和max变化、mask Jaccard/面积。低尾比例固定0.5，不按测试分数扫参数。若 Δb 不能解释正常扰动的主要分数变化，或仅mask变化造成“收益”，停止公共加性解释。

固定候选后再用原50threshold独立校准；clean阈值冻结后评stress，不按stress标签重定阈值。原top1%、原max、校正top1%、校正max为直接对照；若AD-P读出有两分支，必须重做相同fit标准化和threshold校准，不能只减原图分数但沿用原阈值。小/大缺陷按预定面积分层仅作诊断，不能分层选模型。image指标和joint检测+定位必须一起看，避免再次出现 RHPM/RDR 的FP下降/FN上升。

本轮定向检索**未找到足以确认该精确低半均值公式在工业AD中首创或有效的原论文依据**。没有直接文献匹配既不证明新颖性，也不证明值得发表。它是可解释且便宜的baseline变体，先研究机制，再谈贡献。

## 2. N：参考局部密度、支持和hubness不是同一件事

设归一化特征的距离 d(q,b)=1-qᵀb，b*(q)是原1NN。可诊断原始参考来源排除后的尺度：

```text
rho(b) = median of the k nearest distances from b to patches
         belonging to other ORIGINAL reference images
diagnostic score = d(q,b*(q)) / max(rho(b*(q)), epsilon)
```

这是“相对于该正常原型通常的跨来源变化，query偏离多大”的 OUR_HYPOTHESIS；不是 PatchCore 或 SoftPatch 原式。尚未选择k、epsilon或运行。需用normal-only预检固定并比较无归一化/普通top2/分来源支持，不能把kernel、密度、hubness全混在一臂。

重要方向性冲突：大 rho 常代表稀疏或来源不一致；除以rho会**下调**这类原型附近的异常分数，可能保护合法稀有正常结构，也可能掩盖真异常。SoftPatch反而用 outlier weight **乘以**距离以削弱被污染参考的吸引力。二者目标相反，不能以“文献用了密度”笼统支持除法。PatchCore的邻域重加权也不是简单除rho。

**hubness** 指某些 bank patch 被大量 query 选中。winner频率大可能只是合法重复背景/纹理，不等于有害hub。先在50fit按原始来源、前景面积标准化统计，不使用全测试pool拟合访问频率；若真用测试pool就变成 transductive protocol，当前不采用。只保存1NN map不足以重建这种几何。

K4下排除同源8旋转能防伪密度，但只剩3个独立图像来源，估计会很不稳定；不应把成千patch当独立样本报极窄CI。boundedCPU先固定normal query与bank patch hash抽样、来源映射、chunk和最大比较量；确认normal稀有结构被错判的机制后再考虑全量NN。

## 3. L：对称原图裁块的最强依据与代价

当前最直接的本项目证据来自旧RDR控制：原图672 R2相对旧A clean FN 265→239但FP 63→73；bright FP170→200。说明读取更高分辨率有可能改善检出，也已经显示代价。它是已有控制结果，不应改名为新正结果。裁块需要证明不是再放大同样误报。

冻结几何后从原图RGB裁块，query/reference均同样处理，保留整图上下文；不以GT或旧异常响应选择位置。共享crop bank与位置bank是不同机制，VisA多物体/位移可能违反位置对齐。第一版不强制锁定H/L对应，因RDR独立NN四条件FP/FN都优于锁定对应完整法。

最低必要对照：AD-P、旧A、原图672、crop only、global+crop、相同crop坐标与编码数的detail-deprived控制（原图先降448再升回原尺寸再crop）。native小组件覆盖与common448指标并列；native结果不可直接跟448 GT结果比涨幅。记录大缺陷区域完整性、背景FPR、融合主导来源、bank字节与GPU墙时；更多crop并非免费。

## 4. 本轮核对的3篇原论文与官方代码

仅定向方法审阅，未复现作者成绩，未做全面首创性搜索；没有读取论文全部实验和supplement。以下 AUTHOR_RESULT / VERIFIED_SOURCE_SCOPE_ONLY 不代表 OUR_EXPERIMENT。

1. **Roth et al., Towards Total Recall in Industrial Anomaly Detection / PatchCore，CVPR2022。** 本轮读 [arXiv v2，2022-05-05](https://arxiv.org/html/2106.08265)，§3.3 Eq6–7：最大NN距离的图像分数结合所匹配正常patch的邻域重加权，定位从patch距离还原。CVF PDF请求403，改读作者arXiv版本。不能把邻域支持包装为全新思想。[作者代码](https://github.com/amazon-science/patchcore-inspection)中的 `patchcore.py::_predict` 和 `common.py::NearestNeighbourScorer.predict` 此次读到的是kNN距离均值再max路径；读取片段未见论文Eq7，故移植Eq7必须单列为按论文实现，不能仅称官方代码默认行为。文件固定commit `8a7748c84b7fee463cb2b27a466ff6c0b7d60882`；patchcore.py SHA256 `70cb638cd78692159e4a210424b37763558e8af8969109ef3d83765c351f3027`，common.py SHA256 `e18e05d976f029ecad1fe786c270fdb8d6f2f1bf69d466f22f90704154e7fe7d`。

2. **Jiang et al., SoftPatch: Unsupervised Anomaly Detection with Noisy Data，NeurIPS2022。** 读 [正式PDF](https://proceedings.neurips.cc/paper_files/paper/2022/file/637a456d89289769ac1ab29617ef7213-Paper-Conference.pdf) pp5–7，§3.2.3–3.3 Eq4–8及§4.1设置起始：LOF评估训练patch相对邻域密度，outlier weights保留于bank，推理对1NN距离乘该权重；其核心目标是受污染正常训练数据。原论文用测试异常构建特定noisy benchmark，这是其研究协议，**不授权我们借测试异常训练**。读[官方softpatch.py](https://github.com/TencentYoutuResearch/AnomalyDetection-SoftPatch/blob/7538369c5ef3411a17b34db6a537efa1aa8fd097/src/softpatch.py)的 `_compute_patch_weight/_compute_lof/_predict`：LOF按空间位置跨图估计，推理乘coreset_weight。若我们改成DINO cosine、全空间、跨来源，则是移植机制，不是原法复现；其default lof_k=5也不能照搬仅4独立来源。commit `7538369c5ef3411a17b34db6a537efa1aa8fd097`，SHA256 `a6cea5d750802346251aba5c24849debf55cede823b13d5aca743d08c67c0849`。未把2024 arXiv扩展/SoftPatch+版本混为2022原文。

3. **Rolih et al., Divide and Conquer: High-Resolution Industrial Anomaly Detection via Memory Efficient Tiled Ensemble，CVPRW2024。** 本轮读 [arXiv v1，2024-03-07](https://arxiv.org/html/2403.04932v1) §3.1–3.3 Eq1–5及Fig2–3文字说明，未再次查看图像像素；以前项目审阅记录已包含原图查看，本轮不冒充新视觉审阅。该方法每个tile位置独立模型，重叠图平均回拼，默认图像tile分数取均值，训练/测试对称切块；论文链接官方实现到 [Anomalib](https://github.com/openvinotoolkit/anomalib)。本轮未定位固定版本的tiled ensemble代码，不声称代码复现。它证明这条设计已有明确先例；其内存主张不等于总计算量减少。我们将其用于K4 frozenDINO要重新检验位置假设、上下文和正常预算。

## 5. 旧失败约束和停止边界

- `research/course/p3_hotspot.py`：D037是50fit地图上逐空间median/IQR，非query scalar。C不能复用D037分数，也不能说早前负结果已经否定所有query校正。
- `research/outputs/course_p3_rhpm_v1/RUN_CONCLUSION.md`：降低FP同时增加FN；其正常合成光照抑制成立却未转化真实召回。C必须重复报告救回FN和丢失TP，不能只展示变化更小。
- `research/outputs/course_p3_rdr_v1/RUN_CONCLUSION.md`：锁定H/L对应与source中心未优于简单对照；完整细节支路Pixel AP5.213%，normal主导更多。L必须隔离信息、匹配、融合；N不能只换source命名重跑同一差分。
- `docs/P3_REFERENCE_SMALL_DEFECTS_REVIEW.md`：seed敏感性由bank、fit和threshold共同变化；N必须区分reference机制与校准波动。减少seed差异而增加全seedFN不算稳定性收益。
- 失败区域读出的“放大窗口报警区域”不同于C，但C也没有新空间信息。不能用更保守FPR或变大的热区替代共同检测/定位收益。

若任何候选不优于强简单控制，则停在该冻结版本，保留本地负结果，不按同一批测试标签反复改权重/低尾比例/窗口直到出正数。若出现开发集改善，只称 development signal；十二类/新类别验证仍须先冻结、单列历史暴露。此文件不改变DPM执行或GPU授权。
