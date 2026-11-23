# HiFusion 与 HiCrop：从课程要求、中期展示到当前研究的技术详解

这项研究的核心可以概括为：**利用少量正常参考图，把“局部看起来是否异常”“整张产品图是否应该报警”“异常区域在哪里”分开建模，再通过受控实验判断裁块、特征和评分规则分别贡献了什么。**

目前的研究已经从早期 **HiFusion 的整图与裁块融合**，发展到 **HiCrop 的局部检索定位，以及根据热点再看一眼的 fine-crop 图像读出**。真正值得理解的，是这条变化背后的证据，而不只是最后一张性能表。

> 阅读用途：课程复习、组内讲解和研究 review。本文将两次技术说明整合为同一叙事，保留公式、实验口径、版本差异与负结果。证据截点为 **2026-11-23**，不作为实时任务状态入口。
>
> 本文整理既有材料，不新增模型实验。课程要求是任务约束；示意图是解释工具；实验结果与机制假说分别标明。当前任务状态仍以 `TASKPLAN.md` 为准。

## 阅读导航

- [版本、材料与证据边界](#versions)
- [1. 任务定义与课程要求](#task)
- [2. 正常参考、DINO 特征与最近邻检测](#baseline)
- [3. 四窗 HiCrop 与两个不同版本的 HiFusion](#crops)
- [4. 六页中期 slides 的问题、结果与消融](#slides)
- [5. 用受控实验拆解裁块收益](#controls)
- [6. 最近邻与正常子空间：评分规则的影响](#scoring)
- [7. 热点引导的单次 fine crop](#fine)
- [8. 可选七系数图像评分头](#head)
- [9. 另一条路线：多骨干 local/global 系统](#composite)
- [10. 校准、指标与端到端定位](#calibration)
- [11. 历史失败实验的技术教训](#failures)
- [12. 研究主张、review 问题与术语](#review)
- [来源与版本](#sources)

<a id="versions"></a>

## 版本、材料与证据边界

课程依据是用户提供的五页 `Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf`，slides 是六页 `VisA_Midterm_Progress.pptx`。两份文件已全文/逐页读取，slides 的演讲备注和全部图表也已检查。课程文件与之前已核验版本的核心技术及评估要求一致，但文件字节不同；不能称其哈希相同。文件哈希见文末。

研究源码与数据表固定到 `research/hifusion-next-diagnosis@cc049a7a`；论文解释固定到 `docs/hifusion-paper-current@364fc80d`。旧多骨干快照仍对应 `8b422d31`，`cc049a7a` 新增的是 fine-crop 读出归档，没有把旧系统整体改成新模型。

| 版本 | 核心结构 | 正常数据与拟合 | 本文中的作用 |
|---|---|---|---|
| 中期 PPT 的历史 HiFusion | DINOv2 整图＋四裁块；正常尺度校正后融合 | K 张参考，另50张正常 fit＋50张正常 threshold；展示含seed17历史例 | 解释最初动机、clean收益及Lo消融 |
| 后来的受控 HiCrop / HiFusion | 固定 DINOv2-S/14；四窗，或整图与四窗原始距离平均 | 同参考、K1/2/4/8、seeds0/1/2；另20张正常校准 | 分离分辨率、视野、库容量和评分规则 |
| 单骨干 fine crop | DINOv3-B/16四窗＋热点引导的第五窗 | 固定公式不训练；每产品K张参考＋20张校准 | 改进 image ranking，原四窗定位图保留 |
| fine crop＋七系数头 | 上一读出乘以有界学习修正 | 每dataset/shot/seed汇总12K或15K正常原图生成合成训练对 | 轻量学习的扩展，不能称全套training-free |
| 多骨干 local/global | DINOv3局部＋DINOv2-G SubspaceAD整图＋DINOv2-S支持 | 同K参考；拟合正常子空间，另20张校准 | 较强完整系统对照，非单骨干同成本比较 |

**文中“VERIFIED”表示引用的数值/实现有已核验记录，不等于独立复现、未见数据确认或方法普适有效。** 机制解释若没有独立隔离对照，仍属 `OUR_HYPOTHESIS`；已完成研究结果属 `OUR_EXPERIMENT`。所有“当前”均限定于上述固定版本。

---

<a id="task"></a>

## 1. 任务定义与课程要求

给定某类产品的 $K$ 张正常图，例如四张正常胶囊照片，模型对一张新照片输出：

$$
I \longrightarrow \big(M(I),\,s(I),\,\hat y(I)\big)
$$

其中：

- $M(I)$：像素级 anomaly map，回答“可疑位置在哪里”。
- $s(I)$：image anomaly score，回答“这张图整体有多可疑”。
- $\hat y(I)=\mathbf 1[s(I)>\tau]$：经过阈值后的 OK/NG 判断。

**这三个东西相关，但并不等价。**

一张图可能有很好的缺陷热图，却因为图像分数低于阈值而被判为正常；也可能因为背景上的一个高响应点被正确判为 NG，但热图根本没有指出真实缺陷。

课程要求的 Part 1、Part 2、Part 3，实际上是在逐步改进这条完整链路：

| 部分 | 技术任务 | 要理解的核心问题 |
|---|---|---|
| Part 1 | Template Difference | 原始像素差异为什么容易把光照、姿态变化当成缺陷 |
| Part 2 | 官方 AnomalyDINO | 预训练 patch 特征为什么能用少量正常图识别异常 |
| Part 3 | 实现一个有依据的改进 | 改进究竟解决了哪个失败模式，又付出了什么代价 |

课程要求 PDF 第 2–4 页明确：六类足够，十二类可选；Part 3 不要求一定提高主指标，但必须实现，并用受控实验和失败案例解释。**因此，研究价值不等于尝试的方法数量，也不等于必须宣称 SOTA。**

课程的必做比较是Template Difference、官方AnomalyDINO与一个改进；AE、AnomalyCLIP、额外robustness和arXiv上传为可选扩展。必需报告Image AUROC、包含正常图零mask的Pixel AUROC、各shot三个seed的mean±std，以及同设备时间/显存；Pixel AP与AUPRO可选，报告AUPRO时上限为0.30。报告需6–8页正文、公开代码入口和可运行或录制demo，并展示五个有代表性的困难例。PDF中的提交与运行说明是课程要求，不是本次执行命令、修改仓库可见性或发布的授权。

---

<a id="baseline"></a>

## 2. 正常参考、DINO 特征与最近邻检测

Template Difference 可以理解为先找到相近正常模板 $T^\star$，再计算：

$$
D(x,y)=|I(x,y)-T^\star(x,y)|
$$

问题在于，正常产品稍微移动、变暗、反光，像素差异也会很大。

AnomalyDINO 把比较对象从 RGB 换成 DINOv2 的 patch embedding。

DINOv2 是预训练视觉编码器；AnomalyDINO 是利用这个编码器构建的异常检测方法。**backbone 和 detector 不能混为一谈。** DINOv2 提供通用视觉特征，正常参考库才告诉检测器“这个产品允许什么样的外观”。[DINOv2 官方模型说明](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)、[AnomalyDINO 官方实现](https://github.com/dammsi/AnomalyDINO)

以项目受控实验中的 $448\times448$ 方形输入为例：

$$
448/14=32
$$

DINOv2 ViT-S/14 因而产生 $32\times32$ 个 patch token，每个 token 是一个 384 维向量。正常参考图的这些向量构成 memory bank：

$$
B=\{b_1,b_2,\ldots,b_N\}
$$

对查询图中的一个单位归一化特征 $z$，最近邻异常分数为：

$$
d(z,B)=1-\max_{b\in B}z^\top b
$$

直观上：

- 能找到很相似的正常特征，距离小；
- 找不到相似的正常特征，距离大。

这里没有直接学习“划痕分类器”或者“破损分类器”。它学习或存储的是正常外观，异常来自**与正常参考的不匹配**。

这也解释了它的优点与局限：

- 不需要为所有缺陷类型收集训练样本；
- 但未被参考图覆盖的合法正常外观，也可能被判断为异常；
- 缺陷如果在特征空间里仍接近某种正常纹理，也可能漏检；
- 预训练特征具有一定变化容忍性，但不保证对工业光照、位移和细小缺陷都理想。

另外，“一个 token 对应一个小区域”不代表它只看这个区域。Transformer 的 self-attention 会引入其他位置的信息。**同一块物体，在整图里和在裁块里，特征可以不同。** 后面的研究正是在检验这个问题。

---

<a id="crops"></a>

## 3. 四窗 HiCrop 与两个不同版本的 HiFusion

如果先把一张大图缩成 448，再把小区域放大，已经丢掉的纹理无法恢复。HiCrop 则先从原图裁块，再送入编码器。

受控 DINOv2 版本使用四个贴近四角的重叠窗口，每个窗口宽高为原图的 $4/7$，分别缩放到 $448\times448$。

这样，同一条小划痕在网络输入中会占据更多像素。每个窗口依然有 $32\times32$ 个 token，但它们覆盖的原图范围更小，局部采样更细。

整个定位过程是：

1. 正常参考和查询都采用相同的四窗几何。
2. 正常窗口做八个旋转视图，构建正常特征库。
3. 查询窗口中的每个 token 检索正常最近邻。
4. 把四个距离网格投影回原图坐标。
5. 重叠区域取平均，再做前景支持处理和平滑。

**正常参考的窗口是汇总进共享库的，并不要求左上查询只能匹配左上参考。** 这样可以利用出现在其他位置的合法正常结构。

后来受控论文版本的 HiFusion 在裁块地图 $C$ 之外加入整图地图 $W$，在原始距离尺度上直接平均：

$$
M_{\mathrm{HiFusion}}=\frac{W+C}{2}
$$

HiCrop 则保留裁块地图作为主要定位输出。

### 3.1 历史 PPT 的 HiFusion 不能套用同一个融合公式

PPT 第3页概念图表达“whole＋local”，但其热图明确标注为 **simulated / illustrative**，不是实际预测。图中只有查询侧详细画出裁块；正常参考同样需要对应的窗口编码，才能构建局部参考库。

历史冻结实现先用50张正常 fit 图估计分支尺度，再融合：

$$
M_{\mathrm{HF,history}}
=\frac12\frac{W}{a_W}+\frac12\frac{C}{a_C}.
$$

这里 $a_W,a_C$ 分别是正常拟合图上各分支 top-1% 图像分数的 IQR（四分位距）。这个步骤对地图做的是 **scale-only** 校正，并非先对每张测试热图单独归一化，也不是对地图逐像素减去正常中位数。

对融合图再提取两种读出：top-1%均值 $t(I)$ 与最大值 $m(I)$。用相同50张正常 fit 图分别拟合中位数与IQR，计算：

$$
z_{\mathrm{top}}(I)=\frac{t(I)-\operatorname{median}_{fit}(t)}{\operatorname{IQR}_{fit}(t)},\qquad
z_{\max}(I)=\frac{m(I)-\operatorname{median}_{fit}(m)}{\operatorname{IQR}_{fit}(m)}.
$$

$$
s_{history}(I)=\max\{z_{\mathrm{top}}(I),z_{\max}(I)\}.
$$

随后在另外50张正常 threshold 图上取排序第49个分数作为阈值，按严格大于判断异常。**这不是当前课程要求的20张正常图第95百分位协议。** Whole同读出对照采用相同类型的读出校准，以减少把读出变化误认为裁块收益的风险。

因此，中期方案同时包含局部视图、正常分支尺度校正与图像读出设计；后来的受控版本把原始地图直接平均，是另一个明确版本。两者都叫 HiFusion 时，必须写清协议，不能只凭名称合并表格。

来源：[历史融合与IQR](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/3ae28756219daf3ae14626a502606c5614fe5f44/research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/pilot_core.py#L184)、[历史分数和阈值](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/3ae28756219daf3ae14626a502606c5614fe5f44/research/outputs/p3_crop_boundary_v1/evidence/crop6_v1/run.py#L135)。

这两个名字的区别很重要：**HiFusion 多了整图检索融合；HiCrop 更强调四窗本身的定位能力。** 当前论文 Section 3 明确记录了窗口、旋转、拼接及评分规则。[当前方法说明](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/364fc80d732a0bdbeecf0274af7f368c30a5bedf/report/hifusion/HiFusion.tex)

---

<a id="slides"></a>

## 4. 六页中期 slides 的问题、结果与消融

这六页不是当前全部研究的缩略版，而是早期 HiFusion 的一次阶段性叙述。第1页定义“从正常样本发现缺陷”；第2页诊断；第3页提出融合；第4页给总体结果；第5页给实际案例；第6页用Lo消融检验解释。

### 4.1 第2页：未命中与响应越界是两个问题

右侧 chewinggum 例子的真实缺陷很小，Whole 热图的响应却扩散到更大区域。它说明“有可疑位置响应”与“边界精确”不同，不能仅凭该图判断整图是否报警。

左侧比较的是 **小缺陷区域命中率**：

$$
46.51\%\;\longrightarrow\;55.07\%.
$$

它统计六类clean数据、K4、三个seed，448×448评价网格中面积不超过196像素的小区域，使用正常数据校准的像素阈值。它**不是image recall，也不表示平均覆盖55.07%的缺陷面积**。小区域的面积定义在评价网格上，不是原图上固定196像素；也不能把区域面积条件误读为14×14的固定正方形缺陷。

- 没有命中：局部异常证据不足或未超过像素阈值。
- 命中但越界：响应存在，但空间支持不精确。

裁块可能改善命中，却不一定改善边界；放大之后，正常纹理和产品边缘也可能更突出。PCA mask和热图平滑的效果也应与特征本身区分。

### 4.2 第3页：提出假设，不用示意热图证明性能

本页假设是整图缩放可能隐藏细小缺陷。正常参考和查询分别生成whole/local特征，执行patch matching后拼回全图并融合。图中的模拟热图只用于解释流程，实际性能证据在第4–6页及实验回执。

这页没有证明收益完全来自高频细节。第6页专门检验这一解释，后来才进一步进行等容量视野交叉实验。

### 4.3 第4页：主要受控比较是 Whole 与 HiFusion

历史VisA12、K4、三个seed、clean条件下：

| 指标 | Whole，同读出 | HiFusion | 变化 |
|---|---:|---:|---:|
| Image AUROC | 92.55% | 95.05% | +2.50 pp |
| Recall | 68.92% | 76.56% | +7.64 pp |
| FPR | 5.46% | 5.38% | −0.08 pp |
| Pixel AP | 41.58% | 47.68% | +6.10 pp |

HiFusion的Image AUROC为95.05±0.22%；PPT未给Whole同读出行的seed标准差，不能从其他行借用。pp表示百分点，与相对百分比变化不同。

这支持在该历史设置下加入局部视图改善了clean检测和定位。两方法FPR很接近，但并未严格固定相同误报数，因此不能把Recall差直接称为同FPR增益。

PPT还列出native AnomalyDINO的92.61±0.53%和SubspaceAD的94.80±0.46%作为背景。前者是历史协议，后者骨干与正常数据预算不同。不能从这四行直接宣称HiFusion在完全公平条件下优于所有外部方法，更不能升级为独立确认或SOTA结论。

### 4.4 第5页：有热图亮点仍可能是漏检

两个Cashew例子使用K4、seed17、匹配色标，但方法各自采用正常数据校准的报警阈值：

| 案例 | Whole | HiFusion | 能说明什么 |
|---|---|---|---|
| Cashew 001 | 漏检 | 检出 | 裁块融合在这个案例中使最终分数足以越过自身阈值 |
| Cashew 003 | 漏检 | 漏检 | 存在局部暖色响应仍可能不足以触发报警 |

$$
\text{局部出现响应}\;\neq\;\text{图像分数超过阈值}\;\neq\;\text{缺陷区域充分覆盖}.
$$

两例都属于选出的解释案例，不能代替总体统计。颜色便于观察响应；OK/NG取决于原始分数和阈值，不能凭图像显示自动拉伸后的亮度判断。

### 4.5 第6页：LoFusion保留了大部分增益

历史PPT的消融表：

| 方法 | Image AUROC | Pixel AP |
|---|---:|---:|
| Whole | 92.55% | 41.58% |
| LoFusion | 94.75% | 47.07% |
| HiFusion | 95.05% | 47.68% |

LoFusion先缩小整图，再放回原尺寸并按同一几何裁块。按表内显示值计算：

$$
\frac{47.07-41.58}{47.68-41.58}=90\%\quad\text{（Pixel AP增益保留）},
$$

$$
\frac{94.75-92.55}{95.05-92.55}=88\%\quad\text{（Image AUROC增益保留）}.
$$

它反驳了“收益完全来自原始高分辨率细节”的解释，但不单独证明所有收益都由局部上下文造成。相对Whole，Lo仍然改变视野、表观尺度、参考编码和计算量；需在后续实验中继续拆分。

PPT把matched K1/K4、同FPR召回和小缺陷定位验证列为下一步，是当时的计划；不能将其当成2026-11-23仍全部未完成。后续已出现四档参考预算、视野交叉、评分交互及fine-crop结果。第5节的94.3%属于后来的受控版本，与这里的90%不可混用。

### 4.6 50 fit＋50 threshold意味着额外正常数据

PPT第6页披露了50 fit＋50 calibration normals。K4只表示检索参考数，不能表述成“整个系统只用了四张正常图”。正常数据角色如下：

| 数据角色 | 历史PPT方案 | 当前课程要求/后续主协议 |
|---|---|---|
| 正常参考 | K张，建立检索bank | K1/2/4/8；方法间相同参考身份 |
| 正常拟合 | 额外50张，估计尺度和读出统计 | 课程20张校准图不得用于此类拟合 |
| 正常阈值校准 | 另50张，历史冻结分位规则 | 每类排序前20张正常训练图，q95；从参考抽样中排除 |
| 参考seed | 展示含seed17，历史系列17/29/43 | 课程指定0/1/2 |
| 测试图 | 已用于开发评价 | 测试标签不用于阈值/参数选择；历史暴露须继续披露 |

旧结果仍有研究价值，但不能重命名为新课程协议结果。本文保留旧数值并标注其用途，不改写旧实验。

---

<a id="controls"></a>

## 5. 用受控实验拆解裁块收益

裁块同时改变至少四件事：

- 局部细节的采样密度；
- token 能看到的上下文；
- 正常参考库的内容和容量；
- 编码与检索的计算量。

只比较“整图”和“四裁块”，无法判断究竟是哪一个因素有效。

项目因此做了三类关键控制。

**第一类：Hi 与 Lo，检验原始细节的贡献。**

- Hi：直接从原图裁块。
- Lo：先把整图缩到 448，再放回原尺寸，然后执行相同裁块。

两者窗口位置、编码次数、参考库规模基本保持一致，差别主要是裁块前是否保留原始细节。

四参考 VisA 的 Pixel AP：

| 配置 | Pixel AP |
|---|---:|
| Whole | 41.78% |
| LoFusion | 47.48% |
| HiFusion | 47.83% |

Lo 保留的融合增益比例是：

$$
\frac{47.48-41.78}{47.83-41.78}=94.3\%
$$

这意味着，在这项设置里，**即使先损失原始高频细节，大部分增益依然存在**。所以不能把全部收益解释成“划痕看得更清楚”。

**第二类：提高 whole-image 分辨率，检验是否只是像素预算增加。**

四参考 VisA：

| 配置 | Pixel AP | 小缺陷覆盖率 |
|---|---:|---:|
| Whole-448 | 41.78% | 65.79% |
| Whole-840 | 47.88% | 74.24% |
| HiCrop | 48.78% | 75.65% |

表中的小缺陷覆盖率采用该研究的 tiny-defect 分组和 1% pixel FPR 工作点；它不是 PPT 的“面积≤196像素的区域命中率”，不能直接比较数值。

提高整图分辨率已经恢复了大部分小缺陷覆盖。HiCrop 与 Whole-840 的直接差异也不能一概说成统计显著。

因此，更合理的问题是：

> 在相近计算或采样预算下，裁块的上下文和参考匹配方式，是否还有额外价值？

**第三类：交叉查询视野和参考视野，检验特征是否“视野匹配”。**

在参考描述符数量相同的条件下，四参考 VisA 的结果是：

| 查询视野 | 整图参考库 | 裁块参考库 |
|---|---:|---:|
| 整图查询 | 41.78 | 36.28 |
| 裁块查询 | 39.84 | 47.10 |

单位为 Pixel AP%。

换成裁块参考：

- 对整图查询，下降 5.50 个百分点；
- 对裁块查询，上升 7.26 个百分点。

这说明，**参考库并非越“丰富”就一定越好；正常特征以什么视野编码，会影响它能否解释查询特征。**

**机制解释（OUR_HYPOTHESIS，未单独隔离因果）**：裁块改变了放大比例和上下文，查询与参考采用相近视野时，特征比较更一致。实验支持这种视野交互，但尚未把“放大比例”和“上下文范围”完全分离为两个独立原因。[受控实验及其限制](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/364fc80d732a0bdbeecf0274af7f368c30a5bedf/report/hifusion/HiFusion.tex)

---

<a id="scoring"></a>

## 6. 最近邻与正常子空间：评分规则的影响

最近邻方法问的是：

> 查询特征是否接近某一个见过的正常特征？

正常子空间方法问的是：

> 查询特征能否由正常特征的主要变化方向解释？

假设正常特征均值为 $\mu$，主成分矩阵为 $U$，子空间残差可以写成：

$$
r(z)=\left\|(z-\mu)-UU^\top(z-\mu)\right\|_2^2
$$

它与最近邻有根本区别：

- 最近邻保留具体正常样本的局部形态；
- 子空间允许由多个正常变化方向构成一种正常表示。

项目在固定编码器、几何和读出的条件下，仅替换评分规则。四参考 VisA：

$$
\Delta_{\mathrm{NN}}
=\mathrm{AP}_{\mathrm{crop}}-\mathrm{AP}_{840}
=+0.90
$$

$$
\Delta_{\mathrm{PCA}}=-2.22
$$

所以评分规则对裁块相对收益的影响是：

$$
\Delta_{\mathrm{PCA}}-\Delta_{\mathrm{NN}}=-3.12
$$

这支持一个重要结论：

**“什么尺度最好”与“用什么正常模型评分”是耦合的，不能先独立决定最佳裁块，再假定任何 detector 都能获益。**

注意，这里有两种容易混淆的 PCA：

- **PCA 前景掩码**：决定哪些空间位置保留或降低权重；
- **PCA 正常子空间**：通过重建残差计算异常程度。

前者是支持区域处理，后者是异常评分模型。保留正常方差的 99%，也不等于“异常识别准确率 99%”。[评分交互实验，Appendix A.1](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/364fc80d732a0bdbeecf0274af7f368c30a5bedf/report/hifusion/appendix_current.tex)

---

<a id="fine"></a>

## 7. 热点引导的单次 fine crop

该结果来自 2026 年 11 月 23 日归档的 `cc049a7a`；它不在中期 PPT 中。

当前单骨干版本使用 DINOv3-B/16，窗口输入为 $512\times512$。整体过程可以这样看：

```mermaid
flowchart LR
    A["K 张正常参考"] --> B["粗窗与细窗特征库"]
    C["查询图像"] --> D["四个重叠窗口"]
    D --> E["正常最近邻距离与粗热图"]
    B --> E
    E --> F["保留四窗定位地图"]
    E --> G["最强响应位置"]
    G --> H["选择并编码一个更细窗口"]
    B --> I["细尺度正常检索"]
    H --> I
    E --> J["组合图像分数"]
    I --> J
    J --> K["正常校准阈值 → OK / NG"]
```

具体做法如下。

四窗距离先拼接为 $56\times56$ 网格，取最高 31 格的均值：

$$
b=\operatorname{TopMean}_{31}(D_{\mathrm{coarse}})
$$

然后找到粗网格的最大响应位置，在九宫格候选窗口中，选择中心最接近该位置的**一个**细窗口。

细窗口的宽高为原图的 40%，仍编码成 512，因此它比原来的 $4/7$ 窗口看得更细。

正常参考预先准备：

$$
9\text{ 个位置}\times8\text{ 个旋转}=72\text{ 个细尺度视图}
$$

对每张参考图，用平均特征挑选四个最相似视图，再在它们的 token 中做最近邻检索。**选四个视图不等于对四个最近邻求平均；每个查询 token 最终仍取一个最近邻。**

细网格为 $32\times32$，取最高十格均值作为 $f$。最终免训练分数是：

$$
\boxed{s_{\mathrm{fine}}=b^{3/4}f^{1/4}}
$$

写成对数更容易理解：

$$
\log s_{\mathrm{fine}}
=\frac34\log b+\frac14\log f
$$

粗尺度仍主导判断，细尺度提供有限修正：

- 当细尺度分数 $f>b$ 时，组合分数高于粗尺度分数；
- 当 $f<b$ 时，组合分数降低；
- “细看后仍有响应”本身不保证增分，变化方向取决于两个数值的相对大小。

这不是把整张图都提高分辨率，而是把额外计算集中到一个候选热点。每张查询需要五个窗口；每张正常参考预计算 $32+72=104$ 个视图。

**第五窗只改变 image score，没有回写像素定位图。** 因此当前证据支持的是图像排序改进，不能直接称为新的像素定位提升。[直接推理实现](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122/hicrop_peak_neighbors_20261121/predict_zoom.py#L21-L58)

还有一个版本差异：这里 VisA 使用基于边框颜色相似性和连通性的 RGB 背景权重，最多把背景响应减半；MVTec 使用全支持。**它不是旧版 DINOv2 PCA 前景掩码。**

---

<a id="head"></a>

## 8. 可选七系数图像评分头

基础距离只表达“离正常参考远不远”。七系数头进一步读取：

- 峰值是否特别尖锐；
- 高响应尾部是否较宽；
- 高响应是否形成连通区域；
- 早层和末层是否在相同位置支持异常。

这些统计量经过训练集 median/IQR 标准化，并裁剪到 $[-4,4]$，得到 $z$。图像分数乘以：

$$
\exp\left[0.2\tanh(w^\top z)\right]
$$

所以带细窗的完整读出是：

$$
s_{\mathrm{head+fine}}
=s_{\mathrm{fine}}\exp\left[0.2\tanh(w^\top z)\right]
$$

这个修正被限制在约 $0.819$ 到 $1.221$ 倍之间，避免小头完全覆盖原来的检索证据。

训练使用正常参考产生的正常视图和配对合成缺陷，通过 ranking loss 让合成缺陷得分更高。这里只优化七个权重，但中心、尺度也来自训练数据。

七个输入分别为：早层top4/base、top125/base、最大3×3均值/base的log ratio，早层top31最大八连通块占比，末层与早层top31均值的log ratio，末层在早层热点上的相对响应，以及早层top31与末层top94的重叠比例。这里base指早层top31均值。“早层”在本版本特指倒数第三层，并不是网络最初几层。

每张指定正常参考产生两个正常视图和四个配对合成缺陷；训练采用温度0.10的pairwise logistic ranking loss、$0.10\lVert w\rVert^2$正则及100步Adam。输入尺度使用IQR且下限0.05，不是均值/标准差标准化。训练只能说明对该合成任务的拟合，真实缺陷迁移仍须看冻结后的评价。

数据预算必须说清：

- 每个产品的检索库仍只有 $K$ 张正常图；
- 七系数头在同一 dataset、shot、seed 内跨产品汇总训练；
- VisA 每次拟合因此使用 $12K$ 张原始正常图，MVTec 使用 $15K$ 张；
- 另有每产品 20 张正常校准图，不参与这个头的训练。

因此，**固定 fine-crop 公式可以称为 training-free；加七系数头的版本有训练，也不属于完全独立的单产品 $K$-shot 拟合。**[特征定义与评分](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122/hicrop_defect_rank_20261121/rank.py#L42-L72)、[正常参考训练协议](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122/hicrop_visa_support_head_20261121/protocol.md)

最新结果如下，均为类别、三次参考抽样和四档 shot 等权平均：

| 图像读出 | VisA AUROC / matched recall | MVTec AUROC / matched recall |
|---|---:|---:|
| 四窗 | 95.55 / 81.34 | 97.42 / 90.69 |
| 四窗＋七系数 | 95.96 / 83.85 | 97.52 / 91.04 |
| 四窗＋细窗，免训练 | 96.18 / 84.51 | 97.39 / 90.49 |
| 四窗＋细窗＋七系数 | 96.32 / 85.58 | 97.46 / 90.83 |

这张表说明：

**细看热点在 VisA 上有稳定的平均收益，但 MVTec 没有相同收益。** 不能把它解释为普适的“多看一次就更准”。新细窗的统一设备延迟和峰值显存表也还不完整，不能套用旧四窗的效率数字。[四档完整结果](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122/README.md)

---

<a id="composite"></a>

## 9. 另一条路线：多骨干 local/global 系统

它不是上述单骨干 fine crop 的同义名称。

这个系统包含：

- DINOv3-B 局部裁块分支，提供局部距离 $L$；
- DINOv2-G/registers 的 SubspaceAD 整图分支，提供正常子空间残差 $G$；
- 额外的 DINOv2-S 前景支持；
- RGB guided filter，帮助粗 patch 距离沿图像边界重建。

像素地图采用：

$$
H=(L^2G)^{1/3}
$$

局部证据权重较大。它倾向于保留同时获得局部和全图残差支持的位置，但也可能压低只被某一分支发现的缺陷。

图像分数则另算：

$$
s_{\mathrm{img}}
=\sqrt{ES}
\sqrt{
\frac{\operatorname{TopMean}_{1\%}(H_{1/2})}
{\operatorname{RMS}(H_{1/2})}
}
$$

这里：

- $E$ 是局部分支图像分数；
- $S$ 是整图分支分数；
- 后面的比例衡量高响应相对整张地图能量是否突出；
- $H_{1/2}$ 使用固定的半背景支持。

如果全图因为拍摄条件而普遍升高，prominence 比值可能帮助削弱它；但**弥散型真实缺陷也可能受到削弱**。这是设计取舍，不能仅凭公式就认定有效。

定位端还可依据正常参考的前景可靠度切换全支持；图像端保持固定半背景计算。它体现了项目越来越明确的原则：

> 可以给定位和整图判断使用不同证据，但必须分别验证两条输出。

该系统四参考时达到 VisA 97.20% Image AUROC、62.52% Pixel AP；MVTec 为 98.50%、71.64%。但它使用更多编码器、更大骨干和正常子空间拟合，不能与单个 DINOv2-S 直接作同成本比较。[组合协议与实际执行顺序](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/global_local_snapshot/predict.py#L55-L73)

---

<a id="calibration"></a>

## 10. 校准、指标与端到端定位

AUROC 衡量的是异常图是否总体排在正常图前面。它不直接回答：

> 在部署阈值下，每一百张正常产品会误报几张？

课程规定每类留出按文件名排序的前 20 张正常训练图，使用其分数的第 95 百分位作为阈值：

$$
\tau=Q_{0.95}\{s(I_1^{cal}),\ldots,s(I_{20}^{cal})\}
$$

这些校准图必须与正常参考分开。

然而，校准图的第 95 百分位，**不保证实际测试或部署 FPR 等于 5%**。原因包括样本少、按文件名确定性抽样，以及参考、校准与实际查询的外观分布不同。

最新 fine-crop 版本的跨 shot 宏平均 q95 测试 FPR，约为：

- VisA：8.40%；
- MVTec：14.21%。

而前表里的 matched recall，是利用测试正常标签，把不同方法调到相同误报数量后比较召回。这是评估用的 ROC 工作点，**不是直接可部署的阈值规则**。[评价代码](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122/hicrop_peak_neighbors_20261121/project_zoom_eval.py#L29-L47)

评价指标还需要按问题分开：

| 指标 | 衡量内容 | 不能据此直接推断 |
|---|---|---|
| Image AUROC | 异常图与正常图的排序 | 某个部署阈值下的FPR/Recall |
| Recall / FPR | 给定阈值下漏检与误报 | 跨阈值整体排序，或缺陷区域定位 |
| Pixel AUROC | 类别内全部测试像素的异常排序 | 每个小缺陷都被充分覆盖 |
| Pixel AP | 缺陷像素的precision–recall表现 | 与Pixel AUROC数值可互换 |
| AUPRO@0.30 | 在指定背景误报范围内的区域覆盖 | 与旧AUPRO@0.05是同一指标 |
| 小区域命中率 | 是否命中预定义的小区域 | 区域覆盖比例或image recall |

类别宏平均应先在各类别内计算，再等权平均；不同类别的图数不应无意中改变其权重。可视化允许使用说明清楚的色标，但计算AUROC/AP不能先对每张测试图分别min–max缩放。预先定义的query-relative prominence是评分函数的一部分，与为显示而逐图拉伸再拿去评价是两件事。

同时还要区分独立定位和端到端定位。如果系统判正常后隐藏热图，实际输出为：

$$
M_{\mathrm{end\text{-}to\text{-}end}}(I)
=\mathbf1[s(I)>\tau]M(I)
$$

即使 $M(I)$ 原封不动，改动 $s(I)$ 造成新的漏检，端到端定位仍会退步。这正是早期“边界检测分数＋原 HiFusion 热图”不能仅凭保留原地图就宣布成功的原因。

---

<a id="failures"></a>

## 11. 历史失败实验的技术教训

最重要的几条教训是：

**降低正常热点，不等于识别出假热点。**
普通增强适配在 capsules/cashew、K4、seed0 的小试中，将64个正常来源及64个异常来源各做六种扰动（各384次判断，来源间条件相关），把官方方法的 11 FP / 95 FN 改为 22 FP / 54 FN：少漏检，但多误报。后续局部收缩校正得到 7 FP / 112 FN，误报更少，却失去大量真实检出。它学到了正常距离的局部尺度，不是“这个热点为假的概率”。[局部校正结果及解释](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/3ae28756219daf3ae14626a502606c5614fe5f44/research/outputs/local_contraction_v1/README.md)

**跨窗口一致，也不等于真实异常。**
最新边缘实验中，正常误报的强边缘响应跨窗重复比例约为 96.6%，真实缺陷为 98.7%。两者都很稳定。因此，“在多个窗口重复出现就可信”不足以区分它们；按跨窗不一致衰减边缘，也没有改善总体排序。[边缘控制实验](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122/hicrop_edge_overlap_20261122/protocol.md)

**正常前景定位准确，也不等于异常检测有效。**
chewinggum 的正常前景定位可以通过光照与位移几何检查，但移动裁块会改变 token 上下文、参考匹配、边界覆盖和校准分布。几何门通过，只说明“坐标变换可以工作”；不能替代真实缺陷与正常误报评价。[原图裁块及边界研究](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/3ae28756219daf3ae14626a502606c5614fe5f44/research/outputs/p3_crop_boundary_v1/README.md)

这些结果共同说明：**真实缺陷与困难正常外观，经常共用“高距离、尖峰、边缘、跨视图稳定”等统计特征。** 一个规则如果只压制这些表面特征，通常会同时损伤真实缺陷。

---

<a id="review"></a>

## 12. 研究主张、review 问题与术语

理解或讲解这项研究时，应当检查下面这条完整技术链：

**少量正常参考定义允许的外观 → 裁块改变细节与上下文 → 查询和参考的编码视野影响匹配 → 评分模型决定什么算偏离正常 → 图像读出决定哪些局部证据触发报警 → 独立正常校准决定实际工作点。**

目前最有依据的技术主张是：四窗检索具有明确的定位价值；其收益依赖视野配对和评分规则；热点引导的一次细看在 VisA 上改善了图像排序。仍未解决的是跨数据集普适收益、稳定的实际误报控制、完整成本评价，以及在未参与开发的数据上确认结论。三次 seed、更多类别和 bootstrap 能描述已有结果的稳定性，但不能把已经反复研究过的测试集重新变成独立确认集。

### 12.1 当前证据支持哪些主张

| 主张 | 证据状态与限制 |
|---|---|
| 历史HiFusion在当时clean设置优于Whole同读出 | OUR_EXPERIMENT / VERIFIED；历史预算与seed，不替代新协议 |
| 原始细节不能解释全部裁块收益 | 由Hi/Lo控制支持；不能据此把全部剩余收益归因于上下文 |
| 查询与参考视野存在交互 | 等参考容量实验支持；尺度、上下文和覆盖仍未完全独立拆开 |
| 评分规则改变裁块相对收益 | 受控NN/PCA交互支持；不能称所有直接几何差异都显著 |
| 单骨干fine crop改善VisA排序 | 固定四档开发结果支持；MVTec无同样平均收益 |
| 七系数头不需要训练 | CONTRADICTED；存在合成缺陷ranking训练与训练统计量 |
| 20张正常图q95确保部署FPR≤5% | CONTRADICTED；已有实际测试FPR高于5%的结果 |
| 保留定位地图就保证端到端定位不退步 | CONTRADICTED；image gate可以隐藏原本有用的地图 |
| 多骨干组合与单DINOv2-S同成本 | UNVERIFIED，结构与计算预算实际不同 |
| 已建立未见数据上的普适方法成功 | UNVERIFIED；本文引用数据曾参与开发 |

### 12.2 讨论和review时的检查问题

1. 这张表对应哪个版本、骨干、输入几何、参考身份和seed？
2. “K-shot”之外，正常fit、calibration、合成训练、跨类别共享分别用了多少数据？
3. 比较的是图像排序、固定阈值报警，还是像素定位？分母是图、像素还是缺陷组件？
4. 裁块是否同时增加了参考token和encoder次数？有没有Lo、高分辨率whole、等容量库对照？
5. 新模块是否比更简单的同预算对照好？是否同时报告新增FP与新增FN，而非只报告净变化？
6. 参数是否在看当前测试异常表现之前冻结？新seed是否仍复用了同一批已暴露测试图？
7. 定位改进是否在image判正常后仍向用户输出？若隐藏，应另评端到端结果。
8. 延迟是否包含编码、参考建库和检索？共享GPU测时与isolated测时是否明确区分？

这些问题用于理解既有证据，不是自动启动新实验的计划。

### 12.3 常用术语对照

| 术语 | 本项目中的含义 |
|---|---|
| Backbone | 提取视觉特征的预训练编码器，如DINOv2-S/14 |
| Detector | 特征、正常建模、地图、图像读出和阈值组成的完整检测方法 |
| Reference / support | 用于构建正常检索库或拟合指定正常模型的参考原图 |
| Memory bank | 从正常参考及其允许增强中提取的描述符集合 |
| Calibration | 用独立正常数据确定报警工作点，不等同参考训练 |
| Fit | 对正常尺度、子空间或小头参数进行估计；冻结backbone并不排除fit |
| Readout | 把空间距离/热图转为图像分数的规则 |
| GT / mask | 评价用缺陷标注，不得参与最终测试参数选择 |
| FP / FN | 正常误报 / 异常漏检；需同时注明统计单位和分母 |
| Development | 已经用于方法分析或选择的数据，不能重新包装成未见确认 |
| Paired comparison | 使用相同样本/参考抽样对比，以减少身份差异干扰 |
| IQR | 第75与第25百分位之差，用于稳健尺度估计 |
| pp | Percentage points，百分点；不是相对百分比 |

<a id="sources"></a>

## 来源与版本

### 用户提供的课程材料

原PDF与slides不纳入Git。名称和哈希用于定位同一版本；PDF页码、slides页码已在正文注明。

| 材料 | 阅读范围 | SHA256 |
|---|---|---|
| Project_2__Few_Shot_Industrial_Visual_Anomaly_Detection.pdf | 全文5页，全部页面视觉核对；核心约束在pp.2–4 | `5b3c81449e2eb5cb277e1a936adb6198d490b70eec4dab4d77e5bc6066968deb` |
| VisA_Midterm_Progress.pptx | 全部6页、全部图表与演讲备注；第3页热图为模拟示意 | `f68b6b56177eec512f7e98e8c8c54b4d554a22fd444d91b090a91d135156f56a` |

### 固定仓库证据

- [课程要求摘记](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/blob/3ae28756219daf3ae14626a502606c5614fe5f44/docs/COURSE_REQUIREMENTS.md)：对PDF约束的导航，历史符合性判断不能覆盖更新后的实验回执。
- [历史HiFusion源码](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/3ae28756219daf3ae14626a502606c5614fe5f44/research/outputs/p3_crop_boundary_v1)：解释50-fit/50-threshold、边界保护和正常前景研究。
- [受控研究与当前论文](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/364fc80d732a0bdbeecf0274af7f368c30a5bedf/report/hifusion)：Section3–5及Appendix A提供几何、评分、细裁块与组合模型的版本定义。
- [fine-crop协议、源码与表格](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/cc049a7a47ea92cd1f8f7d9290527a79987a0dbf/research/outputs/hicrop_current/fine_crop_20261122)：四预算读出与边缘控制，归档仍依赖原运行环境。
- [多骨干工作快照](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/tree/8b422d314f6a783bcb57cd21173a7f2ff1fb044e/research/outputs/hicrop_current/global_local_snapshot)：旧local/global组合；不是fine-crop的新像素评价。
- [AnomalyDINO官方实现](https://github.com/dammsi/AnomalyDINO)、[DINOv2官方模型说明](https://github.com/facebookresearch/dinov2/blob/main/MODEL_CARD.md)：用于区分detector与backbone；作者实现与本项目受控修改不可混称。

本文合并讲解材料并修正版本混用，不改变冻结代码、实验数据、原始结果或停止结论。机器审计通过、方法有效、人工批准和课程提交是不同状态。
