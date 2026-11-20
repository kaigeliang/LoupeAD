# 新增错误的缓存归因

2026-11-04，COMPLETE_CPU_SELF_CHECK。A直接完成，未委派B，不称独立审核。只读取AB-008已封存的距离图、keep、格级GT/有效视野和逐图分数；0模型forward、0训练、0新原图/像素GT解码。原实验源码、阈值、输出和完成回执不变。本分析是开发集事后诊断，不是新方法实验或独立确认。

覆盖全部128来源（64正常、64异常）的896条clean/扰动观察，以及768条同源clean→扰动配对。逐图重放官方分数最大误差0；验证896份距离缓存原SHA，并核对GT/有效域与封存CSV的峰值、top-k及可见面积。重点为9次新增FP、8次新增FN，共8正常/5异常来源，不把条件重复当独立样本。

## 可以拆清的部分

**正常误报分三组：4次边界参与越界、1次距离与mask共同作用、4次有效区域匹配距离变化。新增漏检不是GT被mask删除：8次GT格全部在keep内，恢复clean mask仍然8次漏检。** 距离与分数汇总共同决定报警，不应当成互斥的四个原因。

### 正常图：9次新增误报

- **边界参与越界，4次：** capsules Normal/168 −12°、333 −12°、594 +12°及−12°。仅将不完整有效视野格置零、保持原top-k分母和阈值，就从FP变回TN；原top15中分别有3、3、2、2个不完整有效格。这里比此前“无效格上最高峰”的2次更多，因为最高峰合法不代表其他入选格合法。边界去除不能撤销编码器已混入的边界影响，也不证明其他有效格没有变化。
- **距离与mask交互，1次：** cashew Normal/050 blur。clean分数0.125318；只换blur距离、保留clean mask为0.166810；只换blur mask、保留clean距离为0.139783；两者一起为0.193170，超过0.181887阈值。新增keep 5格、移除0格。两个单独变化均未越界，组合才越界；均分交互项后的距离/mask贡献为+0.047439/+0.020412。没有旋转插值或边界混杂。
- **有效域距离变化仍足以误报，4次：** capsules Normal/303 −12°、525 combined、cashew Normal/006 −12°、098 blur。恢复映射的clean mask并排除边界仍然FP；主投影及最近邻距离、中心mask两项敏感度检查中结论一致。098 blur尤其直接：mask虽新增3格，但不改变top-k分数，+0.035508变化由已保留区域的匹配距离解释。只能称有效域热点，缓存没有物体语义标注，不能把它们都叫物体纹理或真实背景。

### 缺陷图：8次新增漏检

所有8次均为capsules，top1%=15格。GT覆盖格全部保留；最高响应格均有GT重叠且完全位于有效视野内。缺陷峰值全部高于原图像阈值，但最高15格均值低于阈值；每次只有1–4个保留格高于阈值。这是对原读出的解释，峰值阈值不是经独立正常校准的替代方法。

1. **5次主要由无GT重叠评分格贡献降低解释总分下降：** 000 +12°、blur、combined，012 +12°、combined。它们对总下降的贡献比例分别131%、63%、69%、88%、73%；超过100%表示GT支持部分反而抵消了一部分下降。特别是000 +12°，GT峰值0.259048→0.314677、GT支持的top15贡献增加0.004216，但无GT支持贡献降低0.017873，图像分数0.165343→0.151686，跌破0.153105。**缺陷峰值更强仍可能漏检，说明原报警依赖其他高分格共同支撑。** “无GT重叠”不等于语义背景；这些格可能位于正常物体、邻域或背景。
2. **3次GT支持的高分格贡献减少更明显：** 004 −12°、035 +12°、095 −12°，入选top15的GT重叠格分别2→1、2→1、5→3。004峰值几乎不变，095峰值上升，但其他GT支持格不足以维持均值。这是格级GT支持与排序变化，不证明真实缺陷面积物理缩小。
3. **模糊有一个不依赖旋转映射的明确距离下降例：** 000 blur，保留clean mask与观察mask得到相同分数0.146593；边界贡献为0；相对clean的−0.018750全部来自距离/读出变化。缺陷峰值下降0.056138，但仍为0.202910，高于图像阈值。

取消mask后8次都能报警，但GT格原本已全部保留，新增放进评分的是无GT重叠格，不能把这种救回叫恢复缺陷信号。

![8次漏检的排序距离曲线](contributors/fn_rank_profiles.png)

图中横轴为排序名次，不是同一物理patch；虚线为原图像阈值，只用于解释，不把它当像素判定阈值。所有8次除峰值以外的14格均值均下降，3次峰值上升。没有改变k、重新拟合阈值或选新参数。

## 全部正常图的代价核对

下表是相同原阈值下的**反事实诊断**，不是公平校准后的方法比较；映射clean mask需要配对原图，部署不可用。每列384次条件观察，分别来自64张正常和64张异常。

| 读出/反事实 | 正常FP | 异常FN | 相对官方的判断变化 |
|---|---:|---:|---|
| 原官方 | 11 | 95 | 原封存值 |
| 不完整有效视野格置零 | 7 | 101 | 修正4次FP，同时新增6次FN |
| 恢复映射clean mask | 6 | 98 | 修正5次FP；救回2次FN，同时新增5次FN |
| 取消mask，沿用原阈值 | 111 | 53 | 新增100次FP，减少42次FN |
| 改max，沿用top1%阈值 | 255 | 17 | 新增244次FP，减少78次FN |

去边界丢失的6次原TP：capsules Anomaly/006 combined、008 +12°/combined、037 −12°/combined、095 combined。这些原报警的最高峰也都与GT重叠；所以“GT峰值正确”和“图像报警依赖边界分数支撑”可以同时存在。诊断不能直接升级为删边界的改进。

## 归因规则及不能识别的部分

[规则](protocol.json)在读取本轮地图分析结果前固定。主分析将clean距离图在patch中心双线性映射到观察坐标；clean keep先扩成像素格块、最近邻仿射，再按patch覆盖率≥0.5返回网格。有效域使用已存`valid_fraction==1`。`T`始终是完整网格最高floor(1%)均值，屏蔽格置零，k不随mask/有效域变。

令D0/M0为投影clean距离/keep，D1/M1为观察距离/keep，V为完整有效域：Fij=T(Di×Mj×V)。报告：

- 几何/投影项：F00−clean分数；它包含插值、网格重采样和视野裁切，**不是已识别的模型几何失效**。
- 距离项：½[(F10−F00)+(F11−F01)]；mask项：½[(F01−F00)+(F11−F10)]。这是两因素平均顺序分摊，相互作用均分，不是唯一物理因果贡献。
- 边界项：原观察分数−F11。四项相加严格等于观察−clean分数（误差<1e−12）。
- 聚合另做精确恒等式：共同有效域内，分数差=固定clean top-k位置上的响应变化+重新选择top-k的增益；后者非负，因此不能把“重新选择”本身解释为在同一观察图上降低分数。
- 读取初轮结果后追加了[贡献核算](contributors/contributors.json)：直接按各自top15划分GT支持/无GT支持，以及峰值/其余14格；没有选择新检测器。这是事后解释，不是预注册效用检验。

**旋转的距离/几何数值不能强归因：** 双线性映射会压平尖峰。7次含旋转新增FN中，6次距离项在改成最近邻映射后由正转负。以000 +12°为例，主投影“几何−0.03827、距离+0.02516”，最近邻则“几何−0.00508、距离−0.00802”。两种都精确分解总差，但物理解释不同。因此保留敏感度，不声称已证明旋转损害编码器特征。距离缓存也不含完整扰动特征/最近邻身份，不能继续拆分编码变化与邻居切换。

不依赖该距离插值选择的结论包括：8次GT未被mask删掉、换回clean mask均不救回；边界置零修正4次FP；050 blur的mask×距离交互；无旋转blur的距离变化；原始排序分数与GT支持贡献核算。两种mask投影对17次事件的恢复判断相同。

## 已完成与下一步边界

目前已定位到**读出层面的具体依赖**：部分真缺陷报警需要其他无GT高分格支撑，而正常热点和填充格也能提供同类支撑。应保留这一问题及反例；它与既有“局部证据→报警”工作相连，本轮增加的是拍摄扰动下的具体分解，不能称全新研究主题。简单max、取消mask、全删边界都不满足本数据上的正常/异常保护目标，不重跑这些旧方案。

缓存可支持的拆分至此完成；不为补齐编码器/邻居的不可识别部分启动模型。后续方法或新推理需另行明确范围。本轮不修改报告、不合并dev/main、不重启AB-008候选。

## 复核与复现

- [逐对结果CSV](output/all_pairs.csv)、[含三种投影的全部JSON](output/all_pairs.json)、[17次新增错误](output/new_errors.json)、[分组汇总](output/summary.json)。
- [输入缓存SHA清单](output/input_manifest.json)、[分析回执](output/receipt.json)、[贡献核算回执](contributors/receipt.json)。下载文件逐一与回执SHA核对。A自检包含零角投影恒等、同图交换零变化、随机数组分解恒等及非负选择增益；不是B独立复核。
- [主脚本](../../../../scripts/research/analyze_acquisition_cache.py)、[贡献脚本](../../../../scripts/research/analyze_acquisition_contributors.py)，依赖numpy/OpenCV/matplotlib，仅CPU。远端源缓存位于`/data/disk1/home/kgliang033/runs/acquisition_state_v1_20261104/attempt01`；临时分析产物保留于`/tmp/ab008-cache-attribution-iJ2lh9CV`，本目录有完整小型输出，重现不依赖临时目录。

```sh
CUDA_VISIBLE_DEVICES='' python scripts/research/analyze_acquisition_cache.py \
  --run /data/disk1/home/kgliang033/runs/acquisition_state_v1_20261104/attempt01 \
  --rows research/outputs/acquisition_state_v1/results/evaluation/per_image.csv.gz \
  --protocol research/outputs/acquisition_state_v1/cache_attribution/protocol.json \
  --out /tmp/unique-cache-analysis-output
CUDA_VISIBLE_DEVICES='' python scripts/research/analyze_acquisition_contributors.py \
  --run /data/disk1/home/kgliang033/runs/acquisition_state_v1_20261104/attempt01 \
  --analysis /tmp/unique-cache-analysis-output \
  --out /tmp/unique-contributors-output
```

输出目录必须不存在，避免覆盖任何证据。下面逐例表覆盖所有17次事件；不把格图审阅当原RGB语义标注。

| 事件 | 原图 / 条件 | clean→观察分数 | 主要可识别因素 | 缓存格图 |
|---|---|---|---|---|
| new_FN | capsules/000.JPG / rotate_plus | 0.165343→0.151686 | 无GT支持贡献下降主导 | [00](output/cards/00.png) |
| new_FN | capsules/000.JPG / blur | 0.165343→0.146593 | 无GT支持贡献下降主导 | [01](output/cards/01.png) |
| new_FN | capsules/000.JPG / combined | 0.165343→0.134233 | 无GT支持贡献下降主导 | [02](output/cards/02.png) |
| new_FN | capsules/004.JPG / rotate_minus | 0.178512→0.139057 | GT高分格贡献减少 | [03](output/cards/03.png) |
| new_FN | capsules/012.JPG / rotate_plus | 0.159905→0.142904 | 无GT支持贡献下降主导 | [04](output/cards/04.png) |
| new_FN | capsules/012.JPG / combined | 0.159905→0.138637 | 无GT支持贡献下降主导 | [05](output/cards/05.png) |
| new_FN | capsules/035.JPG / rotate_plus | 0.155695→0.140269 | GT高分格贡献减少 | [06](output/cards/06.png) |
| new_FN | capsules/095.JPG / rotate_minus | 0.169818→0.152230 | GT高分格贡献减少 | [07](output/cards/07.png) |
| new_FP | capsules/168.JPG / rotate_minus | 0.135409→0.154607 | 边界格参与阈值越界 | [08](output/cards/08.png) |
| new_FP | capsules/303.JPG / rotate_minus | 0.146722→0.164157 | 有效域距离改变，原mask亦FP | [09](output/cards/09.png) |
| new_FP | capsules/333.JPG / rotate_minus | 0.150557→0.154608 | 边界格参与阈值越界 | [10](output/cards/10.png) |
| new_FP | capsules/525.JPG / combined | 0.125491→0.156267 | 有效域距离改变，原mask亦FP | [11](output/cards/11.png) |
| new_FP | capsules/594.JPG / rotate_plus | 0.142369→0.157008 | 边界格参与阈值越界 | [12](output/cards/12.png) |
| new_FP | capsules/594.JPG / rotate_minus | 0.142369→0.156714 | 边界格参与阈值越界 | [13](output/cards/13.png) |
| new_FP | cashew/006.JPG / rotate_minus | 0.151718→0.184232 | 有效域距离改变，原mask亦FP | [14](output/cards/14.png) |
| new_FP | cashew/050.JPG / blur | 0.125318→0.193170 | 距离×mask交互 | [15](output/cards/15.png) |
| new_FP | cashew/098.JPG / blur | 0.153540→0.189047 | 有效域距离改变，原mask亦FP | [16](output/cards/16.png) |
