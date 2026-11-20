# 拍摄条件鲁棒性：全图共享参考成像状态（AB-008）

状态：**COMPLETE_VERIFIED / NO_GO_FIXED_RECIPE**。用户2026-11-04明确授权实验并将主目标改为拍摄条件（光照、旋转、轻微模糊）鲁棒性。AB-007双向内容转移停止实施，0模型前向；新任务从a8159e5分出research/acquisition-state，不修改旧冻结设计。此候选为我们构造的待检验机制，不声称全球首次。

## 实际结果与决定

按冻结源码`f6ef8a5`完成**4,092 forward、0训练/反传**。936个观测=128 query×7条件+40 clean cal；不是936张独立图。预测/阈值先封存，随后才读取GT。执行375.75秒（不含模型加载，包含参考状态编码/检索/IO/hash），峰值allocated约936MiB；外层3600秒总进程限制未触发。GPU已释放。它是增加参考bank和查询视图成本的鲁棒性候选，不是加速方案。

下表每个单条件都是64张正常、64张异常；数值为 **FP / FN**。非clean合计是各384次判断，仍来自相同64正常/64异常原图。

| 输入条件 | 官方受控复现 | 四旋转分数均值 | 四旋转热图均值 | **共享成像状态** |
|---|---:|---:|---:|---:|
| clean | 1 / 19 | 3 / 15 | 3 / 15 | **3 / 15** |
| dim gamma1.18 | 1 / 19 | 3 / 16 | 3 / 15 | **3 / 15** |
| bright gamma0.85 | 1 / 18 | 3 / 15 | 3 / 15 | **3 / 16** |
| rotate +12° | 1 / 14 | 2 / 18 | 2 / 13 | **2 / 15** |
| rotate −12° | 5 / 16 | 3 / 14 | 3 / 13 | **3 / 13** |
| blur sigma1 | 2 / 14 | 2 / 15 | 2 / 14 | **2 / 13** |
| combined | 1 / 14 | 2 / 21 | 4 / 16 | **3 / 15** |
| **六扰动合计** | **11 / 95** | **15 / 99** | **17 / 86** | **16 / 87** |

完整10臂/每类/每条件见[逐条件统计](results/evaluation/by_condition.csv)，全部8,960行见[逐图表gzip](results/evaluation/per_image.csv.gz)，[判决及配对区间](results/evaluation/summary.json)。**93门中11门失败，固定版本停止，不调参数重跑。**

- 相对四旋转分数均值，非clean少12次FN但多1次FP；配对原图bootstrap的候选−对照95%区间：FN `[−19,−6]`，FP `[−3,6]`。这是历史开发数据的条件描述区间，不是独立确认。
- 更关键的是，相对同读出的四旋转热图均值，非clean仅少1次FP、却多1次FN；两者总错误均103。差值区间FP `[−3,0]`、FN `[−2,5]`。**不能把相对分数均值的改善归因于新的共享状态机制。**
- 最坏条件至少错过一次的异常原图：候选20、分数均值24、热图均值20；至少误报一次的正常原图：候选5、分数均值5、热图均值6。这些支持有限取舍，不能覆盖逐条件保护线失败。
- 自由逐view/逐patch增强bank为13 FP / 90 FN，总错误也103；错位状态为16 / 86。共享状态未建立超过这两个预定机制控制的优势。全均值选状态16 / 88、固定bank均值13 / 91、单view共享状态8 / 93也全部保留，不后选它们替代主候选。

![全部关键对照的固定阈值鲁棒性](figures/robustness.png)

## 失败定位与空间证据

两类候选阈值与四旋转热图均值**精确相同**；见[阈值](results/thresholds.json)。因此二者的决策差异在本轮来自选中参考状态后的分数，而非重新降阈值。状态0时两者图和分数相同，这类相对分数均值的救回不能归功于状态适配。

具体反例：capsules037、087在+12°下原热图均值命中GT格且报警，共享状态选择gamma1.25后变成漏检。037分数0.143066→0.140772，阈值0.142279；087分数0.142315→0.142256，阈值相同，后者贴近阈值。共同成像解释仍可能减少真实缺陷证据，不能由bulk残差较小推出报警更可靠。

相对分数均值，Normal594在+12°和组合条件新增2次FP，Normal525在+12°消除1次FP；净增加1次不代表只影响了一次判断。cashew074在clean/bright各新增一次漏检；虽然clean总FN仍15，个体正确性已经交换，不能写成“全部干净成功例保持”。

相对分数均值共19个决策差异，其中14次异常救回、2次异常丢失、2次新正常FP、1次正常FP消除。14次救回中10次argmax格有GT支持；另外4次为cashew007/+12°、062/blur、064/clean、074/dim。前三个top1%贡献格集合中仍有GT，不能仅按argmax断言纯背景；**074/dim连贡献格集合都无GT支持，必须单列为非缺陷证据救回**。GT格相交仍不证明因果归因，图像标签正确不等于找到了缺陷。

B已实际查看全部19张卡，见[完整视觉复核](review/visual_review.json)（AI辅助审图，非人工标注）。四个非GT峰救回的具体解释：cashew007/+12°、062/blur、064/clean分别有3/2/2个top-k格与GT相交；其中064的最高峰明确在左上外部背景，必须标为“背景峰＋另有缺陷贡献格”，不能写成纯缺陷救回或纯背景集合。074/dim的10个贡献格都不接触GT，目视热点在产品表面，标为“物体非GT热点救回”，不误称外背景。

Normal594两条件的数值峰在有效域内的左下被画幅截断的胶囊端部；top-k另含3个完全无效的右下反射边界格。故既有真实正常结构热点，也有人工边界影响，不能将整个FP解释为padding或背景导致。原始数字扰动只是压力测试，不能等同真实重拍。

全部19张变化卡见[索引](figures/cards.json)；19卡针对分数均值差异，不冒充涵盖与全部10臂的差异。相对热图均值的8个差异另列于[诊断](results/diagnostics.json)。GT变换后无完全裁失实例；边界部分裁失与有效格限制仍逐图披露。平均每异常图的有效格AP：clean 0.614121（热图均值0.614170），六扰动0.609021（0.601685）；这是描述性副终点，**不是完整Pixel AP、定位鲁棒GO或课程全量结果**。

## 工程核验与复现

[预测独立审计](review/audit_predictions/receipt.json)：52,490检查、9,360分数、20阈值、4092前向身份及全部输入hash；432个正常token对完整bank的独立FP64距离，最大差6.70e−7。[评价独立审计](review/audit_evaluation/receipt.json)：763,060检查、8,960行、93门、2000次source bootstrap、全部保存空间字段/AP，额外4异常原图×7条件的GT几何独立重建；最大标量差4.44e−16，NO_GO判决一致。独立审核是另一个Agent的独立实现，不是人工评审，也没有重新编码全部扰动特征。

[冻结协议](protocol.json)、[预测封存](results/prediction_seal.json)、[启动记录](launch.json)、[最终预审](review/final_pre_review.json)、[独立审核程序](review/audit_acquisition_state.py)。科学runner SHA `0c337945f5b79113462c2b791cbb305884a3ff3fe02f67b821723a9a5d89291a`，协议SHA `5712b697488390f60aa6718bafb1e5c38a60f82e205a0c46a6d0ceae711de913`；本次未改冻结科学源码或协议。原始设计的README hash可在冻结commit恢复，当前入口追加结果。绘图工具仅补入热图均值曲线与overview-only入口，分数/阈值/卡片没有重算或选择。

远端完整目录`/data/disk1/home/kgliang033/runs/acquisition_state_v1_20261104`，Python为`/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。`attempt01/maps`、18个完整bank、16正常审计特征、评价mask格数组保留远端，不将大缓存/数据集加入Git。本地保存完整分数、阈值、逐图CSV、日志、图卡及独立回执；gzip只无损封装原CSV/ledger，解压SHA与回执一致。

```bash
python scripts/research/acquisition_state.py selftest
python scripts/research/acquisition_state.py predict --protocol research/outputs/acquisition_state_v1/protocol.json --run <fresh-run>
python scripts/research/acquisition_state.py evaluate --protocol research/outputs/acquisition_state_v1/protocol.json --run <sealed-run>
python research/outputs/acquisition_state_v1/review/audit_acquisition_state.py --stage predictions --protocol <protocol> --core scripts/research/acquisition_state.py --run <sealed-run> --output <fresh-prediction-audit>
python research/outputs/acquisition_state_v1/review/audit_acquisition_state.py --stage evaluation --protocol <protocol> --core scripts/research/acquisition_state.py --run <sealed-run> --prediction-audit <prediction-audit> --output <fresh-evaluation-audit>
python scripts/research/plot_acquisition_state.py --protocol <protocol> --run <sealed-run> --out <fresh-figures>
```

需具备协议绑定的原始资产/缓存环境；上面是复现入口，不是自动重跑许可。本轮结束，不扩大状态网格、扰动幅度、参考组或确认集；保留简单TTA作后续鲁棒性强对照，不把本负结果包装成方法成功。

## 目标与已有失败

同一产品发生拍摄条件变化后，减少额外正常误报、额外缺陷漏检及缺陷定位损失，同时保住clean性能。保持每个方法在clean normal calibration上确定的阈值，不能在每个测试扰动上重新校准。检验数字扰动，不等于真实换光源/重新拍摄；轻微模糊也可能销毁细节，不能承诺不可见缺陷仍可恢复。

旧[选择性复检](../selective_reinspection_v1/README.md)在bright条件下有明显正常尾部代价；旧[rotation×gamma](../rotation_gamma_tta_v1/README.md)与四旋转的288次判断相同；旧[光度校正](../photometric_contamination_v1/README.md)的区域排除未超过trimmed10。故不再以增加TTA或留区拟合作为贡献。

## 单一假设与算法

大部分成像变化作用于全图，而缺陷通常局部。对每张查询只允许选择一个正常参考成像状态，可吸收全局拍摄差异，又避免每个patch从任意退化参考中各找解释，把局部缺陷也吸收掉。大面积缺陷、局部反光和不同区域照明可能破坏此假设，失败保留。

冻结DINOv2 ViT-S/14和原K4，正常参考原有8旋转保留。对每个已准备的参考RGB额外构造9个固定状态：gamma∈{1,.8,1.25}×Gaussian sigma∈{0,.8,1.6}，先gamma后blur。identity状态使用原tensor/缓存，其他状态不进行学习、调色拟合或目标异常训练。每个状态建立等大小独立bank；9倍bank空间与参考编码开销必须披露。新增正常来源为0。

查询做原图和3个90°旋转，逆旋转每层deep的1NN距离图后均值得到每个状态的图d_s。keep仅由当前观测的未旋转查询按原PCA规则计算，所有臂和视角共用；不读取其clean配对图、条件标签或GT。对keep内d_s排序，取最低floor(.8N)项均值L_s，s*=argmin L_s（状态按上述顺序，平局取前）。全图统一用d_s*，图像分数沿用全图最高1%均值。不加official OR，因为须允许修正被扰动诱发的官方误报。

主候选 `shared_trim`，与以下固定对照共用观测及bank：official（identity bank/单view）、rotation4（identity bank/4view）、shared_mean（全部keep均值选状态）、union_patch（每patch min_s d_s）、bank_mean（mean_s d_s）、wrong_state（(s*+4)%9）、rotation_score_mean（identity bank每view先top1%再均值；沿用旧强TTA读出，其展示map仍为均值，不与该score等价）、union_view_patch（先每view逐patch min_s再均值，真正自由增强bank）、shared_single（仅未旋转view的同一trim规则）。各臂独立使用20 clean正常校准图linear q95且所有扰动固定此阈值；不得按测试FPR选阈值、后选最佳消融或更新bank。

## 首轮固定验证

capsules/cashew、seed0、K4，继承BNM128历史query（每类32正常/32异常）及40cal，reference/cal/query互斥，明确历史开发暴露。7条件：clean、gamma1.18(dim)、gamma.85(bright)、旋转+12°、旋转−12°、Gaussian sigma1.0、gamma1.18→blur1.0→旋转+12°组合。参数在生成数据前固定，与参考状态网格不同；模型函数不能接收条件身份。处理prepared RGB，旋转双线性/reflect101，固定中心、保持画幅；报告视野裁切，不把人工旋转当真实3D姿态。cal仅clean，参考不来自query。

主终点：固定阈值下每条件FP/FN、相对同源clean的TN→FP及TP→FN；每个source跨条件聚合worst-case错误，所有正常图完整评价。像素证据以变换后的GT与预测高分格相交、GT可见面积及格AP辅助报告，背景救回单列；旋转GT先按原短边448最近邻resize、右/下patch裁切，再用同中心同矩阵最近邻warp且外部填0，同时以RGB的双线性warp浮点全1、只保留权重完整的像素得到有效域；定位AP仅在完全有效的格上解释，部分/全裁失逐图记录。RGB反射边界造成的复制内容不当作有来源GT证据。定位为描述性副终点，未通过定位保护门不得宣称定位鲁棒性；不能仅以AUROC均值或更稳定但始终错误的预测过门。

预定开发门：候选在每类及总体、clean和每个非clean条件的FP/FN均不得多于rotation4及旧强rotation_score_mean；6个非clean条件合计FP与FN相对rotation_score_mean至少各减少2次，且worst-case正常误报source和异常漏检source均不增加。候选的非clean总错误须严格少于union_patch、union_view_patch、bank_mean、shared_mean和wrong_state，否则共享trim机制未建立。shared_single仅用于分解旋转成本，不替代主方法。所有门都是实用筛查，不是统计显著性。

配对bootstrap按128个原图、class×label分层2000次seed20261104，保留同图全部条件，报告FP/FN差及worst-case差95%区间；条件/view不是独立样本。不调参重跑；增加FP或FN违反保护线为NO_GO_FIXED_RECIPE，其余增益不足为NO_INCREMENT_ESTABLISHED，身份/几何/数值失效为INCONCLUSIVE。通过最多DEVELOPMENT_SIGNAL，不能称独立确认或已证明真实拍摄鲁棒。

预算：128×7×4+40×4=3744查询forward；8原参考×8旋转×9状态≤576参考forward；资格/复算预留≤64；总计划≤4384，硬上限6000图像forward、3600秒GPU、24GiB allocated、0训练/反传。复用合格identity缓存会减少实际开销；共享设备成本标shared，不称速度方案。预测与阈值封存后才开封GT评价，所有失败日志保留。

## 先例与证据边界

本地已核对跨版本证据图谱及旧鲁棒/光度/视图工作，未找到相同“全图共享退化参考状态 vs patch自由选择”的固定检测小试。全局nuisance估计、鲁棒trim、参考增强和TTA均是已知工具，组合不自动成为原创贡献。参考先例：[RoDA](https://arxiv.org/html/2503.14910v1)（旧光度审核已记录异常可能影响域对齐）；本轮只沿用此关系，未复现其方法。真正待验证的是全图约束在本扰动与few-shot条件下，是否比自由增强bank保留更多缺陷且减少正常误报。
