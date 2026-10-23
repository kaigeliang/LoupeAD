# 原图分块放大：独立协议审查

状态：PROTOCOL_REVIEW_ONLY；未启动 GPU，未读新增六类，未修改 tracked 文件。2026-10-23。

已读：AGENTS、TASKPLAN、TEAM_WORKFLOW、COURSE_REQUIREMENTS、native_crop_preflight，以及 run_p3_af / p3_af / p3_readout / run_p3_rdr 的实际实现。用户新授权允许先估算后小规模验证，且结果仅留本地；这优先于仓库默认 milestone push。

## 最小范围与数据预算

固定 cashew + capsules、seed17、K4、clean only。两类来自旧六类开发范围；完整测试集分别150、160图，不从已知错误中挑样本。每类维持原50 normal_fit + 50 normal_threshold，引用同一冻结 split，不增加正常数据、不借测试正常图校准。共享 K4 reference、八个45度旋转和冻结DINOv2。这里只能判断一次开发性pilot，不能称独立确认、跨seed稳定或VisA十二类结果。

参考原图8张、每图8个旋转；校准200图，测试310图。两个crop版本各4tile，因此需新编码 `(510 + 8*8)*4*2 = 4592` 个448输入。整个原图448分支应核验后复用既有缓存。若选择全量重建它，则另574次forward，必须单列额外成本，不冒充必要crop成本。

## 冻结操作定义

- 原图在任何canonical448降采样前取2×2均匀crop；连续理想范围每轴 `[0,4/7]`、`[3/7,1]`，即tile间相对25% overlap。
- 整数box取整方案必须固定并记录每图实际xyxy。小数边界、PIL半开box、cv2像素中心映射不可混用。每tile独立缩放到448×448，同一插值器和ImageNet normalization。
- 参考与query同样取crop；参考在裁块并resize后执行baseline同款8旋转。不要先旋转整图再裁块，否则边界/位置/黑边分布变成另一个干预。
- 高细节版本使用原RGB。低细节版本先以baseline同款插值降到448×448，再恢复到原尺寸，再按完全同样的box裁块。参考/query两侧都做此步骤；仅query降质会混入domain mismatch。
- 两个版本各有独立pool：K4 × 8 rotations × 4tiles × 1024patches。所有crop位置共享bank，不强加空间对应。baseline bank使用ALL参考patch，不筛reference PCA mask；crop应同样保留ALL bank patch。
- query使用既有whole448的global keep投影到common448，两个crop版本完全共享。避免每个crop重新拟合PCA引入额外mask干预。此设计无法恢复被whole mask完全排除的缺陷，应明确限制。
- 每tile的32×32距离图按原crop box反投影到common448，仅在该tile footprint有效。固定uniform overlap average；不要max-overlap或根据异常分数选择tile。先stitch，再共同query mask，最后统一sigma4。不要先给每tile sigma4再stitch，或将sigma4误作原图像素单位。
- 原global W保持已冻结AD native32→bilinear448→sigma4 map。

## 精确融合建议

令 C 为上述crop map，W为whole map。对每分支b，在50 fit normals上求每图top1%均值t_b，然后取s_b=IQR({t_b})，使用既有正常fit退化处理并记录floor触发。固定

`F = 0.5 * W / s_W + 0.5 * C / s_C`。

使用scale-only形式保留非负距离和背景0。它与先减median再平均只差每class/seed的固定常数；随后的P读出对top/max各自以同一50 fit median/IQR标准化，因此该常数严格抵消。避免对已中心化负图再把背景强行重设0。

每个arm的P读出固定：map top1%和map max分别以50 fit median/IQR标准化，然后max；50 independent threshold normals求rank49，严格大于判异常。不要在test上搜索fusion权重、tile数、sigma或阈值。

主要arm为HiFusion；LoFusion是同成本、同geometry的细节对照；HiCrop作为机制消融。还必须有W_P_same_readout：既有W map走同一448 top/max/P过程，无新编码成本。旧AD_P用native32 top1%，若只与旧AD_P比，提升可能来自readout改变。历史AD_P单列，不能替代这个control。

## 算力账本与小规模benchmark

- baseline bank32768patch =48MiB float32/384d；每crop bank131072patch =192MiB；Hi+Lo+whole同时驻留约432MiB，不含模型/激活/工作区。
- 每query四crop分别匹配四crop pooled bank：单版本16×baseline dot products；两版本32×，加whole最多33×。编码5视图并不意味着总runtime仅5倍。
- 1024×131072完整相似度矩阵为512MiB；128 query patch分块为64MiB。流式保留max可控显存；相同数学定义须验证分块结果。
- 全部4592 crop特征float32落盘约6.73GiB，仅特征体积，不含npz/元数据；可以仅保存reference bank和query原生距离图/哈希，query feature流式释放，避免无谓大缓存。
- benchmark只用reference/normal_fit，测warmup后单forward、两bank/四crop NN、decode/resize/postprocess、peak allocated/reserved、并发GPU状态。按实际样本数外推，并单列启动/IO/失败成本。当前没有实测时长，不应先写分钟/GPU小时数。
- 当前DPM不得中断或争用其卡导致不可解释计时；实时核对GPU UUID/PID/owner。若同卡并发，则必须披露，不能将并发wallclock当独占效率。

## 评价与停止

冻结源码、协议、input hashes、正常校准parameters以及全部test分数后才读取本轮标签/GT。旧test已用于开发这一事实不变。所有arms相同common448 GT nearest geometry，同一Pixel AP/AUROC和AUPRO@0.05积分实现。不要与前一轮constant14×14投影的diagnostic pixel绝对值直接比较。

报告image AUROC/AP、normal-only固定阈值Recall/FPR和TP/FP/FN/TN；pixel AP/AUROC/AUPRO；逐class和macro；高细节相对matched W与LoFusion分别配对。小缺陷coverage可作diagnostic，不能代替主定位指标。记录原图/448下component面积定义。

预设联合正向要求至少检测和定位各有一项真实改善，且显式检查Recall/FPR/Pixel AP/AUPRO代价。若只在AUROC升而Recall降，或Pixel AP升而AUPRO降，写成tradeoff；不事后改gate。仅一seed/两class即使胜出也只是值得扩展，不能宣布最终成功。建议固定paired-bootstrap按imageID同时作用所有arms，报告不确定性；不要把CI含0解释为已证明无害。

禁止得分后反复换crop位置/去掉不利类别/更改mask/只报告更好的secondary arm。首轮失败就保留负结果和解释，扩参须另立方案。
