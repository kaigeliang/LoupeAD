# 拍摄条件鲁棒性：全图共享参考成像状态（AB-008）

状态：PREPARING。用户2026-11-04明确授权实验并将主目标改为拍摄条件（光照、旋转、轻微模糊）鲁棒性。AB-007双向内容转移停止实施，0模型前向；新任务从a8159e5分出research/acquisition-state，不修改旧冻结设计。此候选为我们构造的待检验机制，不声称全球首次。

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
