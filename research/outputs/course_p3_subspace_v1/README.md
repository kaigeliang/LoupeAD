# 正常子空间与1NN互补：受控缓存筛选

用户要求继续寻找有效改进后，重新核对未实际测试的机制。裁块回退修复局部定位却未守住检出保护；本轮转向正常特征分布建模，历史失败不改判。当前状态只维护 [TASKPLAN](../../../TASKPLAN.md)。

主候选 **PCA_NN** 将正常PCA重建残差与原1NN地图按正常fit IQR等权融合；预定次候选 **PCA99** 使用残差单路；**Random_NN** 用同维度随机子空间作反证控制。99%解释方差来自[官方参数](https://raw.githubusercontent.com/CLendering/SubspaceAD/main/src/subspacead/config.py)，不在测试集挑rank。机制来源为[SubspaceAD](https://arxiv.org/html/2602.23013v1)；本轮S/14末层、448、8旋转、单位特征和query mask均沿用项目，不能称官方G骨干/多层/672/30旋转复现。阅读范围与备选淘汰理由见[来源记录](source_review.json)。

[冻结协议](plan.json)规定：原六类、K4、seeds17/29/43，先跑clean完整筛选；K4与50fit/50threshold身份不变。PCA只拟合K4 reference特征，fit正常图仅用于尺度/读出，另50张取第49顺位阈值；没有异常训练、测试阈值搜索或额外正常信息。所有新臂先导出分数并封存，再统一打开GT。沿用相同query mask与postprocessing，重新核验AD_P/Amulti控制数值。

进入鲁棒性阶段要求相对AD_P的clean图像排序、Recall/FPR、PixelAP/AUPRO5和联合命中共同守住，并且PixelAP/联合命中不劣于Amulti；完整输出每类每seed和配对FP/FN，随机控制同样好时不能宣称PCA机制成立。近似像素差不足以判断时不晋级。筛选只是development资格，不是稳健成功或新类别确认；即使通过，也先冻结后续四条件验证，不直接扩十二类。

运行在kgliang-server独立checkout，复用原AF认证特征和bank，CPU2线程、各阶段1小时上限。GPU当前由其他用户占用，本轮零encoder forward。PCA单路可降低bank存储，但混合臂仍需要原1NN bank；缓存评分时间不代表完整部署延迟。

复现依次运行 `scripts/normal_subspace/produce.py --cache <AF缓存> --out <新目录>`，再运行 `evaluate.py --scores <封存目录> --evaluation <原crop6评价资产> --out <新评价目录>`；不覆盖旧输出。原始native数组/模型留服务器，只收集可移植分数、指标、来源与回执。
