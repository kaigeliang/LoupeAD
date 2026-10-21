# 初始化待核验说法处置

|原ID|本轮处置|证据/限制|
|---|---|---|
|V01|VERIFIED|AD05 ADC01/04/05；PCA与rotations已有；reference mask默认False、query mask启用分清|
|V02|VERIFIED限定|AD02；Fig9 MVTec，VisA为seed/shot表而非相同文字案例|
|V03|VERIFIED限定|AD03 Cable Swap，VisA未独立验证|
|V04|VERIFIED限定|AD04 VisA类别消融及MVTec图，非所有变换有害|
|V05|VERIFIED限定|AC04五个近义词，不是任意prompt稳定|
|V06|VERIFIED|AC01 ACC02/05，辅助正常/异常+mask监督|
|V07|VERIFIED已缓解|RM01；不从Intro读成residual|
|V08|VERIFIED限定|RW03/04；后作对前作诊断与TokenCLIP自身失败分开；AppH MVTec|
|V09|VERIFIED论文方法|RW06；新框架官方代码未找到，memory图预算未完全给出|
|V10|VERIFIED限定|RW07；AA-CLIP MVTec小缺陷/跨边界案例，未推广core3|
|V11|原描述不适用于当前v2|RW08：DP/PS/FP，对抗PGD，额外50normal probe数据；v1未差分，旧labelled calibration不能直接引用|
|V12|VERIFIED任务与机制|RW05；LOCO规则+normal calibration，不能说纯score-only无额外预算|

VERIFIED指原件/固定源码在所述范围支持，不是本组复现。hypotheses H01–H03保持UNVERIFIED，没有OUR_EXPERIMENT条目。
