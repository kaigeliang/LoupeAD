# 局部增量保护：受控小规模验证（AB-010）

状态TRAINING_COMPLETE / PROXY_GATE_FAILED / REAL_QUERY_EVALUATION_NOT_RUN，冻结bf8d9f8；[B预审](pre_review.json)及[独立CPU27项检查](independent_core_check.json)通过。用户已明确授权按[历史复核方案](../robustness_next_plan_v1/README.md)实现并运行，计划包含全部正常图；旧[方法草案](../defect_increment_design_v1/README.md)保持原字节。A实现/运行，B独立预审及结果审计；SPACE/RTC保持停止。

## 本轮实际结果：在预定代理门停止

完成8个checkpoint（4训练臂×2类）、4800次优化更新、396次encoder图像forward；GPU生产流程230.91秒，训练seal记录226.70秒。全部训练/代理来源为8张K4正常参考；另4张正常cal只做编码器资格。64正常+64异常query尚未运行，rawdual及官方等真实测试比较也未执行。不能把已有官方FP/FN与本轮代理指标拼成性能比较表。

| 类别 / 代理验证集 | 普通增强增量能量保留率 | 增量保护保留率 | 普通增强相对重构误差 | 增量保护误差 |
|---|---:|---:|---:|---:|
| capsules / 新随机数复制、细线 | 98.13% | 70.61% | 0.56269 | 0.34982 |
| cashew / 新随机数复制、细线 | 78.05% | 63.52% | 0.52941 | 0.36062 |
| capsules / 未训练平滑局部亮度编辑 | 52.35% | **46.42%** | 0.37310 | **0.39525** |
| cashew / 未训练平滑局部亮度编辑 | 53.55% | 54.63% | 0.32990 | 0.32843 |

这里保留率是**能量比**，即扰动后编辑增量平方范数除原始clean编辑增量平方范数，不是召回率，也不是范数比。误差相对原clean增量能量归一化，越低越好；能量越高不自动意味着方向更正确。

唯一触发主候选停止的组为capsules/heldout：正常配对误差0.37037→0.10083，同时编辑增量能量比0.46424低于预设0.5。程序保存`PROXY_COLLAPSE_STOP`并在任何新query前退出，未调参、改阈值或绕过门槛。cashew/heldout未触发。

可支持的解释：目标在训练同类编辑的新随机数验证上降低了增量重构误差，但这个改善没有稳定迁移到另一种编辑。**平滑局部亮度本身可能是正常变化，绝非真实缺陷真值；因此该门失败不能证明真实缺陷漏检增加，也不能证明整个方法家族无效。** 保留这一预先冻结的停止决定，不将它事后改名为真实检测负结果。目前没有“减少真实漏检且不增加正常误报”的新证据。

完整[代理指标](execution/attempt01/proxy_metrics.json)、[训练历史与checkpoint哈希](execution/attempt01/training.json)、[训练停止seal](execution/attempt01/training_seal.json)、[原失败日志](execution/run.log)、[原失败回执](execution/failure.json)和[流程状态](execution/pipeline_status.json)均保留。GPU已释放；完整136代理特征与8checkpoint保留在远端隔离目录，未删除或重写。

停止路径在原producer写`array_manifest.json`之前发生，故原training seal逐项绑定了训练/代理指标/代理名单及间接绑定checkpoint，但**没有逐个绑定proxy NPZ字节**。独立审计已核其起止哈希稳定和数值一致，不伪造原时点seal。实际测试分数、阈值、GT评价和变化图均NOT_RUN；不以未运行记零错误。

## 独立核验与结论边界

B独立CPU审计[PASS](audit/receipt.json)：11663项检查、141782610个数值、418输入末尾重hash，耗时150.72秒；未import生产算法，用NumPy/erf重建适配器和SciPy FP64距离，重算136四元组、288条per-proxy指标、24组汇总及唯一停止条件。代理算术最大差1.30e−7，原bank与clean teacher缓存逐值一致。0新encoder/GPU/query/GT，不声称独立训练重放。原4cal编码器parity只核producer记录，没有再次编码。

[独立原特征对照](audit/identity_proxy_diagnostics.json)显示，未适配DINO在平滑编辑上的扰动后/clean增量能量比为capsules1.12595、cashew1.00785。适配后能量明显降低；但这不等于异常检出率降低，也不能把0.464能量比说成响应消失——对应合并RMS幅度比约0.681。相比普通适配，protected在capsules未见编辑的能量、方向保留和误差均更弱，cashew略好；保留这种异质性。[完整独立解释](audit/interpretation.json)。

[审计脚本](../../../scripts/local_increment/audit.py)本轮仅执行`--audit-proxy-stop`分支，完整检测审计分支未运行。机器[关闭回执](closeout.json)将真实FP/FN置null而不是0。[12文件传输校验](transfer_receipt.json)远端/本地SHA一致；[资源及清理](gpu_after_and_cleanup.txt)确认模型GPU已释放，仅原常驻274MiB进程保留；本轮一次性CPU预检临时目录已移除。未生成测试图册，未修改旧实验或报告。

## 固定问题与数据

是否能在同一AnomalyDINO特征、参考、增强和训练预算下，相比普通增强适配减少拍摄扰动漏检且不增加正常误报？不把局部编辑代理当真实缺陷标签，不宣称全球原创或保证有效。

capsules/cashew、K4/seed0：每类4正常参考用于拟合与完整8旋转bank；20其他clean正常图只做阈值；每类32正常+32异常query。共128历史开发query（64正常）×7条件、40cal。来源完全沿原BNM/AB008，非未见确认；不读取182余集。四旋转及官方结果精确重放原sealed输入；新扰动只重新提取一次mid/deep特征以运行所有新臂及rawdual。

测试条件保留clean、gamma1.18/.85、±12°、blurσ1、gamma1.18→blur1→+12°。原448短边、保比例、patch14裁剪、float RGB变化、原始特征PCA keep均不变；各臂共享观测图的原keep，不依适配特征改变mask。训练不使用query、cal或GT，推理不输入clean配对图/扰动标签。

## 方法与固定实现

冻结DINOv2 ViT-S/14；仅在深层单位特征后训练g(z)=normalize(z+U GELU(Vz))。rank8，V随机/U零，初始恒等且梯度可动；中层仅供rawdual对照。参考和查询同样适配并重新单位化，不能通过缩范数压距离。

K4每源8训练编辑、4新随机数验证编辑、4未见机制编辑、1sham，共136四元组。训练/验证编辑为42×42像素复制和细线；heldout为平滑局部亮度变化，sham不编辑。编辑位于prepared图内，已知3×3格支持加一格环，均非产品/缺陷GT。四元组为x,E(x),T(x),T(E(x))，同T先gamma/blur再90°整数旋转，精确逆转非方形patch grid。

8种训练T按协议固定轮转。validation/heldout使用前4种T且编辑随机数不同；是K4来源内的代理检查，不是新来源或未见拍摄条件确认。heldout平滑亮度代理也可能属于正常变化，正用于暴露“保护编辑≠识别缺陷”的局限。

所有损失在g后的单位特征计算，向量平方范数按通道求和、再按token平均：

- Linv：g(Tx)与g(x)的平方距离。
- Lanchor：四种输入的g特征对原单位特征平方偏移。
- Ltail：正常x/Tx对其他K3适配参考的最近邻距离上尾均值，距离为半平方欧氏。
- Lpreserve：编辑区及固定环内，g(TE)−g(Tx)对stopgrad(F(E)−F(x))的平方误差。
- Lclass：同架构适配器加训练用线性头，编辑中心格的正常/编辑四元组均衡BCE；推理丢弃头，仍用1NN。

每步同一固定NumPy随机序列选择一个四元组，再抽256全图位置并联合25格编辑环。Ltail是这些正常token的top1%近似上尾，非全图精确上尾。训练银行每源固定均匀取256token，涵盖原8旋转；严格排除当前源所有旋转。推理仍使用完整原bank，不改变few-shot正常来源预算。

固定600步Adam、lr0.001、无weight decay；固定最后一步，不用真实query选checkpoint。四臂均有Linv+0.1Ltail+Lanchor。protected额外加Lpreserve；shuffled改用不同参考源的编辑增量方向并匹配当前增量范数，零donor方向直接停止；synthetic加0.1Lclass。适配器梯度范数clip10，所有臂同初始化、同数据/增强/更新步数。系数不是网格搜索结果。

## 对照与门槛

13个预定输出：official、重新cal的raw_max、raw_two_layer、四旋转map_mean/score_mean，以及ordinary/protected/shuffled/synthetic各自top1%与max。主要候选预先固定protected_max；protected_top完整报告但不能事后换成主候选。

各臂同cal20线性q95、严格大于阈值，跨测试条件固定。rawdual沿旧sqrt(deep×mid)空间最大值、normal-max20、OR官方报警；clean168分数和两类门槛与旧C2PR原始结果逐值核验。rawdual公式及保守工作点不同，不能将其当同校准的单臂AUROC原分数；ROC用两支各自阈值归一化后max，明确是复合报警分数。

在读取新query特征值前固定所有checkpoint并封存代理指标。正常验证误差下降、但protected编辑能量保留率低于原clean增量能量0.5时停止，不靠改权重续跑。报告validation/heldout的正常不变性、正常尾部、编辑能量保留、方向投影和相对重构误差；sham应为零增量。该门只拒绝明显坍缩，不能代替真实缺陷检验。

全量评价逐类/条件FP、FN、相对自身clean新增错误、固定官方clean正确集受损、每源worst-case；列GT格支持救回、丢失原成功、非GT救回。非GT不自动叫背景，边界参与单列。置信区间按类别×标签分层、原图携带全部条件重采样2000次；重复条件不是新样本，零新增FP不保证总体风险为零。

晋级要求主候选相对官方、同读出ordinary/synthetic、raw_max、rawdual及两种四旋转：clean FP/FN不增加，六扰动总FP不增加且FN严格减少，正常源worst-case不恶化，GT支持救回多于GT支持丢失。shuffled仅机制控制，不替代强对照。每类/条件退步完整披露；失败即固定配方NO_GO，不扫参、不升级到其他seed/余集。曲线只诊断阈值贸易，不据测试标签选择阈值。

## 预算、核验与复现

[机器协议](protocol.json)冻结全部系数/身份/预算；[rawdual旧控制](raw_control.json)绑定旧结果来源。预计4正常cal资格+392代理+768扰动query=1164新encoder forward；3000上限、GPU流程1800秒、24GiB allocated。4臂×2类×600=4800更新。所有臂共享编码缓存，训练/检索流水线测时标shared，不声称端到端加速。只运行一轮，不自动扩预算。

CPU先核恒等恢复/首步梯度、NN距离及两侧梯度、停止梯度、非方形逆rot、编辑支持、sham和读出。正式训练前核4cal的fresh mid/deep/raw特征对旧缓存误差≤2e−5；所有936观测核原PCA mask一致、未适配深层距离对旧map≤2e−5。任何数值/来源/预算失败立即停止并保留日志。

运行环境沿原远端Python。隔离目录包含protocol.json、raw_control.json、contract.json与source/{core,run,evaluate,acquisition_state}.py；contract绑定源码和协议sha。执行run.py --root目录，成功SEALED_PRE_GT后才能执行evaluate.py --root目录。评价前重新验证所有936来源×条件、cal门槛、源码、训练seal/checkpoint、数组、旧GT receipt/hash；不重新拟合。原权重/缓存/协议/结果/报告不覆盖。

此固定配方在代理门结束，真实测试步骤仍NOT_RUN；不会因实现了评价脚本就称已经完成真实FP/FN对照。该步骤若未来执行必须作为明确的新诊断阶段保留当前停止记录，不能静默跳过门槛或把此次结果改判成功。
