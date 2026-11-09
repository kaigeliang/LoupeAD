# VisA：合成正常扰动 PNQ 代理最小机制实验

**已完成：NO_GO_FIXED_RECIPE。** 用户授权以VisA为主实现并运行最小机制实验。当前任务状态见[TASKPLAN](../../../TASKPLAN.md)。[冻结协议](protocol.json)只适用于本轮新候选，不恢复历史停止的PCA/Context等配方。

两类capsules/cashew、K4 seed0，复用BNM历史128 query（各类32正常/32异常）与40正常cal，非独立确认。仅K4参考用于basis，cal20/类另披露，不称全部正常信息仅K。基线原8旋转bank与query mask/预处理/末层特征不变；查询和校准复用哈希验证缓存，新参考合成图做新鲜DINO前向。

四臂：原AnomalyDINO；clean普通centered PCA；同全部增强特征的centered PCA；synthetic差分uncentered二阶矩。后三臂rank8固定，对同baseline最近邻residual正交投影，平方Euclidean/2。故分数降低是数学必然，不能视为成功；各臂仅normal cal20独立取q95阈值。为隔离子空间机制，本轮不加Mahalanobis whitening或分数融合；不能称完整PNQ-AD。O单独输出，低O不改判正常，零residual另记。

合成仅gamma .8/1.25和brightness .8/1.2，4张原参考逐位置差分；严格称数字代理，不称物理多光照。额外32合成+8API/cache parity前向，cap48、1800s/2GiB，零训练。同增强PCA用于控制额外合成预算，clean PCA成本较小另披露。

先保存预测/normal阈值及hash seal，再读GT。原图pixel AUROC/AP、AUPRO.30（131072 bins）、逐组件native hit与O能量保留、FP/FN及2000次原图bootstrap。组件像素阈值为normal cal各图max的q95，10%覆盖视为命中；非test-normal oracle。GT→token按shortedge448最近邻、右下裁至patch14、any overlap诊断。所有正常图参与pixel评价。

预设联合门：每类FP/FN均不增，总FP至少少1；每类PixelAP和AUPRO下降不超过1pp；总错误严格少于同增强PCA。否则固定版本NO_GO，不扫rank/增强/阈值，不因失败换类；通过最多development signal，非通用确认。

复现：`python scripts/research/pnq_visa_proxy.py infer --protocol <protocol.json> --run <new-run>`；封存后运行同脚本 `evaluate`。需要协议固定的服务器父缓存/模型/数据；不覆盖历史输出。


## 结果：未实现“减少误报且保留真实缺陷”

[完整指标](results/evaluation/metrics.json)、[逐图变化](results/summary/changes.csv)、[预设判决](results/evaluation/decision.json)。128张历史开发query（64正常、64异常），一个固定参考组，不作独立确认。

| 方法 | FP / 64正常 | FN / 64异常 | Image AUROC macro % | Pixel AP macro % | AUPRO.30 macro % | 组件命中 / 103 | 判出且命中组件 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原AnomalyDINO | 1 | 19 | 96.4844 | 46.4629 | 96.3485 | 49 | 45 |
| clean PCA rank8 | 2 | 18 | 97.0703 | 47.5257 | 96.6434 | 52 | 48 |
| 同增强PCA rank8 | 2 | 18 | 97.0703 | 47.5230 | 96.6431 | 52 | 48 |
| **合成PNQ rank8** | **2** | **19** | **96.5820** | **48.1672** | **96.6254** | **46** | **43** |

PNQ没有消除任何原FP，新增capsules正常333；异常判定名单完全不变。333的原score0.150557低于正常校准阈值0.153105，投影score虽然降到0.139385，但新的正常阈值降到0.139068，成为FP。这说明分数收缩不保证正常尾部改善；不能为消除该FP事后改阈值。

三个原命中的组件不再达到native normal-cal阈值下10%覆盖线：capsules037组件1（193pixels，覆盖46.11%→0%）、071组件1（24670pixels，10.11%→9.81%）、093组件1（705pixels，39.15%→6.81%）。这是固定pixel工作点的定位损失，071贴近预设10%线；不能将全部差异都解释为缺陷完全消失。037/093也显示不能只看平均Pixel AP。组件阈值按各方法normal cal独立确定，结果不等于投影的纯因果效应。

与此同时，PNQ的Pixel AP确有+1.7043pp、AUPRO.30 +0.2768pp，两个类别的聚合定位指标都未触发1pp非劣失败。但未减少FP、未优于同增强PCA的总错误；预设联合门失败，固定配方停止。不追加rank/增强/阈值扫描，不因局部正向指标改判GO，也不据本小试否定所有物理配对PNQ。

GT token上的平均sqrt(O)约0.9678，是有效query-mask内GT格的逐图特征能量保留，不是“96.78%缺陷检出率”。低O不曾改判normal；固定observability分箱见[描述性风险统计](results/summary/summary.json)，没有建立校准概率、因果关系或跨域预测价值。[2000次条件bootstrap](results/evaluation/bootstrap.json)给出PNQ ΔFP95%区间[0,3]、ΔFN[0,0]；区间条件于固定参考/校准/历史队列，不覆盖开发选择。该bootstrap未由独立checker复算。

![全部PNQ判定变化及定位丢失来源](results/summary/review_cases.png)

AI检查了上述全部4张来源图的对照卡（非人工标注）：正常333的热点仍存在；037/093的小GT区域响应变弱；071的主缺陷区域仍有明显热点，其失败主要是固定覆盖门槛附近的变化。图中每行baseline/PNQ共用颜色范围，不对模型score做缩放。视觉印象只作辅助，组件覆盖与阈值数值才是上述结论依据。

## 核验、成本与复现

冻结推理/评价源码commit `402a847`；[运行回执](results/execution.json)：40次新增参考forward，零训练，推理/评分279.40秒（不含模型加载；含参考编码、评分/IO），peak allocated约121.1MiB；shared GPU RTX A6000，同卡其他任务仍在运行。不是独占测时或端到端部署速度。168份新预测对应128query+40cal；query/cal backbone特征为经哈希和baseline parity验证的缓存复用，不冒充168次新鲜前向。新参考API/cache parity最大误差0。完整features/maps/bases保留服务器run，不加入Git。

独立B核验：[预测/判决](results/review/predictions_and_decision.json)检查174份seal文件、168记录、K4来源/差分构造/二阶矩/PCA、24固定token全bank FP64距离与投影，最大差2.78e−17；[native像素](results/review/pixels.json)检查40cal阈值、64异常mask、412条组件×方法、PixelAP/AUROC/AUPRO和GT格几何，最大差2.78e−16。没有重跑encoder；像素使用相同标准cv2/scipy原语，核验的是固定131072-bin指标，非连续排序精确值。65536-bin敏感性同时保存在metrics里。

长期工具：`scripts/research/pnq_visa_proxy.py`（infer/evaluate）、`summarize_pnq_visa_proxy.py`（聚合/定性图）、`audit_pnq_visa_proxy.py`（--run --out --evaluation）、`audit_pnq_visa_pixels.py`（--run --out）。数学回归3项通过，真实输出独立核验通过，与科学NO_GO分开记录。

服务器完整run：`/data/disk1/home/kgliang033/runs/pnq_visa_proxy_v1_20261109/attempt01`；冻结source在同级`source/`，Python `/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。保存预测/阈值seal、原日志及所有失败门；没有覆盖历史研究、报告、数据或AD2资格记录。
