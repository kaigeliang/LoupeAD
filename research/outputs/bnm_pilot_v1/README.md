# BNM 两类严格参考预算小试

状态：FROZEN / RUNNING。实现冻结e0d1c6a，来源名单封存9dd1c55；实际阶段以TASKPLAN及服务器pipeline_status为准。用户2026-11-02明确授权实现BNM，并和官方AnomalyDINO、双层独立平均、独立max、联合平均比较，正常图一起评价。

## 问题与固定范围

BNM在冻结DINOv2-S/14第6/12层配对正常token上计算 `min_j max(d6(q,j),d12(q,j))`。距离为单位特征平方L2/2。它检验共同正常解释是否优于独立匹配及可补偿的平均目标；不预先认定这种失配是实际漏检原因，不声称全领域首创。

| 方法 | 每个query token的距离 | 主要比较用途 |
|---|---|---|
| 官方AnomalyDINO | `min_j d12(q,j)` | 不变末层基线 |
| 双层独立平均 | `(min_j d6(q,j) + min_j d12(q,j))/2` | 双层信息本身 |
| 独立max | `max(min_j d6(q,j), min_j d12(q,j))` | 去掉共同token约束的BNM对照 |
| 联合平均 | `min_j (d6(q,j)+d12(q,j))/2` | 同token匹配但允许一层补偿另一层 |
| BNM | `min_j max(d6(q,j),d12(q,j))` | 同一个正常token在两层均须匹配 |

- capsules、cashew，两者均为课程六类；前者考察正常外观变化，后者接续中层补充线索。两类已用于历史开发，非独立确认。
- K4、seeds0/1/2；排除按序前20张正常train后，按官方源码连续切片选每seed4参考，不称随机抽样。
- 每类32正常test＋32异常test，按固定路径SHA排序选取；共128测试原图，40正常train仅最终image q95校准，无normal-fit。三参考组不增加独立测试样本数。
- 官方短边448、原生长宽比、右下裁到14倍数、8参考旋转、单query视图；五臂共用末层PCA mask。每图固定PCA RNG=0是明确的可复现性修订。
- 图像聚合沿用官方完整grid top1%，地图沿用官方原尺寸bilinear及sigma4平滑。20cal仅 `np.quantile(.95, method='linear')`、strict `>` 图像阈值，不保证样本外5%FPR。

冻结机器协议：[protocol.json](protocol.json)。最新五页课程PDF和历史实验预算差异见[课程要求](../../../docs/COURSE_REQUIREMENTS.md)；本轮不使用旧50-fit/100cal，也不扩大为全课程矩阵。

## 评价与解释

主指标Image AUROC；BNM对official为主要基线比较，对independent_max为机制比较，四对照全部保留。按class×label原图成组bootstrap2000次，绑定全部参考seed和方法，报告95%及四比较Bonferroni98.75%近似区间；条件于固定参考/校准/开发队列，不证明泛化。

同时报告所有正常/异常的native pixel AUROC/AP、图像FP/TP、正常像素尾部和区域命中得失。像素0.1%正常面积阈值使用query normals，严格标为诊断oracle，不能部署或据此调方案。原图区域按8连通，small为短边448等效面积≤196，hit为区域覆盖≥10%。保存新增与丢失身份，seed重复不冒充物理缺陷。

像素连续指标用固定131072-bin，65536及固定每类first1N1A精确排序检查数值敏感性。图像AUROC精确。主区间跨零记未确认；负点估计不等于证明无效。若BNM未超过简单对照，停止当前固定配方，不继续调层号/尺度/权重。

## 实现与复现

- [producer](../../../scripts/research/run_bnm.py)：准备/身份核验、360主前向＋4官方API检查、五臂穷举检索；完整504条官方detector缓存重放检查。GT像素只在预测封存后交给evaluator。
- [evaluator](../../../scripts/research/evaluate_bnm.py)：输入封存校验、正常阈值、原尺寸像素/区域、配对统计。
- [CPU评价回归](../../../scripts/research/test_evaluate_bnm.py)；producer `selftest`覆盖独立公式、分块、tie和代数关系。
- [独立匹配核验](../../../scripts/research/audit_bnm_matching.py)：完整bank配对和文件哈希，每条记录固定8个token用FP64距离重算，所有图像分数独立重算；不读GT或加载encoder。
- [独立指标核验](../../../scripts/research/audit_bnm_metrics.py)：复算q95、图像指标、正常/异常得失及2000次配对bootstrap；[定性图工具](../../../scripts/research/plot_bnm.py)仅在评价完成后选择四个事后诊断例，图例不作为总体收益证据。

服务器产物根：`/data/disk1/home/kgliang033/runs/bnm_pilot_v1_20261102`。代码与协议复制到独立run目录，既有冻结产物只读；原图、checkpoint、完整特征和地图不进入Git。CPU环境为既有aiaa3201-p1p2；完整原数据使用主项目visa_course/raw，不能用luna的局部raw符号链接。

```sh
python source/run_bnm.py selftest
python source/run_bnm.py prepare --protocol protocol.json --run .
python source/run_bnm.py infer --protocol protocol.json --run .
python source/evaluate_bnm.py --run-root . --protocol protocol.json --output evaluation
python source/audit_bnm_matching.py --run . --output audit_matching
python source/audit_bnm_metrics.py --run-root .
python source/plot_bnm.py --run-root .
```

资源：RTX A6000共享使用，400前向硬上限、GPU阶段30分钟/8GiB，CPU评价60分钟计划上限；无训练，不占卡守位。五臂共用检索的耗时不冒充单方法延迟，当前不作效率优势主张。启动、失败和最终资源实测另由运行回执记录。
