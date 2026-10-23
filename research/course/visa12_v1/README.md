# VisA 十二类数据与协议审计

本目录为成员 B 的独立 CPU 数据审计与协议交付；当前状态、分支、PR 只维护于 [TASKPLAN](../../../TASKPLAN.md)。正式基线和 P3 评价未运行。本目录的原始 JSON 是CPU审计使用的冻结输入/回执，本文集中解释方法、限制与复现；它们不是十二类 P3 的执行许可。原六类源码和结果保持原件。

## 证据与来源

- **V12-S01 · CODE_OBSERVATION / VERIFIED**：官方来源为 [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff/tree/2a692ab575001cbde74d402d897a7286086c6199)，固定 commit `2a692ab575001cbde74d402d897a7286086c6199`；服务器该快照的全部文件 SHA256 与 `research/course/source_snapshots.json` 对上。使用 `split_csv/1cls.csv`，不是2cls split；SHA256 `a48557e6033318cb90556f706196bc9d247a776a23ea51aecee5a80dd0332995`。README、LICENSE-DATASET、split 和 prepare_data 读取/核验日期 2026-10-23。数据 CC BY 4.0；代码许可与数据许可分别记录于官方快照。
- **V12-S02 · CODE_OBSERVATION / VERIFIED（本地身份）**：服务器 archive `../aiaa3201/data/downloads/VisA_20220922.tar`，官方 URL `https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar`。历史来源回执是 `research/outputs/p1_cpu_prep/prepared_files.json` 的 archive 字段；本轮重新内容核验见 `audit.json`。此 SHA 为本地冻结值，官方 publisher checksum 未提供，不能称官方 SHA 认证。
- **V12-H · CODE_OBSERVATION / VERIFIED**：[history_review.json](history_review.json) 的 V12H-01–07 给出历史18份来源、固定 commit/行号和逐样本哈希。`pcb1`、`macaroni1` 各68张图已历史CPU解码，其中24张test（12 normal/12 anomaly）用于 labelled development；D027 各56张unique query/calibration scored，另4 reference 实际进入 bank。历史暴露不能因扩类而消失。历史哈希与当前tar匹配结果见审计回执；没有找到历史使用记录只限定于已审查来源，不等于证明完全未使用。
- **V12-P / V12-R / V12-C**：[baseline_plan.json](baseline_plan.json) 集中保存固定源码位置、P1/P2/P3规格、复用条件、补跑矩阵与成本依据。历史实验回执的查阅不等于本轮独立复现。

## 数据角色与协议

[protocol.json](protocol.json) 扩至官方键名 `candle, capsules, cashew, chewinggum, fryum, pipe_fryum, macaroni1, macaroni2, pcb1, pcb2, pcb3, pcb4`。`pipe fryum` 是课程文字，loader键是 `pipe_fryum`。新manifest直接保留旧六类 `classes` 规格（包括列表顺序），新增六类沿用旧 partition/shuffle namespace，防止仅因协议文件改名而改变旧抽样。（V12-P01、V12-S01）

正常官方 train 分为100 calibration、64 AE validation、剩余 fit；AD/template references 从fit嵌套抽取，因此 reference 与 AE train **有意重合**，与 calibration/validation/test 分离。每次 AD 披露 K+100 target normals；AE 披露全部fit+64+100；AC ranking没有target reference，但有MVTec辅助训练，阈值轨用100 target normals。跨seed允许reference重合，不能将这些合法重用算泄露。（V12-P01/P02）

P3仅冻结同一100 calibration按 `sha256('p3-readout-v1|'+image)` 排序后50fit/50threshold的角色；主比较K4、三seed和common448。十二类主比较的 image 与 pixel 阈值均依[共同协议 §4](../../../docs/P3_VISA12_COMPARISON_PROTOCOL.md#4-固定共同设置与阈值)，使用同50张 threshold 图的第49顺位、strict `score > threshold`；不论地图是否改变，所有主比较臂均匹配该预算。P1/P2仍使用100正常第96顺位。历史readout的100-normal pixel阈值仅可作历史上下文，不能用于十二类主比较。candidate及机制消融仍待另行冻结，不重启旧NO_GO路线。

common448、native_ad448、native_ac518分别保留。image AUROC/AP/FPR/recall、Wilson95，pixel AUROC/AP、AUPRO@0.05/@0.30（8-connectivity，65536-bin近似），seed sample SD(ddof1)。最终分别汇总旧六类、新六类、十二类macro。解码mask只做尺寸、标签与内容完整性检查；不展示缺陷案例或根据异常表现挑参数，未进行模型forward。（V12-P03/P04）

审核保留 `protocol.json`、`baseline_plan.json` 及审计回执的原始字节与哈希。两份JSON中关于历史100-normal pixel阈值的提案措辞不作为十二类主比较规则；上述共同协议优先，后续runner须使用单独冻结的执行协议，不能直接将本目录提案作为P3运行配置。审核范围与机器核验见[review_receipt.json](review_receipt.json)。

## Loader 与复用边界

[loader.py](loader.py) 是显式 archive 输入的只读 CPU adapter，不改旧 common.py 全局路径。读取native RGB与二值mask，缺失异常mask直接失败；normal空mask按官方标签生成。CPU geometry smoke不代表完整detector parity或正式runner已经迁移。

旧 `common.py` 固定六类路径，旧 evaluator 只在六类齐全时macro，旧feature/prediction cache也不足以按新协议隔离。因此后续 `exp/visa12-baselines` 必须采用独立RUN/cache/输出上下文，补充十二类聚合和parity检查；不得直接运行旧pipeline写入冻结目录。（V12-R02、V12H-06）

旧六类仅满足以下条件可复用：样本/内容hash、角色/顺序、reference、源码/权重、预处理与几何、后处理、阈值与评价口径一致，保留原协议hash及产物lineage。此次核验数据与旧分区不会自动认证全部旧预测/权重。本轮不读取全部大型旧预测，不声称重新通过其完整结果审计。（V12-R01/R02）

## 审计方法与复现

完整tar就地流式读取；不下载、训练或使用GPU。记录每图sample ID（路径SHA256前20位）、文件SHA256、解码RGB像素SHA256、尺寸、官方split/标签、实际角色、mask哈希和值域。文件/像素级精确重复与跨集合重复分别统计；这不覆盖perceptual近重复，也不能认证拍摄来源独立；本清单全部样本的 `source_group` 语义为 UNKNOWN。P3共同协议要求的来源/近重复组隔离尚未通过，不能因本次精确重复审计通过而宣布P3执行就绪或独立confirmation。历史pilot记录按相同路径+内容hash关联。

审计运行命令、源码hash、Python/Pillow/NumPy、耗时、数据路径、输出hash见 `audit.json` 和 `checks.json`。若需重跑，用新的空输出目录；工具拒绝覆盖原审计。目录内不包含完整图片、mask、权重、缓存、凭据或大型预测。

## 后续补跑与资源

[baseline_plan.json](baseline_plan.json) 中所有新模型配置均为 PLANNED：新增六类共174 class-config（模板ECC/no-alignment各6、AE6、AD两轨各72、AC两轨合计12），另需parity、efficiency和固定指标核验。P3矩阵候选待A审定，不能填虚构结果。

成本由旧A6000 isolated benchmark按新增查询数量外推，标为 OUR_HYPOTHESIS / UNVERIFIED；不包含全部CPU指标、完整产物写盘/缓存I/O、重试或调度等待，不是GPU运行授权。实际GPU时间本轮为0。资源数值与公式以机器计划及本轮数据计数为准。

## 本轮实际回执与数量

**V12-AUDIT-001 · OUR_EXPERIMENT / VERIFIED（仅CPU数据审计）**：[audit.json](audit.json)，576.069秒；10,821图像+1,200 masks=12,021资产全部解码，0缺失、0错误、0图像文件/解码像素精确重复、0 mask文件重复，主角色与P3角色无内容交叠。参考集合与AE训练池的设计重用另记，不算泄露。每类mask值域均为官方id2class的子集，二值化规则为>0。旧六类4,805个展开资产全部与archive哈希一致；旧六类分区及P3划分逐项相同。历史271图+48masks全部匹配，具体ID和哈希见manifest与history记录。上述不证明近重复、拍摄来源独立或从未历史暴露。

**V12-CHECK-001 · OUR_EXPERIMENT / VERIFIED（仅CPU接口检查）**：[checks.json](checks.json)，12类各1正常/1异常，共24图；三种image geometry、nearest448二值mask、hash/非法路径/缺失异常mask/未知label的拒绝检查通过；官方源码全部pin通过。合成fixture在本地及服务器通过。无detector forward、训练或模型测试成绩。

| 类别 | 官方train normal | AE fit / reference pool | validation | calibration | test normal | test anomaly |
|---|---:|---:|---:|---:|---:|---:|
| candle | 900 | 736 | 64 | 100 | 100 | 100 |
| capsules | 542 | 378 | 64 | 100 | 60 | 100 |
| cashew | 450 | 286 | 64 | 100 | 50 | 100 |
| chewinggum | 453 | 289 | 64 | 100 | 50 | 100 |
| fryum | 450 | 286 | 64 | 100 | 50 | 100 |
| pipe_fryum | 450 | 286 | 64 | 100 | 50 | 100 |
| macaroni1 | 900 | 736 | 64 | 100 | 100 | 100 |
| macaroni2 | 900 | 736 | 64 | 100 | 100 | 100 |
| pcb1 | 904 | 740 | 64 | 100 | 100 | 100 |
| pcb2 | 901 | 737 | 64 | 100 | 100 | 100 |
| pcb3 | 905 | 741 | 64 | 100 | 101 | 100 |
| pcb4 | 904 | 740 | 64 | 100 | 101 | 100 |

所有类别正常train均满足172最低预算，未改变预算或借用test。新增六类fit共4,430、test共1,202；pcb3/pcb4各201 test。（V12-AUDIT-001）

旧数据实际位置为 `~/projects/aiaa3201/data/visa_course/raw`；新六类7,216个图/mask资产当前在已验证tar中，未写入旧raw。若后续选择独立展开，新增需要1,209,458,819 bytes（约1.126GiB），不是缺失数据。本轮服务器分区检查约249GiB可用，是检查时快照，不保留磁盘额度。正式runner还须决定archive adapter或独立materialization。

按历史A6000回执外推，新增基线模型阶段约2.08–2.13单卡小时；只作数量级估计，不是上限或已批准排期。新增52,258张448² float32主map未压缩约39.07GiB，建议至少预留60GiB新增工作空间，native maps、cache、CPU指标与重试另计。P3候选未定，无法诚实给出其最终耗时。（V12-M01、V12-C05；OUR_HYPOTHESIS / UNVERIFIED）

## 固定运行与恢复命令

起始commit `2cfb7a54c54ed817c9c3ef307e76e2b0e976d5c4`；审计/loader源码commit `dc7df1de32e65cde5d224163d4a9932d9b57a42c`，另有逐文件SHA用于验证。服务器独立clone `~/projects/aiaa3201-member-b-visa12`。服务器直连GitHub fetch超时后，通过本地已fetch的Git bundle同步同一commit；原工作区未切换分支。分支最终SHA与PR状态只在Git/PR及TASKPLAN维护。

实际运行日志：[cpu_audit.log](cpu_audit.log)；服务器原件 `runs/visa12_cpu_audit/audit.log`。重跑需新空输出目录，以下示例输出到忽略的runs，避免覆盖本回执：

```sh
cd /data/disk1/home/kgliang033/projects/aiaa3201-member-b-visa12
TASK_PYTHON=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$TASK_PYTHON" research/course/visa12_v1/audit.py \
  --archive ../aiaa3201/data/downloads/VisA_20220922.tar \
  --split-csv ../aiaa3201/third_party/spot-diff/split_csv/1cls.csv \
  --old-manifest research/outputs/course_p1p2/manifest.json \
  --pilot-manifest research/outputs/p1_cpu_prep/selection_manifest.json \
  --protocol research/course/visa12_v1/protocol.json \
  --existing-root ../aiaa3201/data/visa_course/raw \
  --out-dir runs/visa12_cpu_reaudit
"$TASK_PYTHON" research/course/visa12_v1/checks.py \
  --archive ../aiaa3201/data/downloads/VisA_20220922.tar \
  --legacy-root ../aiaa3201 --out-dir runs/visa12_cpu_reaudit
"$TASK_PYTHON" research/course/visa12_v1/selfcheck.py
```
