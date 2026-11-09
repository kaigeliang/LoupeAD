# PNQ-P1：M²AD逻辑组探索（完成，NO_GO_FIXED_RECIPE）

完整官方Motor数据获取、文件资格与有界机制实验已完成。**固定配对投影未减少误报，也未证明保留真实缺陷；按预设门停止，不调参/换样本/扩类。** VisA仍是课程主数据；本轮M²AD仅为独立于课程主线的研究补充，不更新课程报告。

用户明确允许“小规模探索：按官方逻辑目录分组，明确不声称物理独立确认”。文件/逻辑对应技术门PASS，physical-object独立资格仍NOT_PASSED，结果不是独立确认。最新《分析3201实验方案》两轮f8387fca/81d1edb0的范围与来源见[资格协议](protocol.json)；合成VisA PNQ旧NO_GO保持停止。

## 实验结果

80正常＋80异常帧，16个逻辑目录各十灯，固定Motor/view000。原生像素指标与图像/组指标完整见[metrics](mechanism_results/evaluation/metrics.json)。

| Arm | FP/80正常 | FN/80异常 | Image AUROC | Group max AUROC | Pixel AP | AUPRO .30 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 1 | 79 | 61.17% | 64.06% | 3.10% | 83.72% |
| reference_pca | 1 | 79 | 63.39% | 67.19% | 4.06% | 85.37% |
| unpaired_cov | 1 | 79 | 62.88% | 62.50% | 3.71% | 85.25% |
| paired_cov | 1 | 79 | 67.64% | 59.38% | 5.91% | 87.66% |
| shuffled_cov | 1 | 79 | 66.20% | 62.50% | 5.08% | 87.24% |

五臂报警图身份完全相同：正常Good/047的I07误报，异常hole_2_011的I07报警。7/8异常逻辑组十灯全部不报警，8/8组至少一灯漏报；normal any-alarm为1/8组。14个唯一逻辑组标注组件（其中12个小组件）的any-light/all-light/joint命中均为0；唯一异常帧报警不能写成已定位真实缺陷。区域命中要求normal校准像素阈值上覆盖≥10%，small≤0.1%原生面积。

paired的Pixel AP较baseline上升2.81pp，Image AUROC上升6.47pp，但group max AUROC下降4.69pp。AUPRO来自扫阈值曲线，组件命中使用固定normal校准阈值，二者不代表同一工作点。排序指标改善没有转化为固定校准点的实际检出收益，且未优于unpaired/shuffle的错误数。组级bootstrap三对照的五项错误计数差区间均[0,0]；它们只是固定refs/cal下按逻辑目录重采样，不建立物理独立性。

[预设决定](mechanism_results/evaluation/decision.json)的三个失败门：无baseline FP下降；未严格减少相对unpaired的总帧错误；未严格减少相对shuffled的总帧错误。保护门未恶化不能替代这些必要收益门。结论仅限此固定配方/名单/校准，不由本结果否定所有真实配对思路，也不启动PNQ v2搜索。

## 冻结设计与成本

[条件计划](mechanism_plan.json)和[元数据名单](mechanism_roster.json)先于新图像结果读取冻结；文件审核后生成[运行协议](mechanism_protocol.json)与[哈希绑定名单](mechanism_cohort.json)。按固定SHA256排序，排除已知旧暴露Motor/Good000/003/004/009/010及NG bending_1_036，不因结果替换目录。

4reference目录仅I01、各8个RGB旋转形成32张reference bank；10fit目录×10灯=100额外正常拟合图，8cal目录×10灯=80额外校准图，8Good+8NG query目录×10灯=160查询图。344唯一RGB输入、352唯一输入文件；另有数据资格阶段300正常图的像素读取，全部登记development exposure。**不是strict-K4 fitting，不把校准或资格读取隐藏到K4预算内。**

冻结DINOv2 ViT-S/14最后层、448输入、unit features、原baseline NN及rank8。五臂为controlled AnomalyDINO-style baseline、reference PCA、unpaired covariance、paired covariance、shuffled covariance；baseline做feature API和距离parity，不称本轮完整官方检测器复现。paired使用同目录十灯45对差分的未中心化second moment；unpaired/shuffle使用完全相同100fit图；shuffle每灯每图一次。无rematch/whitening/fusion/低O覆盖。

每臂image/pixel阈值均由8normal cal逻辑组各十灯最大值的经验q95(linear)获得，strict >，不保证5%FPR。[全部预测/阈值seal](mechanism_results/prediction_seal.json)与零GT独立审计完成后才decode缺陷mask；不使用detectable选灯/样本。共享view mask是标注区域，不能当成逐灯人工可见性真值。

[实际执行](mechanism_results/execution.json)：376forward（372特征＋4 API parity），261.97秒shared、117,189,120 bytes peak torch allocated、API parity max0、零训练；cap400/1800秒/2GiB。GPU推理已结束并释放。CPU独立复核不增加forward。

## Notion §5.4：封存缓存信息审计（已完成）

用户要求读取Notion更新并完成下一步，逐项核对发现[PNQ-P1页面](https://app.notion.com/p/4137f2177a2781b8877cdc522656666f)在本轮开始核对时标PLANNED/NOT_RUN，且NSC/DL/DR与GT外对照没有完整数值。此次按[独立冻结CPU协议](information_protocol.json)补解释审计，原实验/原NO_GO/阈值/四个rank8 bases全不变。**这是结果已暴露后的post-hoc缓存分析，不是新的独立确认或GO评估。** cal8已用于正常阈值、queryGood8已用于正式评价，两者仅对basis拟合逻辑目录互斥，物理独立未确认。

主NSC：每逻辑组45灯对×全部1024unit-feature tokens先汇总投到nuisance子空间的移除能量/(总差分能量+1e-12)，再对8组macro。secondary token-ratio层级均值、pooled总量比另列于[summary](information_audit/summary.json)，不能混用。

| 冻结子空间 | cal8主NSC | queryGood8主NSC |
|---|---:|---:|
| reference_pca | 29.64% | 29.19% |
| unpaired_cov | 29.44% | 29.19% |
| paired_cov | 47.47% | 47.18% |
| shuffled_cov | 47.23% | 46.98% |

paired相对unpaired在queryGood上+17.98pp，相对shuffle仅+0.20pp（cal相对shuffle+0.24pp）。[逻辑组bootstrap](information_audit/normal_contrasts.json)描述区间分别为query paired−shuffle [+0.059,+0.342]pp、cal [+0.046,+0.484]pp；每次保留整组45灯对，不把patch/灯对当独立对象。这是条件性、事后、单类逻辑目录重采样，不是物理独立显著性证明；小幅正差也不是“完全没有配对信号”，更不能覆盖原实际检测门失败。

GT/outside-GT使用原baseline NN residual d（unit query−原bank[nn]）、原foreground keep、原1024→448 nearest→14格any-GT支持。下表DL是token移除能量比的“token→有支持帧→逻辑组”均值，DR是范数保留比，**不是召回率**。组内能量weighted retained与其sqrt另列，不把norm和energy比例互换。GT外包含正常产品/文字/结构及背景，不等于纯背景，也不是因果缺陷损失。

| 冻结子空间 | GT DL移除能量 | GT外 DL移除能量 | GT DR范数保留 |
|---|---:|---:|---:|
| reference_pca | 5.95% | 9.11% | 96.96% |
| unpaired_cov | 6.00% | 9.04% | 96.93% |
| paired_cov | 4.95% | 15.63% | 97.48% |
| shuffled_cov | 6.10% | 15.58% | 96.88% |

paired的GT raw ||d||²均值0.369605→remaining0.350648；GT外0.228292→0.192715（此能量未除2，不是最终image score）。GT范数保留97.48%只说明投影没有把该残差整体清空，不能据此声称保留了已检出缺陷：原14组件仍0命中、FP1/FN79完全不变。NSC用正常灯差/all tokens，DL/DR用异常参考残差/keep，二者不能当成同一残差的因果分解。当前不能把失败唯一归因于缺陷投影损失，也不能据此重调校准阈值。

[GT支持记录](information_audit/gt_support.json)：80帧均有粗GT且均未被keep剔除（coarse GT保留比例均1.0），8组均有GT支持；这不证明每个原生小组件都被粗网格独立表达。近零能量、空GT或全被keep排除按NA/支持数处理，不补样本，不将0伪装成有效比值。DL/DR未计算置信区间。

[CPU回执](information_audit/receipt.json)：6.67秒、2880 pair-arm记录、640 region-arm记录；0GPU/0新encoder特征/0forward/0fit/0阈值改变。原seal及bases hash绑定；[B独立复核](information_audit/independent_review.json)用直接δ@U的不同计算路径重算37,734标量、6个normal bootstrap，最大累计能量差1.09e-11，PASS。[完整逐组与逐区域记录](information_audit/residual_groups.json)保留，不改变原NO_GO_FIXED_RECIPE。工具`analyze_m2ad_information.py`与`audit_m2ad_information.py`提供可复用CPU入口；4项新数学/NA回归通过，合并本任务最小CPU回归为25项＋10subtests。Notion原方案与项目总览已targeted同步当前状态和摘要，历史计划保留；[同步回执](information_audit/notion_sync.json)记录两次工具成功且无warnings，不更改页面verified属性或共享权限。

## 数据与来源资格

[下载回执](download_receipt.json)：官方HF ChengYuQi99/M2AD，revision05abc5d03167354a7ef98541236b5c0bd00abadf，Motor.zip共14,955,220,087bytes，SHA256 eeffdb29450b5ffc5cb9bbc85afa5010ee633eefb87c4515c0f20b74f93e3e0f，与官方LFS匹配。下载块合并验证后清除，原ZIP保留，未在Will落地完整数据。

[完整文件审核](data_audit.json)：13,200文件CRC、12,000RGB与metadata逐路径一致，100目录均有12×10配置；所有PNG header、mask/seg存在/尺寸和split完整性通过，errors=[]。300normal view000解码，270/270几何筛查通过，所选22normal目录198/198通过；无精确跨目录重复。[清单](manifest.csv)、[成员哈希](member_hashes.json)、[几何](geometry.json)、[重复检查](duplicates.json)均冻结。几何是筛查，不证明配准真值或物理身份。

[B独立数据审核](independent_data_review.json)核源/输出SHA、中央目录/metadata、300normal的encoded SHA/CRC/RGB SHA并重算270几何，最大差1.11e-16。B未重复整包15GB SHA/CRC，范围单列；审核阶段testRGB/GT mask像素0。[服务器输入审核](input_preflight.json)核352输入文件字节，模型启动前无GT decode。

[独立来源审核](source_audit.json)：当前全库998目录/119760路径；旧72d6620f…为999/119880，唯一旧有新无Holder/NG/damage_1_030，Dice/Good/033两版均无。删除原因未知，不补齐。数据卡Apache-2.0，代码docs/LICENSE GPLv2，不能混称。[作者issue5](https://github.com/hustCYQ/M2AD/issues/5)在本轮核查时open/0评论；跨目录复用同一实物仍未澄清。官方生成代码支持within-directory条件对应，不证明跨目录物理独立。旧cache/旧失败证据原样保留。

## 独立复核与复现

[B零GT机制复核](mechanism_results/independent_mechanism_review.json)：620 seal文件、376 ledger、372 features、240预测、完整cov/basis与全token投影、8组阈值通过；完整cov误差1.19e-16，投影/FAISS差最大6.42e-7（容差2e-6），无额外forward。

[B独立评价复核](mechanism_results/independent_evaluation_review.json)：160帧/16逻辑组、8份唯一GT、700条component×light×arm、1945标量、原生131072 bins及65536敏感性、2000次组bootstrap和全部gates重算通过，最大差3.33e-16。工程核验PASS与科学NO_GO分别记录。

工具：`download_m2ad_archive.py`→`audit_m2ad_pnq.py`→`prepare_m2ad_mechanism.py roster/bundle`→`pnq_m2ad_mechanism.py infer/evaluate`；独立checker为`audit_m2ad_archive.py`、`audit_m2ad_mechanism.py`、`audit_m2ad_evaluation.py --gt-open`。脚本位于`scripts/research/`，所有源码/辅助函数哈希见冻结协议。CPU回归21项＋10subtests通过；不读取GT选阈值或扫参。

完整原始archive/normal资格副本/机制输入保留于Mac `/Users/kaigeliang/datasets/M2AD/05abc5d03167354a7ef98541236b5c0bd00abadf/`；完整模型特征、预测、bases、输入和原日志保留于服务器`/data/disk1/home/kgliang033/runs/pnq_m2ad_logical_v1_20261109/`（attempt01/source）。服务器Python为`/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。大数据/权重/缓存不进Git，Git仅存源码、协议、manifest、结果和审核回执。此阶段完成并停止，未合并dev/main、未发表/提交课程。
