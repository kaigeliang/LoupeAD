# 按需多尺度复检：机会与路由资格检查

状态：**COMPLETE / TRADEOFF_STOP**。固定旧分支存在可救回机会，但本次唯一discrepancy候选未兑现，停止此候选，不调阈值/路由、不扩类、不启动GPU。冻结机器协议中的NOT_RUN仅为事前历史状态。用户授权一轮CPU小规模验证，新增GPU/训练为0。冻结协议见 [protocol.json](protocol.json)。先核验已有AD_P与Amulti逐图身份，再封存不使用异常标签的路由/阈值/输出，最后才评价旧开发标签。原六类均已曝光，不是独立确认。

主问题是在25%批复检配额下，首轮局部/全局响应分歧能否优于随机和距阈值最近优先，同时保持正常误报与小缺陷命中。10%/50%只描述，不能救主预算。reference4+fit50+threshold50共104张正常图，各臂完全一致；预算是每类已知批中的第二次编码次数上限，不能直接当成FLOPs或时延节约，两个bank常驻也不节省bank容量。Amulti的672来自448 canonical放大，不代表新native细节。


## 已完成结果（OUR_EXPERIMENT）

协议及runner在运行前经独立代理审核并提交/推送为 `64505e1a7ccde3a250f06ab060353e3476cea0f4`。协议SHA256 `03dc4f34a897055f01dd3a93d6e0cc6080a262c1b90f77c7db8dad46e7ac0112`，runner `c9bcac2d200d2b08e2493ae8be17785cf48fe0bc5db3979cdfce3c26bd64928a`；运行后均未改。六类960个原始test ID、3个固定reference seeds、4个已有条件，只有clean用于主要条件CI；四条件不当独立样本。

以下为六类等权、再平均三个seed的百分比。25%批配额取floor，实际macro复检24.78%，不是计算量减少75.22%。联合小组件命中指图像判NG且冻结像素地图命中该小组件；它不是独立PixelAP/AUPRO，也不认证组件身份不变。

| 流程 | clean Recall | clean FPR | clean联合小组件命中率 | bright FPR |
|---|---:|---:|---:|---:|
| 原AD_P，不复检 | 79.61 | 5.41 | 42.07 | 6.19 |
| 随机25%（100固定重复平均） | 80.01 | 5.33 | 43.19 | 7.44 |
| 距fit阈值最近优先25% | 84.83 | 6.30 | 44.55 | 12.39 |
| **本轮discrepancy候选25%** | **80.06** | **6.72** | **42.20** | **12.28** |
| 全量Amulti复检 | 85.28 | 5.87 | 49.53 | 16.37 |

**机会存在，路由未成立。** 旧固定分支oracle在至少一个seed可救回110张唯一原图；151次跨seed机会不是151张独立图。25%配额下召回的乐观上界增益+8.39pp，小组件联合命中单独最大化的上界+9.33pp；两者是不同oracle策略，不可合并成一个可部署系统，也不构成重校准策略的普适上界。

候选clean Recall相对base仅+0.44pp，同时区间[−1.28,+2.22]pp；相对随机+0.05pp，区间[−1.33,+1.53]pp。联合小组件命中相对base仅+0.13pp，区间[−1.48,+1.59]pp；相对随机为负，区间[−2.43,+0.41]pp。八项primary对比采用单项99.375%的Bonferroni条件bootstrap区间；完整八项均保留[主回执](run/results/summary.json)。

**保护门槛也失败。** bright FPR12.28%相对base6.19%增加6.09pp；shift为9.56%相对6.35%增加3.20pp，均超过2pp容忍。pipe_fryum clean Recall下降8.67pp，超过单类5pp损失限制。不是只因统计功效不足而暂停；不能换到10%/50%诊断预算救主判决。简单margin路由有明显clean点估计收益，但bright FPR12.39%同样越界，本轮不将对照事后晋级成新主候选。

**收益归因反驳了当前复检解释。** clean有63次救回与55次新增漏检，其中40次救回发生在未复检图像；被复检图像仅23次救回、46次新增漏检。固定候选最终阈值后，纯base的Recall为82.56%，真正换到第二分支后降为80.06%：第二测量只有12次救回、却带来57次损失。上述为重复seed事件计数，不能当独立图数。这说明当前微小净收益不能归功于第二尺度选择机制；降低最终阈值的收益与复检的损失需要分开。

![按需复检的收益与误报代价](figures/reinspection_screen.png)

**研究决定：** 停止这个signed读出差路由，不扩参数、训练或新数据。保留“第二尺度有可恢复机会”作为开发证据，尚未证明首轮信号能预测这种机会；本轮没有建立CVPR候选。报告可将这次有对照的实现/失败分析接在已有EA_split工程结果后，但不自动改报告或宣称课程提交完成。

## 执行故障、恢复与独立审核

不使用异常标签的prepare完成72组、全部正常身份与旧hash检查；prepare耗时1.92秒。唯一evaluate完成数值计算后，在最终JSON序列化numpy布尔值时失败，原[exit1](run/execution.json)与[traceback](run/evaluation.log)保留。已有events、cells、oracle、5000次bootstrap数组没有丢失。经独立复核同意，[恢复程序](../../../scripts/research/recover_reinspection_summary.py)只读取保存数组重建summary并转换JSON标量；未重跑评分、抽样或encoder。13份既有文件字节不变，恢复记录及复核分别见[recovery.json](run/recovery.json)、[recovery_review.json](run/recovery_review.json)。不能把原执行写成exit0。

独立实现从原AF分数和map-only组件摘要重建每个随机重复的route/pred/joint、完整校准、5000次bootstrap和全部判决；**22130项身份/完整性检查、1738组数值比较PASS，最大差1.42e−14**。见[独立回执](run/independent_receipt.json)。独立代理数值审核不等于人工科学验收或独立encoder复现。旧AD_P/Amulti的72配置端点全部复算一致。

所有阶段新增encoder forward、训练更新及GPU使用均为0。源图/像素GT未读取；使用归档标签和逐图组件计数。正常104图总预算包含reference、fit与threshold，三个reference seed为分开实验，不合成K12；重复分析能访问已有归档，不能声称研究者只接触104张图。

## 产物与复现

- 完整本地：`/Users/kaigeliang/course/y3/cv/outputs/selective_reinspection_screen_20261028_v1`。Git的[run/](run/)保留全部数值数组、回执和失败日志；prepare阶段的cells/calibration/fits JSON按原字节gzip封装，解压即可按prepare回执校验。
- 主执行：`python scripts/research/run_selective_reinspection.py prepare --output <fresh run>`，再`evaluate --output <fresh run>`。冻结runner保留原序列化故障；如得到同一故障且全部数值文件已保存，再运行`python scripts/research/recover_reinspection_summary.py --run <fresh run>`，禁止覆盖旧run。
- 独立审核：`python scripts/research/reinspection_audit/independent_audit.py --repo <checkout> --run <full run> --output <fresh audit>`；不导入producer。
- 作图：`python scripts/research/plot_reinspection.py --summary <summary.json> --output <fresh figures>`。图只展示已封存统计，不重新评价或选参数。
- 复现依赖numpy；作图另需matplotlib。Python/numpy运行版本和原命令见[launch](run/launch.json)。本轮完整CPU CI为154 passed、7 skipped（CUDA相关），资料/链接检查通过。21个完整运行/图/审核/源码文件已同步到服务器专属目录 `/data/disk1/home/kgliang033/runs/selective_reinspection_screen_20261028_v1` 并逐项SHA256一致，见[归档回执](remote_sync.json)。图已视觉检查。

## 冻结对照与判决

原AD_P、全量Amulti、随机、距fit-only阈值最近优先，以及唯一候选signed readout discrepancy（渲染地图峰值与原网格top1%分数分别按fit50标准化后相减，不声称语义global/local机制）。实际路由只看448首轮输出。分支分数各用fit50中位数/IQR标准化，对完整路由流程使用另50正常图第49顺位严格大于阈值。按批固定配额依赖批组成，不能声称逐图在线路由或conformal覆盖保证。

带标签oracle仅是旧分支固定决策切换的乐观上界；召回与小区域联合命中分别最大化，不是一个同时实现两者的部署策略，更不是重校准策略的全局上界。它用于判断固定分支是否值得进一步研究。

主晋级要求clean召回和联合小区域命中相对原模型及随机均至少+2pp并有同时CI支持，相对margin不劣超过1pp；clean召回至少4/6类、2/3seed支持。同时限制误报、各扰动及单类召回损失。小组件只能复用逐图hit计数，不能识别同图内组件命中交换，不能据此认证逐组件无新增漏检；新增漏检图像和计数下降均披露。详见机器协议的数值、优先级与停止理由。任何不通过均停止本轮，不扩参数/类别或开启GPU。

## 复现与边界

旧分数、阈值和组件摘要来自已封存AF；预处理、reference、正常划分、逐图键及历史指标必须复算一致。只重组已保存的图像判断与组件命中，不能由摘要重新得到混合地图PixelAP/AUPRO；完整课程定位评价另计。旧实验失败与报告保持不变。

本轮收尾只更新原任务入口与完成索引；prepare JSON压缩而不保留Git内重复明文。冻结源码、原失败日志、数值数组及其他任务文件均保留；没有新建平行进度文档。
