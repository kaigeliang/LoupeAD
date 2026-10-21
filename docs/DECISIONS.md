# 决策记录

## 2026-10-20 · D001：选择课程 P2

已决定研究 few-shot industrial visual anomaly detection；核心数据为 VisA。
优先满足课程三部分和评估要求，目标拓展至全部 12 类。

## 2026-10-20 · D002：单仓库覆盖开发与最终交付

拟使用 `kaigeliang/aiaa3201-few-shot-anomaly-detection`。
初始化包准备完成，远程创建尚未执行。开发先 Private，最终公开前另行审查。
计划 main/dev/research 分支与最终 tag/Release，不创建第二个“最终库”。

## 2026-10-20 · D003：暂停预设通用模块

用户指出研究顺序应为逐模型阅读与失败诊断，再选择问题与方法。
因此 CAR-AD、consistency-aware refinement、background suppression + calibration、
multi-scale + memory refinement 均降为未验证线索。
没有任何一个被选为已批准的 Part 3 方法。

## 2026-10-20 · D004：限定首轮研究任务

核心论文：AnomalyDINO、AnomalyCLIP、ReMP-AD。
扩展论文只为核对重叠与剩余问题，不意味着全部纳入大规模复现。
参考覆盖/参考利用与小缺陷信号丢失阶段，是可推翻的诊断问题，不是最终路线。
允许结果只适用于检索类模型，甚至只改进 AnomalyDINO。

## 2026-10-20 · D005：初始证据状态

初始注册表仅核对部分论文元数据/官方入口；不宣称完成方法、失败图和代码审查。
前期聊天中涉及背景、提示敏感性、TTA、SPDL/TokenCLIP 等说法均需独立追溯证据。
ReMP-AD 正文/补充材料的核验是首轮重点，不从摘要填补缺失结论。

## 尚未决定

具体算法、创新名称、最终第三对照模型、额外训练/校准数据预算、硬件、deadline、
许可证，以及是否具备跨模型通用性。后续改变须附证据和理由。


## 2026-10-20 · D009：真实私人仓库与研究分支已建立

gh api user已核验kaigeliang。审读脚本、确认目标不存在后创建private仓库：https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection 。
main默认分支与dev初始化提交均为7bbeea5ceedce229b6b5b0d9da122a88a7973391，研究从dev创建research/literature-audit。无覆盖/删除/force push，无账号/权限/可见性修改。

## 2026-10-20 · D010：采用逐模型证据与固定代码版本

三个核心正文/supp均取得；AC同时比较v8/v12，OpenReview camera-ready仍403。48条来源证据、11行failure matrix、固定3个官方commit见research/outputs。
发现AD已有PCA/rotation/top1%、AC有辅助mask监督和独立global head、ReMP已有CTB/GPR/VLPF且需要辅助MLP训练（AD01/ADC01/AC01/ACC01/RM01–02）。不能把三者概称training-free或共享一个失败原因。

## 2026-10-20 · D011：主诊断C1、备选C2；不批准新算法

C1=AnomalyDINO reference rotation的异常语义风险（AD04、ADC01）；C2=小缺陷local证据到image score的生存（AC03、ACC01）。C3覆盖/利用暂缓。
最小pilot及反证/退出协议见research/outputs/pilot_protocol.md。no-rotation、max/top1%、关闭平滑、random/coreset为强简单对照；解释完则停止创新主张。SPDL已有DINO图传播+CLIP-gated memory residual（RW06–07），不能直接重命名。

## 2026-10-20 · D012：预算口径与研究边界

正常reference、selection、校准、适配和正常开发query全部记消费并集；有标签开发样本永久排除独立confirmation。
严格K参考ranking与K+32 normal calibration部署轨分列，后者不称严格K-shot；AC使用目标normal定阈值后不称整个系统strict target-data-free。
本轮只全文/静态审查与设计，无模型推理、训练、GPU作业、新算法、Demo或dataset下载。官方AC clone附带prompt checkpoint未加载；实际backbone权重SHA/硬件预算/数据manifest待后续。


## 2026-10-21 · D013：仅完成P1的CPU资产与追踪代码准备

用户授权主方向最小诊断准备，明确GPU推理等新命令。取得官方VisA传输tar并仅解包固定P1清单；取得DINOv2-S/14权重并CPU strict加载，未forward。
A0八角度旋转与A1关闭旋转共用96开发query、reference与query mask；K1/4、seeds17/29/43、每类32normal calibration，数据角色和消费并集全部留manifest。
prepared_files共271images+48masks；confirmation2066图仅登记路径，未解包/解码。CPU合成feature检查16项通过，原评分/原生map对齐；这不是VisA效果实验。
来源追踪记录reference ID、angle、patch坐标及逆warp中心；同时保留d0-daug和tie边界，非零angle匹配不自动视为有害。
A2/A3暂缓；没有新算法、真实模型推理、训练、GPU作业或自动排队。CUDA主机未指定，平台环境与真实forward仍未验证。
本次研究分支research/p1-cpu-prep。详细资产SHA/回执见research/outputs/p1_cpu_prep/。
