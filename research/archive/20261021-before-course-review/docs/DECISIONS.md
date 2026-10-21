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

## 2026-10-20 · D006：按用户要求先建报告模板

用户单独授权先在 Overleaf 创建模板，因此本轮仅增加报告骨架，不改变研究方向。
项目：https://www.overleaf.com/project/6ad7572ac00afff52bf57a72 。
官方 CVPR author-kit 固定为 `291758547e923160eb4d37079b7b9f0dfce82355`，
`cvpr.sty` 与 `ieeenat_fullname.bst` 保持原样；使用 camera-ready 模式。
本地 pdfLaTeX/BibTeX 与 Overleaf 在线编译均成功。本地修复表格越栏并目视核对。
所有实验仍为 PLANNED，Part 3 未决定；GitHub、arXiv ID、第二作者保留占位。
参考文献由课程原件生成简略种子，不视为已核验论文元数据。
未上传课程 PDF、数据或权重；未发布 arXiv、提交 Canvas 或修改仓库可见性。
下一步是填写作者信息，继续逐模型文献审查并以真实结果替换占位。

## 2026-10-20 · D007：先写背景与相关工作，方法等待阅读后决定

按用户明确要求，只将 Introduction、Related Work 和对应引用写成英文初稿，
不填实验结果、不提前选算法、不写已实现贡献或提升。围绕任务定义、正常数据
预算、既有方法与评价边界组织叙述；覆盖课程十篇推荐文献及 VisA 来源论文。
原文定向核对、SHA256、版本和证据 ID 见 `research/outputs/writing_20261020/`。
已识别 AnomalyDINO 自带旋转/PCA masking/分数聚合；AnomalyCLIP 使用辅助
异常/分割监督，不能将 frozen backbone 写成整个系统 training-free。
这是写作所需的局部文献核对，不替代 R10–R32 的完整研究任务。
下一步仍是逐模型完整阅读和实现审查，再选择问题、方法与实验；当前无阻塞。

## 2026-10-20 · D008：暂停 PDF 导出

用户要求先不要导出 PDF，并删除已生成 PDF。已将本地模板 PDF、Introduction /
Related Work 草稿 PDF 和临时编译 PDF 移至废纸篓。后续先直接在 Overleaf 编辑，
不自动导出本地 PDF。Overleaf 项目、LaTeX 源文件和阅读用论文资料保留。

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


## 2026-10-21 · D014：通用插件目标与三模型共同诊断

用户明确将通用改进插件作为目标，要求调整为AnomalyDINO、AnomalyCLIP、ReMP-AD共同诊断。D003与D011的旧主备执行顺序被本决定覆盖；原论文结论、反证要求与停止条件保留。
共同诊断复用冻结96开发query，先保存各自原生几何/分数路径，用统一sample/component/stage接口定位信号丢失。AD旋转只是其特有控制；AC独立global与ReMP多分支融合分别记录。不能将同FP/FN当同机制，也不能提前宣布通用插件有效或实现任意模块。
强简单基线和正常FP损害检查先于插件设计；最终三模型迁移、成本与监督预算须分列。当前只资产与CPU准备，不运行真实encoder forward、GPU推理或训练。

## 2026-10-21 · D015：新增模型权重与CPU接口准备边界

AnomalyCLIP/ReMP共用官方OpenAI ViT-L/14@336px，完整934088680字节下载，SHA256与官方URL一致。两官方backbone CPU严格加载；AC官方`9_12_4_multiscale_visa/epoch_15.pth`按train.sh对应MVTec辅助训练，prompt严格加载、buffers与backbone比对通过；checkpoint Git blob与固定官方commit一致。
ReMP官方仓库完整tree/README/branches/tags/releases/issues及有目标web搜索未找到trained projection。配置需要用于VisA的MVTec-trained `trainable_linearlayer`；保持BLOCKED，未运行含训练的run_visa.sh、未补训、未随机替代或联系作者。
统一接口保留global/native/prepost/post及可选reference来源；ReMP先插值logits后softmax、VL_seg默认dim=1归一化、cohort minmax原样记录，常数cohort明确undefined。已有编码接线保持默认锁定；合成score一致性不等于真实CUDA效果。
新增依赖仅本地.venv并冻结版本；原P116项CPU检查与当前统一接口检查分别留日志。真实encoder调用、GPU作业、训练更新、检测指标均未执行。资产/来源/限制见research/outputs/three_model_cpu_prep/。

验证补充：统一接口17项与P116项分进程通过；OMP/BLAS线程受限时合并33项通过。最初未限线程的组合进程发生原生segfault，具体根因未确认，保留combined_process_failure.log；默认验证器隔离进程并限制线程。未放宽科学断言或执行真实encoder。


## 2026-10-21 · D016：ReMP-AD 作者入口与HF/补充材料扩展检索仍无权重

用户要求继续找官方投影权重，并重申不训练、GPU等命令。查通讯作者Guanglei Yang个人/HIT主页及Projects/Publications、合作者Wangmeng Zuo/Debin Zhao的HIT公开正文、Yanli Ji主页、作者页所链GitHub公开repo列表、HF models/datasets/spaces公开API（ReMP-AD/ReMP_AD/ReMPAD/cshcma及宽泛词）、CVF HTML/正文/补充PDF与ICCV会议列表。
CVF公开文件普通HTTPS取得且与既有固定SHA一致；正文仅原GitHub文字URL，supp无URL，两个PDF均0嵌入附件。Guanglei项目页仍Coming soon；对应公开论文页最新栏目2023。没有查到官方checkpoint下载入口。
结论仅为本次有界公开检索未找到，不声称作者从未发布；作者页链接的IIL实验室站返回502，内容未核验。缺失的是MVTec辅助训练后用于VisA的trainable_linearlayer，不接受CLIP backbone、AnomalyCLIP prompt或随机投影替代。
保持TM-C03/BLOCKED；不改变已冻结模型资产和未推理状态。完整URL/HTTP/哈希/范围/排除记录见research/outputs/remp_weight_search_20261021/。本轮未联系作者、不补训、不启动或排队GPU。


## 2026-10-21 · D017：通用插件扩展为9候选、建议5核心验证对象

用户坚持通用插件，并要求查更多模型，而不是仅增加一个对照。静态核验8个公开仓（两个WinCLIP实现算同一家族），加已有AD/AC共9候选。建议核心保留AD/AC，新增APRIL-GAN、PatchCore-K、SubspaceAD；AdaptCLIP/WinCLIP/MuSc/AA-CLIP为条件扩展。不是9模型已运行，也不是批准实现多套新算法。
APRIL官方仓有12.6MB MVTec-trained线性投影，固定commit匿名HEAD200，未下载加载；PatchCore官方CNN/coreset，VisA与K图轨需适配；SubspaceAD原版为DINOv2-G registers 672、30增强+正常PCA拟合，公开backbone约4.55GB，不能拿现有S14成本冒充原版。
AdaptCLIP来源链可核验到作者HF，但gated=auto，固定文件匿名HEAD401；不能因可见文件名就称可下载。WinCLIP维护实现需明确非原作者代码；MuSc的测试cohort信息预算不与独立query混排；AA官方训练后adapter仍未找到。ReMP缺失权重状态不改变。
提出AD/AC诊断开发→冻结插件→新增方法迁移验证，若按迁移结果调参则重新划定确认。每模型同权重/几何/样本/K-seed对照，目标normal校准与辅助异常监督分列。课程高分要求依据原件p2，不以更多名字或不公平论文数字保证分数。未实现新算法/新接口、未下载完整新模型权重、未真实推理/训练/GPU作业；详细来源与范围见research/outputs/model_screening_20261021/。
