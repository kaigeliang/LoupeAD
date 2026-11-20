# 研究论文与课程报告

当前写作入口：[最新成果论文 PDF](hifusion/build/HiFusion.pdf) / [LaTeX](hifusion/HiFusion.tex)，基于 `c9999789` 的 2026-11-20 完成结果。编译命令：`cd report/hifusion && mkdir -p build && python3 build_current_results.py && tectonic HiFusion.tex --outdir build --keep-logs`。正文8页，参考文献及AI使用说明1页，完整附录34页。[来源与独立审查/排版回执](hifusion/generated/validation.json)支持本轮核心数字和PDF检查。论文将全 shot 机制对照、最新多骨干候选、校准与负结果分开；历史原稿及冻结实验保持原件。当前进度只见 [TASKPLAN](../TASKPLAN.md)。

下文为保留的旧课程报告导航，其日期和实验范围不覆盖新稿。

# 课程收尾报告与研究叙事

本轮使用已有模型输出，完成新的冻结配对评价；未训练或推理。独立确认实验已获授权并冻结，但数据访问门尚未通过。报告定位为十二类 VisA 基线、Part 3 受控改进尝试与失败分析；不宣称新检测器或已具备CVPR贡献。

- [完整英文研究稿 PDF](build/analysis.pdf) / [LaTeX](analysis.tex)：主文+参考文献+复现附录，含现代对照主表及完整22行矩阵；原GT核查及MVTec完整配准对照已补入，非投稿就绪声明。
- [课程报告 PDF](build/main.pdf)：8页正文 + 1页参考文献；英文CVPR版式。
- [LaTeX 主文件](main.tex)：可编辑源稿，保留方法/预算/校准定义；完整逐类及划分表在 generated/。
- [可写与不可写清单](CLAIMS.md)：证据、负结果、未运行及归因限制。
- [分析型研究故事](STORY.md)：按三个受控问题组织主线，含英文摘要/引言/贡献措辞、图表结构及CVPR缺口。
- [与AUPIMO等工作的实质区别](PRIOR_ART.md)：核读5篇一手文献；明确已有概念、尚存区别和未核实近邻。
- [逐例修复与损失复核](generated/story_evidence_verification.json)：仅重算11520条既有记录，含960不同原图；未启动实验。
- [表格验证](generated/verification.json)和[后续结果验证](generated/closeout_verification.json)：953项基线检查及31项后续哈希/来源检查；仅保存产物复核，不是新实验或人工验收。

源稿来自独立 worktree 的既有未提交稿；[快照身份](draft_source_manifest.json)记录来源，原稿未修改。原作者套件出处保留于PROVENANCE.txt。文献来源清单与证据表位于sources/；本轮没有重新阅读全文核验全部历史引用。STORY的新增先例链接另注明实际阅读范围。

复现表格和编译（仓库根运行）：

```sh
python3 report/build_results.py
python3 report/verify_closeout.py
python3 report/build_story_evidence.py
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

`build/`只保存本地产物，不提交编译缓存。原始图像、实验产物和旧结果保持不变；生成器在本机还核对受保护原稿，其他机器无原稿时 `verify_closeout.py` 的该项会明确跳过。完整实验复现另见仓库既有协议，不由这两个脚本运行。

课程要求映射：Part1模板/AE；Part2 AD四shot三seed及AC比较；Part3裁块、边界回退和校准尝试及受控负结果。指标、预算、效率、二十例以上病例材料均有既有来源；报告正文展示代表图，完整病例在各结果目录。不得把课程分析完成等同于成功新方法、正式课程验收或CVPR投稿资格。

待外部交付事项：合作者信息、独立人工审阅、demo及任何要求的外部提交。未同步Overleaf、未提交Canvas/arXiv/CVPR，未修改仓库可见性。课程旧候选保持停止；本轮单独授权的MPDD确认已完成。新版课程要求已更新于[课程约束](../docs/COURSE_REQUIREMENTS.md)：arXiv可选；现有报告仍为旧seed/校准协议，不能直接标为新版指定复现。研究稿三项补强包E1/E2/E3见[STORY §7](STORY.md#7-三项证据补强包已开始缓存补证)，首轮缓存补证已完成逐图关联与语义拆分，三项仍未全部通过；详见[补证结果§8](STORY.md#8-缓存补证首轮结果2026-11-02部分完成)及[机器回执](generated/cache_evidence_supplement.json)。


研究稿新增补证：600张原GT哈希及7200条区域计数核验；[GT身份回执](generated/story_asset_audit.json)。MVTec全15类、1725图、1888原区域的[配准对照回执](generated/cached_alignment_evidence.json)显示always-output下any-hit净+11、>50%覆盖净−5；仅回放保存记录，不是完整IAP或新独立确认。范围判断见[STORY §9](STORY.md#9-第二轮缓存补证与成稿2026-11-02)。

研究稿复现：先运行`python3 report/build_story_evidence.py`；需要重新读取远端原件时运行`python3 report/audit_story_assets.py`与`python3 report/audit_cached_alignment.py`。用含matplotlib环境运行`python report/build_analysis_figures.py`生成图表，再在report目录执行`latexmk -pdf -outdir=build analysis.tex`。图表PDF随源稿保存；预览图和编译中间件留在忽略的build目录。课程源稿不被替换。


现代检测器补证已按预先冻结协议执行，见[唯一实验入口](../research/outputs/modern_confirmation_v1/README.md)。AD参考数增长全部预定对照均双标准净改善，AC几何对照有符号反转；支持与反证均进入正文。MPDD六类独立确认现已完成：主结果与校准敏感性进入正文，预设风险预测器未通过门槛；完整矩阵和不可估计项均保留。


MPDD访问更新：403已查明为我们的urllib客户端未保留重定向Cookie；加CookieJar后匿名目录可读，两端复现。不是已证实的作者链接失效。见[诊断回执](../research/outputs/modern_confirmation_v1/access_diagnosis.json)；访问修复后已完成全量数据资格与实验；历史403回执保留。

MPDD新增表格复现：`python3 report/build_mpdd_tables.py`，使用实验入口的主结果和机制回执；研究稿现为8页正文、1页参考文献、2页附录。对应最新判定见STORY§12。
