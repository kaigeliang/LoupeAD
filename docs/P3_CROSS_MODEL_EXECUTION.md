# P3 连续跨模型融合执行入口（D040）

日期：2026-10-22。用户已明确授权按 [D039 方案](P3_CROSS_MODEL_PLAN.md) 实现并运行三个 AD K4 seed 的现有缓存消融；**只有达到冻结推进条件后，才使用 GPU 做正常图误报审计**。D039 的 DESIGN_ONLY/NOT_RUN 是授权前记录，不阻止本轮实现。本文在候选评分前冻结，最终执行状态与结果以新输出目录回执为准。

## 固定范围

- common448、原六类、AC + AD K4 seeds17/29/43，三个 pair 独立评价，不做三 seed 推理集成。
- 原 primary 与 00–15 共17个 normal split，50 fit / 50 threshold；完整固定矩阵，不根据主结果跳过划分。
- 单模型 AC/AD 的 B1/B2/B3/B4/P 为控制，新增 E-mean、E-max、E-soft，主候选始终 E-soft；T=1、等权、不搜索参数。
- 新输出 `research/outputs/course_p3_crossmodel_v1/`；原地图仅引用，定位不受整图正常/异常判断门控，不生成修改后的地图。
- D039 的精确差值门槛、逐 seed/类别保护、paired CI 和至少12/16稳健性门槛共同决定是否允许下一阶段 GPU 审计。简单控制胜出不能悄悄替换主候选。
- 本轮不实现 reference/context 备选，不训练，不增加 K 或模型，不改 Overleaf，不提交课程。

## 执行与证据顺序

1. 在服务器对原6240张地图与6240份元数据做完整SHA核验，并验证旧冻结结果；保存 `source_cache_audit.json`。本机与服务器 scalar features / source inventory 哈希必须一致。
2. 实现新 core、runner、评价和独立复核；合成测试通过后，冻结代码、D039设计、正常ID、来源和评价规则到 `execution_protocol.json`。
3. CPU计算全部17个划分。每个划分4680条 AC–AD pair 记录、13个臂，保存无标签分数、参数、阈值与哈希。所有划分完成后生成总 `score_receipt.json`。
4. 校验总分数回执后才载入测试标签评价。保留全部臂/类别/seed、误报总数、四类判断变化、固定案例、定位联合成功与小缺陷分层；primary 做2000次共享图像索引的配对bootstrap。
5. 独立脚本从原始scalar重算全部分数与阈值，并独立核对指标和gate；不以自检替代独立复核。
6. 若全部推进门槛通过，核对 GPU 占用后，在既有每类64张validation normals上补AC/DINO缓存，原全部候选与对照沿用已冻结阈值做误报审计。否则明确记录未获条件性启动资格并结束本轮，不启动GPU。
7. 保存报告、案例、成本和完成回执，正常提交/推送 `dev`；`main` 及归档tags不改。

当前960张图已用于前两轮诊断，所有新成绩仍是 development evidence。正常拆分与三个reference seed不能产生独立确认。GPU阶段只有新的正常图，没有新的异常图，不用于证明Recall泛化。

## 文件保护

保留 D035/D037/D039 的计划、源码、分数、参数、报告与回执；本轮使用新文件，旧回执包含的207份artifact及18份code/document继续逐一校验。`report/` 和 `research/outputs/writing_20261020/` 原18份文件、服务器独立未跟踪脚本保持原样。服务器临时运行日志和本轮产物只写新目录，不执行reset/clean或强推。

## 复现入口

从仓库根目录依次使用：

```sh
python3 scripts/course/audit_p3_crossmodel_cache.py --root /absolute/server/repo --output /absolute/new/source_cache_audit.json
python3 -m unittest discover -s tests -p 'test_p3_crossmodel.py'
python3 scripts/course/run_p3_crossmodel.py freeze
python3 scripts/course/run_p3_crossmodel.py score
python3 scripts/course/evaluate_p3_crossmodel.py
python3 scripts/course/verify_p3_crossmodel.py
python3 scripts/course/report_p3_crossmodel.py
```

来源审计须在原始map所在服务器执行，将生成的回执放入新输出目录；scalar评分与评价可在本地完成。已完成输出只核验，不覆盖变更结果。最终摘要见 `research/outputs/course_p3_crossmodel_v1/README.md` 与 `completion_receipt.json`；其存在与状态由执行后的实际文件确认，本文不预称完成。
