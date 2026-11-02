# 固定正常上下文编码：机制与检测小试

状态：初次执行ENGINEERING_PARITY_FAIL；后端作用域修正FROZEN_READY。用户2026-11-02授权先验证本候选。独立分支`research/normal-context` / [PR #38](https://github.com/kaigeliang/aiaa3201-few-shot-anomaly-detection/pull/38)继承PR #37的冻结小试工具与样本身份；不修改或重新判定旧BNM、Δ、ContextNormal或局部隔离实验。

## 初次执行与后端修正

原冻结`a9b913c`在第一组4张正常参考的标准前向复现门停止：最大raw差异0.0002002716064453125，超过既定0.0002。尚未生成候选bank、query/cal预测或读取GT；不是方法检测负结果。[原失败](initial_failure/failure.json)、[4次前向ledger](initial_failure/forward_ledger.jsonl)及原运行日志保留，旧producer、协议和服务器目录不变。

代码审查确认原BNM未覆盖PyTorch SDPA默认调度，而初次producer全局关闭flash/memory-efficient后端，影响了标准模型路径。最小修正让standard capture、manual replay、official probe和mask encoder恢复默认调度，仅在conditioned `encode`中局部启用MATH；不放宽容差，不换样本或方法。后端差异是否解决原误差仍须同参考重放验证，未profile具体kernel。

修正单独冻结`run_normal_context_backend.py`及`backend_protocol.json`。保留两个producer是冻结证据保护的明确例外，原文件不作为当前运行入口。新运行上限2196加原失败4次，总上限仍2200，预计总2072次；校验原失败文件和ledger后才启动。GPU阶段仍是infer≤3600秒、benchmark另≤900秒。

## 固定问题与方法

OUR_HYPOTHESIS / UNVERIFIED：用K张正常参考的固定上下文替代待测图的token间交互，能否在排除无关query上下文影响后保留缺陷区分能力？本轮只检查实现和clean检测资格，不把结构保证直接称为部署鲁棒性。

1. 标准冻结DINOv2-S/14读取每组K4原始正常参考的0°图，保存全部12层`norm1→qkv`产生的patch K/V；标准前向中的CLS仍参与参考表征生成，但不进入外部上下文行。
2. 新编码从patch embedding与原位置编码开始。每层query只读取该层固定K/V，不读取自身或其他query的K/V；保留原projection、LayerScale、残差、逐token LayerNorm/MLP。去除query CLS反馈。
3. 正常bank与query都经同一条件编码器，最终LayerNorm、L2归一、完整bank squared-L2/2最近邻。Bank仍为同K4×8原RGB旋转；上下文只使用这K4原图，不额外扩正常来源。
4. `self_only`每个token只读自身V；`shuffled_value`用固定逐层置换只打乱V与K的配对。共同重排K/V属于零效应实现检查，不能充当机制消融。

五臂固定为`official / independent_mean / self_only / shuffled_value / normal_context`。前两臂直接继承已通过官方重放的原始预测；新三臂重新编码，所有方法复用原始官方PCA foreground mask、top1%读出与native插值/高斯后处理。因mask仍依赖整图，逐patch特征的局部性不等于最终masked score/map不变。独立计时包含新三臂为计算mask所需的标准encoder。

## 数据、检查与停止条件

使用BNM已封存的capsules/cashew、K4、seeds0/1/2、每类32正常+32异常query以及20正常demo校准。共128原始测试图、40校准图、24不同正常参考来源；所有query均为历史暴露的development。相同参考/校准/query身份跨方法配对，旋转不算新来源。cal20不用于上下文、拟合、选择或调参，只定q95 demo阈值，无out-of-sample 5%误报保证。

每class×seed以字典序首张query正常图的固定中心patch做合成probe：中心9×9 token岛保持输入不变，岛外RGB等价值×0.85；另做中心2像素暗线及组合条件。四种编码器均记录原始中心向量。局部不变性是实现核验，暗线响应是合成敏感度，不是实际缺陷性能证据。

所有预测与K/V、bank、feature身份先封存；独立FP64抽token全bank匹配、全部image scores、父预测一致性通过后，评价器才解码真实GT。正常图全零mask参与native Pixel AUROC/AP。报告q95阈值下FP/FN、召回、Image AUROC、PixelAP和低FPR ROC召回；后者是query标签下的诊断，不是可部署阈值。正常query参与的像素operating point同样只作oracle。

主候选相对官方若宏平均AUROC下降超过1pp、召回下降超过3.125pp、正常FPR增加超过3.125pp或PixelAP下降超过1pp，停止固定配方。容差为本轮预先设置的描述性保护线，不是等效性检验。通过保护线只获得clean资格；还需与self-only及打乱控制比较才能讨论正常上下文的价值。AUROC提升不是主目标；合成不变性不能独自晋级为鲁棒性收益。不扫层数、权重、阈值或扩大样本，不自动启动后续扰动矩阵。

当前修正方案见[backend_protocol.json](backend_protocol.json)，原[protocol.json](protocol.json)保持冻结。三项AUROC对比与三项低FPR召回对比分别使用配对source bootstrap及各自Bonferroni区间，不声称六项共同FWER控制；三参考组不是独立随机抽样的稳健性证据。

## 成本与复现

计划1860次预测/探针前向，加208次独立计时前向；总上限2200，预测GPU阶段3600秒、计时900秒、峰值20GiB。使用共享A6000，保留他人进程。计时使用seed0、每类固定2正常+2异常、3重复及每方法/类1次排除warmup，包含RGB解码、特征提取、PCA mask、同一GPU完整匹配和native map，准备建库成本单列。没有训练或速度收益承诺。

入口（`RUN`与`PROTOCOL`须指向全新运行目录和已冻结协议）：

```sh
python scripts/research/test_normal_context_encoder.py
python scripts/research/evaluate_normal_context.py --selftest
python scripts/research/audit_normal_context.py --selftest
python scripts/research/run_normal_context_backend.py prepare --protocol "$PROTOCOL" --run "$RUN"
python scripts/research/run_normal_context_backend.py infer --protocol "$PROTOCOL" --run "$RUN"
python scripts/research/audit_normal_context.py --run-root "$RUN" --stage predictions --output "$RUN/audit_predictions"
python scripts/research/evaluate_normal_context.py --run-root "$RUN" --protocol "$PROTOCOL" --output "$RUN/evaluation"
python scripts/research/audit_normal_context.py --run-root "$RUN" --stage metrics --output "$RUN/audit_metrics"
python scripts/research/run_normal_context_backend.py benchmark --protocol "$PROTOCOL" --run "$RUN"
```

编码器合成测试需要PyTorch；其余CPU评价/指标selftest使用已有CI依赖。服务器大数组只保留run根及hash manifest，不进入Git。失败日志和冻结源码不可覆盖；工程失败与科学负结果分别报告。

## 原创性边界

[ADPretrain](https://arxiv.org/html/2511.05245v1)已有normal K/V及可学习projector，[PL-SCEA](https://arxiv.org/html/2609.03655v1)已有冻结attention修改；旧[局部隔离检查](../locality_intervention_v1/README.md)也已有全层隔离正控制。本候选关注“全层固定外部normal K/V＋bank/query对称编码”的具体算子及正常上下文相对self-only的作用。有限查新未发现精确同构，不保证全球首创，也不以未验证假设宣称贡献成立。
