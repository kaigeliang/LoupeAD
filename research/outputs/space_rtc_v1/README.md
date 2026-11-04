# SPACE重实现与残差一致性小试

2026-11-04，AB-009。正式训练运行中；性能结果尚未产生。用户已授权四臂小规模验证，A实现执行，既有B独立审查关键科学/代码问题。

## 复现资格

这是 **SPACE论文重实现的短程few-shot适配**，不是作者代码复现或论文98.5% VisA分数复现。有界搜索尚未找到可核验作者实现。结构、loss、5000步预热和评分依据[SPACE arXiv v1](https://arxiv.org/html/2411.05822v1) §§3.1–3.3、4.2、Appendix A、Algorithm A；基础PDN/AE与教师权重来自明确标注unofficial的[EfficientAD](https://github.com/nelson1425/EfficientAD/tree/fcab5146f84ae17597044ad5ddf1656ccf805401)，Apache-2.0。

出版版核对：已取得WACV主文和补充PDF，目视核验主文pp3–4 Figure3/Eq1–18及补充p1 Algorithm A/训练细节，未发现影响本次冻结实现的实质差异；弱项下标矛盾与学生EMA语义缺口仍存在。SHA及范围见[核对回执](publication_check.json)，不声称全文逐字一致。

上游[预训练脚本](https://github.com/nelson1425/EfficientAD/blob/fcab5146f84ae17597044ad5ddf1656ccf805401/pretraining.py)配置Wide-ResNet101-2的ImageNet1K_V1权重及ImageNet训练集。我们仅复用公开PDN教师，没有重训教师或独立核验其原始预训练数据；“normal-only”仅指本轮目标数据训练。

原始论文训练70k（MVTec AD）、120k（LOCO），VisA步数未明确；本轮10k且每类只用4张训练图，不能与作者标准训练数值直接比较。课程Part2 AnomalyDINO基线仍独立保留。

## 冻结实现选择

- PDN-M教师和学生均384通道、56²输出；RGB直接resize256²，ImageNet输入mean/std。教师统计只来自K4。
- FE在第三方AE的encoder末端kernel8瓶颈由64改256，decoder首层输入相应改256，输出仍384。该层解释基于基础代码，不是作者确认的完整层表。FM三层384→384、3×3、padding1，前两层ReLU，最后residual加输入。FE会收到FM误差梯度，student不接收逻辑支路梯度。
- criterion为逐C×H×W EMA .999。首步用全位置KD、随后使用上一时刻criterion，末尾更新。weak loss按正文Eq5的D_ow，区别于Algorithm A第24行D_os；空选集返回有梯度路径的零。
- 学生权重EMA论文语义不全：本实现online学生训练，shadow=.999用于FM输入及最终两支评分；不把权重EMA与criterion EMA混淆。这项属于IMPLEMENTATION_CHOICE。
- 所有臂用相同弱平移±3px、H/V独立50%翻转再RandAugment N4/M10、逻辑支ColorJitter(.2,.2,.2)。原SPACE不额外逆变换特征。Adam lr1e-4固定、学生decay1e-5、FE/FM1e-6，batch1，FP32；学习率/调度是披露的补充选择。
- structural/logical各用独立正常验证图地图q90/q99.5线性归一化，继承EfficientAD的0.1倍率；不裁剪负值，等权融合、pad4再双线性到256²、max评分。各臂20正常cal线性q95、严格>报警，跨条件固定。

## 四臂与样本

| 臂 | 原SPACE目标 | 额外同一正常拍摄视图目标 |
|---|---|---|
| space | 保留 | 无 |
| same_aug | 保留 | 学生匹配stopgrad(S_clean) |
| aug_kd | 保留 | 学生匹配T_aug，普通同视图蒸馏 |
| rtc | 保留 | 学生匹配stopgrad(S_clean)+T_aug−T_clean |

后三臂相同额外门控政策 `(T_clean−S_aug)^2 < criterion`、系数1、5000步后启用；实际mask随模型变化，不宣称mask值完全相同。aug_kd是**同门控普通蒸馏对照**，没有同时测无门控KD；结论仅针对这个受控比较。前三种额外目标不改变原SCL、逻辑结构或推理路径。新增视图按global_step%3循环gamma1.10/.90/blur sigma.65（5000步首个是blur），未加旋转训练或额外几何对齐；旋转作为泛化检查。

两类capsules/cashew、seed0。每类4张正常用于权重/teacher统计/criterion训练；8张独立历史正常reference（旧seed1/2）仅拟合地图分位数；20张clean正常仅定报警阈值；32正常+32异常query。四种用途互斥，全部来源身份/字节hash冻结。这是 **K4训练+8地图归一化+20阈值校准**，不是总计只看4张正常图。128 query全部已有历史暴露，不是独立确认。

测试七条件：clean、gamma1.18、gamma.85、±12°、sigma1 blur、gamma1.18→blur1→+12°。在SPACE resize256后施加，不与之前DINO448扰动结果混为同一输入协议。所有正常图及所有条件完整配对。GT只在预测/阈值封存后用于定位/救回归类，不选模型。

## 预算、门槛和停止

每类每臂总10k步，5000共同预热checkpoint含optimizer/criterion/shadow；实际50k训练步，等价80k独立执行步。固定末步、没有中途test选优。smoke最多32步，不作为正式训练。总上限6 GPU小时/24GiB，出现非有限值、输入隔离、公式/回读失败停止；不得自动扩参数或更换增强。

主要判据：RTC相对每个对照，六扰动汇总FP严格减少、FN不增加；clean FP/FN不增加；各类别×条件FP/FN不增加（总144门）；另外逐源worst-case和新增错误不得被汇总隐藏。输出每类/每条件、结构支/总图、源级配对bootstrap。若只胜原SPACE而不胜同增强/KD，不支持残差目标增益；降低FP却增加FN，固定配方NO_GO。源数量小、单seed、训练预算短，任何正向发现只算开发小试证据。

预测封存后列出所有救回/新FN/新FP/消除FP。救回以GT内是否有超阈值证据及max是否落GT区分；无GT支持不称真实缺陷救回。空间背景与正常产品表面的区分需图像复核，不把所有GT外自动叫背景。

## 复现入口与资产

代码：`scripts/space_rtc/{model,run,check}.py`。远端根 `/data/disk1/home/kgliang033/runs/space_rtc_v1_20261104`，预检与正式attempt分目录，冻结运行代码不可就地改。教师sha256 `a66e1513cbc252e7907531ef4536155e338a48e8edf3a5e6a66498f661414b9c`，common.py sha256 `0c40d52b7999cfca890ad42dc8171ed538f37c7e1d0f4b669db834ee5232fee8`。所有训练权重、原图和大地图缓存只在远端保留，不进入Git。

当前：A14项CPU+32步GPU smoke通过；B361项独立CPU及源码/协议预审PASS，正式attempt01已启动，supervisor PID1718847，源码a5b3525，contract9051c021，结果不作提前判断。原SPACE阅读文档作为历史设计保留，本页是这轮执行/结果唯一入口。

正式运行完整manifest已归档到[manifest.json](manifest.json)，与[contract](contract.json)哈希一致。B结果审计器另存`scripts/space_rtc/audit.py`，不参与训练；A已复核，合成210检查通过，真实结果审核尚未运行。源级训练历史只能由冻结代码、日志、共同warmup与optimizer步数支持，不冒称独立逐步重训。

以下是服务器上未来重放同一冻结版本的命令示例，本轮未重复执行。输出目录必须是新目录，旧checkpoint和证据不得覆盖。需要同一合法数据副本、已固定的教师资产和环境；不会借用任何query图训练。

```bash
set -e
SPACE_SOURCE=/data/disk1/home/kgliang033/runs/space_rtc_v1_20261104/attempt01
SPACE_REPLAY=/data/disk1/home/kgliang033/runs/space_rtc_v1_replay
SPACE_PY=/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python
mkdir "$SPACE_REPLAY"
cp -R "$SPACE_SOURCE/source" "$SPACE_REPLAY/source"
"$SPACE_PY" "$SPACE_REPLAY/source/run.py" prepare --out "$SPACE_REPLAY" \
  --assets /data/disk1/home/kgliang033/runs/space_rtc_v1_20261104/assets/pinned \
  --data /data/disk1/home/kgliang033/projects/aiaa3201/data/visa_course/raw \
  --cohort /data/disk1/home/kgliang033/runs/bnm_pilot_v1_20261102/cohort.json
cp "$SPACE_SOURCE/protocol.json" "$SPACE_SOURCE/contract.json" "$SPACE_REPLAY/"
CUDA_VISIBLE_DEVICES=0 "$SPACE_PY" "$SPACE_REPLAY/source/launch.py" --out "$SPACE_REPLAY"
```

原始父cohort必须保持，重建manifest若不等于冻结哈希，launcher会拒绝。原卡忙碌时按仓库共享GPU规则重新检查，不把上述卡号当独占预留。独立审计与报告图是完成后的CPU步骤，不改变训练或阈值。
