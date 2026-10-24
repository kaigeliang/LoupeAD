# EA_split：正常校准扩量与类别召回保护

本轮承接 [EA_split 整体正向候选](../course_p3_subspace_v1/README.md)，检验 capsules 等类别的召回退化能否通过更稳定的正常阈值缓解，同时保留四条件整体收益。用户在 2026-10-24 授权继续实验，随后明确选择等待 kgliang-server 空闲 GPU；不共享当前占用卡。当前执行状态只维护 [TASKPLAN](../../../TASKPLAN.md)。

## 固定干预

[机器协议](plan.json)复用 D041 已固定的每类153张新增正常图，加到旧50张 threshold 正常图中，得到203张；50张 fit、K4 reference、三seed、E-mean 分数、融合权重和 Amulti 定位图/像素阈值全部不变。取第196顺位并严格 `>`，保持 `8/204 = 2/51` 有效尾概率，与旧50张的第49顺位一致。第194顺位仅为 nominal-alpha 次对照，不能替代未通过的主候选。

新增918张 normal 来自原 train pool，排除所有 K/seed reference union、旧 fit/threshold、validation 和 test。共253张 target adaptation normals，额外数据预算明确披露，不称 strict K4-only。原 P1 AE 曾使用 train pool；不能声称全项目未见。正常样本增加的理论 FPR 稳定性依赖固定评分及连续 iid 假设；采集组未知，实际改善必须实测。

## CPU 诊断与证据

[正常尾部](diagnosis/normal_tail.csv)和[阈值敏感性](diagnosis/threshold_sensitivity.csv)只使用旧正常校准分数。2000次 bootstrap 保持 fit 参数固定，不从 bootstrap 挑选新阈值。capsules 的 E-mean 阈值区间宽度分别为 fit IQR 的4.76、5.78、5.78倍；AD-P对应3.10、1.61、2.09倍。它描述当前50样本尾部的敏感性，不证明203样本的实际召回或误报改善。

来源检查对新增与受保护图做原始文件、解码像素精确哈希和64-bit pHash近重复标记。精确重叠阻止运行；pHash小距离只是候选标记，不用于换图、挑样或断言独立性。原图采集组保持 UNKNOWN。

[内容核验回执](preflight/receipt.json)已检查3004张新增/受保护图，918张新增图无文件或解码像素精确重复；capsules近重复标记为0。其余类别共8980对pHash距离≤4候选，保留[明细](preflight/near_pairs.csv)，不将近外观相似判为独立或重复采集事实。新增图的DINO/AC缓存均为0，必须实际补算。此内容审计执行源码为 `b5aa6953465edef53bc3b6c38f5733577b9c64db`，与最终协议的同名审计脚本/输入字节一致。

## 验证与停止规则

- 主候选 EA203 同时对比 EA50、AD203、AD50；原13个分类臂全部获得相同203-normal阈值预算，仅作 clean 对照，不能评后换主候选。
- 四条件分别检查 Recall、FPR、FP/FN、图像 AUROC/AP、独立定位 PixelAP/AUPRO5、逐图联合 TP；阈值干预必须保持图像排序和像素指标恒等。
- 对比 AD203 的每类/seed/condition Recall 损失≤2pp、FPR增加≤2pp；同时披露零损失数量。capsules 每条件三seed平均 Recall 必须相对 EA50 严格提高。
- 相对 EA50 的整体 Recall/联合TP不下降，FPR/FP/FN不增加；相对两种 AD 预算的整体指标也须保护。未通过时保留全部结果，不更换 rank 或扫参。
- 2000次按类/标签分层的原图配对 bootstrap，共享seed/condition抽样；区间条件于固定校准及已选方法，不覆盖采集组或开发选择。旧六类已暴露，不是独立缺陷召回确认。

执行最多918新增图+18正常 parity 图，各做一次 DINO448 与 AC448，共1872次 encoder forward；无新测试图 forward、无训练。1卡、2 CPU线程、20% allocator 上限、1小时 cap。先认证正常内容及模型身份，原标量 parity <2e-5、变换分数误差<0.002且旧正常决策一致，封存新正常分数；再独立封存阈值；最后读取冻结测试标签。资源不足或数值身份失败即停止，不自动重启。

## 复现

在本分支独立 checkout 使用原项目目录作为只读 `--base`：

```sh
python scripts/ea_calibration/preflight.py --base <original-repo> --out runs/preflight01
python scripts/ea_calibration/produce.py --base <original-repo> --preflight runs/preflight01 --out runs/scores01
python scripts/ea_calibration/seal.py --scores runs/scores01 --out runs/thresholds01
python scripts/ea_calibration/evaluate.py --sealed runs/thresholds01 --out runs/evaluation01
python scripts/ea_calibration/audit.py --scores runs/scores01 --sealed runs/thresholds01 --evaluation runs/evaluation01 --out runs/audit01
```

所有输出要求新目录，禁止覆盖。`produce.py` 默认拒绝已有GPU进程；本次不使用共享参数。先跑 `python -m unittest discover -s tests -p test_ea_calibration.py`：4项测试覆盖整数rank、ties/非法值、23,400个历史正常变换分数和跨seed参考排除。后续64/class正常审计仅在本轮开发门槛通过后单独冻结，当前不执行。

正式执行可调用 `bash scripts/ea_calibration/launch.sh`：先连续三次、间隔10秒检查无计算进程、GPU利用率≤5%、空闲显存≥14GiB，再持有独占文件锁启动一次。输出已存在、已有启动回执或资源繁忙均拒绝启动；无共享、自动重跑或覆盖。

用户随后明确要求常驻排队：新增 `scripts/ea_calibration/queue.py` 作为独立调度层，在服务器 `runs/execution/queue.py` 运行，保持运行checkout `405790c` 与原实验协议不变。队列每60秒查GPU，持有 `queue.lock`，空闲才调用既有launcher；非资源等待的执行失败直接退出，不自动重跑。`queue_state.json` 与 `queue.log` 记录状态；桌面自动跟进只读队列和结果，不再调度。

用户随后明确指示“我们先把我们的进程塞进去吧”，覆盖此前等待要求。仅停止自己的队列918861，新增独立[共享启动包装](execution/launch_shared.sh)并传入原生产脚本已有的 `--allow-shared-gpu`；冻结405790c源码、数据和科学门槛不改。保留20% allocator和1小时cap，其他用户进程未动。[授权回执](execution/shared_authorization.json)及[启动回执](execution/started.json)记录本次实际共享运行；计时必须披露并发干扰，不作为独占效率。
