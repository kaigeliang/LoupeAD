# 局部探针可检测性：Stage A

本轮已执行，判决 **INCONCLUSIVE_STOP；Stage B NOT_RUN**。跨编辑族的连续响应存在正相关，但留出编辑几乎全部未达到原检测阈值，缺少二分类支持，不能据此验证漏检风险。不是整个探针思路被证伪，也不是晋级通过。全部结论属于 `OUR_EXPERIMENT`，仅针对正常开发图上的数字编辑。

用户授权冻结并执行正常图跨编辑族最小验证，只有通过门槛才进入 B。[原始机器协议](protocol.json)保持冻结字节，SHA256 `d2325c955416679d87f94317405a270489cf25fa8bfb6a399ca26c2110035163`；冻结时的 `PLANNED_NOT_RUN` 为历史状态。运行源码 commit `3c7bd89dd62a0afb449c31e92ee8e5f1bc46a44c`。本轮没有真实 test 图/GT 访问、训练或已有报告修改。

32正常图（candle/capsules各16）各分8 fit/8 screen；每图4个由原PCA前景选定的位置，两探针族 line/chroma × 两强度，以及留出纹理位移族 × 两强度，加原图/sham，共832实验 forward；K4八旋转64 reference forward及4 parity，完整运行900次。编辑在 native RGB 完成，再走 common448。8个ECDF fit池各32值；screen为16张源图、64完整位置、128个challenge，均有非零编辑能量。统计以源图为cluster，不能把128个编辑当128个独立样本。

| 冻结指标 | 结果 | 含义 |
|---|---|---|
| candle / capsules 的跨族 Spearman | 0.4272 / 0.6137 | 两类均为正 |
| macro Spearman及源图bootstrap 95% CI | 0.5204 [0.2809, 0.6762] | 连续响应关联得到本次screen支持 |
| 最佳简单对照的 macro绝对相关 | 0.1366（image margin） | 比较包含原image/local margin、局部对比度和梯度 |
| 相关增益及95% CI | +0.3838 [-0.0724, 0.4400] | 点估计较高，但增益CI跨零，未证实稳定额外价值 |
| 正signed probe响应比例 | candle 92.97%；capsules 73.44% | 均超过预设60% |
| candle，challenge 0.5 / 1.0 | 0/32、0/32命中 | 两层均缺少命中样本 |
| capsules，challenge 0.5 / 1.0 | 0/32、1/32命中 | 唯一有命中的层也低于至少4命中门槛 |
| 漏检风险 macro AUC / 增益 | 未定义 | 不能填0.5、不能只报告唯一可算的0.7097 |
| 有效bootstrap | rho与rho增益各2000/2000；AUC及增益各0/2000 | 二分类支持门槛未通过 |

完整数值与门槛见[统计回执](run/evaluation/summary.json)。工程门槛全部通过，样本几何/fit/能量支持均通过；按工程→支持→点估计→CI的冻结优先级，二分类支持不足首先触发 `INCONCLUSIVE_STOP`。`candidate_nonconstant=false` 是旧字段将 rho/AUC 同时可定义作为资格条件的命名问题，本次由 AUC 未定义触发，不能解读为 V 恒定。rho增益CI虽未被单列为最终门槛，仍完整披露。不调强度、阈值、方向，不用连续相关替换原联合门槛。

逻辑上，这轮建立的是“对小线条/色彩扰动更敏感的位置，通常也对纹理位移更敏感”的关联线索。它尚未跨过两道桥：响应排序能否预测原阈值下漏检，以及合成编辑规律能否迁移到真实缺陷。当前challenge全类命中率仅1/128，第一道桥无法估计，第二道桥没有运行。两种响应均由同一检测器、同一位置、同一类RMS归一化得到，仍可能共同反映局部纹理/模型敏感性；现有四个简单对照不能排除所有混杂。

此外，28×28窗口之外占绝对响应总质量的中位数约81%–91%（因类别/族而异）；这只是质量占比，窗口外面积很大且包含平滑影响，不能直接推断远处单位面积响应更强或建立全局因果机制。原PCA前景限制、数字编辑/量化及非独立采集组等边界保留；本次位置都有效并不说明未采样或mask-out区域可信。后续若另立协议，应先用单独正常开发池验证challenge是否具备检出/漏检动态范围，再冻结新screen；本次数据已暴露，不能重新命名为独立确认，本轮不执行该后续。

**执行与审核。** 首次运行因第二张历史特征缓存已退役，在34次reference/parity前向后失败，尚无实验probe输出；保留[原失败回执](attempt01_failure/inference/failure.json)和原日志。一次[事前工程恢复](execution_recovery.json)改用已封存的全网格距离/前景cache核验同样四张校准图，并保留两张仍存在的直接feature parity。科学协议、32个样本、编辑和门槛均未改；恢复预算为900次，累计上限明确从900修订为934次，不能声称原预算内完成。

恢复完整运行900次、累计934次；GPU推理过程116.32秒，PyTorch峰值allocated约237.0 MiB，shared RTX A6000，非独占测速。两次controller合计127.96秒，不包含CPU准备/统计/审核；CPU复算零encoder forward。四张full-grid距离误差0，keep完全相同；两张可用feature误差0；FP64 CPU cosine最大误差6.24e-7；32张sham分数/地图差0。见[推理回执](run/inference/receipt.json)、[启动](run/launch.json)、[执行](run/execution.json)。GPU任务已正常退出。

源代码独立代理复核见[source_review.json](source_review.json)。[CPU重建审核](run/reconstruction_audit.json)复查803份文件哈希、32原图和768编辑行，重建native编辑/canonical哈希、地图、分数、signed响应、检出/censor和控制量，最大误差0。它复用编辑生成器，不是独立encoder重跑，也不替代人工科学验收。[独立统计审核](run/independent_audit.json)不导入producer模块，4,658项检查通过，独立复算ECDF、cells、点指标、全部2,000次cluster bootstrap及gates，最大差2.78e-16，复现相同停止结论。这是代理复核，不是人工科学验收。

**复现与证据路径。** 仓内 `run/` 为原样便携JSON/日志，不含图像/权重/原数组；`attempt01_failure/`保留失败证据。完整数组位于：

- 服务器 `/data/disk1/home/kgliang033/runs/probe_detectability_stagea_20261027_recovery01/artifacts`；同目录 `source/`保留冻结源码。
- 本地 `/Users/kaigeliang/course/y3/cv/outputs/probe_detectability_stagea_20261027_recovery01/artifacts`，803份推理产物哈希已逐份核对。
- 首次失败运行位于对应 `probe_detectability_stagea_20261027_v1` 路径，保持原样。

原执行入口为 `scripts/research/run_probe_detectability.py prepare|infer|fit|evaluate --output <fresh artifacts> --data <normal data root> --assets <pinned assets>`；这只是复现说明，不是重跑授权。重建审核入口 `scripts/research/verify_probe_detectability.py --run <artifacts> --data <normal data root> --output <new audit.json>`，只读封存产物、32个正常源图并输出新回执。5项针对坐标/编辑/测量/统计/判决优先级的CPU测试已通过。已有报告、第三方快照、权重及其他任务文件保持原样。

独立统计复现：`python scripts/research/audit_probe_detectability.py --artifacts <full artifacts> --protocol research/outputs/probe_detectability_v1/protocol.json --output <new audit directory>`；只读JSON/哈希，标准库+numpy，无模型/GT。
