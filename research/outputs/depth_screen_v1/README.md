# DINOv2 depth screen v1

**状态：`SCREEN_CRITERIA_NOT_MET`；固定第6层候选停止，Luna 滚动研究继续。** 这一轮只比较第6层与第12层的正常参考检索，开发样本上的筛查未达到[预先冻结条件](protocol.json)。原末两层 attention 限制实验检查固定中心的合成上下文漂移，没有评估该检索比较；此前把它的 NO_GO 等同于本次结果是错误，现已纠正。层深比较本身不作新颖性主张。

四个已暴露开发类、三 reference seed、K1/K4下，L6−L12 的类别均值图像 AUROC：capsules **−0.3993**、cashew **−0.0775**、macaroni1 **+0.0035**、pcb1 **−0.0440**。四类异常图 patch-grid AP 差分别为 **−0.2522、−0.0814、−0.1462、−0.1504**，类别平均 **−0.1575**。图像与参考配置并非独立样本；未计算 bootstrap。Patch-grid AP 使用GT占用大于零的单元及末层共享的前景掩码，不是 pixel AP 或 AUPRO；结果不证明所有中间层、所有类别或其他方法均无效。

## 已完成执行

- [协议](protocol.json)在 GPU 结果前由提交 `76adb3d` 冻结，比较第6层/第12层，图像、八旋转参考、末层前景掩码、阈值和计算预算相同。47 张参考、128 张校准正常图、96 张查询图和48张开发 GT mask；确认预留 2,066 张未加载。先封存分数，再读取开发 GT。
- kliang-server / kgliang033 上的 [preflight](attempt01/preflight.log)通过；独立目录 `/data/disk1/home/kgliang033/runs/luna_depth_screen_v1_20261027/`，PID `1152328`，执行日志 [depth_screen01.log](attempt01/depth_screen01.log)。604次前向、160.83秒、2,688分数行、零训练；进程已结束，GPU恢复到360 MiB已用 / 48,191 MiB空闲，另一个进程未改变。
- 4次官方末层特征 parity 最大绝对差 **0**；48次 GPU/FAISS 距离检查最大差 **1.1325e−6**（容差2e−5），索引分歧0。末层与前次 RotRef A0 的1,344个配对图像分数最大差 **0**。
- [结果摘要](attempt01/analysis/summary.json)、[图像指标](attempt01/analysis/metrics.json)、[网格指标](attempt01/analysis/patch_metrics.json)与[独立算术审核](attempt01/analysis/independent_audit.json)均保留。审核复算48组图像指标及288组异常图网格指标，最大差2.23e−16；没有独立重建预处理、GT占用或encoder。15份本地副本与远端SHA-256一致，详见[证据清单](attempt01/evidence_manifest.json)；完整网格分数与GT网格证据留在远端原目录。

运行器 [run_depth_screen.py](../../../scripts/p1/run_depth_screen.py)，分析器 [analyze_depth_screen.py](../../../scripts/p1/analyze_depth_screen.py)，算术审核器 [audit_depth_screen.py](../../../scripts/p1/audit_depth_screen.py)。此筛查不含训练、确认集、完整像素定位、强方法基线或完整模块消融，也未建立方法有效性。按照冻结规则不扫层数或修改阈值；后续转向依据不同的新机制。

**GT访问更正：** 评分前已选开发mask文件被读取用于SHA核验；未在评分中解码或使用mask像素。原回执中 `gt_masks_read_before_seal: false` 不应作为文件读取断言。详见[统一更正](../rotref_minimal_v1/README.md#开发-gt-文件访问表述更正)。
