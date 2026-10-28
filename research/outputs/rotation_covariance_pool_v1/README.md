# 正常图协方差估计的四旋转汇总

当前状态：FROZEN / READY_TO_RUN，无检测收益结论。前两条新增信号路线失败后，本轮改为正常图估计四视角的固定汇总权重，不再向TTA叠加max辅助信号。只在 `kliang-server/kgliang033` 的CPU运行，复用缓存，0新模型前向、0训练、0图像或GT读取。

[查重](prior_art.json)确认TTA权重优化、正常校准的异常集成和最小方差协方差权重已有先例；本轮只是具体DINO四旋转场景的开发筛查，不宣称新方法。正常图分数方差低不等于更能识别缺陷，必须检验真实开发查询与简单对照。

[冻结协议](protocol.json)限定每类/seed原32正常cal按路径SHA拆16fit/16cal。fit16的四视角分数估计样本协方差，固定50%对角shrinkage及数值ridge，求非负simplex最小方差解u，最终权重 `w=0.125+0.5u`，保留每视角最低0.125；不扫描shrinkage或下界。主臂按原始分数加权均值，各自cal16最大值阈值strict>。对照是原四视角等权均值、仅对角方差权重、循环错位主权重、逐视角normal median/IQR标准化后的等权均值。三个seed/四类/96张历史查询不变，不能当独立确认；参数只拟合正常图，异常metadata只核身份，性能在分数封存后计算。

输入为旧12-view缓存中的gamma=1四视角。核验672组都有rotation_k0/1/2/3，且四视角均值与旧TTA672条分数逐位相等。继承旧TTA的八角reference bank、四query视角和此前前向成本，没有新增bank、支持区域或encoder差异。旧cal32与本轮cal16工作点不能混比。

入口 [screen_rotation_covariance_pool.py](../../../scripts/research/screen_rotation_covariance_pool.py)：`--protocol protocol.json --output NEW_DIR`；独立审核 [audit_rotation_covariance_pool.py](../../../scripts/research/audit_rotation_covariance_pool.py)。`--self-test`验证对角解、边界KKT及权重下界，不能据此宣称标签泄漏检查。保存全部fit参数、协方差/权重/KKT、normal-fit/cal方差、分数、阈值、迁移和封存哈希。CPU2线程、180秒硬超时，远端run根 `/data/disk1/home/kgliang033/runs/terra_rotation_covariance_20261028_v1`。
