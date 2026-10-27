# 配对正常参考的相位响应筛查

当前状态：RUNNING，outer PID1212797（启动快照）；1084次前向已开始，尚无检测收益结论。由本聊天Terra子agent实现、查重和独立复算，root串行冻结并启动。仅使用 `kliang-server/kgliang033`；报告、Overleaf和其他任务源码不改。

## 假设与先例

把图像的patch取样网格平移半个patch，正常参考与查询区域的特征可能一起变化。候选用原视角最近正常锚点的响应，扣除查询的同类变化，检验剩余差异是否补充原检测距离。具体公式为 `mean_v ||(q_v-q_0)-(r_v[A]-r_0[A])||²`，锚点A跨视角固定。该假设不等于真实缺陷因果解释。

[查重记录](prior_art.json)保留直接先例：Phase Marginalization已有半patch多相位平均、特征方差及可靠度加权；Shift Equivariance工作亦说明patch、位置编码和context影响。剩余待检验点只是“固定正常对应区域的配对响应差”，不主张首创或无人做过。Luna旧等token相位诊断、旋转源一致性和逆定位负结果不变；本次不复活其公式，也不调上一轮nullspace补偿。

## 冻结方案与证据预算

[协议](protocol.json)绑定源码、权重及全部上游输入哈希。[角色审查](data_review.json)核对271个不同路径及271个不同文件SHA256，fit/cal/query/reference之间无路径或字节交叉；不证明视觉近重复或采集独立。

四个已曝光VisA开发类 capsules/cashew/macaroni1/pcb1，96查询图（48正常48异常），K4参考seeds17/29/43共享查询图。每类16 normal-fit估计中位数/IQR，另16 normal-cal按本臂最大分数定阈值，严格大于才报警；异常标签不用于拟合或选参数。47个不同参考＋128 normal-fit/cal＋96查询＝271张，各4相位，共1084次新前向，0训练，0 GT mask读取。四视角为(0,0)/(7,0)/(0,7)/(7,7)像素正向reflect平移；先归一化token，按原物理中心逆双线性采样、再L2归一化。共同有效区域排除不可插值边界，所有新臂使用相同query前景/support和reference有效token库。该库小于旧identity库，容量及匹配变化须报告。

主臂是正常fit标准化后 `max(z_TTA,z_paired_response)`。必要控制为只看query响应、同源半网格错位响应、不同源最近锚点响应、四相位各自重检索距离图均值、固定锚点距离均值，以及phase0本身，各用同样标准化和融合；单路分数也留档。不同源锚点不是严格距离匹配，记录与最近源的距离gap，不按gap筛选样本。原TTA沿用八角reference bank、四旋转query和既有前景支持/费用，是额外强对照，不能称同支持区域对照。

预定排序收益路径或实际错误收益路径满足任一路才进入下一阶段，条款见协议；同时披露全部类别/seed。主臂失败则停止此固定配对响应/max融合，不据结果更换参数。不能由小开发集宣称CVPR贡献或独立确认；本轮不读取GT，所以无pixel AP/AUPRO结论。反射平移同时改变位置、context、padding及插值，不归因纯patch aliasing。

## 执行与复现

入口为 [screen_patch_phase_response.py](../../../scripts/research/screen_patch_phase_response.py)，`--protocol protocol.json --output NEW_DIR --device cuda:0`；`--self-test`只运行合成CPU几何检查。独立保存结果审核入口 [audit_patch_phase_response.py](../../../scripts/research/audit_patch_phase_response.py)，`--run RUN_DIR --protocol protocol.json --output NEW_AUDIT_JSON`，不重新编码图像。

正式执行前源码及协议先提交；远端独立run根为 `/data/disk1/home/kgliang033/runs/terra_patch_phase_response_20261027_v1`。共享A6000，峰值GPU分配上限6GiB、外层硬超时1800秒，其他进程不改。大型四相位特征与网格留在远端，通过manifest/hash绑定；小型协议、回执、分数和审核记录提交。执行中若发生工程失败，保留日志并与科学负结果区分。
