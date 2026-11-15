# HiFusion context-halo 有限开发实验

状态：RUNNING。CPU输入哈希与几何检查通过；TAI GPU0共享运行，controller PID3963797 / producer PID3964229，启动约2026-11-15 23:48 CST。尚无候选结果。用户于本聊天明确要求“你启动实验试一下吧”。

单一假设：扩大裁块上下文可能改善正常与异常排序；重叠区加权的额外价值单独对照。原 4/7 宽高改为 5/7、仍为四角 448 输入，相同结构的线性采样密度为原来的 0.8。ContextHaloUniform 均匀拼接；ContextHaloWeighted 使用距 crop 边缘 0/1/2 token 对应 0.25/0.625/1 的权重归一化拼接，再用原 foreground 与 sigma4。单crop覆盖处权重会抵消，不能声称直接清除反射补边或识别物理有效像素。Whole 保留相同 0.5 标准化系数。

capsules、chewinggum、candle；K4；seed17/29/43；clean 与 shift_12_m8；50 fit + 50 独立 threshold normal。所有数据为历史已暴露 development。候选分别拟合 crop IQR、top1%/max median-IQR 和正常阈值 rank49，严格大于报警；不扫参数，不以测试异常选择阈值。对照 Whole、原HiFusion、LoFusion。

实现：common.py 几何/拼接；produce.py 输入哈希、正常parity、新模型前向、正常校准与评分封存；evaluate_run.py 封存后读取GT并评价。预定主门：clean/shift分别macro FPR不增、Recall不降，shift FPR严格下降；逐类×条件三seed均值的保护失败必须报告；独立与图像门控 PixelAP/AUPRO@.05 均报告，任何明确下降不能称完整升级。small≤2007像素连通区域、画布外14px GT带单列正常校准定位诊断；这不是产品语义边界。

预算：单GPU共享运行≤90分钟、≤12000编码视图、峰值allocated<8GiB、新输出<8GiB、0训练。不影响其他任务。缓存只读，使用小网格保留复现信息，避免新巨型热图。两个fit正常图×每类×三seed重算原whole/crop，map与score最大误差≤2e−4且报警判定相同，否则停止。

A实现，B只读复核设计与代码；算术复核不等于独立模型复现。原worktree迁移后.git绝对路径失效，使用显式git-dir/work-tree操作，不修改其他工作树。

远端独立目录 `/mnt/data/kaigeliang/hifusion_context_halo_20261115`。复用已有 Python环境只读（torch2.1.0+cu121）；没有安装或修改依赖。协议对称记录微小正负像素差为数值不确定。8412为固定完整forward计数；实际计数以score_seal为准。

独立标量审计脚本 `audit.py` 由B编写、A审阅，自检PASS；正式审计待结果完成后运行 `python audit.py --root <run_dir> --expected-protocol-sha256 <protocol_sha> > independent_scalar_audit.json`。不调用producer/evaluator，实现独立混淆表、配对转移、AUC/AP、rank49和宏平均复算；像素仅核对汇总算术，不冒称独立像素重算。
