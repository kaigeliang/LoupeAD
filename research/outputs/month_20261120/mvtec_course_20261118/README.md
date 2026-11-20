# MVTec AD 第二数据集：课程预算实验

用户选择 MVTec AD。使用 kliang-server 上已有的 15 类数据，train/test 图片及异常 mask 已逐文件 SHA256 建档；测试 1,725 张。`manifest.json` 冻结每类前 20 张排序后的正常训练图为校准，从其余正常训练图按类别和 seed 的确定性随机序列抽取嵌套参考，K=1/2/4/8、seed=0/1/2。各方法共享身份；参考、校准、测试互斥。分数封存后才读取测试标签和 mask。此数据集及测试可能参与过本项目先前开发，不能称为独立验证。

指标计划沿用 image/pixel AUROC、pixel AP、AUPRO@0.30、正常校准 q95 的 Recall/FPR，以及逐 K 对三 seed 求均值和样本标准差；像素投影、不同模型预处理几何与直方图近似须随结果披露。时间和峰值显存仍需单独补测。

2026-11-18 00:27 CST：模板差分的小样本 3 图×12 配置检查通过，分数最大绝对误差 1.50e-8、float16 图最大误差 0.000122；完整 CPU 生产任务已运行到第 11 类，完成后自动评价。AnomalyDINO、无额外 fit 的 HiFusion、Anomalib WinCLIP 依次排队，等待当前 VisA SubspaceAD 效率测量完成；每阶段要求上阶段成功封存，均先做正常图 smoke/一致性检查。已启动的 tmux：`cv_mvtec_template_20261118`、`cv_mvtec_ad_20261118`、`cv_mvtec_hifusion_20261118`、`cv_mvtec_winclip_20261118`。GPU 各项尚未开始，其检查和全量运行尚未验证，不应表述为成功。CPU 模板生产与 GPU 效率测试共享机器，不是隔离的性能测量。

SubspaceAD 的 MVTec 任务尚未设置；不能把 VisA 的结果充当 MVTec 结果。等待 TAI 现有 VisA 生产和评测完结后，再核查数据传输、显存和 MVTec 正常图 parity，准备该方法。实验均为后台作业，任何步骤出错会阻断其后队列；需要查看对应日志，而非假定自动全部成功。

服务器目录：`~/projects/related_baselines_setup_20261117/mvtec_course_20261118/`；[身份清单](manifest.json)、[数据哈希收据](frozen_receipt.json)、[模板烟测](template_smoke_receipt.json)及各生产/评价脚本位于本目录。主数据哈希和 GT 映射保留服务器。HiFusion 为 .5 whole + .5 high crop、无额外 fit、top1% 版本，不是先前 50-fit 版本。
