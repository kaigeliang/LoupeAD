# 合成特征噪声小判别头：固定开发筛查 v1

**状态：FROZEN / NOT_RUN。** 冻结DINO特征，以正常fit token及固定Gaussian特征噪声训练简单判别器，检验它是否提供原K4最近邻之外的有用检测/粗定位信息。该方向与 [SimpleNet](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.html) 的特征噪声判别有直接先例；本实验使用不同DINO、归一化、损失和预算，不声称新颖或完整复现。旧DPM测试的是低秩度量与配对保护，真实S1未执行；本轮直接判别头不能改判旧NO_GO。

[协议](protocol.json)固定线性头、冻结随机特征+线性头、两层MLP主臂和residual adaptor+MLP诊断臂；它们共享同一正常fit、采样和合成噪声、更新次数，参数量如实列出。原K4和较高成本四视图均值为固定对照。每类32张fit正常、另32张阈值正常及24张开发查询；每臂正常阈值不使用异常。无真实异常训练标签，但合成负例构成监督，不能称零训练或严格总预算K4-shot。

预算352 encoder前向、48个头共19200步、1800秒，三个训练seed复用查询图。预检读取开发mask文件字节作SHA，分数封存后才读取既有开发GT网格和标签；不使用确认预留数据。仅固定主MLP及预设门槛决定是否做更充分开发实验；通过不等于独立确认或方法成功，失败只停止此固定版本。
