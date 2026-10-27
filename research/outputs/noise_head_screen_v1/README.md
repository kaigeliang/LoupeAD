# 合成特征噪声小判别头：固定开发筛查 v1

**状态：STOPPED_DETERMINISM_CONFIGURATION / CANDIDATE_EFFECT_NOT_EVALUATED。** 冻结DINO特征，以正常fit token及固定Gaussian特征噪声训练简单判别器，检验它是否提供原K4最近邻之外的有用检测/粗定位信息。该方向与 [SimpleNet](https://openaccess.thecvf.com/content/CVPR2023/html/Liu_SimpleNet_A_Simple_Network_for_Image_Anomaly_Detection_and_Localization_CVPR_2023_paper.html) 的特征噪声判别有直接先例；本实验使用不同DINO、归一化、损失和预算，不声称新颖或完整复现。旧DPM测试的是低秩度量与配对保护，真实S1未执行；本轮直接判别头不能改判旧NO_GO。

[协议](protocol.json)固定线性头、冻结随机特征+线性头、两层MLP主臂和residual adaptor+MLP诊断臂；它们共享同一正常fit、采样和合成噪声、更新次数，参数量如实列出。原K4和较高成本四视图均值为固定对照。每类32张fit正常、另32张阈值正常及24张开发查询；每臂正常阈值不使用异常。无真实异常训练标签，但合成负例构成监督，不能称零训练或严格总预算K4-shot。

预算352 encoder前向、48个头共19200步、1800秒，三个训练seed复用查询图。预检读取开发mask文件字节作SHA，分数封存后才读取既有开发GT网格和标签；不使用确认预留数据。仅固定主MLP及预设门槛决定是否做更充分开发实验；通过不等于独立确认或方法成功，失败只停止此固定版本。

## 运行失败与工程排查

预检通过并开始执行；在首类的88次正常fit／校准／开发图编码之后、首次判别头矩阵运算时，PyTorch报告启用了确定性算法但未设置CUDA cuBLAS工作区配置，作业停止。**实际优化器更新0次；没有生成开发分数、阈值或指标，也没有产生模型效果结论。** 失败记录、日志和原始fit统计见[attempt01](attempt01/evidence_manifest.json)；冻结源码、协议及原始失败现场不改。

单独的无真实图像工程检查在启动前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，两次合成矩阵前向／反向得到相同梯度SHA，见[检查日志](attempt01/cublas_synthetic_check.log)。该检查说明一种配置在此设备上可通过简化算子，不证明完整实验可复现或候选有效；不计作判别头训练。若未来另立版本研究此问题，应先把环境变量及真实完整训练可复现检查写进新协议。按照本版冻结的停止规则，没有自动重跑或调整噪声、步数和筛查门槛。

共享GPU作业结束后显存恢复到360MiB占用，原有另一进程仍在；8份失败证据与远端SHA一致。预检为已选开发mask读取字节作SHA，未解码mask像素，也未读取确认图像。88次encoder前向属于失败成本，不能忽略；本次无完整编码或指标。
