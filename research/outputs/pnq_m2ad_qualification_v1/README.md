# PNQ-P1：M²AD真实配对数据资格

最新《分析3201实验方案》用户继续指令落实为：VisA保留课程主线；合成PNQ负结果停止；M²AD单类别真实配对资格，合格后才推进机制验证。状态只维护[TASKPLAN](../../../TASKPLAN.md)。

[冻结资格协议](protocol.json)固定Motor、HF revision05abc5d03167354a7ef98541236b5c0bd00abadf、view000、十灯；全ZIP核官方LFS SHA与CRC，元数据/逻辑身份完整性、正常图几何/重复、历史暴露和物理独立性分开审查。零模型/GPU/GT mask像素，不训练、不扫参、不改VisA停止结果。

此前已有[Motor内容范围下载](../crossworktree_direction_audit_v1/m2ad_content_receipt.json)与[正常迁移](../crossworktree_direction_audit_v1/m2ad_normal_transfer_download.json)。原cache在failure-led-agenda工作区保留，不覆盖；Good000/003/004/009/010与NG bending_1_036已有像素暴露，不能称Motor全新确认。后续qualification读取的对象同样登记用途。

物理跨目录身份/Good→NG是否重复使用仍要官方来源；[issue5](https://github.com/hustCYQ/M2AD/issues/5)当前无回复。文件完备与同逻辑目录条件对应可单独通过，但不能由此认定独立physical-object split。M²AD灯ID不是已知数值光源标定；detectable不是独立人工可见性GT，不参与选灯/选样本。

下载工具：`python scripts/research/download_m2ad_archive.py --protocol research/outputs/pnq_m2ad_qualification_v1/protocol.json --out <outside-git-data-directory>`。分块校验可恢复，完整文件匹配官方LFS SHA后才删除冗余下载块；原archive保留。不会将原始数据/缓存加入Git。


## 已核实的来源与版本差异

[独立来源回执](source_audit.json)实际读取官方固定版本文本/元数据3.69MB：当前HF main仍05abc5d…、GitHub为a606aa0…；数据卡声明Apache-2.0，代码docs/LICENSE为GPLv2，二者不能混称。当前998目录/119760路径；旧72d6620f…为999/119880，唯一old-only组Holder/NG/damage_1_030，Dice/Good/033两版均缺失。差异原因未获作者说明，不能补齐或改当前样本数。issue5当前open/0评论；来源核验通过不等于物理独立性通过。

本轮下载遇到直接HTTPS长流过慢与官方hf_xet低吞吐，切换配置服务器Will流式访问同一官方URL，数据直接保存Mac；8并发、不在Will存储archive，不扩大模型预算。旧范围下载工具/来源/负结果原样保留。最终文件必须匹配HF LFS SHA再计完整。

数据审计工具：`audit_m2ad_pnq.py --protocol <protocol> --archive <Motor.zip> --metadata <jsons.zip> --out <new-out>`；全member CRC+SHA、所有PNG header、12×10及split完整性、mask存在/尺寸、正常固定view解码/精确重复/几何screen。测试/GT只读取压缩成员字节与header，未decode像素。normal副本逐文件核SHA；输出逻辑角色仅candidate，不签physical split。几何筛查阈值预登记于协议，不用其自动证明身份。


## 用户允许的逻辑目录探索

用户最新明确选择“允许小规模探索：按官方逻辑目录分组，明确不声称物理独立确认”。因此物理独立门仍NOT_PASSED，但文件/配对技术检查和固定名单正常几何通过后可做逻辑目录探索。[条件冻结方案](mechanism_plan.json)和[元数据冻结名单](mechanism_roster.json)在新图像结果读取前按SHA256确定；已知历史暴露目录均排除，不因技术筛查或结果更换名单。固定Motor/view000/全部十灯；4reference(I01×8rotation)、10fit×10灯、8cal×10灯、8Good+8NG query×10灯。376计划forward（含4次API parity），cap400/1800秒/2GiB shared，零训练。

五臂为controlled AnomalyDINO-style baseline、reference PCA、unpaired covariance、paired covariance、shuffled covariance，rank8与原NN匹配固定。paired使用同目录十灯全部45差分；unpaired/shuffle用相同100fit帧；shuffle每灯每图只用一次。baseline目前仅做feature API和距离代数parity，不称本轮官方完整复现。校准以8normal逻辑组各十灯最大值的经验q95；不保证5%FPR。先封存全部预测与阈值再decode GT；共享view mask不能解释为逐灯人工可见性。物理独立性未确认、十灯相关性和小样本限制保留。

必须同时保护frame FP/FN、normal any-alarm、anomaly zero-alarm及any-miss组数、组件any/all/joint命中与PixelAP/AUPRO；FP须下降且严格优于unpaired/shuffle帧错误数。未满足即NO_GO_FIXED_RECIPE，不扫rank/换灯/换样本。若全部通过，也只称LOGICAL_DEVELOPMENT_SIGNAL_ONLY。VisA仍是课程主数据。


## 实际文件资格结果

[下载回执](download_receipt.json)确认完整14,955,220,087bytes及官方LFS SHA一致。[文件审核](data_audit.json)核13,200文件CRC、12,000RGB、100完整120配置目录、所有PNG header、300normal固定视角RGB；errors为空、270/270几何筛查通过、无精确跨目录重复。所有正常几何读取均登记development exposure，测试RGB/GT mask像素读取0。全量[成员哈希](member_hashes.json)和[清单](manifest.csv)冻结。

[B独立数据复核](independent_data_review.json)核源/输出SHA、中央目录与metadata、300normal的SHA/CRC/RGB hash及270几何；固定名单198/198通过，几何数值最大差1.11e-16。B没有重复整包15GB SHA/CRC，其核验范围单列。技术门PASS；physical门仍NOT_PASSED。

[运行协议](mechanism_protocol.json)与[资格绑定名单](mechanism_cohort.json)在模型前冻结；[资源快照](resource_preflight.json)登记共享GPU。当前实验尚未运行，不把代码/数据PASS写成方法有效。完整archive、normal几何副本和418MB原始输入在Mac datasets固定revision目录保留，不进Git。
