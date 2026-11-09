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
