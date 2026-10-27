# 局部探针可检测性：Stage A

本轮用户授权冻结并执行正常图跨编辑族最小验证，只有通过原定门槛才进入 Stage B。机器协议 [protocol.json](protocol.json) 为冻结来源；本轮不访问真实 test 图/GT，不训练，不改已有报告。

32正常图（candle/capsules各16）分8 fit/8 screen，每图4个由原PCA前景选定的位置、两探针族×两强度、留出纹理位移族×两强度，加原图/sham，共832实验forward；K4八旋转64 reference forward及4 parity，总上限900、1800秒。编辑先在native RGB完成再走common448，不声称物理成像可检测性。

输入资格、正响应动态范围、跨族连续相关、原阈值下challenge检出/漏检及简单对照增量均须通过，才是STAGE_A_GO_FOR_STAGE_B_ONLY。任一统计功效/动态范围不足记INCONCLUSIVE_STOP，不按通过处理；工程错误INVALID_STOP；支持足够但点估计失败NO_GO_STOP。不扫强度/阈值、不换族、不反转探针方向。

冻结协议故意比单纯相关更严格：probe fit完全不读取challenge，统计以源图为cluster。simple controls为原image/local阈值间隔、局部对比度与梯度；continuous对照取绝对相关，binary使用固定方向并在bootstrap内取最强对照。该机制实验不证明真实漏检或部署收益。未覆盖区域未知，PCA排除位置单独披露。

运行、结论、复算与复现将集中更新本页；真实大数组保留独立run目录，便携回执/统计入库。
