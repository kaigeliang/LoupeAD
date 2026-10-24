# fit50正常图配对亮度探针

依据[退化诊断](../course_p3_ea_calibration_v1/regression_diagnosis01/README.md)，用原六类fit50正常图检验同图增亮/变暗响应，不接触测试图或标签。[固定协议](plan.json)记录图像ID、输入/代码哈希、GPU预算及校正准入规则；当前状态只维护[TASKPLAN](../../../TASKPLAN.md)。

600变换图复用三seed DINO参考库，共600 DINO + 600 AC forward；clean复用原封存normal scores。共有1800组配对响应。模型固定为 delta E_mean = beta × delta mean luminance（common448 Rec709），零截距OLS；每类/seed同一算法。按原图SHA256排序轮转为五折，每折40原图训练、10原图验证，两方向及所有seed共享图像fold。

全部类/seed/方向的OOF响应绝对误差必须≤未校正的75%，且各fold slope同号，才允许推进统一校正。门槛为本轮预先声明的工程筛选规则，不代表文献结论。只检验响应稳定性，不能证明异常召回保护；后续只有固定修正并完成EA50/EA203/AD50/AD203四条件对照，才能判断capsules和整体收益。任一类未通过则停止该线性形式，不按测试结果挑类别、换专家或扫参数。

用户已授权kgliang GPU并保留此前共享许可；唯一GPU UUID及现有PID实时核验，20% allocator、1小时cap，不终止其他用户。运行独立冻结源码与输出，旧EA203及诊断结果保持原字节。运行脚本有独占锁和started/产物重复启动保护；失败回执保留。
