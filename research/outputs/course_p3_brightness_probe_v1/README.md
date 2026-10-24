# fit50正常图配对亮度探针

本轮结论：**COMPLETE_VERIFIED / LINEAR_CORRECTION_NO_GO**。配对GPU探针和normal-only五折验证完成；固定线性校正没有任何一类通过双方向、三seed全部门槛，不推广、不进入测试集修正评价。该结论只否定本轮线性形式，不等于所有亮度处理均不可行。

依据[退化诊断](../course_p3_ea_calibration_v1/regression_diagnosis01/README.md)，用原六类fit50正常图检验同图增亮/变暗响应，不接触测试图或标签。[固定协议](plan.json)记录图像ID、输入/代码哈希、GPU预算及校正准入规则；当前状态只维护[TASKPLAN](../../../TASKPLAN.md)。

600变换图复用三seed DINO参考库，共600 DINO + 600 AC forward；clean复用原封存normal scores。共有1800组配对响应。模型固定为 delta E_mean = beta × delta mean luminance（common448 Rec709），零截距OLS；每类/seed同一算法。按原图SHA256排序轮转为五折，每折40原图训练、10原图验证，两方向及所有seed共享图像fold。

全部类/seed/方向的OOF响应绝对误差必须≤未校正的75%，且各fold slope同号，才允许推进统一校正。门槛为本轮预先声明的工程筛选规则，不代表文献结论。只检验响应稳定性，不能证明异常召回保护；后续只有固定修正并完成EA50/EA203/AD50/AD203四条件对照，才能判断capsules和整体收益。任一类未通过则停止该线性形式，不按测试结果挑类别、换专家或扫参数。

用户已授权kgliang GPU并保留此前共享许可；唯一GPU UUID及现有PID实时核验，20% allocator、1小时cap，不终止其他用户。运行独立冻结源码与输出，旧EA203及诊断结果保持原字节。运行脚本有独占锁和started/产物重复启动保护；失败回执保留。


## 实测响应与校正稳定性

下表为held-out正常配对响应的残差MAE / 原响应MAE，给出三seed范围；越低越好，固定准入线为≤0.75，>1表示校正反而放大响应误差。这里不是异常检测错误率或Recall。

| 类别 | dim_070 | bright_130 | 双方向门槛 |
|---|---|---|---|
| candle | 1.204–1.300 | 0.731–0.734 | 未通过 |
| capsules | 0.953–1.009 | 0.890–0.926 | 未通过 |
| cashew | 0.868–0.927 | 0.920–0.954 | 未通过 |
| chewinggum | 1.168–1.401 | 0.901–0.930 | 未通过 |
| fryum | 0.775–0.818 | 0.983–1.032 | 未通过 |
| pipe_fryum | 0.841–0.865 | 1.143–1.187 | 未通过 |

完整[五折结果](analysis01/normal_cv.csv)、[逐图响应](analysis01/paired_responses.csv)、[fold系数](analysis01/fold_models.csv)与[结论回执](analysis01/receipt.json)。所有配置的fold斜率符号一致，但这不足以表示预测准确：响应幅度与增亮/变暗不对称仍使误差门槛失败。

candle正常图平均dim分数漂移约−0.131，bright约+0.738，明显不对称。该线性拟合在bright改善约27%，在dim却恶化20–30%，不适合仅因亮条件改善而推广。capsules是dim约+0.235、bright约−0.251的相反响应方向，其残差改善也不足25%；统一按正向亮度敏感性纠偏会忽略这一差异。

fryum的bright响应三seed均值为+0.189、−0.002、+0.015，存在参考seed依赖；三seed平均AC贡献−0.141、AD贡献+0.209，相互抵消。dim约−0.278，主要来自AC（−0.271）。这与原“新增正常高尾多由AC贡献”的诊断结合，支持把正常外观响应与亮度响应分开研究，而不是直接降低fryum阈值。[专家分解](expert_response.csv)经1800项加和复核。

## 成本、执行与核验

冻结执行源码5b17e6e3b19906c8c62be4013a90451657ded8b3；[GPU回执](scores01/receipt.json)：600 DINO + 600 AC forward，300正常原图、600变换图、1800个seed配对分数；301.20秒、峰值allocated 2,011,812,864 bytes（约1.87GiB）。共享GPU计时不能当独占效率；正常结束[exit_code=0](execution01/exit.json)，GPU进程已退出。没有追加GPU或自动队列。

[独立审核](audit.json)重建23,400个标量变换、9,072项OOF算术/原图fold检查；两项合成检查分别验证已知线性响应准入与非线性响应拒绝。服务器分析已完成；传输时SSH临时断连，本地先用同一冻结脚本重算，随后回收[服务器分析回执](server_analysis01/receipt.json)，[跨主机核验](cross_host_verification.json)17,244单元最大差1.78e−15，结论一致。没有因此重跑encoder。前轮EA203/诊断61份封存文件哈希未变。

独立审核是算术/分组重放，不是第二套encoder推理。clean分数复用原封存值，本轮没有额外clean parity编码；原实验的微小fresh标量误差边界仍保留。五折只覆盖原fit50及两个固定扰动强度，不能称跨采集组或独立部署验证。

## 对下一步的决定

停止本轮“单斜率 × 全图平均亮度”校正，不按bright单条件结果选模型，不为capsules另设回退，不更改EA203分数或阈值。因此原capsules/clean召回收益证据保持原样，但没有新修正已保住召回或解决误报的效果结论。

下一方向应解释candle响应不对称的来源（饱和、背景/前景差异等尚为OUR_HYPOTHESIS），并检查fryum的AC正常外观高尾。任何分区/非线性校正都必须新冻结推理时可观测的输入与正常验证协议，不能使用“当前是bright测试条件”这一标签，也不能从本轮测试误报反推类别阈值。本轮不扩参数或矩阵。

复现：produce.py按plan在服务器生成scores01；analyze.py用同一原图fold产生analysis01；audit.py从原始normal scalars和clean scores复算；expert_response.py验证专家分解。所有脚本位于scripts/brightness_probe；完整结果入口为本页，实时状态只见TASKPLAN。
