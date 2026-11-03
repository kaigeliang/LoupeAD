# 产品像素敏感性补检（AB-004）

状态：原数值资格STOP（2/8方向），检测主评测未运行。保留[原协议](protocol.json)与原失败日志；[一次L2数值资格修订](protocol_l2.json)已独立预审，候选/阈值未变，累计操作1264≤1280。

前轮共享正常组合残差仍把正常背景点当成异常，并未超过简单双层的GT支持救回数。正常罕见外观不等于任务缺陷；单靠外部背景过滤又无法覆盖物内正常凹槽等热点。新假说：响应对产品像素的敏感性比响应token所在位置提供额外信息。

候选固定原rawdual前2热点，以raw-RGB输入梯度L1质量在K4 RGB估计产品支持内的比例加权；官方报警保留。它改变所用证据（像素扰动敏感性），不是再重组正常特征距离。梯度不是物理因果，前景估计不是语义真值，物内正常热点仍可能保留。

强对照包括同一支持的full/top2位置加权、错位同面积支持、梯度总幅度、原rawdual及同阈值过滤。cal20只定阈值、不拟合支持；资格检查使用四张固定正常query。全部128 query为历史已暴露开发集；3seed不是独立图像。不声称全球原创或独立确认。

先四张正常query检验可微特征/分数复现及双步长有限差分。数学资格通过才执行全504record；保存原梯度和支持、全部正常FP、GT支持/非GT救回及丢失。硬门要求不新增正常FP，且GT支持超过原rawdual与强控制；失败不调参。

[梯度归因原始论文作者摘要](https://proceedings.mlr.press/v70/sundararajan17a.html)与[FB-CLIP作者摘要](https://openaccess.thecvf.com/content/CVPR2026/html/Hu_FB-CLIP_Fine-Grained_Zero-Shot_Anomaly_Detection_with_Foreground-Background_Disentanglement_CVPR_2026_paper.html)仅用于先例边界，不宣称全文复现。旧四角donor/paired-response不含输入梯度；旧foreground/Otsu方法保留作为简单对照而非新颖性。
