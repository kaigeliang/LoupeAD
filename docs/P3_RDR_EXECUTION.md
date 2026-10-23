# D048 RDR执行细化（冻结前）

用户2026-10-23授权GPU、正常检查后完整八臂六类三seed，达标再S2/S3。设计D047原样保留，新输出course_p3_rdr_v1，旧冻结结果不改。

H用PIL RGB bilinear原图直接672；L逐值沿用D043的448 canonical、扰动/旋转后OpenCV linear到672。H的光度在672 uint8上乘倍率/rint/clip，平移18/−12，镜像边界；H参考先原图到672再同函数旋转。与L物理几何一致，但重采样、量化与旋转不交换，其差属于本次视图干预，不能全部归于原始缺陷细节。用angle0正常输入重放确认L特征，记录H/L RGB差异；全部低特征核hash。

共同使用L的48×48 PCA keep，不以H重新mask。K4每来源8旋转、每旋转2304token，bank顺序source/rotation/token；NN按索引顺序首个最大cosine，固定shuffle seed由类别和seed派生，同source内置换全部rotation/token。float32 normalize、TF32关闭，NN分块128。

R6/R7正常中心为每张fit图在每source有效token的median，再对图median取median；不足10张正常fit图命中则类别全局图median。R5无source中心。每臂的top1%只在有效token上取floor(0.01*n)，至少1。50fit图scalar IQR用于尺度；IQR≤1e−6 max(1,maxabs)则该分支不可用，退回base并记录。负中心化值保留，未mask token不进入image top。map先在48grid标准化，背景填min(0,有效最小值)，再统一448/sigma4；base map用50fit map-max的median/IQR标准化，与detail map逐像素max。image使用AD-P scalar与detail top分别尺度化后的max。因此地图与image读出分别解释，定位必须另评估。

R2严格沿旧A的448/H两scale正常top1尺度与等权grid融合，使用旧A的448 fit。R0/R1分数和地图重放旧AD-P/A。所有臂clean50threshold rank49固定用于扰动。真实GT仅在全部分数和map fits封存后评价。

CPU评价复用已验证指标算法的新版本文件，保存旧源码SHA及新入口SHA；576行、2000次同步跨seed图像bootstrap。R6唯一主候选，R2/R3/R4/R7机制控制。新分支失败或IQR退化不调参续搜。GPU单进程allocator24%、4CPU线程、nice10，不终止其他进程。

正常检查含K4 leave-one-original-reference-out（排除全部旋转）、12份L新鲜前向重放及H/L像素差异、固定正常光度响应诊断；不以真实异常结果决定参数。部署成本另做同负载fresh R0/R1/R6测量，不能只计缓存评分。normal fit与threshold所有图等预算，source拟合属于额外统计处理而非额外样本。
