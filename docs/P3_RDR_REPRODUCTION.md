# D048 RDR复现与结果核验

设计见P3_REFERENCE_DETAIL_RESPONSE_PLAN.md，运行细化见P3_RDR_EXECUTION.md。源码、输入、正常阶段和分数分别封存；首次结果在research/outputs/course_p3_rdr_v1，原始H特征和近邻响应在服务器runs/course_p3_rdr_v1。不要删除或覆写已封存版本，不在已评价的测试集上调参续跑。

## 环境与固定执行

服务器kliang-server，根目录`/data/disk1/home/kgliang033/projects/aiaa3201`，Python `/data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python`。单GPU，allocator24%，4CPU线程，nice10，必须检查实时剩余显存并保留其他任务。使用原DINOv2-S/14权重，不下载新模型，不训练。

首次流水线依次执行run_p3_rdr.py的prepare、audit、normal_check、features、score、finalize。run_p3_rdr_pipeline.sh完成此顺序，pipeline_exit.json记录最终阶段和退出码。分数封存以前不得进行真实GT评价。已有文件只在内容hash与源码一致时复用。

run_p3_rdr_post.sh等待预测exit0，随后运行：

1. evaluate_p3_rdr.py --workers 4：72个class/seed/condition工作项，576行；正常阈值固定，像素精度超阈值自动exact。
2. benchmark_p3_rdr.py：交替R0/R1/R6 fresh部署计时，144有效样本/臂+36warmup/臂；冻结分数重放校验。
3. verify_p3_rdr.py：float64 NN/响应spot oracle、source中心、所有新输入/特征/raw hash与旧AF产物。
4. diagnose_p3_rdr.py：clean六类三seed的细节单图定位和对应一致性，90行；仅诊断，不重新拟合。
5. check_p3_rdr_image.py：576×6图像指标独立计算并逐项比对。

post_exit.json分别记录五项退出码。仅预测完成不等于整轮完成。随后render_p3_rdr.py生成七张图，实际查看后才写视觉回执；report_p3_rdr.py汇总结果并应用成本门槛。completion_receipt.json记录最终状态及所有可移植结果hash。

## 结果与预算边界

原960张图已用于开发，三seed共享图像；paired bootstrap同步跨seed抽图，不能当作2880独立图像。每类K4参考+50fit+50threshold，source中心是新增正常统计处理，不是strict-K-only。R0/R1必须与旧AD-P/A的分数及阈值一致。

H直接原图bilinear672，L旧448后cv2linear672；物理视场一致但重采样、旋转、亮度量化不交换，不能声称纯物理高频因果干预。新矩阵只增加H特征5008次前向，S0额外60次，部署测试1080次。真实部署R6需448 base、672 L、672 H三个encoder forward。

S1预设系统与机制门槛通过才可S2新扰动、继而S3预留384正常图。失败后记录NO_GO，不自动扩大source划分、调top比例、阈值或另选一个控制臂改名成功。未来改变方法必须新的输出版本及重新明确协议。

## 检查范围与限制

独立oracle为18个固定query、72个token点，检验float64近邻最优性和响应；float32近似并列时检验保存索引同样最优，不把合理浮点并列当错误。全量raw检查有限性/hash，而非每token独立float64重新匹配。源码核验和哈希证明执行一致性，不证明方法有效或首创。

颜色缺陷子类型不在冻结manifest中，未事后猜标签；小/大缺陷按原始GT面积折算448单位，any-hit单独报告。案例按固定翻转类型及词典序选取，不作为总体效果证据。热图各panel独立1–99%色阶，只能看空间位置，不能跨panel比较颜色强度。

## 本轮实际批量修订

用户在运行中明确授权扩大batch。见[P3_RDR_BATCHING](P3_RDR_BATCHING.md)：144 normal配置的双视图NN逐值一致后，新增batched入口接续已有raw。原143退出与最终恢复exit0分别保留；最终证据不能只检查第一次pipeline退出。数学producer及旧结果不变。
