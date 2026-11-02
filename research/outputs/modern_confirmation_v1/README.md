# 现代检测器对照与独立确认 v1

状态：**MODERN_MATRIX_COMPLETE_VERIFIED / INDEPENDENT_CONFIRMATION_BLOCKED_DATA_ACCESS**。协议冻结commit `c6062ae`，随后实际执行22组完整配对；零新模型forward、零训练。没有用缺少独立数据的事实把旧数据重标为holdout。

## 冻结与复现

- [协议](protocol.json)：主检验AD common448 K1→4、3seed；次检验common/native各3seed的全部相邻K对，共18组，加AC common448→native518。全部15类、1725原图、1888原区域；保存阈值，any-hit/严格>50%，always/gated；零与反向符号区分。
- [启动回执](launch.json)绑定实际执行源码与协议hash；[完整结果](result.json)含390类配置detail来源哈希、22组×15类指标和正常/异常/区域四状态。
- 执行：`python3 scripts/research/audit_modern_confirmation.py`，需要只读kliang-server；不导入模型、不拟合阈值、不修改旧实验文件。

## 主检验和反证

AD K1→4的seed17/29/43在always-output下，any-hit净+183/+351/+275，>50%净+192/+331/+273；全部18组相邻K次检验的两项净变化也为正，gated同样为正。不能把模板对照的符号反转推广为现代检索器的普遍现象。主检验仍有any-hit损失33/21/20、>50%损失17/15/14，但均被新增成功超过；正常FP净增加4/5/17，不能称免费收益。

AC几何对照always-output any-hit净+12、>50%净−40；gated净−16/−47。AUROC91.29→91.55、PixelAP34.18→34.54、PRO.05 62.55→63.15，FPR4.077→1.006、recall67.13→65.68（百分制）。normal新FP0/消除12，异常新报警50/丢失80。地图、几何与独立校准阈值一同变化，非等实测FPR；不能把它叫作单独分辨率的因果作用。

以上MVTec数据早已评价；本轮只是在计算新配对区域结果前冻结分析，不构成新独立样本。AD参考增长与AC几何变化也不是同一种干预。

## 独立确认：已冻结，未运行

按[MPDD作者仓库](https://github.com/stepanje/MPDD)指定全官方队列，预定AD common448 agnostic K1→4、seeds0/1/2、前20正常校准、剩余正常哈希排序嵌套参考；不训练，最多3000query/100reference forward、60 GPU分钟。必须先获得可核验原件、冻结hash manifest、查train/test重复与项目暴露，预测封存前不读test masks。

[数据访问回执](data_access.json)：作者SharePoint链接在Mac两种正常请求和kliang-server均403；范围明确的服务器副本搜索无合格MPDD命中。未完成内容/暴露资格，未运行正常smoke或正式推理。GPU资源只读检查有余量，不是算力不足；未终止或干预其他用户510MiB驻留进程。访问失败不是检测负结果。

下一项具体依赖：全量合法MPDD官方原件（train、test/validation和像素mask）或可访问的作者下载链接。取得后沿用冻结协议完成资格、正常smoke和有界推理；不得根据已知现代矩阵结果换数据集或调标准。

## 写作

现代支持与反证均进入[英文研究稿](../../../report/analysis.tex)的现代对照节，完整22行矩阵入附录。独立确认未完成写入正文。当前支持“操作依赖的异质性”，不支持“现代检测器普遍符号反转”或“独立确认已通过”。
