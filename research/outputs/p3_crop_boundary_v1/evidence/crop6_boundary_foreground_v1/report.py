from pathlib import Path
import csv,json
import numpy as np
R=Path(__file__).resolve().parent
lines=[]
def p(s=''):lines.append(s)
def table(h,rows):
 p();p('| '+' | '.join(h)+' |');p('| '+' | '.join(['---']*len(h))+' |')
 for row in rows:p('| '+' | '.join(map(str,row))+' |')
 p()
conds=['clean','dim_070','bright_130','shift_12_m8'];names=['原图','变暗','变亮','位移']
def mean(rows,cond,arm,key):return np.mean([float(r[key]) for r in rows if r['condition']==cond and r['arm']==arm and r[key]!=''])
p('# 边界响应接管与正常前景定位：CPU 小规模验证')
p();p('2026-10-23 · OUR_EXPERIMENT / VERIFIED · 完成，本地保留，无GPU、无encoder forward、无commit/push。')
p();p('**两类位移误报都明显下降，但伴随召回损失；边界没有被直接清零，边缘定位仍出现损伤。** capsules的图像检测有值得保留的正向信号；chewinggum前景定位通过几何预检，但当前边界接管的检测收益接近直接whole，不能称联合升级。旧开发集上的后验方法探索，不是独立确认。')
p();p('## 固定方案与正常样本边界')
p();p('capsules：离画布边缘≤14px由whole接管，14–28px平滑过渡，≥28px维持原HiFusion。四边对称，宽度取固定patch尺度，未按测试结果扫参。chewinggum：先正常样本前景定位，再在估计物体边界两侧采用同样14/28px接管；定位拒绝时整图回退whole。前景mask仅确定位置与接管权重，不作为缺陷排除mask，填洞也不删除暗缺陷。')
p();p('统一公式为 `M_new=(1−0.5g)·W/IQR_W +0.5g·H/IQR_H`，g∈[0,1]。所以新地图处处≥0.5·W/IQR_W，接管区域为完整whole响应，**没有把边缘置零**。这只是相对于已有whole响应的保留性质，不能保证真实缺陷一定被whole识别；原有foreground支持也未被重新设计。')
p();p('两类均使用既有sealed W/H热图，三个seed及全部四条件。融合尺度沿用原normal-fit；新image top/max标准化只用各自50 normal-fit，阈值只用50 clean normal-threshold的rank49、strict >，固定用于全部条件。像素诊断阈值独立使用50正常图地图最大值的rank49，不能与image标准化阈值混用。没有用测试正常/异常标签选择阈值或宽度。')
p();p('capsules方法与前景定位规则各自在真实新计算前封存；chewinggum前景通过后，追加冻结了“前景边界whole接管”的CPU热图消融，才读取该候选真实指标。这一消融不等于重新移动crop再编码；输入对齐后的检测效果仍NOT_RUN。')
p();p('## 真实检测结果：三seed均值')
p();p('每格是“召回率 / 误报率（%）”；新方案各自重新进行上述正常校准，不借测试标签匹配误报率。')
for cls in ['capsules','chewinggum']:
 rows=list(csv.DictReader((R/'map_results'/f'{cls}_metrics.csv').open()));p('### '+cls)
 table(['条件','原HiFusion','新边界接管','whole同读出'],[[n]+[f"{mean(rows,c,a,'recall')*100:.2f} / {mean(rows,c,a,'fpr')*100:.2f}" for a in ['HiFusion','BoundaryWhole','W_same_readout']] for c,n in zip(conds,names)])
p('capsules位移：FPR **16.67→3.33%**，Recall **87.33→83.67%**，AUROC **95.09→98.61%**。相对whole同读出的81.67%召回/5.00%FPR，新方案仍多2.00pp召回且少1.67pp误报。相对AD_P原位移Recall77.33%，原HiFusion的+10.00pp增益剩+6.33pp，约保留63.3%；这个比例是宏平均增益之比。三seed新召回92/91/68%，FPR5/3.33/1.67%，不能说参考seed问题已解决。')
p();p('capsules位移跨三个seed：移除24次FP、无新增FP，同时丢失14次TP、救回3次TP。正常测试图只有60张，三个seed重复，不能将180次判断当180张独立正常图。原图召回轻降0.33pp，变暗+0.67pp，变亮召回不变但多1次FP；不是所有条件严格支配旧方案。')
p();p('chewinggum位移：FPR **64.67→12.00%**，Recall **99.33→95.67%**，AUROC **98.06→97.78%**。whole本身是Recall95.33%/FPR9.33%，所以接管方案只多0.33pp召回，却多2.67pp误报；不能仅与失控的原HiFusion比较就称优于强基线。原图召回96→95%，变亮93.33→91%，仍有代价。')
p();p('chewinggum的clean正常25图拟合的对比度拒绝规则在变暗条件对150/150张测试图都触发whole回退；clean/变亮/位移测试图没有触发。该事实说明前景几何稳定不代表当前质量阈值具有光照鲁棒性。回退后因新读出normal校准仍不同，指标不必与原W完全相同。未根据这些测试结果放宽拒绝阈值。')
p();p('## 边缘缺陷是否被牺牲')
p();p('**不能只凭“没有清零”宣称保护成功。** 本轮额外读取sealed GT，只用于冻结后的评价：capsules边缘图定义为异常GT与画布外28px相交；chewinggum为GT与该图估计前景边界接管区域相交，后者是算法定义的邻域，不是人工物体边界标注。')
table(['位移，三个seed平均','原HiFusion','新边界接管'],[
['capsules边缘图的image召回（8张）','87.50%','91.67%'],
['capsules边缘GT像素召回','8.14%','5.39%'],
['capsules边缘GT区域any-hit','33.33%','29.17%'],
['chewinggum边界邻域图image召回（76张）','99.12%','94.30%'],
['chewinggum边界邻域GT像素召回','82.95%','76.63%'],
['chewinggum边界邻域GT any-hit','93.86%','89.04%']])
p('any-hit指该图指定GT区域至少一个像素过正常校准阈值，不是连通组件召回。像素Recall按每seed该区域的GT像素总数加权后再跨seed平均；不是PixelAP/AUPRO。本轮未重跑完整PixelAP/AUPRO，不能由这里概括全部定位性能。')
p();p('明确失败例：capsules `Anomaly/062.JPG`、seed17、shift，图像判断新旧都为异常，但边缘GT从至少一个像素命中变为零命中。这是在保留whole响应的情况下发生的真实局部损失。没有删除它，也没有为救这个测试案例再调宽度。')
p();p('chewinggum变暗时因全图回退，代码中的接管邻域变为整图，相关“edge”列覆盖所有100张异常图，不能把它与其他条件76张物体边界邻域队列当作同一个边缘子集。报告主边缘表因此只比较同一位移条件的同一队列。')
p();p('## chewinggum正常前景定位本身：几何预检通过')
p();p('固定规则：448灰度Gaussian sigma2，每图Otsu分割，保留最大亮色8连通区域并填洞，提取质心和包围框。只用已有50 normal-fit图，按ID排序前25张拟合面积/对比度范围，后25张内部验证；没有读取异常标签或原normal-threshold50来改规则。拒绝：前景触画布2px外缘、面积超出0.8×fit最小至1.2×fit最大、对比度低于0.8×fit最小。每类三个K4正常reference只确定中心坐标基准。')
p();p('验证25图×8非零位移：中心相对等变误差 **p95=0.206px，最大0.380px，拒绝率0%**，通过≤1px/≤5%的几何门槛；fit同样通过。含identity共450行。底层只有25张验证原图，各变换相关；这些图也在之前的开发预检中出现过，因此不是新的独立确认集。')
p();p('这是位移前后估计中心增量与已知位移的一致性检查，不是人工前景标注IoU或异常图定位保证。上面的真实热图接管结果进一步说明：中心稳定，并不自动带来检测或定位收益。')
p();p(f'![正常验证前景定位]({R}/chewinggum_localization.png)')
p();p('## 决策与后续边界')
p();p('- capsules：保留为**图像检测的正向诊断**，但当前版本边缘像素覆盖下降，不能作为检测/定位联合升级直接采用。后续若将检测读出与定位地图分开，仍须评价image漏检造成的端到端定位损失，不能仅以“保留旧热图”宣布问题解决。')
p('- chewinggum：保留正常前景定位模块的几何结果；当前前景边界接管不晋级，强whole对照更有竞争力，且边界异常召回下降。真正按前景坐标移动原图crop再编码尚未运行，不能用平移旧热图冒充其效果。')
p('- 不继续在这批已见异常上扫边缘宽度/融合权重，不以观察到边缘损失后直接屏蔽GT区域，也不启动GPU。下一版应先冻结只用正常样本的规则及边缘召回保护门槛，再独立验证。')
p();p('## 复现、成本与完整性')
p();p('capsules热图CPU重算约19.82秒，chewinggum前景定位约13.11秒，前景边界热图重算约77.02秒；传输、哈希、检查另计。热图计算在原私有TAI的CPU runtime执行，结果已取回本地；未导入模型、未使用GPU。第一次capsules启动在导入sklearn时失败，尚未生成新指标，改用等价的秩和AUROC公式后执行；随后由本地sklearn逐cell复核。')
p();p('已核验6个rawmaps源哈希和GT包哈希；旧HiFusion/W的分数逐条重放一致。独立CPU审计共**7,728项检查通过**，包括sklearn AUROC、阈值决策、Recall/FPR与原分数重放；新像素计数尚未由第二套完整地图实现独立重跑。所有输出为旧开发集诊断。')
p();p('- [capsules执行方案](map_results/capsules_plan.json)、[capsules逐cell](map_results/capsules_metrics.csv)、[capsules正常校准参数](map_results/capsules_parameters.json)。')
p('- [前景定位方案](chewinggum_plan.json)、[正常fit/validation逐图](chewinggum_localization.csv)、[几何回执](chewinggum_receipt.json)。')
p('- [chewinggum热图方案](map_results/chewinggum_plan.json)、[逐cell指标](map_results/chewinggum_metrics.csv)、[定位拒绝记录](map_results/chewinggum_gate_log.json)。')
p('- [全部决策改变及边缘命中损失](decision_changes.csv)、[独立审计](audit_receipt.json)；map_results中同时保存全部逐图新旧分数。')
p('- 脚本：[capsules](capsules.py)、[前景定位](chewinggum.py)、[chewinggum热图接管](chewinggum_maps.py)、[独立审计](audit.py)。前景图片已视觉检查。')
(R/'README.md').write_text('\n'.join(lines)+'\n')
