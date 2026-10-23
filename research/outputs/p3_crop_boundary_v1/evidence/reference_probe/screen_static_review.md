# Screen v1 独立静态审查

2026-10-23。只读审查 `screen_v1/screen.py`、`protocol.json` 和历史冻结代码；没有读取新候选结果、测试标签或 GT；没有修改被审代码。

审查脚本 SHA256：`53bfcd20e269a61cb92561a01efaebe1e0f2f4dd7fec80d7a8173445723d523c`。

## 判定

**PASS_STATIC_NO_BLOCKING_IMPLEMENTATION_FINDING**。此结论是代码和协议结构审查，不等同实际运行完成、数值复算或新方法有效。

- R2：`d[:,:,4]` 固定 identity state，只沿四个原始参考来源轴取最小两个距离。原始 source 维度由冻结 RHPM `banks_for/distances` 定义；单来源的八旋转属于同一组。先前 normal probe 已核对 seed17 六类的原图来源、bank block 以及 CPU cosine parity，最大误差1.0133e-6；不把该小样本核验说成所有缓存数值已复算。
- Q：使用真实缓存 `keep`，不是 `C0>0` 推断；有效前景不足64时明确 `b=0`；其余减去最低 floor(n/2) 前景分数均值，float64计算后转float32，不clip，背景固定0。
- normal fit / calibration：以冻结 `normal_groups` 身份分别提取50/50，集合互斥且与test身份分离；fit只用clean正常，所有扰动使用同一clean正常阈值。
- P：native32网格最高10项均值作为global，固定cv2线性448+sigma4 Gaussian的max作为local；各自正常fit median/IQR带同规格floor，随后max(zglobal,zlocal)。符合历史AD-P读出结构。
- 阈值：50个独立threshold正常图sorted index48，strict greater。旧AD/AD-P分数沿用且阈值精确重放。
- 对照：同时保留真实历史AD/AD-P与C0重建读出；记录重render造成的数值及决策差异，不覆写旧基线。
- 数据边界：脚本读取旧score role与raw缓存，不读取真实标签/GT。将新score/hash/receipt封存后再评价。

## 解释与协议注意

1. Q只在固定前景支持集上消除公共加性偏移，弥漫缺陷也会被消除。前景减常量但背景保持0会改变前景/背景排序及平滑边界，不得声称完整定位排序不变或恢复了空间细节。
2. R2当前没有普通pooled top2匹配控制。可做可行性筛选，不能归因于“不同来源”特有机制，更不能声称新颖性已确立。
3. promotion的“primary localization nondecreasing”未指明指标与geometry。已建议主负责人在阅读新labels前书面固定具体指标，如common448 Pixel AP和AUPRO@.05是否均非降；不能看完结果后挑一种定位指标。
4. 当source顺序对应关系保持、同一来源的所有视图仍在其列内时，R2对四来源列的置换不变。整体min parity本身不足以证明分组正确，故必须保留冻结代码来源和先前来源映射探针证据。

未运行被审代码；toy test由执行agent负责。未修改仓库tracked文件、DPM或远端源缓存；未push。

## 独立评价器补充审查

评价器 `screen_v1/evaluate_local.py` SHA256 `c85f7ec5c383cd92dc5080f201b24d7a5d1a3bad606bfc26721c100c6c9d4646` 与评价计划所冻结值匹配。结论 **PASS_STATIC_NO_BLOCKING_IMPLEMENTATION_FINDING**；未读取新结果或标签内容、未运行评价器。

- `HERE.parents[3]` 实际解析为 `/Users/kaigeliang/course/y3/cv/project/aiaa3201-ref-small-defects`，路径正确。
- image阈值只取normal_threshold身份50图，条件不重复：score阶段已断言calibration全为clean；本阶段再次核对阈值等于冻结parameters。
- image macro对每class×seed均权，all4再对条件均权；clean pixel macro对class×seed均权。各指标的比较单位一致，不使用总体样本数较大的类获得额外权重。
- bootstrap将每个原始image在三个seed/条件的paired决策差先平均，再在class/label内对image重采样，正确保留同图重复结构；固定六类等权，CI条件于此开发集及冻结阈值，不涵盖normal校准抽样、class总体随机性或选方法偏差。
- 像素阈值用候选native map-max的normal_threshold第49位；不会将P标准化单位直接套到原始像素分数。
- nearest14x14图的像素AP/AUROC聚合同分数组且按196像素计数；PRO按GT组件面积倒数加权，AUPRO@.05做截断线性积分。相同geometry下比较C0/R2/Q。
- promotion已明确 Pixel AP 与 AUPRO@.05 均非降vsC0，解决上节协议歧义；该geometry是定位诊断，不是原native RGB或历史bilinear+Gaussian定位结果。
- 当前label manifest文件SHA与既有mask receipt来源SHA匹配（只计算文件hash，没有解析labels）。动态读取的旧 `exact_pixel_metrics` 所在源码SHA：`842d601b9b08901c81f2fa4ef24513f99388f32294bf65b6713c93f9e22f0aff`。

建议最终审计回执补记外部metric源码与manifest哈希，避免只冻结评价脚本而遗漏动态依赖。已通知主负责人；无需改变方法参数或门槛。
