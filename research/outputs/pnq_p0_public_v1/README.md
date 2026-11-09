# PNQ-P0：公开数据资格审核

本轮实现用户要求的《分析3201实验方案》最新结论：public / medium / research，先做数据资格，不提前写完整 PNQ 模型或启动 GPU。当前状态只维护于 [TASKPLAN](../../../TASKPLAN.md)。

## 方案分析与修正

最终候选是 PNQ-AD（配对正常特征差分二阶矩 → nuisance quotient → observability），此前 RCT/SpecNAD 不作为本轮主线。最新回复末尾明确要求先 PNQ-P0。数据不合格就停止真实配对实验，不用合成增强替代真实证据。

官方原论文 [IJCV 2026，§§3.2–3.4](https://doi.org/10.1007/s11263-026-02743-0) 的定向阅读支持：训练/验证为常规照明正常图；公开测试含多照明与标签；private/mixed 共享场景；改变照明时固定其他采集条件。**这些采集说明不建立文件级配对身份。** 用公开测试正常对象拟合后，该对象及全部照明副本必须登记 development，不能继续用于独立评价。未知 private 标签不能当作正常。阅读范围限上述章节及附录 A，未做全文文献排重。

历史 [Fisher 等价反证](../defect_observability_v1/README.md) 和 [普通正常子空间负结果](../course_p3_subspace_v1/README.md) 保持原结论。经验配对假设与旧 Fisher 准则不同；普通 PCA/投影本身不作为新颖性。PNQ 的有效性和原创性均未建立。

聊天中的 Layer 5/11、448/672、K4、seeds17/29/43 保留为待冻结研究候选，尚未核对现有基线的完整 feature identity。最新版[课程要求](../../../docs/COURSE_REQUIREMENTS.md)采用 seeds0/1/2 与 demo20 校准；不得冒充同协议。12月11日仅来自旧计划，未核 LMS。B5 如果只删除 observability 输出而不改变 score，检测成绩按定义不变，应比较风险/覆盖分析，不能制造“精度消融”。

## 已实现的长期工具

```bash
python -m pip install Pillow
python scripts/research/audit_pnq_public.py \
  --root /path/to/mvtec_ad_2 --out /path/to/new-p0-output
# 得到文件级官方身份映射和几何审查证据后：
python scripts/research/audit_pnq_public.py \
  --root /path/to/mvtec_ad_2 --evidence /path/to/evidence.json \
  --out /path/to/new-p0-reviewed-input
python -m unittest discover -s tests -p test_pnq_public_audit.py -v
```

根目录下须直接包含 can/fabric/sheet_metal。工具输出 `data_audit.json`、`paired_manifest.csv`、`pair_candidates.json`。无数据退出2；已有输出拒绝覆盖。只对 train/validation 和显式有来源、哈希绑定的 public normal 解码，不读 mask pixels，不做 encoder forward。对其他图像仅清点路径/文件哈希。未知文件名不生成 scene/object/light ID。所有配对即使字段齐备也仅为待独立来源/几何审核候选；工具本身从不宣告 Gate1 通过。

`--evidence` 是 JSON 对象列表，每条必须含 `image_path`（相对根目录）、`image_sha256`、`scene_id`、`object_id`、`view_id`、`lighting_id`、`identity_source`、`normal_source`、`lighting_source`、`geometry_source`、`registration_status`、`normal_or_anomaly`、`role`。来源须指向可重查的官方映射具体位置或带身份的审查记录，不能填相似度猜测；`registration_status=VERIFIED`只是待审输入声明。role 为 unassigned/reference/nuisance_fit/calibration/evaluation。不确定物理 object ID 时保留空值，不伪造；该组不晋级。身份与引用真实性由独立审核确认，不以非空字符串替代事实。

工具核查同 scene/object 的跨角色泄漏及精确文件/RGB重复；近重复筛查单列 NOT_SCREENED，需取得数据后完成。mask_path仅记录引用。官方版本、许可、archive hash 与获取记录需在真实下载后补充，不从第三方镜像抄为本地事实。缺少三个类别、几何证据、正常标签或独立组数时不能完成 Gate1。

## 后续阶段的具体入口

[protocol_v1.json](protocol_v1.json) 记录 P0 范围与未来 pilot 候选。Gate1 通过前，feature extraction / covariance fit / calibration / B0–B5 / bootstrap / Real-IAD 全部 NOT_RUN。先核验数据版本与实例映射，再做正常图几何/近重复审核；按对象整体分角色，reference 与 fit/cal/eval 分离；50/25/25只为讨论比例，不直接随机拆图。组数与可用正常预算不足时明确 pilot-only。

正式 pilot 还须预登记 rank、lambda、残差协方差来源、normal threshold、非劣界限、匹配/预处理、预算等。B2/B3/B4正常图和forward/calibration预算等价；Track A只可从K参考产生合成代理，Track B披露额外配对正常图。所有预测/阈值先封存再读异常 mask。评价包括 image/pixel、AUPRO0.30、缺陷保留、risk-coverage 和≥2000次对象组级 paired bootstrap。Real-IAD的视角变化单独建模，不与照明混合。

## 本轮真实证据与限制

[data_audit.json](data_audit.json) 仅为指定预期根目录 `data/mvtec_ad_2` 不存在的可得性回执，未执行真实数据集清点；[paired_manifest.csv](paired_manifest.csv)只有表头，**不是合格样本数据**。当前检查未发现副本，不代表所有机器或目录都不存在数据。官方页面多次 timeout/502，未获得可核实下载地址或文件内容；没有提交注册表、绕过权限或下载第三方镜像。

[verification.json](verification.json)记录工程测试与独立复核，不能替代真实数据资格。当前 Gate1 未通过，零模型训练、GPU、mask像素读取与正式评价。取得官方数据和可追溯文件映射是下一步的外部依赖。


## 继续获取官方数据（2026-11-09）

用户已明确授权继续获取官方文件，资格通过后推进后续实验。[本轮获取回执](acquisition_attempt.json)记录浏览器、协议、DNS与服务器探测；姓名/邮箱不写Git，表单尚未提交。旧mydrive直链及share页面均失效；新官网仍不能实际加载。目前没有新域名迁移证据：mvtec.de实测301回mvtec.com/de/，官方索引仍为research-teaching路径。路径变化不等于已经取得新的archive链接。

已读取[固定版本VAND loader](https://github.com/cvpr-vand/vand-2026/blob/25b437d6063894a9b8fc62affc4352d25483b6da/utils/industrial/dataset.py#L77-L109)：good/bad目录支持标签规则，private标签未知；该代码没有scene/object/light映射，不能据其自动证明配对。good/bad可有同basename，未来候选分组必须保留标签命名空间。独立Agent核对一致，未执行第三方代码或读取图像/GT。

服务器新发现的shared/aiaa3201目录只确认VisA等课程资产，未定位AD2；历史acquisition-state记录AD2准备计划和M²AD元数据，未找到AD2已下载回执。当前Mac约177GiB可用，服务器disk1仅约18GiB，取得完整archive时优先存Mac，不能按旧磁盘快照安排服务器下载。下一依赖仍为可用的官方post-form下载链接或可定位的历史官方副本；Gate1未通过，后续实验不执行。
