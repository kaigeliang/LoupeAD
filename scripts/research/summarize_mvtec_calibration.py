"""Validate archived nominal transitions and summarize the complete CPU replay."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]; out=root/'research/outputs/modern_confirmation_v1'
p=json.loads((out/'mvtec_calibration_result.json').read_text()); prior=json.loads((out/'result.json').read_text())
checks=0
for q,z in zip(p['pairs'],prior['pairs']):
 assert (q['old'],q['new'])==(z['old'],z['new'])
 for c,old in zip(q['classes'],z['by_class']):
  assert c['class_name']==old['class_name']
  for k,v in c['nominal']['regions'].items():
   gate,criterion=k.split('_'); prefix=criterion+'_'+gate
   assert v['gain']==old[prefix+'_01'] and v['loss']==old[prefix+'_10']; checks+=1
rows=[v for c in p['configurations'].values() for v in c.values()]
spatial=sum(any(z['head_alarms']==r['normal_costs'][0]['head_alarms'] and z['positive_pixels']>r['normal_costs'][0]['positive_pixels'] for z in r['normal_costs'][1:]) for r in rows)
receipt=dict(status='VERIFIED',nominal_class_criterion_pairs=checks,maps_verified=p['maps_verified'],class_configurations=len(rows),same_head_alarm_higher_spatial_cost_class_configs=spatial,new_forwards=0,training_steps=0,verdict='NO_NEW_DESIGN_LAW_ESTABLISHED',sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [out/'mvtec_calibration_protocol.json',out/'mvtec_calibration_result.json',out/'mvtec_calibration_launch.json',root/'scripts/research/replay_mvtec_calibration.py']})
(out/'mvtec_calibration_verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
lines=['# MVTec校准敏感性与空间误报复核','', '结论：未建立超出已有校准知识的新设计规律。保留为分析证据，不据此继续宣称CVPR级设计贡献。', '', '2026-11-02；26配置、15类、22成对比较；52,650张缓存地图完整校验；1,320个类/判据成对名义转移与旧结果一致。CPU回放232秒，零新训练、零新推理。', '', '每类固定20张正常校准图，名义阈值为最大值；每次在同一对配置中删去同一张正常图，用19张重新取最大值。下表范围只允许整个数据集一次删除一张校准图；不是同时删除各类一张的范围，不是置信区间，也不是总体误报率保证。地图、参考库和模型均不变。GT仅用于事后计数，不选择部署阈值。', '', '| 旧配置 → 新配置 | Half净变化 | 单次删除范围 | 名义损失/所有删除下仍损失 | 类别净变化变号数 |','|---|---:|---:|---:|---:|']
for q in p['pairs']:
 a=q['aggregate']['always_half']; lines.append(f"| {q['old']} → {q['new']} | {a['nominal']['net']:+d} | [{a['single_omission_min']:+d}, {a['single_omission_max']:+d}] | {a['nominal']['loss']}/{a['persistent_loss']} | {len(a['class_sign_reversals'])} |")
lines += ['', 'Half为原始GT八连通区域严格超过50%像素命中；上表为always-output。完整JSON同时保留any-hit、图像门控、逐类20次删除及正常成本。区域在seed/配置间重复，不能把这些计数当独立样本。', '', '## 支持与反证', '', '- 主对照K1→4的充分覆盖净增192/331/273，在所有单次删除下仍为正；46次名义区域损失中24次在所有删除下仍损失。45个类/seed单元中9个净变化可以变号。总体改善稳健，不代表每个局部结论稳健。', '- 18个相邻扩库对照中，17个充分覆盖净增在单次删除下仍为正；native seed43 K4→8从+11可变到−6（门控+10到−7）。这限制了旧文“18组都改善”的适用范围，不能再推广到校准扰动后。', '- CLIP充分覆盖退步在删除下仍负：−40，范围[−53,−23]；any-hit的+12范围却为[−3,+27]。因此某些损失稳健，但正负判据反转本身也依赖校准。', '', '## 正常空间代价', '', f'- 全部390个类/配置中，{spatial}个存在一次删除，使正常图像报警数不变但正像素增加。这里的分母是重复配置，不是独立类别或独立实验。', '- 例：native seed43 K4→8，删除hazelnut正常218，类内Half净变化−3→−20，使全局+11→−6。K4正常正像素91→158、K8为42→62；两边图像报警始终0/40，门控后正常正像素也始终为0。空间代价取决于实际是否输出未门控地图，不能把隐藏地图误报当已发送报警。', '- 也存在不同模式：common seed17 metal_nut删除057，类内Half净变化−7→+21；旧配置正常正像素0→100，新配置仍0，图像报警均0/22。因此不能将所有“恢复”都解释成新配置空间误报增加；必须成对审查两边。', '', '## 与MPDD及先例的关系', '', 'MVTec是已暴露缓存的事后复核，且增强/前景设置与MPDD受控无增强版本不同；不是新增独立确认。两数据集支持“总体收益与个例校准敏感性可以并存”，不支持所有损失都由校准解释。MPDD预设风险信号失败的NO_ADDED_PREDICTIVE_VALUE_ESTABLISHED保持不变。', '', 'Bates等的校准条件误报率分析已解释小正常集的随机波动；Deng的工业异常分析已区分报警、空间重叠和校准置信度；AUPIMO已使用正常像素FPR。我们的成对区域身份审查更具体，但未证明现有方法无法表达、未提出经验证的无GT风险预测器或等误报预算下更优的更新策略。因此“分开报告图像与空间代价、检查校准影响”是有依据的工程建议，尚不是新设计原理。直接先例及阅读边界见report/PRIOR_ART.md。', '', '本轮结案：完成缓存复核与查新；关闭把校准敏感性本身包装成新颖CVPR主贡献的路线。保留论文的诚实分析叙事，不自动追加新训练、推理或候选搜索。']
(out/'MVTEC_CALIBRATION_AUDIT.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(receipt,indent=2))
