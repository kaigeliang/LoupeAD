"""Package the frozen-record visual review; does not run a model or tune parameters."""
import collections
import hashlib
import html
import json
import statistics
from pathlib import Path

P = Path(__file__).parent
cases = json.loads((P / 'cases.json').read_text())
render = json.loads((P / 'render_receipt.json').read_text())
notes = [
    '亮度较高；细竖纹蜡面对应较平滑蜡面，边缘与烛芯相对位置略异。主要是中心通过、周围失败。',
    '平移后仍大致找到蜡面或同向圆边，但边缘距中心的位置不同；正常竖纹附近也被拒绝。',
    '多数位置通过。中心最差例的周围已通过，两边都是正常蜡面，烛芯与圆边相对位置略异。',
    '上缘和右缘大方向相符，亮度和轮廓偏移明显；有一个参照中心通过、另一个失败的例子。',
    '上下文参照为同类蜡面，但圆边和烛芯位置不完全对应；周围通过仍可能中心失败。',
    '多为右缘与蜡面，参照方向基本匹配；亮度和边界位置有差异，中心也有拒绝。',
    '中心最差例的两个参照距离约0.028和0.679，一个很近、一个越界；同时周围也失败。',
    '原始亮度下仍拒绝正常蜡面细纹和圆边；不能把这个原图的问题完全归因于亮度增强。',
    '与原图类似区域，变暗后和正常参照有亮度差；以周围拒绝为主。',
    '右下蜡烛上缘及侧缘多被拒绝；参照圆边大方向相符，但亮度和精确位置不同。',
    '原图的上缘和边外细小亮部附近出现中心拒绝；需区分细纹/边界差异与特征的非局部影响。',
    '变暗版本仍有周围通过、中心拒绝的圆边位置；所选最差中心的两个参照均失败。',
    '同向右圆边的周围可通过，中心却均失败；另有正常背景加圆边，中心通过而周围约2.5倍门槛。',
    '增亮后蜡面趋于饱和；上缘位置主要周围失败，也有两个参照中心意见不一致。',
    '原图也有周围相符、中心失败；正常蜡面细竖纹与参照纹理/烛芯位置不同。',
    '变暗后仍有与原图相似的上缘周围拒绝及蜡面中心拒绝；非单纯增亮问题。',
    '平移后的上缘周围明显拒绝；中心最差例为同向斜圆边，一个参照通过、另一个失败。',
    '圆边外背景主要周围拒绝；正常蜡面中心可因两个参照中一个距离大而失败。',
    '增亮后许多蜡面仍通过，左侧背景/圆边周围拒绝；不能把所有亮度差都视作必然失败。',
    '原图左侧背景/圆边的中心非常接近参照，但周围越界；另有周围很近而中心失败的蜡面。',
    '变暗后左侧边外背景仍周围失败；多数被选参照的区域类型正确，边界和光照不同。',
    '平移后边外背景最差周围距离约3.43倍门槛；参照圆边相对位置不够一致，右缘也有中心失败。',
    '原图左缘蜡面中心通过而周围拒绝；右缘存在周围通过但中心均失败，边界位置略异。',
    '变暗后重复原图的左右圆边问题；所选右缘中心失败例两个参照均越界。',
    '平移后左缘与右缘仍是主要失败位置；同类结构匹配存在，但精确位置和中心特征一致性不足。',
]
assert len(notes) == len(cases) == 25
totals = collections.Counter()
donor_counts = collections.Counter()
observations = []
annotated = []
for q, stat, note in zip(cases, render['case_statistics'], notes):
    assert q['case_id'] == stat['case_id']
    totals.update(stat['counts'])
    t = q['thresholds']['ContextNormal']
    lookup = {tuple(r['cell']): r for r in q['matches']['ContextNormal']}
    for r in lookup.values():
        assert len(r['donors']) == 2
        for d in r['donors']:
            assert [d['tile'], d['row'], d['col']] == [d['center_tile'], d['center_row'], d['center_col']]
        pc = [d['d_ctx'] <= t['t_ctx'] for d in r['donors']]
        pr = [d['d_ctr'] <= t['t_ctr'] for d in r['donors']]
        donor_counts['context_' + str(sum(pc))] += 1
        donor_counts['center_' + str(sum(pr))] += 1
        donor_counts['joint_' + str(sum(a and b for a, b in zip(pc, pr)))] += 1
    for o in q['observations']:
        rs = [lookup[tuple(c)] for c in o['cells']]
        observations.append(dict(case=q['case_id'], seed=o['seed'], cells=len(rs),
                                 supported=sum(r['supported'] for r in rs),
                                 context_failures=sum(r['C'] > t['t_ctx'] for r in rs),
                                 center_failures=sum(r['R'] > t['t_ctr'] for r in rs)))
    annotated.append(dict(case_id=q['case_id'], image=q['image_id'], condition=q['condition'],
                          counts=stat['counts'], visual_note=note,
                          detailed_visually_reviewed_cells=[r['cell'] for r in stat['selected_panels']],
                          detail_sheet=f"sheets/{q['case_id']}.jpg", all_matches_sheet=f"sheets/{q['case_id']}_all.jpg"))
assert totals == {'pass':483, 'context_only':921, 'center_only':131, 'both':211}
assert len(observations) == 48 and all(o['context_failures'] and o['center_failures'] for o in observations)
photometric_pairs = []
for base in cases:
    if base['condition'] != 'clean':
        continue
    a = {tuple(r['cell']): r for r in base['matches']['ContextNormal']}
    for q in cases:
        if q['image_id'] != base['image_id'] or q['condition'] not in ('bright_130', 'dim_070'):
            continue
        b = {tuple(r['cell']): r for r in q['matches']['ContextNormal']}
        keys = sorted(a.keys() & b.keys())
        photometric_pairs.append(dict(image=q['image_id'], variant=q['condition'], common_cells=len(keys),
                                      clean_pass=sum(a[k]['supported'] for k in keys),
                                      variant_pass=sum(b[k]['supported'] for k in keys),
                                      median_context_delta=statistics.median(b[k]['C']-a[k]['C'] for k in keys),
                                      median_center_delta=statistics.median(b[k]['R']-a[k]['R'] for k in keys)))
(P/'rule_diagnostics.json').write_text(json.dumps(dict(donor_pass_counts=dict(donor_counts), observations=observations,
    fixed_cell_photometric_pairs=photometric_pairs,
    scope='Read-only original-threshold statistics; shared-cell selection is post-hoc and FP-conditioned. No new predictions or tuning.'),indent=2)+'\n')
receipt = dict(
    status='POST_HOC_VISUAL_DIAGNOSIS_COMPLETE', reviewer='Codex visual inspection; not independent human annotation',
    scope='25 eligible false-positive image-condition cases, 12 normal candle originals; not 25 independent images.',
    coverage=dict(cases=25, original_query_images=12, normal_donor_images=50, unique_case_cells=1746,
                  detailed_visually_reviewed_cells=123, additional_thumbnail_sheet_reviewed=['C13'],
                  all_other_cells='Recorded distances/decisions checked and complete galleries exported; not individually visually annotated.'),
    verification=dict(source_rgb_sha256='62/62 PASS', query_transformed_rgb='25/25 PASS', query_H_view_pixels='100/100 PASS',
                      donor_H_view_pixels='200/200 PASS', same_donor_center_coordinates='PASS'),
    totals=dict(totals), donor_pass_counts=dict(donor_counts), observations=observations, cases=annotated,
    conclusions=[
        '最明确的数量瓶颈是正常报警位置的周围相似度支持不足；不是仅靠视觉就能把原因唯一归为检索或骨干。',
        '详细面板多能找到蜡面/同向圆边/背景等相应区域，但精确边缘、纹理、烛芯位置仍有差异。未做完整语义标注，不能给出检索错误率。',
        '131个位置周围通过但中心失败；环形上下文相似不足以保证中心特征可比。中心距离受局部对应、表征及更远上下文等影响，当前材料不能拆清。',
        '规则对每处的两个参照取最差距离，并要求整幅报警的所有49–77处通过；使局部支持不足直接导致零撤警。不是只缺一两个点：支持比例中位23.0%、最高70.4%。',
        '每次报警都同时有周围失败和中心失败；单独去掉任意一项仍不足以全部通过。这是原记录逻辑检查，不是新参数实验。',
        'q95-of-image-q95阈值校准与报警选中区域的全位置通过不是同一统计目标；是否构成主要校准失配仍需独立正常开发集验证。',
        '正常样本只能显示正常变化未得到充分支持，不能证明模型看不出真实缺陷，更不能证明放宽规则不会漏检。',
    ],
    source_hashes={name:hashlib.sha256((P/name).read_bytes()).hexdigest() for name in ['cases.json','input_hashes.json','render_receipt.json','normal_bundle.json','normal_view_hashes.json']},
    no_parameter_changes=True, no_new_model_forward=True, no_training=True,
)
(P/'review_notes.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2)+'\n')
esc = html.escape
parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>ContextNormal：25组误报图像检查</title><style>body{font:16px/1.7 system-ui;max-width:1120px;margin:36px auto;padding:0 24px;color:#17212b}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd3da;padding:8px;text-align:left}img{width:100%;height:auto}details{margin:14px 0;border:1px solid #ccd3da;padding:12px}summary{cursor:pointer}a{color:#135fa0}.note{background:#f0f4f8;padding:16px}</style><h1>ContextNormal：25组误报图像检查</h1>',
         '<p>冻结结果的事后诊断 · 2026-10-25 · 未调参数、未跑新推理、未训练。</p>',
         '<p class="note">25组来自12张正常蜡烛原图。已核对全部1,746处的记录，并逐图查看按固定距离规则选出的123处详细对照（各含两个实际Context参照和两个Center参照）。其余位置提供完整缩略图，但不声称逐点完成视觉标注。这不是独立人工审计，也不是泛化性能评估。</p>',
         '<h2>最明确的结论</h2><p><b>周围区域的正常支持不足，是当前最明显的瓶颈；“两个参照 × 所有位置必须通过”的规则让这些局部失败变成整图零撤警。</b>参照大多在正确的大类区域，但细致对应不稳定；现有正常图不足以判定骨干能否区分真实缺陷。</p>',
         '<table><tr><th>原门槛下的位置状态</th><th>数量</th><th>比例</th></tr>']
for label, key in [('两项都通过','pass'),('中心通过，周围失败','context_only'),('周围通过，中心失败','center_only'),('两项都失败','both')]:
    parts.append(f'<tr><td>{label}</td><td>{totals[key]}</td><td>{totals[key]/1746:.1%}</td></tr>')
parts.append('</table><p>跨seed重复位置已去重；不同图像条件仍分别计数，位置之间并不独立。两参照中心均通过：1,404/1,746（80.4%）。最终同时满足周围和中心的只有483处（27.7%）。有199处仅一个参照同时通过两项，但另有1,064处两个参照均未同时通过；因此不能只归咎于“必须两个”。</p>')
parts.append('<h2>三种解释，证据分别支持到哪里</h2><ul>')
for s in receipt['conclusions']: parts.append('<li>'+esc(s)+'</li>')
parts.append('</ul><h2>具体证据</h2><p>C13：右圆边周围距离0.073/0.090均低于0.09764，中心0.703/0.737均高于0.48622；“周围像”没有保证中心可比。C20：原图左缘背景的中心0.075/0.048均通过，周围0.169/0.178均失败。C07：同一位置一个参照中心0.028、另一个0.679，展示了取最差参照的影响。</p><p>亮度不是唯一解释。对同一原图的共同网格位置比较，0617原图与增亮版共有45处，支持数13→3；0427原图与变暗版共有64处，支持数6→10。影响方向并不一致。这些都是所选误报中的描述性比较，不能推广为全数据规律。</p>')
parts.append('<h2>25组逐图记录</h2><p>蓝框：5×5邻域外框；紫框：中心token。面板展示9×9范围以方便定位，框不代表ViT的完整感受野。距离数字来自原封存记录。</p>')
for q in annotated:
    counts=q['counts']; label=f"{q['case_id']} · {Path(q['image']).name} · {q['condition']}"
    parts.append(f'<details id="{q["case_id"]}"><summary>{esc(label)} — 通过 {counts.get("pass",0)} / {sum(counts.values())}</summary><p>{esc(q["visual_note"])}</p><a href="{q["all_matches_sheet"]}">全部位置与实际两个参照</a><img loading="lazy" src="{q["detail_sheet"]}" alt="{esc(label)}"></details>')
parts.append('<h2>复核边界</h2><p>62张源图文件哈希、25张查询变换后的像素哈希、100个查询H视图和200个参照H视图像素哈希均与冻结导出一致；所选参照中心坐标与周围匹配位置一致。本轮没有重算全库最近邻或特征向量。最值得进一步区分的是“周围匹配是否形成可靠中心对应”与“正常校准是否覆盖报警区域”；当前不修改参数，正式NO_GO结果保持原样。</p><p><a href="review_notes.json">逐图记录与核验摘要 JSON</a> · <a href="rule_diagnostics.json">规则及同位置光照比较</a> · <a href="render_receipt.json">像素核验与面板选择记录</a></p></html>')
(P/'review.html').write_text(''.join(parts))
print(json.dumps({'cases':len(annotated),'totals':dict(totals),'donor_pass_counts':dict(donor_counts),'visually_reviewed_detail_cells':123,'output':str(P/'review.html')},ensure_ascii=False))
