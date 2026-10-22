"""Report the frozen D039 cached ablation; no fitting, scoring, or GPU launch."""
from pathlib import Path
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.course.evaluate_p3_crossmodel import (
    OUT, BASE, CONFIGS, NEW_ARMS, METRICS, read, sha, csvread, write, verify_inputs)

REPORT_OUTPUTS = ('README.md', 'cost_summary.json')


def check_inputs():
    inputs = verify_inputs()
    evaluation = read(OUT / 'evaluation_receipt.json')
    assert evaluation['input_sha256'] == inputs
    for name, digest in evaluation['output_sha256'].items():
        assert sha(OUT / name) == digest, name
    verification = read(OUT / 'independent_verification.json')
    assert verification['status'] == 'INDEPENDENT_VERIFICATION_PASS'
    inputs.update({str((OUT / n).relative_to(ROOT)):sha(OUT / n)
                   for n in ('evaluation_receipt.json','independent_verification.json','scalar_timing.json')})
    for name in ('efficiency_receipt.json', 'tables/efficiency.csv',
                 'benchmarks/benchmark_ac_common448.json','benchmarks/benchmark_ad_common448.json'):
        inputs[str((BASE / name).relative_to(ROOT))] = sha(BASE / name)
    if (OUT / 'model_inventory.json').exists():
        inputs[str((OUT / 'model_inventory.json').relative_to(ROOT))] = sha(OUT / 'model_inventory.json')
    return inputs, verification


def summarize_cost():
    receipt = read(BASE / 'efficiency_receipt.json')
    for name in ('benchmarks/benchmark_ac_common448.json','benchmarks/benchmark_ad_common448.json'):
        assert sha(BASE/name) == receipt['files'][name]
    wanted = {'ac_common448','ad_common448_k4_s17'}
    rows = [r for r in csvread(BASE/'tables/efficiency.csv') if r['configuration'] in wanted]
    assert len(rows) == 2
    models = {}
    for row in rows:
        cid = row['configuration']
        source = 'benchmarks/benchmark_ac_common448.json' if cid == 'ac_common448' else 'benchmarks/benchmark_ad_common448.json'
        document = read(BASE/source)
        groups = [r for r in document['results'] if r['configuration'] == cid]
        assert len(groups) == 6
        models[cid] = dict(
            original_frozen_efficiency_row=row,
            model_load_seconds=groups[0]['model_load_seconds'],
            source=source, source_sha256=sha(BASE/source),
            per_class=[dict(class_name=g['class_name'], bank_bytes=g['bank_bytes'], bank_items=g['bank_items'],
                            model_load_seconds=g['model_load_seconds'], bank_build_seconds=g['bank_build_seconds'],
                            reference_encoder_seconds=g['reference_encoder_seconds'], summary=g['summary']) for g in groups])
    value = dict(status='CACHED_FUSION_TIMING_PLUS_PRIOR_SINGLE_MODEL_COST',
        new_cpu_scalar_timing=read(OUT/'scalar_timing.json'), prior_single_model_cost=models,
        prior_gpu=receipt['device'], prior_conditions=receipt['conditions'], prior_timing_note=receipt['timing_note'],
        budget=dict(backbones=2, reference_images_per_class=4, fit_normal_images_per_class=50,
                    threshold_normal_images_per_class=50, reference_seed_ensemble_at_inference=False,
                    new_model_forward_in_cached_phase=0, new_training_steps=0),
        combined_pipeline=dict(end_to_end_latency_status='NOT_MEASURED', peak_gpu_memory_status='NOT_MEASURED',
            note='Prior AC and AD timings are separate runs; their sum is not a measured combined pipeline, and GPU peaks cannot be added or substituted for combined residency. CPU scalar timing excludes both encoders and bank work.'),
        parameter_inventory=read(OUT/'model_inventory.json') if (OUT/'model_inventory.json').exists() else {
            'status':'NOT_VERIFIED_FROM_PORTABLE_ARTIFACTS','note':'No invented parameter count; frozen backbone does not mean zero model/storage cost.'})
    return value


def format_table(macro, arms):
    rows=['| Arm | I-AUROC | I-AP | Recall | macro FPR | micro FPR | FP / FN（3 seed 决策总数） |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for arm in arms:
        v=macro[arm]
        rows.append(f"| {arm} | {100*v['image_auroc']:.3f}% | {100*v['image_ap']:.3f}% | {100*v['recall']:.3f}% | {100*v['fpr']:.3f}% | {100*v['micro_fpr']:.3f}% | {v['FP']} / {v['FN']} |")
    return rows


def report():
    inputs, verification = check_inputs()
    receipt_path=OUT/'report_receipt.json'
    if receipt_path.exists():
        previous=read(receipt_path)
        assert previous['input_sha256'] == inputs
        for name,digest in previous['output_sha256'].items():
            assert sha(OUT/name)==digest, name
        print('Existing report verified; no changes',flush=True)
        return
    assert not any((OUT/name).exists() for name in REPORT_OUTPUTS), 'Preserve partial report before recovery'
    macros=read(OUT/'macro.json');gates=read(OUT/'gates.json')
    deltas=csvread(OUT/'paired_deltas.csv');changes=csvread(OUT/'decision_change_summary.csv')
    main=macros['primary']['ad_k4_mean'];softgate=gates['arms']['E_soft']
    eligible=gates['gpu_audit_eligible_pending_independent_verification']
    assert bool(verification['gpu_audit_eligible'])==eligible
    cost=summarize_cost()
    case_count=len(read(OUT/'selected_cases.json')['cases'])
    lines=['# P3 第三轮：AC–AD 连续融合固定缓存消融', '',
        '**状态：缓存阶段已完成并独立复核；全部结果仍为暴露的 development benchmark。**', '',
        '本轮执行 [D039 固定方案](../../../docs/P3_CROSS_MODEL_PLAN.md)：AC 与 AD K4 seeds17/29/43 分别配对，原主划分及16个既定正常划分，六类、13个臂。未把三个 seed 合成一个推理模型；未改权重、温度、reference、地图或正常信息预算。', '',
        ('**E-soft 已通过预设缓存推进门槛，可进入用户授权的384张正常图 GPU 误报审计。** 本页仅记录缓存阶段；没有把正常图审计当成已执行结果。' if eligible else
         '**E-soft 未通过预设推进门槛，按计划停止本轮；不启动 GPU 正常图审计。** 简单控制的结果全部保留，不事后替换主候选或继续搜索温度/权重。'), '',
        '## 原主划分结果', '',
        '下表是六类 macro 指标，再对三个配对 seed 求均值。FP/FN 是三个 seed 对同一960图的决策计数之和，不是2880张独立图。AC 行重复三次仅为配对显示。', '']
    lines+=format_table(main,('AC_B1','AC_B2','AC_B3','AC_B4','AC_P','AD_B1','AD_B2','AD_B3','AD_B4','AD_P',*NEW_ARMS))
    lines+=['','## 每个 seed 的主候选结果','','| Seed | AD-P → E-soft Recall | AD-P → E-soft macro FPR | FP | FN | I-AUROC |',
            '|---|---:|---:|---:|---:|---:|']
    for cid in CONFIGS:
        b,a=macros['primary'][cid]['AD_P'],macros['primary'][cid]['E_soft']
        lines.append(f"| {cid.rsplit('_s',1)[1]} | {100*b['recall']:.3f} → {100*a['recall']:.3f}% | {100*b['fpr']:.3f} → {100*a['fpr']:.3f}% | {b['FP']} → {a['FP']} | {b['FN']} → {a['FN']} | {100*b['image_auroc']:.3f} → {100*a['image_auroc']:.3f}% |")
    lines+=['','## 配对变化与不确定性','','E-soft 相对 AD-P 的三 seed 均值差；pp 为百分点。2000次 paired image bootstrap，类/正常异常分层，全部 seed/arm 共享图像抽样；区间条件于冻结 fit/threshold，不覆盖开发选择与校准划分不确定性。','',
            '| 指标 | 差值 pp | 95% CI pp |','|---|---:|---:|']
    for metric in METRICS:
        r=next(r for r in deltas if r['configuration']=='ad_k4_mean' and r['arm']=='E_soft' and r['comparator']=='AD_P' and r['metric']==metric)
        lines.append(f"| {metric} | {100*float(r['delta']):+.3f} | [{100*float(r['ci95_low']):+.3f}, {100*float(r['ci95_high']):+.3f}] |")
    lines+=['','| Seed / arm | 救回 FN | 丢失 TP | 新增 FP | 消除 FP |','|---|---:|---:|---:|---:|']
    for cid in CONFIGS:
        for arm in NEW_ARMS:
            rows=[r for r in changes if r['configuration']==cid and r['arm']==arm and r['comparator']=='AD_P']
            values=[sum(int(r[k]) for r in rows) for k in ('rescued_FN','lost_TP','introduced_FP','removed_FP')]
            lines.append(f"| {cid.rsplit('_s',1)[1]} / {arm} | {' | '.join(map(str,values))} |")
    lines+=['','## 预注册门槛与稳健性','','| Arm | primary 点估计及 seed/类别保护 | primary 三项 CI 保护 | 辅助划分通过 /16 | 全部门槛 |',
            '|---|---|---|---:|---|']
    for arm in NEW_ARMS:
        r=gates['arms'][arm]
        lines.append(f"| {arm} | {r['by_split']['primary']['point_gate']} | {all(r['primary_ci_checks'].values())} | {r['sensitivity_pass_count']} | {r['statistical_gate_met']} |")
    failed=[k for k,v in softgate['by_split']['primary']['checks'].items() if not v]
    failed+= [k for k,v in softgate['primary_ci_checks'].items() if not v]
    if softgate['sensitivity_pass_count']<12:failed.append('sensitivity_pass_count_below_12')
    lines+=['',f"E-soft 未通过项：{', '.join(failed) if failed else '无'}。所有判断使用未舍入差值；显示百分数不用于 gate。",'',
        '16个划分复用相同正常图及测试图，属于阈值/拟合敏感性，不是16次独立确认；未挑最好划分。完整逐类误报回归在 [gates.json](gates.json) 和 [per_class.csv](per_class.csv)。', '',
        f"E-soft 相对 E-mean 与 E-max 的额外工程价值门槛：**{gates['soft_mechanism']['added_engineering_value']}**。要求两个比较均 Recall 至少+1pp、macro/micro FPR不升且AUROC/AP不降；不通过时不能宣称soft组合本身必要。五指标 Pareto 见 [pareto.json](pareto.json)。", '',
        '## 定位、小缺陷与案例', '',
        'E-mean/max/soft 保持对应 AD 原 map，整图正常也不清零地图。Pixel AP/AUROC/AUPRO 按相同文件身份继承，不是新定位改善；[pixel_integrity.json](pixel_integrity.json) 记录地图引用和旧指标。AC 单模型联合指标使用 AC 原图。', '',
        '原始分辨率 GT 8连通组件与既有正常阈值下的 coverage 只用于解释，未进入运行时选择或阈值。整图+GT命中见 [joint_detection.csv](joint_detection.csv)，按组件尺度的联合命中见 [component_joint.csv](component_joint.csv)。[small_defect_strata.csv](small_defect_strata.csv) 把图像分为“含至少一个≤1patch组件”和“仅更大组件”；含大小混合缺陷的图像归前者，不能把它当纯小缺陷效果。any-hit 是宽松诊断，不等于完整正确定位。', '',
        f"共固定选出 **{case_count} 个 pair/image 案例**。三个新臂相对 AD-P 的所有新增 FP 全纳入；rescued FN/lost TP 取每类哈希最小1与跨类哈希最小3的并集。原始选择及分数/阈值见 [selected_cases.json](selected_cases.json)，所有变化见 [decision_changes.csv](decision_changes.csv)。生成这些记录本身不代表已完成视觉审查；实际审查由独立视觉回执记录。", '',
        '## 成本与预算', '',
        '系统需要两个 backbone、原 K4 reference、同一批50 fit +50 threshold target normals。100个正常 ID 被两个模型使用，不是200个独立样本；未加入 memory bank。三个 AD seed 是报告重复，不在部署时投票。', '',
        '| 既有单模型测量 | mean E2E ms | encoder ms | bank MiB | peak allocated MiB |',
        '|---|---:|---:|---:|---:|']
    for cid in ('ac_common448','ad_common448_k4_s17'):
        r=cost['prior_single_model_cost'][cid]['original_frozen_efficiency_row']
        lines.append(f"| {cid} | {float(r['mean_e2e_ms']):.3f} | {float(r['mean_encoder_or_reconstruction_gpu_ms']):.3f} | {float(r['bank_mib']):.3f} | {float(r['max_peak_allocated_mib']):.3f} |")
    lines+=['',
        '上表来自 P1/P2 在 RTX A6000 的独立 batch1 测量，模型加载及reference编码另列在 [cost_summary.json](cost_summary.json)。组合系统端到端延迟与峰值显存 **尚未实测**；不能相加后称为测量结果。本轮 [scalar_timing.json](scalar_timing.json) 只测已缓存scalar的CPU组合，排除encoder、bank、I/O与加载。参数数量若有独立CPU清点则保存在 model_inventory.json，否则明确未核验，不虚报零成本。', '',
        '## 核验与复现', '',
        '先完成全部17个split的无标签导出再加载评价标签；[score_receipt.json](score_receipt.json) 绑定所有参数与分数。3978个 class×pair×arm 指标与 sklearn核对；既有单模型控制与D035/D037冻结结果一致。独立复算见 [independent_verification.json](independent_verification.json)，评价回执见 [evaluation_receipt.json](evaluation_receipt.json)。', '',
        '```sh','python3 scripts/course/run_p3_crossmodel.py freeze','python3 scripts/course/run_p3_crossmodel.py score',
        'python3 scripts/course/evaluate_p3_crossmodel.py','python3 scripts/course/verify_p3_crossmodel.py',
        'python3 scripts/course/report_p3_crossmodel.py','```','',
        '本轮没有新模型forward、训练或GPU工作。若主候选通过缓存门槛，后续384张正常图审计必须保持全部对照与阈值冻结；它只检验正常误报，不证明异常召回泛化。未通过时停止当前固定矩阵，不自动转用备选或扩展参数搜索。']
    rendered='\n'.join(lines)+'\n'
    (OUT/'README.md').write_text(rendered)
    write(OUT/'cost_summary.json',cost)
    write(receipt_path,dict(status='CACHED_RESULTS_REPORTED',input_sha256=inputs,
        output_sha256={name:sha(OUT/name) for name in REPORT_OUTPUTS},
        gpu_audit_eligible=eligible, candidate_switched_after_evaluation=False,
        old_files_modified=False, new_model_forward=0, gpu_used=False))
    print(json.dumps(dict(status='REPORTED',gpu_audit_eligible=eligible,selected_cases=case_count),ensure_ascii=False),flush=True)


if __name__ == '__main__':
    report()
