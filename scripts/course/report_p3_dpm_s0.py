"""Build the complete S0 report only after independent reconstruction passes."""
import csv,json,time
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from research.course.common import read,save,sha
OUT=ROOT/'research/outputs/course_p3_dpm_v1';WORK=ROOT/'runs/course_p3_dpm_v1'
def rows(n):
    with (OUT/n).open() as f:return list(csv.DictReader(f))
def table(headers,values):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in values])
def pct(x):return f'{100*float(x):.2f}%'
def ratio(x):return '不可辨识' if x is None else f'{x:.3f}'
def main():
    audit=read(OUT/'independent_S0_audit.json')
    assert audit['status'] in ['PASS','PASS_RECONSTRUCTION_CONSTRAINT_CHECK_FAILED']
    constraint_note='108个适配器谱范数检查通过。'
    constraint_failed=audit['status']=='PASS_RECONSTRUCTION_CONSTRAINT_CHECK_FAILED'
    if constraint_failed:
        constraint=read(OUT/'S0_constraint_audit.json')
        assert constraint['status']=='FAIL' and audit['gate_recomputed']=='NO_GO'
        assert sha(OUT/'S0_constraint_audit.json')==audit['constraint_audit_sha256']
        assert sha(ROOT/'scripts/course/verify_p3_dpm_s0_forensic.py')==audit['forensic_source_sha256']
        constraint_note=f"原谱范数审计未通过：108个模型中{constraint['original_guard_failures']}个超过原0.250001检查界，最大{constraint['maximum_spectral_norm']:.12f}（设计上限0.25）。完整矩阵double SVD和double QR/SVD交叉确认。保留失败、未放宽容差、未重投影或重训模型；独立标量/门槛复算通过仅确认诊断结果，不代表约束合规。"
    resume=read(OUT/'selected_scheduling_resume.json');assert resume['discarded_gradient_updates']==0
    assert set(resume['preserved_checkpoint_sha256'])=={'candle_17','candle_29'}
    for n,h in audit['input_sha256'].items():assert sha(OUT/n)==h
    gate=read(OUT/'S0_gate.json');metrics=rows('S0_metrics.csv');macro=rows('S0_macro.csv');pairs=rows('S0_paired_comparisons.csv');families=rows('S0_by_family.csv')
    coverage=read(OUT/'synthetic_input_audit.json')['coverage'];cost=read(OUT/'preparation_cost.json')
    identity_note='完整A identity检查通过。'
    if (OUT/'identity_guard_resume.json').exists():
        repair=read(OUT/'identity_guard_resume.json');numeric=read(OUT/'identity_roundoff_audit.json')
        assert repair['discarded_gradient_updates']==0 and repair['scientific_changes'] is False
        assert repair['audit_sha256']==sha(OUT/'identity_roundoff_audit.json')
        assert repair['wrapper_sha256']==sha(ROOT/'scripts/course/dpm_audited_identity_backend.py')
        assert repair['runner_sha256']==sha(ROOT/'scripts/course/resume_p3_dpm_identity.py')
        assert numeric['status']=='PASS_RAW_AND_BACKEND_PARITY'
        assert numeric['source_sha256']==sha(ROOT/'scripts/course/audit_p3_dpm_identity.py')
        for name,digest in repair['failure_sha256'].items():assert sha(OUT/'identity_guard_failure'/name)==digest
        for name,digest in repair['preserved_checkpoint_sha256'].items():assert sha(WORK/'models'/(name+'.pt'))==digest
        installed=read(OUT/'identity_guard_install.json')
        assert installed['assertions_replaced']==1 and installed['audit_sha256']==repair['audit_sha256']
        assert installed['wrapper_source_sha256']==repair['wrapper_sha256']
        validated=read(OUT/'identity_guard_validation.json')
        assert validated['status']=='PASS' and validated['accepted_audited_rows']==900 and validated['perturbed_error_rejected']
        assert validated['wrapper_sha256']==repair['wrapper_sha256'] and validated['audit_sha256']==repair['audit_sha256']
        cost['normal_identity_diagnostic_seconds']=numeric['seconds']
        cost['failed_identity_attempt_overhead_included_in_training_sum']=False
        failed_trace=[json.loads(s) for s in (OUT/'identity_guard_failure/train_selected.log').read_text().splitlines() if s.startswith('{')]
        cost['failed_next_configuration_wall_seconds_after_last_completed_update']=repair['original_exit']['finished_unix']-max(r['time_unix'] for r in failed_trace if r.get('stage')=='TRAIN')
        identity_note=f"原identity标准化绝对容差曾失败；六类三seed的900次正常图重放（300张来源×3seed）中，{numeric['old_absolute_guard_failures']}项超出原2e-4标准化容差，但原生距离2e-5、特征2e-5及原/加速后端一致性检查均通过。仅修复identity检查为实际原生误差经固定IQR传播的界，并逐图与独立重放核对；科学门槛、训练和分数定义不变。失败日志/源码与三个已完成模型保持，见identity_guard_failure/及identity_roundoff_audit.json。"
    receipts=[read(p) for p in sorted((OUT/'training').glob('*.json'))];assert len(receipts)==18
    cost.update(training_seconds_sum=sum(r['training_seconds'] for r in receipts),teacher_and_identity_seconds_sum=sum(r['teacher_seconds'] for r in receipts),
        completed_class_seed_configs=18,learned_arms=6,updates_per_arm_config=1000,total_per_arm_updates=108000,
        max_training_allocated_bytes=max(r['peak_gpu_bytes'] for r in receipts),
        note_training='Shared GPU wall seconds; sum includes six-arm parallel training, not six times wall time; no deployment latency claim')
    ownpids={p.stem.split('_')[1] for p in WORK.glob('resource_*.json') if p.stem.split('_')[-1].isdigit()};samples=[]
    if (WORK/'resource_timeline.jsonl').exists():
        for line in (WORK/'resource_timeline.jsonl').read_text().splitlines():
            r=json.loads(line);mem=0
            for proc in r['processes']['stdout'].splitlines():
                parts=proc.split(',')
                if len(parts)>=3 and parts[0].strip() in ownpids:mem+=int(parts[-1].strip().split()[0])
            samples.append(mem)
    cost['sampled_max_own_gpu_process_memory_MiB']=max(samples) if samples else None
    cost['resource_timeline_scope']='Partial timeline from first configuration onward; includes overlapping own preflights; not full encoder peak'
    if (OUT/'execution/receipt.json').exists():
        execution=read(OUT/'execution/receipt.json')
        for n,h in execution['log_sha256'].items():assert sha(OUT/'execution'/n)==h
        cost['s0_evaluation_stage_seconds']=execution['s0_elapsed_from_last_training_update_to_last_evaluation_seconds']
        cost['s0_evaluation_timing_scope']=execution['timing_scope']
    save(OUT/'cost.json',cost)
    descriptions={'M1':'identity A（S0固定40源坐标）','M2':'普通ranking','M3':'正常一致性＋尾部','M4':'配对保护，无尾部','M5':'完整DPM','M6':'打乱配对','M7':'普通异常一致性'}
    rr=[]
    for r in macro:
        rr.append([r['arm'],descriptions[r['arm']],f"{r['normal_FP']}/{r['normal_N']}",pct(float(r['normal_FP'])/float(r['normal_N'])),pct(r['unseen_detection']),f"{float(r['mean_class_seed_normal_q90']):.3f}"])
    arm_table=table(['臂','定义','留出正常FP/决策数','正常FPR','未见copy检出率','平均q90（固定标准化单位）'],rr)
    rr=[]
    for c in gate['classes']:
        name=c['class_name'];old=sum(int(r['normal_FP']) for r in metrics if r['class_name']==name and r['arm']=='M1');new=sum(int(r['normal_FP']) for r in metrics if r['class_name']==name and r['arm']=='M5')
        rr.append([name,f'{old}→{new}',ratio(c['normal_q90_ratio'])]+[ratio(c['retention'][f'bin{b}_local_delta_median'])+'/'+ratio(c['retention'][f'bin{b}_global_delta_median']) for b in range(3)]+[f"{c['unseen_detection_change']*100:+.2f}pp",'通过' if c['passed'] else '未通过'])
    class_table=table(['类别','正常FP（3seed）','q90比值','小面积增量保留 L/G','中面积 L/G','大面积 L/G','copy检出变化','联合条件'],rr)
    rr=[]
    for r in pairs:
        rr.append([r['anchor'],f"{float(r['normal_fpr_delta'])*100:+.2f} [{float(r['normal_fpr_ci95_low'])*100:+.2f}, {float(r['normal_fpr_ci95_high'])*100:+.2f}]",f"{float(r['synthetic_detection_delta'])*100:+.2f} [{float(r['synthetic_detection_ci95_low'])*100:+.2f}, {float(r['synthetic_detection_ci95_high'])*100:+.2f}]"])
    pair_table=table(['M5减去对照','正常FPR差及95%CI（pp）','copy检出率差及95%CI（pp）'],rr)
    normal_rows=rows('S0_normal_scores.csv');synthetic_rows=rows('S0_paired_synthetic.csv')
    normal_decisions={};copy_decisions={}
    for r in normal_rows:
        if r['heldout']=='True':
            normal_decisions.setdefault(r['arm'],{})[(r['class_name'],r['seed'],r['image'],r['view'])]=float(r['score'])>float(r['threshold'])
    for r in synthetic_rows:
        if r['family']=='copy':
            for view in ['clean','transformed']:
                copy_decisions.setdefault(r['arm'],{})[(r['class_name'],r['seed'],r['image'],r['bin'],r['index'],view)]=r[view+'_detected']=='True'
    transitions=[]
    for anchor in ['M1','M2','M3','M4','M6','M7']:
        nn=normal_decisions[anchor];nm=normal_decisions['M5'];dd=copy_decisions[anchor];dm=copy_decisions['M5']
        assert nn.keys()==nm.keys() and dd.keys()==dm.keys() and len(nn)==360 and len(dd)==2880
        transitions.append(dict(main='M5',anchor=anchor,normal_decisions=360,copy_decisions=2880,
            added_normal_FP=sum(nm[k] and not nn[k] for k in nn),corrected_normal_FP=sum(nn[k] and not nm[k] for k in nn),
            recovered_copy_FN=sum(dm[k] and not dd[k] for k in dd),lost_copy_TP=sum(dd[k] and not dm[k] for k in dd),
            main_copy_FN=sum(not v for v in dm.values()),anchor_copy_FN=sum(not v for v in dd.values())))
    with (OUT/'S0_paired_transitions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(transitions[0]));writer.writeheader();writer.writerows(transitions)
    transitions_table=table(['对照','新增正常FP','纠正正常FP','救回copy漏检','丢失copy检出','copy漏检（对照→M5）'],
        [[r['anchor'],r['added_normal_FP'],r['corrected_normal_FP'],r['recovered_copy_FN'],r['lost_copy_TP'],f"{r['anchor_copy_FN']}→{r['main_copy_FN']}"] for r in transitions])
    rr=[]
    for fam in ['phase','color','copy']:
        for arm in ['M1','M5']:
            f=[r for r in families if r['family']==fam and r['arm']==arm and r['bin']=='all']
            detection=sum(int(r['detected_decisions']) for r in f)/sum(int(r['decisions']) for r in f)
            rr.append([fam,arm,pct(detection),pct(np.mean([float(r['delta_local_clean_nonpositive_fraction']) for r in f])),pct(np.mean([float(r['delta_global_clean_nonpositive_fraction']) for r in f]))])
    family_table=table(['编辑族（均为源图留出）','臂','两视图检出率','clean局部增量≤0占比','clean整图增量≤0占比'],rr)
    rr=[]
    index={(r['class_name'],r['seed'],r['arm']):r for r in metrics}
    for name in coverage:
        for seed in ['17','29','43']:
            a=index[name,seed,'M1'];b=index[name,seed,'M5'];ratios=[]
            for bin_id in range(3):
                for level in ['local','global']:
                    k=f'bin{bin_id}_{level}_delta_median';old=float(a[k]);ratios.append(float(b[k])/old if old>0 else None)
            qratio=float(b['normal_q90'])/float(a['normal_q90']) if float(a['normal_q90'])>0 else None
            rr.append([name,seed,f"{a['normal_FP']}→{b['normal_FP']}",ratio(qratio),pct(a['unseen_detection'])+'→'+pct(b['unseen_detection']),ratio(min(ratios)) if all(x is not None for x in ratios) else '至少一项不可辨识'])
    seed_table=table(['类别','seed','正常FP/20','q90比值','copy检出率','六项最小保留比'],rr)
    status='S0_COMPLETE_VERIFIED / NO_GO' if gate['status']=='NO_GO' else 'S0_COMPLETE_VERIFIED / GO_S1_PENDING'
    if constraint_failed:status='S0_COMPLETE_RECONSTRUCTED / NO_GO / CONSTRAINT_AUDIT_FAILED'
    stage_note='S1真实六类三seed八臂、S2新扰动及S3预留384正常审计均未运行，原因是预设S0资格门槛失败。' if gate['status']=='NO_GO' else 'S0已通过；还必须运行S1真实六类三seed八臂，整轮任务尚未完成。S2/S3仍由S1系统及机制门槛决定。'
    text=f'''# D050 DPM v1：完整S0结果

**状态：{status}。** 六类×三个seed×六个学习臂全部完成最终1000步，另评identity M1，共126行S0主指标、30,240行合成图组读出、12,600行正常分数。独立阈值/增量/指标/门槛复算通过。{constraint_note}M5满足联合条件的类别为{gate['passed_classes']}/6（要求≥5/6）。

{stage_note} **本页没有真实异常FP/FN、AUROC或Pixel AP提升结论。** 配对增量保护是否优于普通一致性只能先看下列合成资格诊断，不能由此声称真实机制有效。

## 七臂S0总览

{arm_table}

正常为60张源图×两视图×三seed=360次重复决策；copy为480个编辑实例×两视图×三seed=2880次重复决策。全部来自每类10张留出来源，不能当作数百/数千张独立图。各臂S0阈值独立由40训练正常clean分数的第39顺序统计量、严格大于规则确定。总览仅列有正负号的固定坐标q90均值，不对正负混合的比值取平均来解释百分比收益；门槛按每类三seed均值之比判断。

S0固定训练坐标使用40源identity统计；S1的50fit重拟合尚未发生。identity逐值回放旧A另用原50fit统计验证，二者不能混用历史分数。

## 预设资格门槛逐类结果

{class_table}

正常q90比值≤0.90、各面积档局部/整图增量保留≥0.80且sham新增高分率≤2pp，至少5类满足；任一类copy检出下降不能超过5pp。teacher增量中位数≤0标为不可辨识并判未通过，不用epsilon制造保留比。sham为字节完全相同，新增高分率严格0，不能作为学到有效sham约束的证据。

**q90资格定义的局限：** 冻结S0实现同样要求identity正常q90为正才能计算下降比值。candle、cashew、fryum的该基线为非正，直接标为不可辨识、联合条件未通过；这并不等于这三类正常尾部实际上升。标准化有平移零点，负比值不能解释成正常风险降低超过100%。不事后更换坐标/门槛以获得GO；因此本轮NO_GO包含资格定义适用性问题，不能仅据此判定DPM的真实异常检出失败。

## 配对保护与控制臂

{pair_table}

2000次按每类原始留出图片重采样；同一图片的三个seed、两个视图与全部编辑同步抽样。区间仅描述当前小型资格集；不是S1的真实Recall/FPR机制检验，也不保证未知异常泛化。

{transitions_table}

这些是正常/合成资格集上的逐实例配对决策变化，不是真实缺陷的救回FN。全部计数保留相关seed和视图，不能当成独立样本显著性。

## 源图留出上的不同编辑族

{family_table}

phase/color为训练见过的生成方式，但这里的底图源未参与训练；copy生成方式和底图均留出。它们的视觉难度不同，copy可能引入明显背景块；不能把较强copy检出等同于低对比真实缺陷检出。完整面积档、局部/整图、clean/变光结果见[S0_by_family.csv](S0_by_family.csv)。

## 每类每seed的M5与identity

{seed_table}

## 成本、实现核验及限制

- 16,000次新DINO编码，数据准备约{cost['from_gpu_setup_to_data_exit_seconds']/60:.2f}分钟；新缓存{cost['new_cache_bytes']/1e9:.2f}GB。骨干更新0，不能称无训练或零新增forward。
- 18个配置每次并行训练6臂，总108,000次每臂更新；固定训练用时合计{cost['training_seconds_sum']/3600:.2f}小时，teacher及identity合计{cost['teacher_and_identity_seconds_sum']/60:.2f}分钟。共享GPU计时，不能作为独占部署吞吐；S1部署p95尚未实测。
- S0评价阶段计时及原始退出见[执行回执](execution/receipt.json)，原自动审计失败退出仍保留；后续诊断重建完成不将该退出改写为成功。
- 每适配器24,576参数。训练峰值allocated为{cost['max_training_allocated_bytes']/1e9:.2f}GB；进程占用/共享负载和计时范围见[cost.json](cost.json)。允许使用全部空闲显存，未干预别的作业。
- 正常1218份输入、新1500份特征/mask及300份元数据核验通过；7项测试、批量encoder重放通过。{identity_note}先后两次调度优化均在完成配置边界接续，原退出与回执保留，梯度更新未丢弃。全FP32参考库与科学预算不变。
- 预设5280组合成有效3694、排除1586，主要因为增亮饱和。实际参与合成梯度的来源20/20/21/20/20/40；四类完全没有gain1.2训练图组，cashew仅1个该来源。分支/整图统计用40源，局部loss IQR仅用有效编辑来源。该覆盖限制缩小本轮结论的适用范围。
- 六类18个固定例实际查看：PCA前景代理仍含边缘/开口，copy可能复制背景，合成伪影不能视作已消除。见[视觉核查](synthetic_visual_review.json)。未依据结果改生成器、rank、权重、步数或主候选。
- 创新仅为待验证的配对增量保护机制；小adapter、合成监督、正常一致性及尾部惩罚均有先例。未完成相关文献全量全文查重，不宣称方法首创或普遍无效。

复现见[执行记录](../../../docs/P3_DPM_REPRODUCTION.md)。逐臂/逐类/逐seed见[S0_metrics.csv](S0_metrics.csv)，原始读出见[S0_paired_synthetic.csv](S0_paired_synthetic.csv)与[S0_normal_scores.csv](S0_normal_scores.csv)，独立核验见[independent_S0_audit.json](independent_S0_audit.json)。
'''
    (OUT/'README.md').write_text(text)
    save(OUT/'S0_report_receipt.json',dict(status=status,source_sha256=sha(Path(__file__)),report_sha256=sha(OUT/'README.md'),audit_sha256=sha(OUT/'independent_S0_audit.json'),created_unix=time.time()))
    print(json.dumps(dict(status=status,passed_classes=gate['passed_classes'],report=str(OUT/'README.md'))))
if __name__=='__main__':main()
