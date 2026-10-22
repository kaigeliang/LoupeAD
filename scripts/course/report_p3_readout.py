"""Post-scoring report and deterministic qualitative audit, never retune parameters."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.course.p3_readout import CONFIGS, ARMS, fit_scale, scores, normal_threshold

OUT=ROOT/'research/outputs/course_p3_readout_v1'
BASE=ROOT/'research/outputs/course_p1p2'
RAW=ROOT/'runs/course_p1p2_v1/predictions'
DATA=ROOT/'data/visa_course/raw'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def gzread(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def key(x):return hashlib.sha256(x.encode()).hexdigest()[:20]


def main():
    assert read(OUT/'verification_receipt.json')['status']=='VERIFIED'
    reviewed=OUT/'selected_cases.json'
    if reviewed.exists() and any(r.get('review_status')=='VISUALLY_REVIEWED_BY_AGENT' for r in read(reviewed)['cases']):
        raise RuntimeError('Reviewed artifacts exist; preserve them rather than overwrite the case review')
    macro=read(OUT/'macro.json');perclass=rows(OUT/'per_class.csv');deltas=rows(OUT/'paired_deltas.csv');changes=rows(OUT/'decision_changes.csv')
    params=read(OUT/'parameters.json');features=gzread(OUT/'scalar_features.json.gz')
    baseline=read(BASE/'metrics_by_class.json');manifest=read(BASE/'manifest.json')
    split=read(ROOT/'research/outputs/p3_design_20261022/normal_split_design.json')
    gate={};counts={}
    for cid in CONFIGS:
        p,b=macro[cid]['P'],macro[cid]['B1']
        delta={k:p[k]-b[k] for k in ('image_auroc','image_ap','fpr','recall')}
        class_failures=[]
        for cls in manifest['classes']:
            pp=next(r for r in perclass if r['configuration']==cid and r['class_name']==cls and r['arm']=='P')
            bb=next(r for r in perclass if r['configuration']==cid and r['class_name']==cls and r['arm']=='B1')
            if float(pp['fpr'])-float(bb['fpr'])>.05+1e-12:class_failures.append(cls)
        dominated=[]
        for arm in ('B2','B3'):
            q=macro[cid][arm]
            if q['recall']>=p['recall'] and q['fpr']<=p['fpr'] and q['image_auroc']>=p['image_auroc'] and q['image_ap']>=p['image_ap']:
                if any(q[k]!=p[k] for k in ('recall','fpr','image_auroc','image_ap')):dominated.append(arm)
        gate[cid]=dict(delta=delta,engineering_target_met=bool(delta['recall']>=.05-1e-12 and delta['fpr']<=.01+1e-12 and delta['image_auroc']>=-.005-1e-12),
                       class_fpr_regression_over_5pp=class_failures,dominated_by_simple_arms=dominated)
        counts[cid]={kind:sum(r['configuration']==cid and r['arm']=='P' and r['change']==kind for r in changes)
                     for kind in ('rescued_FN','lost_TP','introduced_FP','removed_FP')}
    write(OUT/'gate_assessment.json',dict(status='POST_HOC_DEVELOPMENT_ASSESSMENT_FIXED_PROTOCOL',per_configuration=gate,decision_changes_P_vs_B1=counts,
        rule='Engineering gates were fixed in D034; gates on AD are descriptive, not a new universal-success criterion',
        no_hyperparameter_changes=True))

    fig,axes=plt.subplots(2,2,figsize=(11,8))
    colors={'B0':'#999999','B1':'#222222','B2':'#1976d2','B3':'#8e24aa','B4':'#e67e22','P':'#d32f2f'}
    for ax,cid in zip(axes.ravel(),CONFIGS):
        for i,arm in enumerate(ARMS):
            r=macro[cid][arm];ax.scatter(r['fpr']*100,r['recall']*100,color=colors[arm],s=55)
            ax.annotate(arm,(r['fpr']*100,r['recall']*100),xytext=(4,4+(i%2)*7),textcoords='offset points',color=colors[arm])
        ax.set_title(cid);ax.set_xlabel('Actual macro FPR (%)');ax.set_ylabel('Macro recall (%)');ax.grid(alpha=.2);ax.margins(x=.12,y=.16)
    fig.suptitle('Frozen normal-calibrated readouts: six-class development benchmark');fig.tight_layout()
    fig.savefig(OUT/'tradeoff.png',dpi=160);plt.close(fig)

    selected=[]
    for cid in CONFIGS:
        for kind in ('rescued_FN','introduced_FP','lost_TP'):
            selected += sorted((r for r in changes if r['configuration']==cid and r['arm']=='P' and r['change']==kind),key=lambda r:r['image'])[:2]
    source={s['image']:s for s in manifest['samples'] if s['role']=='test'}
    max_coverage={}
    with gzip.open(BASE/'tables/original_component_sensitivity.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            if r['configuration'] in CONFIGS:
                k=(r['configuration'],r['image']);max_coverage[k]=max(max_coverage.get(k,0),float(r['coverage']))
    (OUT/'figures').mkdir(exist_ok=True)
    for cid in CONFIGS:
        examples=[r for r in selected if r['configuration']==cid]
        if not examples:continue
        fig,axes=plt.subplots(len(examples),4,figsize=(15,3.2*len(examples)),squeeze=False,
                              gridspec_kw={'width_ratios':[1,1,1,1.25]})
        for index,r in enumerate(examples):
            s=source[r['image']];image=np.asarray(Image.open(DATA/r['image']).convert('RGB').resize((448,448)))
            gt=np.asarray(Image.open(DATA/s['mask']).convert('L').resize((448,448),Image.Resampling.NEAREST))>0 if s['mask'] else np.zeros((448,448),bool)
            path=RAW/cid/r['class_name']/(key(r['image'])+'.npz')
            with np.load(path) as z:amap=z['map']
            mt=baseline[cid][r['class_name']]['map_threshold']
            axes[index,0].imshow(image);axes[index,0].set_title(r['change']+'\n'+r['image'],fontsize=8)
            axes[index,1].imshow(gt,cmap='gray',vmin=0,vmax=1);axes[index,1].set_title('GT nearest448')
            axes[index,2].imshow(image);axes[index,2].imshow(amap/max(mt,1e-12),cmap='turbo',vmin=0,vmax=2,alpha=.65);axes[index,2].set_title('Map / old threshold',fontsize=10)
            summary='\n'.join(f'{k}: {float(r[k]):.6g}' for k in ('g','local_max','z_global','z_local','baseline_threshold','candidate_score','candidate_threshold'))
            cov=max_coverage.get((cid,r['image']),0)
            summary+=f'\nmax original-GT coverage: {cov:.3f}\n(unchanged old map threshold)'
            axes[index,3].text(.02,.95,summary,va='top',fontsize=9,transform=axes[index,3].transAxes)
            r['max_original_component_coverage']=cov;r['review_status']='PENDING_VISUAL_REVIEW'
            for ax in axes[index]:ax.axis('off')
        fig.suptitle(cid+' — fixed first2 IDs per change type',fontsize=12)
        fig.subplots_adjust(left=.02,right=.99,bottom=.015,top=.94,wspace=.10,hspace=.22)
        fig.savefig(OUT/'figures'/f'{cid}.png',dpi=120);plt.close(fig)
    write(OUT/'selected_cases.json',dict(selection='First2 sorted image IDs per configuration and change type, P versus B1',cases=selected,
        note='Development examples; permissive original component coverage is descriptive; VisA (Zou et al.,ECCV2022),CC BY4.0'))

    if '--figures-only' in sys.argv:
        print('Figures regenerated; scoring and timing results untouched',flush=True)
        return

    # Timings do not change scores: frozen candidate-only CPU reduction, no I/O/model.
    cost={}
    for cid in CONFIGS:
        latencies=[];fit_times=[]
        for cls in manifest['classes']:
            block=sorted((r for r in features if r['configuration']==cid and r['class_name']==cls),key=lambda r:r['image'])
            test=[r for r in block if r['role']=='test'];chosen=[test[i] for i in np.linspace(0,len(test)-1,8,dtype=int)]
            fit=params[cid][cls]['fit'];tau=params[cid][cls]['thresholds']['P']
            for r in chosen:
                with np.load(RAW/cid/cls/(key(r['image'])+'.npz')) as z:a=z['map']
                def candidate():
                    lm=float(a.max());g=r['global_score']
                    return max((g-fit['global']['median'])/fit['global']['scale'],(lm-fit['local']['median'])/fit['local']['scale'])>tau
                for _ in range(3):candidate()
                for _ in range(20):
                    t=time.perf_counter();candidate();latencies.append((time.perf_counter()-t)*1000)
            lookup={r['image']:r for r in block};fr=[lookup[x] for x in split['classes'][cls]['normal_fit']];tr=[lookup[x] for x in split['classes'][cls]['normal_threshold']]
            t=time.perf_counter()
            ff={'global':fit_scale([r['global_score'] for r in fr]),'local':fit_scale([r['local_max'] for r in fr])}
            ss,_,_=scores([r['global_score'] for r in tr],[r['local_max'] for r in tr],[r['top1'] for r in tr],ff)
            assert normal_threshold(ss['P'])==tau
            fit_times.append((time.perf_counter()-t)*1000)
        cost[cid]=dict(candidate_only_cpu_p50_ms=float(np.quantile(latencies,.5)),candidate_only_cpu_p95_ms=float(np.quantile(latencies,.95)),
                       measured_calls=len(latencies),distinct_images=48,normal_fit_and_threshold_total_ms=sum(fit_times))
    write(OUT/'cost.json',dict(protocol='CPU candidate-only: map max + scalar normalization/max/decision,48 evenly spaced images/config,3 warmups20 repeats; no disk/model time',
                              scope='Warm microbenchmark, not end-to-end model latency; extraction I/O timings in verification receipt',configurations=cost))
    text=['# P3首轮：AC与AD K4缓存消融','',
          '证据：OUR_EXPERIMENT。四配置、六类、6240份原始map缓存；公式和50/50正常划分先冻结，后评价。所有数字是已暴露课程benchmark上的开发结果，不是独立确认。',
          '', '## 固定消融结果','', '| 配置 | Arm | I-AUROC % | I-AP % | FPR % | Recall % |','|---|---|---:|---:|---:|---:|']
    for cid in ('ac_common448','ad_k4_mean'):
        for arm in ARMS:
            r=macro[cid][arm];text.append('| '+cid+' | '+arm+' | '+' | '.join(f'{r[k]*100:.2f}' for k in ('image_auroc','image_ap','fpr','recall'))+' |')
    text+=['','B0为原100-normal阈值context；B1为原生score同50-normal阈值；B2为map-max；B3为top1%；B4为标准化平均融合；P为预指定max融合。AD行是三个seed各自六类macro的均值，SD与所有单seed结果见macro.json。',
           '', '## 主候选P相对B1','', '| 配置 | ΔRecall pp | ΔFPR pp | ΔAUROC pp | 救回FN / 丢失TP | 新增FP / 消除FP |','|---|---:|---:|---:|---:|---:|']
    for cid in CONFIGS:
        d=gate[cid]['delta'];c=counts[cid]
        text.append(f"| {cid} | {d['recall']*100:+.2f} | {d['fpr']*100:+.2f} | {d['image_auroc']*100:+.2f} | {c['rescued_FN']} / {c['lost_TP']} | {c['introduced_FP']} / {c['removed_FP']} |")
    text+=['','## 配对bootstrap','', '| 配置 | 指标 | P−B1 pp | 条件95%区间 pp |','|---|---|---:|---|']
    for r in deltas:
        if r['arm']=='P' and r['comparator']=='B1' and r['configuration'] in ('ac_common448','ad_k4_mean'):
            text.append(f"| {r['configuration']} | {r['metric']} | {float(r['delta'])*100:+.2f} | [{float(r['ci95_low'])*100:+.2f}, {float(r['ci95_high'])*100:+.2f}] |")
    text+=['','固定2000次、按类和normal/anomaly分层、同图跨臂跨seed共享重采样；区间条件于固定正常fit/threshold，不覆盖方法选择偏差。',
           '', '## 预设目标与适用边界','']
    for cid,v in gate.items():
        text.append(f"- {cid}: 工程目标{'达到' if v['engineering_target_met'] else '未达到'}；单类FPR增加>5pp：{v['class_fpr_regression_over_5pp'] or '无'}；被简单臂支配：{v['dominated_by_simple_arms'] or '无完全支配'}。")
    text+=['','工程目标是ΔRecall≥5pp、ΔFPR≤1pp、ΔAUROC≥−0.5pp；不是显著性判据。不能仅以无完全支配宣称复杂融合有必要。B2/B3/B4结果全部保留，不根据这轮test结果修改参数或替换主候选名称。',
           '', '![FPR/Recall trade-off](tradeoff.png)','',
           '## 文件与复现','',
           '- per_class.csv：144行类别/arm指标及阈值、FP/FN。',
           '- paired_deltas.csv：含对B1及简单B2/B3的配对区间。',
           '- decision_changes.csv：全部新增/消除FP及救回FN/丢失TP，比较基准B1。',
           '- selected_cases.json、figures/：确定性选择的案例及待视觉复核状态，非最佳案例挑选。',
           '- execution_protocol.json、score_receipt.json、verification_receipt.json：代码/输入/score哈希、正常预算、源map核验。',
           '- cost.json：候选CPU开销，磁盘读取与模型成本另列，不能当完整推理时延。',
           '', '源map未改、沿用原pixel threshold，没有image-score gating；pixel AUROC/AP/AUPRO/覆盖继承P1/P2不变，未冒称重新计算或定位提升。AC融合ranking为target-normal adapted；AD为K4+100正常预算。',
           '', '在服务器项目根目录，使用原CPU依赖环境，CUDA_VISIBLE_DEVICES为空：',
           '```bash','python scripts/course/run_p3_readout.py all','python scripts/course/report_p3_readout.py','```',
           '已有冻结结果时all会拒绝覆写；阶段复核可运行verify。无模型forward、无训练、无GPU；未扩展P1/其他K或备选，未修改旧报告/Overleaf。']
    (OUT/'README.md').write_text('\n'.join(text)+'\n')
    write(OUT/'report_receipt.json',dict(status='GENERATED_VISUAL_REVIEW_PENDING',script_sha256=sha(Path(__file__)),selected_cases=len(selected),
        files_sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name not in ('report_receipt.json','verification_receipt.json')}))
    print('Report, cases and CPU timing generated',flush=True)


if __name__=='__main__':main()
