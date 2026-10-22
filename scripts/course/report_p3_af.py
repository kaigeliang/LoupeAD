"""Portable D043 figures, fixed diagnostic cases and report; no method selection."""
import os
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import matplotlib.pyplot as plt
from research.course.common import read,save,sha,MANIFEST
from research.course.p3_af import ARMS,SEEDS,CONDITIONS,stress,selective
from scripts.course.run_p3_af import OUT,WORK,source_rgb
from scripts.course.evaluate_p3_af import load_maps,ground_truth,csvwrite,gzread

PRIMARY={'A':'Amulti','B':'Bmask','C':'Ccutpaste','D':'E_mean','E':'E50','F':'AD'}

def csvread(p):
    with Path(p).open() as f:return list(csv.DictReader(f))

def benchmark_summary():
    rows=[]
    for mode in ['dino','ac','joint']:rows.extend(csvread(OUT/f'benchmark_{mode}.csv'))
    result={}
    for arm in sorted({r['arm'] for r in rows}):
        rr=[r for r in rows if r['arm']==arm]
        result[arm]=dict(total_ms=float(np.mean([float(r['total_ms']) for r in rr])),
            p95_ms=float(np.quantile([float(r['total_ms']) for r in rr],.95)),
            encoder_ms=float(np.mean([float(r['encoder_preprocess_mask_ms']) for r in rr])),
            scoring_ms=float(np.mean([float(r['scoring_post_ms']) for r in rr])),
            bank_mib=float(np.mean([int(r['bank_bytes']) for r in rr]))/1024**2,
            peak_gpu_mib=max(int(r['peak_gpu_bytes']) for r in rr)/1024**2,measurements=len(rr))
    banks=[read(p) for p in (WORK/'banks').glob('*/*.json')]
    heads=[read(p) for p in (WORK/'heads').glob('*/*.json') if not p.stem.endswith('transfer')]
    result['_preparation']=dict(coreset_seconds_sum=float(sum(v['coreset_seconds'] for v in banks)),
        heads_training_seconds_sum=float(sum(v['training_seconds'] for v in heads)),
        heads=len(heads),head_parameters=heads[0]['parameters'],head_updates=sum(v['updates'] for v in heads),
        peak_coreset_mib=max(v['peak_gpu_bytes'] for v in banks)/1024**2)
    dispatch=csvread(OUT/'benchmark_selective.csv')
    result['_selective_cpu']=dict(mean_dispatch_us=float(np.mean([float(v['mean_dispatch_us']) for v in dispatch])),
                                  measurements=len(dispatch),underlying_pipeline='same AD or E_mean fresh total cost plus CPU dispatch')
    save(OUT/'cost_summary.json',result);return result

def selective_summary():
    rows=csvread(OUT/'selective.csv');out=[]
    for condition in CONDITIONS:
        for arm in ['AD','E_mean']:
            for delta in [0,.25,.5,1]:
                rr=[r for r in rows if r['condition']==condition and r['arm']==arm and float(r['delta'])==delta]
                counts={k:sum(int(r[k]) for r in rr) for k in ['normals','anomalies','accepted','errors','FN_OK','FP_NG','uncertain','uncertain_normal','uncertain_anomaly','matched_random_errors']}
                counts.update(condition=condition,arm=arm,delta=delta,
                    coverage=counts['accepted']/(counts['normals']+counts['anomalies']),
                    risk=counts['errors']/counts['accepted'] if counts['accepted'] else None,
                    random_risk=counts['matched_random_errors']/counts['accepted'] if counts['accepted'] else None)
                out.append(counts)
    csvwrite(OUT/'selective_summary.csv',out);return out

def figures():
    m=read(OUT/'macro.json');cost=benchmark_summary();sel=selective_summary();folder=OUT/'figures';folder.mkdir(exist_ok=True)
    arms=['AD','Amulti','Bmask','Ccutpaste','Cscar','E_mean','E50','E25']
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for ax,c in zip(axes.ravel(),CONDITIONS):
        for a in arms:
            r=m[c][a];ax.errorbar(100*r['fpr']['mean'],100*r['recall']['mean'],xerr=100*r['fpr']['sd'],yerr=100*r['recall']['sd'],fmt='o',capsize=2,label=a)
        ax.set(title=c,xlabel='Normal false-positive rate (%)',ylabel='Anomaly recall (%)');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8,ncol=2);fig.suptitle('Six-class macro; reference seeds17/29/43; frozen clean thresholds')
    fig.tight_layout();fig.savefig(folder/'robustness.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for a in ['AD','E50','E25','Erandom']:
        axes[0].scatter(cost[a]['bank_mib'],100*m['clean'][a]['image_auroc']['mean']);axes[0].annotate(a,(cost[a]['bank_mib'],100*m['clean'][a]['image_auroc']['mean']),fontsize=9)
        axes[1].scatter(cost[a]['total_ms'],100*m['clean'][a]['image_auroc']['mean']);axes[1].annotate(a,(cost[a]['total_ms'],100*m['clean'][a]['image_auroc']['mean']),fontsize=9)
    axes[0].set(xlabel='Configured bank (MiB)',ylabel='Clean image AUROC (%)');axes[1].set(xlabel='Fresh batch1 total latency (ms)',ylabel='Clean image AUROC (%)')
    for ax in axes:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(folder/'efficiency.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,c in zip(axes.ravel(),CONDITIONS):
        for a in ['AD','E_mean']:
            rr=[r for r in sel if r['condition']==c and r['arm']==a]
            ax.plot([100*r['coverage'] for r in rr],[100*r['risk'] for r in rr],'-o',label=a)
            ax.plot([100*r['coverage'] for r in rr],[100*r['random_risk'] for r in rr],':',label=a+' random@same coverage')
        ax.axvline(80,color='gray',alpha=.3);ax.axvline(90,color='gray',alpha=.3)
        ax.set(title=c,xlabel='Automatic coverage (%)',ylabel='Error risk among accepted (%)');ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(folder/'risk_coverage.png',dpi=160);plt.close(fig)

def gallery():
    m=read(MANIFEST);samples={s['image']:s for s in m['samples'] if s['role']=='test'}
    records=gzread(OUT/'scores.json.gz');tau=read(OUT/'thresholds.json');fits=read(OUT/'normal_fits.json')
    rows=csvread(OUT/'per_class.csv');pixel={(r['class_name'],int(r['seed']),r['condition'],r['arm']):float(r['pixel_threshold']) for r in rows}
    chosen=[];empty=[]
    for direction,arm in PRIMARY.items():
        groups={k:[] for k in ['rescued_FN','lost_TP','introduced_FP','removed_FP']}
        if direction=='F':groups={k:[] for k in ['uncertain_former_FN','uncertain_former_FP','retained_error','retained_correct']}
        for r in records:
            if r['role']!='test':continue
            cls,seed=r['class_name'],str(r['seed']);y=samples[r['image']]['label']
            base=r['scores']['AD']>tau[cls][seed]['AD'];candidate=r['scores'][arm]>tau[cls][seed][arm]
            group=None
            if direction=='F':
                v=int(selective([r['scores']['AD']],tau[cls][seed]['AD'],fits[cls][seed]['AD']['scale'],.5)[0])
                if v==2 and y and not base:group='uncertain_former_FN'
                elif v==2 and not y and base:group='uncertain_former_FP'
                elif v!=2:group='retained_correct' if base==bool(y) else 'retained_error'
            elif y and not base and candidate:group='rescued_FN'
            elif y and base and not candidate:group='lost_TP'
            elif not y and not base and candidate:group='introduced_FP'
            elif not y and base and not candidate:group='removed_FP'
            if group:groups[group].append(r)
        for group,rr in groups.items():
            if not rr:empty.append(dict(direction=direction,group=group));continue
            def h(r):return hashlib.sha256(('af-gallery-v1|'+direction+'|'+group+'|'+r['image']+'|'+str(r['seed'])+'|'+r['condition']).encode()).hexdigest()
            r=min(rr,key=h)
            chosen.append(dict(direction=direction,arm=arm,group=group,**r))
    save(OUT/'selected_cases.json',dict(rule='each direction x error-change group hash-first; F uncertain is not rescued',cases=chosen,empty_groups=empty))
    folder=OUT/'figures';folder.mkdir(exist_ok=True);pages=[]
    for page,start in enumerate(range(0,len(chosen),4),1):
        cc=chosen[start:start+4];fig,axes=plt.subplots(len(cc),6,figsize=(18,3.5*len(cc)),squeeze=False)
        for axesrow,r in zip(axes,cc):
            cls,seed,c,image,arm=r['class_name'],r['seed'],r['condition'],r['image'],r['arm']
            aa=load_maps(cls,seed,image,c,fits[cls][str(seed)]);g=ground_truth(samples[image],c)['gt']
            alias='AD' if arm in ['AD_P','E_mean','E_max','E_soft'] else arm
            base=aa['AD'];cand=aa[alias]
            tb=pixel[cls,seed,c,'AD'];tc=pixel[cls,seed,c,arm]
            rgb=stress(source_rgb(image),c)
            panels=[rgb,g,base,cand,base>tb,cand>tc]
            title=f"{r['direction']} {r['group']}\n{cls}/{Path(image).name} s{seed} {c}"
            titles=[title,'GT448',f'AD score={r["scores"]["AD"]:.4g} tau={tau[cls][str(seed)]["AD"]:.4g}',
                    f'{arm} score={r["scores"][arm]:.4g} tau={tau[cls][str(seed)][arm]:.4g}',f'AD pixel mask t={tb:.3g}',f'{arm} pixel mask t={tc:.3g}']
            for j,(ax,a,title) in enumerate(zip(axesrow,panels,titles)):
                ax.imshow(a,cmap='magma' if j in [2,3] else 'gray' if j else None)
                ax.set_title(title,fontsize=7);ax.axis('off')
            if r['direction']=='F':
                state=int(selective([r['scores']['AD']],tau[cls][str(seed)]['AD'],fits[cls][str(seed)]['AD']['scale'],.5)[0])
                axesrow[5].set_title('output='+['OK','NG','UNCERTAIN'][state]+' at delta0.5\nAD map unchanged; uncertain is not TP',fontsize=8)
        fig.suptitle('Fixed diagnostic cases; independent heatmap scales; pixel masks are not image-gated',fontsize=11)
        fig.text(.5,.005,'VisA: Zou et al., ECCV2022, CC BY4.0. Tiny defects may require original-resolution inspection.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.02,1,.97]);p=folder/f'cases_{page:02}.png';fig.savefig(p,dpi=120);plt.close(fig)
        pages.append(dict(path=str(p.relative_to(OUT)),sha256=sha(p),case_count=len(cc)))
    save(OUT/'gallery_receipt.json',dict(status='RENDERED_PENDING_VISUAL_REVIEW',pages=pages,cases=len(chosen),empty_groups=empty))

def report():
    assert read(OUT/'independent_verification.json')['status']=='PASS'
    assert read(OUT/'evaluation_receipt.json')['status']=='COMPLETE'
    for mode in ['dino','ac','joint']:assert read(OUT/f'benchmark_{mode}_receipt.json')['status']=='COMPLETE'
    m=read(OUT/'macro.json');cost=read(OUT/'cost_summary.json');srows=csvread(OUT/'selective_summary.csv')
    def v(c,a,k):return m[c][a][k]['mean']
    lines=['# D043：A–F六类三个seed有限筛选结果','',
        '固定矩阵已执行；结论限于六类已暴露development及预定合成光照/平移。backbone冻结，仅C训练轻量head；100 target-normal IDs/类（50fit/50threshold），未扩K或正常池。工程替换目标与课程完成要求分列，旧负结果保持。','',
        '**方向判断与强基线比较见 [RUN_CONCLUSION.md](RUN_CONCLUSION.md)。A的空间收益最明显，但相对AD-P仍多6个FP，亮光FPR也更高，尚不能无代价替换。**','',
        '## Clean结果与成本','',
        '六类macro后取三个seed均值；FP/FN为三个seed在同一960图上的重复决策之和。AD为原生AD_B1同50-normal阈值，不能与P1/P2的100-normal阈值或D040的AD-P混用。',
        '', '| 方向/臂 | I-AUROC % | I-AP % | Recall % | macro FPR % | FP/FN | Pixel AP % | small GT hit % | latency ms | bank MiB |',
        '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|']
    pairs=[('baseline','AD'),('prior control','AD_P'),('A','Amulti'),('A control','A672'),('A control','Ainterp'),('B','Bmask'),('B control','Bdilate'),
           ('C cutpaste','Ccutpaste'),('C scar','Cscar'),('C shuffled','Cshuffle'),('D','E_mean'),('D control','E_soft'),('D control','E_max'),
           ('E50','E50'),('E25','E25'),('E random50','Erandom')]
    for name,a in pairs:
        counts=m['clean'][a]['counts_sum_3seeds'];c=cost.get(a)
        latency='未单测' if c is None else f'{c["total_ms"]:.2f}'
        bank=48. if c is None else c['bank_mib']
        lines.append(f'| {name}/{a} | {100*v("clean",a,"image_auroc"):.3f} | {100*v("clean",a,"image_ap"):.3f} | {100*v("clean",a,"recall"):.3f} | {100*v("clean",a,"fpr"):.3f} | {counts["FP"]}/{counts["FN"]} | {100*v("clean",a,"pixel_ap"):.3f} | {100*v("clean",a,"small_region_hit_rate"):.3f} | {latency} | {bank:.2f} |')
    replay=read(OUT/'strong_control_replay.json')
    b2=replay['macro']['clean']
    lines+=['',f'补齐的预定AD-B2控制：AUROC{100*b2["image_auroc"]:.3f}%、Recall{100*b2["recall"]:.3f}%、macro FPR{100*b2["fpr"]:.3f}%，FP/FN{b2["FP"]}/{b2["FN"]}，联合TP{b2["joint_tp"]}；其地图/pixel指标与AD相同，延迟未单独测量，bank48MiB。额外72组CPU回放见ad_b2_control.csv，原21臂冻结结果不改。']
    lines+=['','small GT hit为原始GT组件≤196等效448像素的宽松任意像素命中；不是完整定位。像素operating阈值也由共同50 threshold normals确定，不能与旧100-normal像素阈值直接比较命中数。完整SD、各seed/类别、AUPRO、覆盖与联合TP见macro.json/per_class.csv。','',
            '## 固定clean阈值的鲁棒性','', '| 臂 | dim FPR / Recall % | bright FPR / Recall % | shift FPR / Recall % | worst class×seed FPR % |', '|---|---:|---:|---:|---:|']
    for a in ['AD','AD_P','Amulti','Bmask','Bdilate','Ccutpaste','Cscar','E_mean','E50','E25','Erandom']:
        values=[f'{100*v(c,a,"fpr"):.2f} / {100*v(c,a,"recall"):.2f}' for c in CONDITIONS[1:]]
        worst=max(m[c][a]['worst_class_fpr'] for c in CONDITIONS)
        lines.append('| '+a+' | '+' | '.join(values)+f' | {100*worst:.2f} |')
    lines+=['',f'局部最大值强对照AD-B2的dim/bright/shift FPR分别为{100*replay["macro"]["dim_070"]["fpr"]:.2f}/{100*replay["macro"]["bright_130"]["fpr"]:.2f}/{100*replay["macro"]["shift_12_m8"]["fpr"]:.2f}%，Recall为{100*replay["macro"]["dim_070"]["recall"]:.2f}/{100*replay["macro"]["bright_130"]["recall"]:.2f}/{100*replay["macro"]["shift_12_m8"]["recall"]:.2f}%；图仅展示主臂子集，完整强对照与配对区间另表。']
    lines+=['','![robustness](figures/robustness.png)','','完整clean→error flips见stress_flips.csv；paired_deltas.csv给同图共享重采样的条件区间。真实视角/自然背景变化、未见类别泛化及另外六类尚未评价。合成平移裁切GT已单列，不能将不可见部分计为检测恢复。','',
            '## F：三态决策与复核代价','', '| condition / expert, delta0.5 | coverage % | accepted error risk % | random risk@same coverage % | auto NG FP | auto OK FN | uncertain normal/anomaly |', '|---|---:|---:|---:|---:|---:|---|']
    for r in srows:
        if float(r['delta'])!=.5:continue
        lines.append(f'| {r["condition"]}/{r["arm"]} | {100*float(r["coverage"]):.2f} | {100*float(r["risk"]):.2f} | {100*float(r["random_risk"]):.2f} | {r["FP_NG"]} | {r["FN_OK"]} | {r["uncertain_normal"]}/{r["uncertain_anomaly"]} |')
    prep=cost['_preparation'];receipt=read(OUT/'score_receipt.json');ev=read(OUT/'evaluation_receipt.json');verification=read(OUT/'independent_verification.json')
    lines+=['','![risk coverage](figures/risk_coverage.png)','','UNCERTAIN不是TP，也不默认由人工正确解决。delta=0/.25/.5/1全部预定结果见selective.csv；未根据测试曲线挑delta。随机对照仅以label-blind固定hash匹配实际accepted数量，是cohort匹配诊断，不是部署策略。','',
            '## 成本、精度和证据边界','',
            f'- 18个bank的50% coreset构建总时间{prep["coreset_seconds_sum"]:.2f}s；构建阶段单进程allocated峰值{prep["peak_coreset_mib"]:.1f}MiB。压缩的临时显存/一次性开销不等于部署bank大小。',
            f'- C共{prep["heads"]}个head，每个{prep["head_parameters"]}参数、200更新，总{prep["head_updates"]}更新，head训练时间合计{prep["heads_training_seconds_sum"]:.2f}s；synthetic生成/encoder时间另列在feature metadata，不隐入“训练免费”。每个seed仅4原始normal来源。',
            f'- 预测/合成阶段新DINO image forward {receipt["new_dino_forwards"]}，新AC image forward {receipt["new_ac_forwards"]}；fresh成本测试另有DINO2880、AC600次（含warmup），不将这些额外计算隐去。GPU资源/其他PID记录于运行回执。batch1 fresh8图/类/seed、2 warmup，分开实测单模型和双模型；峰值排除CUDA context和其他进程。',
            f'- F复用底层模型成本，额外CPU三态dispatch实测平均{cost["_selective_cpu"]["mean_dispatch_us"]:.3f}µs/图；不含人工复核时间，复核负担由uncertain数量单列。',
            f'- 共有{ev["class_arm_rows"]}组class×seed×condition×arm指标。nested65536/131072敏感性及确定性normal+anomaly exact子集检查，{ev["exact_repairs"]}个独立地图配置使用全量exact替换（地图别名复用相同精确值）；敏感性不是形式误差上界。',
            f'- 独立复核{verification["baseline_score_pairs"]}个旧分数、{verification["raw_predictions"]}份raw预测、54head来源/更新及全部拒判计数通过；旧输入和新feature内容重新核对。k-center全部indices及嵌套关系已查，greedy前16步独立复算。',
            '- 所有参数、合成生成器、normal阈值和扰动先冻结；分数全部导出后才统一评价真实GT。bootstrap条件于这些冻结选择，不覆盖A–F探索/选择偏差，三个seed不是独立图像扩样。',
            '- A672由448 canonical RGB放大，测试的是更密patch网格，不声称恢复原图细节。B沿用原版PCA实现，不能由一个过滤结果否定所有分割方法。C的两种synthetic及shuffle均保留，synthetic验证不能替代real迁移。',
            '- D本轮复用E-mean不改变D040原E-soft主候选未达标的历史；所有融合地图仍为AD。F风险下降必须同时看coverage、异常拒判量和人工负担。','',
            '![efficiency](figures/efficiency.png)','','效率图AUROC纵轴局部放大，所有压缩点差值不足0.11pp；区间跨0，不能视觉夸大差异。计时有其他GPU训练并发，小幅延迟差仅是本环境观察，不能据此声称C head有额外加速。鲁棒性图error bars为三个reference seed的sample SD。','',
            '补充核验见numeric_audit.json（含6次额外AC oracle forward）、visibility_audit.json及visible_anomaly_metrics.csv。固定synthetic样例显示PCA proxy可包括背景/边界，见synthetic_visual_receipt.json；生成器未据结果改变。','',
            '## 文件与复现','',
            '- execution_protocol.json、input_audit.json、score_receipt.json：先冻结的方案、输入与预测。',
            '- per_class.csv、macro.json、paired_deltas.csv、stress_flips.csv、selective.csv：完整主结果、条件区间和拒判。',
            '- benchmark_*.csv、cost_summary.json：fresh实测成本；原始bank/head/feature位于runs/course_p3_af_v1。',
            '- independent_verification.json、evaluation_receipt.json：数值/计数/来源复核。',
            '- selected_cases.json、gallery_receipt.json、figures/cases_*.png：固定诊断案例；视觉审阅状态另见visual_review_receipt.json，渲染不等于已审阅。','',
            '服务器复现先读docs/P3_AF_EXECUTION.md及固定执行协议。已有产物不得覆写；本结果不是最终报告、公开发布、课程提交或独立泛化确认。','']
    (OUT/'README.md').write_text('\n'.join(lines))
    save(OUT/'report_receipt.json',dict(status='COMPLETE',report_sha256=sha(OUT/'README.md'),source_sha256=sha(Path(__file__)),created_unix=time.time()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['figures','gallery','report']);a=p.parse_args()
    {'figures':figures,'gallery':gallery,'report':report}[a.stage]()
