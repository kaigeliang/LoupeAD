"""Generate report-ready tables/figures from verified complete benchmark exports."""
from pathlib import Path
import argparse,csv,sys,gzip
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.course.common import RUN,PROTOCOL,MANIFEST,read,save,sha,protocol,config_id
OUT=ROOT/'research/outputs/course_p1p2'
METRICS=['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_005','aupro_030','fpr','recall']


def write_csv(path,rows,columns):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)


def main(partial=False):
    p,m=protocol();metrics=read(OUT/'metrics_by_class.json');summary=read(OUT/'summary.json');receipt=read(OUT/'evaluation_receipt.json')
    if not partial:assert receipt['status']=='ALL_CONFIGURATIONS_EVALUATED' and not receipt['binning_review_required']
    tables=OUT/'tables';figs=OUT/'figures';tables.mkdir(exist_ok=True);figs.mkdir(exist_ok=True)
    # Full per-image/region metadata is retained on server; portable compressed
    # CSVs are tracked instead of very large pretty-printed JSON intermediates.
    for source,filename in [('predictions.json','per_image_predictions.csv.gz'),('original_components.json','original_component_sensitivity.csv.gz')]:
        path=OUT/source
        if not path.exists():continue
        values=read(path)
        if not values:continue
        columns=[k for k in values[0] if k not in ['timing','extra']]
        with gzip.open(tables/filename,'wt',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(values)
    raw=[]
    for cid,classes in metrics.items():
        for cls,v in classes.items():raw.append(dict(configuration=cid,class_name=cls,**{n:v[n] for n in METRICS},fpr_ci_low=v['fpr_wilson95'][0],fpr_ci_high=v['fpr_wilson95'][1],normal_test_images=v['normal_images'],anomaly_test_images=v['anomaly_images'],normal_calibration_images=v['calibration_normals'],image_threshold=v['threshold'],pixel_threshold=v['map_threshold'],histogram_bins=v['histogram_bins']))
    write_csv(tables/'per_class_all_configurations.csv',raw,list(raw[0]))
    rows=[]
    for method in ['template','template_noalign','ae','ac']:
        cid=config_id(method)
        if cid in summary:
            rows.append(dict(method=method,track='common448',shot=4 if method.startswith('template') else 0,reference_seed_runs=1,**{n+'_mean':summary[cid][n] for n in METRICS},**{n+'_std':None for n in METRICS}))
    cid=config_id('ac','native_ac518')
    if cid in summary:rows.append(dict(method='ac',track='native_ac518',shot=0,reference_seed_runs=1,**{n+'_mean':summary[cid][n] for n in METRICS},**{n+'_std':None for n in METRICS}))
    for track in ['common448','native_ad448']:
        for k in p['shots']:
            ids=[config_id('ad',track,k,seed) for seed in p['seeds']]
            if not all(cid in summary for cid in ids):continue
            r=dict(method='ad',track=track,shot=k,reference_seed_runs=3)
            for n in METRICS:
                values=[summary[cid][n] for cid in ids];r[n+'_mean']=float(np.mean(values));r[n+'_std']=float(np.std(values,ddof=1))
            rows.append(r)
    write_csv(tables/'macro_mean_std.csv',rows,list(rows[0]))
    per_class=[]
    for track in ['common448','native_ad448']:
        for cls in m['classes']:
            for k in p['shots']:
                ids=[config_id('ad',track,k,seed) for seed in p['seeds']]
                if not all(cid in metrics and cls in metrics[cid] for cid in ids):continue
                r=dict(class_name=cls,track=track,shot=k)
                for n in METRICS:
                    values=[metrics[cid][cls][n] for cid in ids];r[n+'_mean']=float(np.mean(values));r[n+'_std']=float(np.std(values,ddof=1))
                per_class.append(r)
    if per_class:write_csv(tables/'ad_per_class_mean_std.csv',per_class,list(per_class[0]))
    # LaTeX snippet is separate from protected report sources.
    lines=[r'\begin{tabular}{lrrrrrrr}',r'\toprule',r'Method & I-AUROC & I-AP & P-AUROC & P-AP & PRO@.30 & FPR & Recall \\',r'\midrule']
    for r in rows:
        if r['track']!='common448' or r['method']=='ad' and r['shot']!=4:continue
        title={'template':'Template + ECC (K=4)','template_noalign':'Template, no alignment (K=4)','ae':'Conv. autoencoder','ac':'AnomalyCLIP','ad':'AnomalyDINO (K=4)'}[r['method']]
        values=[]
        for n in ['image_auroc','image_ap','pixel_auroc','pixel_ap','aupro_030','fpr','recall']:
            value=f'{100*r[n+"_mean"]:.2f}'
            if r[n+'_std'] is not None:value+=r' $\pm$ '+f'{100*r[n+"_std"]:.2f}'
            values.append(value)
        lines.append(title+' & '+' & '.join(values)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',r'% Percentages; sample std over reference seeds only for AD. FPR uses 100 extra calibration normals/class. AE uses its disclosed normal training pool.'])
    (tables/'primary_comparison.tex').write_text('\n'.join(lines)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':200})
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,n,label in zip(axes.flat,['image_auroc','pixel_ap','aupro_030','fpr'],['Image AUROC (%)','Pixel AP (%)','AUPRO@0.30 (%)','FPR at normal-only threshold (%)']):
        for track,color in [('common448','#235789'),('native_ad448','#a54800')]:
            rr=[r for r in rows if r['method']=='ad' and r['track']==track]
            if not rr:continue
            x=np.array([r['shot'] for r in rr]);y=np.array([r[n+'_mean']*100 for r in rr]);std=np.array([r[n+'_std']*100 for r in rr])
            ax.plot(x,y,'o-',color=color,label='AD, shared 448x448' if track=='common448' else 'AD, official short edge448');ax.fill_between(x,np.clip(y-std,0,100),np.clip(y+std,0,100),color=color,alpha=.15)
        ax.set_xticks(p['shots']);ax.set_xlabel('Normal reference images (K)');ax.set_ylabel(label);ax.grid(alpha=.2)
    axes[0,0].legend();fig.suptitle('Six-class VisA: three random reference selections (mean ± sample SD)'+(' — PARTIAL' if partial else ''));fig.tight_layout();fig.savefig(figs/'ad_shot_curves.png');fig.savefig(figs/'ad_shot_curves.svg');plt.close(fig)
    curves=[]
    for cls in m['classes']:
        path=RUN/'ae'/cls/'learning_curve.json'
        if path.exists():curves.append((cls,read(path)))
    if curves:
        fig,axes=plt.subplots(2,3,figsize=(12,6))
        for ax,(cls,history) in zip(axes.flat,curves):
            ax.plot([r['epoch'] for r in history],[r['train_mse'] for r in history],label='Train (normal)');ax.plot([r['epoch'] for r in history],[r['validation_normal_mse'] for r in history],label='Validation (normal)');ax.set_title(cls);ax.set_yscale('log');ax.set_xlabel('Epoch');ax.set_ylabel('RGB MSE')
        axes[0,0].legend();fig.tight_layout();fig.savefig(figs/'ae_learning_curves.png');fig.savefig(figs/'ae_learning_curves.svg');plt.close(fig)
    metadata=dict(status='PARTIAL_TABLES' if partial else 'TABLES_GENERATED_AWAITING_FULL_ARTIFACT_QA',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),rows=len(rows),per_class_rows=len(raw),files={str(path.relative_to(OUT)):sha(path) for folder in [tables,figs] for path in folder.iterdir() if path.is_file()})
    save(OUT/'table_generation_receipt.json',metadata)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args();main(args.partial)
