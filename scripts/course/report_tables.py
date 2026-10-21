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
    pipeline_diagram(figs)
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
    stress_figure(figs)
    metadata=dict(status='PARTIAL_TABLES' if partial else 'TABLES_GENERATED_AWAITING_FULL_ARTIFACT_QA',protocol_sha256=sha(PROTOCOL),manifest_sha256=sha(MANIFEST),rows=len(rows),per_class_rows=len(raw),files={str(path.relative_to(OUT)):sha(path) for folder in [tables,figs] for path in folder.iterdir() if path.is_file()})
    save(OUT/'table_generation_receipt.json',metadata)


def pipeline_diagram(folder):
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(14,6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    lanes=[('Template\nbaseline','#235789',['Query + 4 normal\nreference images','Nearest template\n+ ECC alignment','RGB residual\n+ Gaussian sigma4','Top1% image score\n+ operating mask']),('Convolutional\nautoencoder','#a54800',['Query + ConvAE\nfit on normals','Normal-val\ncheckpoint','Reconstruction MSE\n+ Gaussian sigma4','Top1% image score\n+ pixel heatmap']),('AnomalyDINO','#21633e',['Query + K normal\nreference images','Frozen DINOv2\n+ 8-view bank','PCA query mask\n+ cosine 1NN','Native top1% score\n+ resized heatmap']),('AnomalyCLIP','#74408e',['Query + transferred\nnormal/abnormal prompts','Frozen CLIP\nwith DPAM','Global and local\ntext similarities','Global image score\n+ local heatmap'])]
    for y,(title,color,nodes) in zip([.79,.57,.35,.13],lanes):
        ax.text(.005,y+.075,title,color=color,fontsize=15,weight='bold',va='center')
        for i,text in enumerate(nodes):
            x=.20+i*.20
            ax.add_patch(FancyBboxPatch((x,y),.18,.15,boxstyle='round,pad=0.008',edgecolor=color,facecolor=color+'12',linewidth=1.5))
            ax.text(x+.09,y+.075,text,fontsize=12.5,ha='center',va='center')
            if i<3:ax.annotate('',xy=(x+.195,y+.075),xytext=(x+.182,y+.075),arrowprops=dict(arrowstyle='->',color=color,lw=1.5))
    ax.text(.5,.035,'Shared primary RGB frame: 448 x 448. Operating thresholds: 100 disjoint normal calibration images per class.',ha='center',fontsize=12)
    fig.tight_layout();fig.savefig(folder/'baseline_pipeline.png',dpi=220,bbox_inches='tight');fig.savefig(folder/'baseline_pipeline.svg',bbox_inches='tight');plt.close(fig)


def stress_figure(folder):
    path=OUT/'p1_stress.json'
    if not path.exists():return
    data=read(path);methods=['template_common448','template_noalign_common448','ae_common448'];conditions=['clean','dim_070','bright_130','shift_12_m8'];lookup={(r['configuration'],r['condition']):r for r in data['summary']}
    fig,ax=plt.subplots(figsize=(9,4.3));x=np.arange(4);width=.24
    for i,(cid,title,color) in enumerate(zip(methods,['Template + ECC','Template, no alignment','Conv. AE'],['#235789','#7a7a7a','#a54800'])):
        values=[lookup[cid,c] for c in conditions];means=np.array([v['fpr'] for v in values])*100
        lower=means-np.array([v['wilson95'][0] for v in values])*100;upper=np.array([v['wilson95'][1] for v in values])*100-means
        ax.bar(x+(i-1)*width,means,width,label=title,color=color,yerr=np.stack([lower,upper]),capsize=2)
    ax.set_xticks(x,['Clean','Brightness x0.7','Brightness x1.3','Shift (+12,-8)px']);ax.set_ylabel('False-alarm rate on 48 normal images (%)');ax.set_ylim(0,100);ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('Part 1: paired synthetic sensitivity at unchanged clean-normal thresholds');fig.tight_layout();fig.savefig(folder/'p1_normal_stress.png',dpi=220);fig.savefig(folder/'p1_normal_stress.svg');plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args();main(args.partial)
