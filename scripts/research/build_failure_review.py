"""Read-only presentation and calibration-normal controls for the failure atlas.

All new numbers are post-hoc descriptive controls. No new threshold or detector.
The frozen primary output directory is never written.
"""
import argparse
import csv
import html
import json
import os
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from analyze_image_failures import read, sha, save, font, fit_image, native_map, overlay


def main(protocol_path, results, output):
    assert not output.exists()
    p=read(protocol_path);receipt=read(results/'receipt.json')
    assert receipt['protocol_sha256']==sha(protocol_path)
    assert sha(Path(__file__).with_name('analyze_image_failures.py'))==p['script_sha256']
    for name,h in receipt['output_sha256'].items():assert sha(results/name)==h,name
    source=Path(p['source_run']);data=Path(p['data_root'])
    records=list(csv.DictReader((results/'per_record.csv').open()))
    cal=list(csv.DictReader((results/'calibration.csv').open()))
    cases=read(results/'cases.json');cal_summary=read(results/'calibration_summary.json')
    parent=read(source/'cohort.json');manifest=read(source/'predictions/manifest.json')
    lookup={(r['image'],r['seed']):r for r in manifest}
    output.mkdir();(output/'calibration_details').mkdir()
    bound={str(protocol_path):sha(protocol_path),str(results/'receipt.json'):sha(results/'receipt.json')}
    thresholds={(r['class_name'],r['seed']):r['threshold'] for r in cal_summary}
    tail_ids={r[k] for r in cal_summary for k in ['second_largest_id','largest_id']}
    cal_peaks=[];tails=[]
    for cls in p['classes']:
        ids=sorted({r['id'] for r in cal if r['class_name']==cls})
        vmax=1.5*max(thresholds[cls,s] for s in p['seeds'])
        for image in ids:
            image_path=data/image;assert sha(image_path)==parent['identities'][image]['sha256']
            bound[str(image_path)]=sha(image_path)
            rgb=np.asarray(Image.open(image_path).convert('RGB'));hw=rgb.shape[:2]
            tiles=[fit_image(rgb)];maps=[];scores=[]
            for seed in p['seeds']:
                rec=lookup[image,seed];path=source/'predictions'/rec['file'];assert sha(path)==rec['sha256']
                bound[str(path)]=rec['sha256']
                with np.load(path) as z: grid=z['grid_scores'][0].copy();score=float(z['image_scores'][0])
                values=native_map(grid,hw);maps.append(values);scores.append(score)
                peak=np.unravel_index(values.argmax(),hw)
                cal_peaks.append(dict(id=image,class_name=cls,seed=seed,score=score,native_max=float(values.max()),
                                      native_peak_y=int(peak[0]),native_peak_x=int(peak[1])))
                tiles.append(fit_image(overlay(rgb,values,vmax)))
            if image in tail_ids:
                card=Image.new('RGB',(1280,620),'white');draw=ImageDraw.Draw(card)
                draw.text((8,3),f'{cls} cal NORMAL {Path(image).name} | selected as top-two cal score in >=1 seed; label unchanged',font=font(14),fill='black')
                for c,tile in enumerate(tiles):
                    card.paste(tile,(c*320+5,52))
                    label='Calibration normal / RGB' if not c else f'seed{c-1}: score {scores[c-1]:.4f}, tau {thresholds[cls,c-1]:.4f}'
                    draw.text((c*320+5,29),label,font=font(13),fill='black')
                y,x=np.unravel_index(maps[0].argmax(),hw);side=int(min(hw)*.2)
                ya,yb=max(0,y-side//2),min(hw[0],y+side//2);xa,xb=max(0,x-side//2),min(hw[1],x+side//2)
                draw.text((8,278),'Seed0 maximum-response crop. No anomaly GT; appearance does not change the normal label.',font=font(14),fill='black')
                crop=[rgb[ya:yb,xa:xb]]+[overlay(rgb,m,vmax)[ya:yb,xa:xb] for m in maps]
                for c,a in enumerate(crop):card.paste(fit_image(a,(310,300)),(c*320+5,307))
                file=f'calibration_details/{cls}_N_{Path(image).stem}.jpg';card.save(output/file,quality=92)
                tails.append(dict(id=image,file=file,selection='Top-two calibration image score in at least one reference group'))
        # All reference identities, keeping each seed's actual four normal sources.
        card=Image.new('RGB',(1280,860),'white');draw=ImageDraw.Draw(card)
        draw.text((8,4),f'{cls}: all 3 groups of K4 normal reference originals (rotations omitted)',font=font(17),fill='black')
        for seed in p['seeds']:
            for col,image in enumerate(parent['references'][cls][str(seed)]):
                path=data/image;assert sha(path)==parent['identities'][image]['sha256'];bound[str(path)]=sha(path)
                x=col*320;y=45+seed*270
                draw.text((x+5,y),f'seed{seed} / {Path(image).name}',font=font(15),fill='black')
                card.paste(fit_image(np.asarray(Image.open(path).convert('RGB'))),(x+5,y+30))
        card.save(output/f'{cls}_references.jpg',quality=90)
    # Add the 20 calibration normals to the 32 query normals as a diagnostic
    # tail control. No value from this calculation becomes a detector threshold.
    peak_comparison=[]
    for row in records:
        if row['label']!='1' or row['alarm']!='False':continue
        cls=row['class_name'];seed=int(row['seed']);peak=float(row['native_gt_max'])
        cq=[float(r['native_max']) for r in records if r['class_name']==cls and int(r['seed'])==seed and r['label']=='0']
        cc=[r['native_max'] for r in cal_peaks if r['class_name']==cls and r['seed']==seed]
        assert len(cq)==32 and len(cc)==20
        peak_comparison.append(dict(id=row['id'],seed=seed,gt_peak=peak,
            query_normals_below=sum(peak>v for v in cq),cal_normals_below=sum(peak>v for v in cc),
            all_52_below=all(peak>v for v in cq+cc),max_cal_normal_peak=max(cc)))
    save(output/'calibration_peak_controls.json',dict(status='POSTHOC_DIAGNOSTIC',calibration_peaks=cal_peaks,
        fn_peak_comparisons=peak_comparison,fn_gt_peak_beats_all_52_normals=sum(r['all_52_below'] for r in peak_comparison),
        note='GT-selected peak is an oracle diagnostic, not a deployable score. All52 normals include calibration+query controls, no fitting.'))
    save(output/'calibration_tail_manifest.json',tails)
    # Empirical CDFs preserve the original score scale; no chosen query threshold.
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    for ci,cls in enumerate(p['classes']):
        for seed in p['seeds']:
            ax=axes[ci,seed]
            groups=[('cal normal (20)',[float(r['score']) for r in cal if r['class_name']==cls and int(r['seed'])==seed],'#2471a3'),
                    ('query normal (32)',[float(r['score']) for r in records if r['class_name']==cls and int(r['seed'])==seed and r['label']=='0'],'#198754'),
                    ('query anomaly (32)',[float(r['score']) for r in records if r['class_name']==cls and int(r['seed'])==seed and r['label']=='1'],'#c0392b')]
            for title,values,color in groups:
                values=np.sort(values);ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',label=title,color=color)
            ax.axvline(thresholds[cls,seed],color='black',linestyle='--',label='fixed cal20 q95')
            ax.set(title=f'{cls}, reference group {seed}',xlabel='Original image score',ylabel='Empirical CDF',ylim=(0,1.02));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.savefig(output/'score_distributions.png',dpi=150);plt.close(fig)
    labels={'persistent_FN':'三组持续漏检','reference_flip_FN':'参考变化时漏检','persistent_FP':'三组持续误报','reference_flip_FP':'参考变化时误报','stable_TP':'三组均检出','stable_TN':'三组均正常'}
    indexed={(r['id'],int(r['seed'])):r for r in records}
    by_id={c['id']:c for c in cases}

    def figure(c):
        offset=45+(c['atlas_row']-1)*265
        return f'<svg viewBox="0 {offset} 1280 265" role="img" aria-label="{html.escape(c["id"])}"><image href="../results/{c["atlas_file"]}" x="0" y="0" width="1280" height="2180"/></svg>'

    content=[];matched=[]
    for c in sorted(cases,key=lambda x:(-x['failures'],x['class_name'],-x['label'],x['id'])):
        rows=[indexed[c['id'],s] for s in p['seeds']]
        candidates=[x for x in cases if x['class_name']==c['class_name'] and x['category']=='stable_TN' and x['id']!=c['id']]
        mean_ratio=np.mean([float(r['score_over_threshold']) for r in rows])
        chosen=min(candidates,key=lambda x:(abs(np.mean([float(indexed[x['id'],s]['score_over_threshold']) for s in p['seeds']])-mean_ratio),x['id']))
        matched.append(dict(id=c['id'],control_id=chosen['id'],selection='Closest mean score/threshold among same-class stable query normals; diagnostic selection, not causal matching'))
        table='<table><tr><th>参考组</th><th>score / threshold</th><th>判定</th><th>高于多少正常图 /32</th><th>top-k与GT相交格</th><th>GT峰值高于多少正常全图峰值 /32</th></tr>'
        for r in rows:
            table+=f'<tr><td>{r["seed"]}</td><td>{float(r["score"]):.5f} / {float(r["threshold"]):.5f}</td><td>{"NG" if r["alarm"]=="True" else "OK"}</td><td>{r["normal_scores_below"]}</td><td>{r["topk_gt_intersection_cells"]} / {r["topk_cells"]}</td><td>{r["native_gt_peak_exceeds_normal_max_count"] or "—"}</td></tr>'
        table+='</table>'
        body=f'{figure(c)}{table}<p>GT面积：{c["gt_fraction"]*100:.4f}%；报警模式(seed0/1/2)：{c["alarm_pattern"]}。正常图的GT为全零，GT重合统计不用于判断正常热点。</p>'
        if c['detail_file']:body+=f'<p><a href="../results/{c["detail_file"]}">打开失败细节图</a></p>'
        if c['failures']:
            body+=f'<details><summary>正常对照：{html.escape(chosen["key"])}（按平均score/threshold接近选取，非因果匹配）</summary>{figure(chosen)}</details>'
        content.append(f'<details class="case" data-category="{c["category"]}" data-label="{c["label"]}" data-search="{html.escape(c["id"])}"><summary>{html.escape(c["key"])} · {labels[c["category"]]} · {c["failures"]}/3错误</summary>{body}</details>')
    save(output/'matched_normal_controls.json',matched)
    tail_links=''.join(f'<li><a href="{r["file"]}">{html.escape(r["id"])}</a></li>' for r in tails)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>逐图失败与正常对照</title>
<style>body{max-width:1320px;margin:32px auto;padding:0 18px;font:16px/1.65 system-ui;color:#17202a;background:#f7f8fa}h1{font-size:28px}summary{cursor:pointer;font-weight:600;padding:12px}details.case{background:white;border:1px solid #d7dce0;border-radius:8px;margin:10px 0;padding:0 12px}svg,img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border-bottom:1px solid #ddd;text-align:left;padding:7px}input,select{font:inherit;padding:8px;margin:5px}a{color:#1565c0}.note{border-left:4px solid #8797a4;padding:10px 16px;background:white}nav{position:sticky;top:0;background:#f7f8fa;padding:6px;z-index:2}</style>
<h1>逐图失败与正常对照</h1><p>128张历史开发图：64正常、64异常；每图3组K4参考。官方共51次漏检、4次误报，涉及22张异常和2张正常。全部图均可查看。</p>
<p class="note">这是一份事后诊断材料。热图红线是GT标注，不是模型输出；每类所有图共用cal-only颜色尺度。参考变化、阈值变化及GT峰值是解释证据，不能据此重选测试阈值或声称新方法有效。AI目视记录不替代人工标注。</p>
<details><summary>查看原始分数分布与固定阈值</summary><img src="score_distributions.png"></details>
<details><summary>校准正常尾部与参考原图</summary><ul>'''+tail_links+'''</ul><p><a href="capsules_references.jpg">capsules全部参考</a> · <a href="cashew_references.jpg">cashew全部参考</a></p></details>
<nav><input id="search" placeholder="搜索类别或编号"><select id="category"><option value="all">全部128图</option>'''+''.join(f'<option value="{k}">{v}</option>' for k,v in labels.items())+'''</select><select id="label"><option value="all">正常＋异常</option><option value="0">仅正常图</option><option value="1">仅异常图</option></select><span id="count"></span></nav>'''+''.join(content)+'''
<script>const els=[...document.querySelectorAll('.case')];function filter(){let n=0;for(const e of els){let ok=(category.value==='all'||e.dataset.category===category.value)&&(label.value==='all'||e.dataset.label===label.value)&&e.dataset.search.toLowerCase().includes(search.value.toLowerCase());e.hidden=!ok;if(ok)n++;}document.querySelector('#count').textContent=n+' 张图';}const search=document.querySelector('#search'),category=document.querySelector('#category'),label=document.querySelector('#label');[search,category,label].forEach(e=>e.addEventListener('input',filter));filter();</script></html>'''
    (output/'index.html').write_text(page)
    for path,h in bound.items():assert sha(path)==h
    save(output/'receipt.json',dict(status='COMPLETE_PRESENTATION_AND_POSTHOC_CONTROLS',script_sha256=sha(__file__),
         primary_receipt_sha256=sha(results/'receipt.json'),primary_script_sha256=p['script_sha256'],input_sha256=bound,
         output_sha256={str(f.relative_to(output)):sha(f) for f in output.rglob('*') if f.is_file()},
         new_encoder_forwards=0,nearest_neighbor_calls=0,calibration_map_records=len(cal_peaks),
         primary_output_unchanged=all(sha(results/n)==h for n,h in receipt['output_sha256'].items())))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--results',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();main(a.protocol,a.results,a.output)
