"""Descriptive stratification of pinned I-BADAS author scores; no detector fitting."""
import argparse, collections, csv, hashlib, json
from pathlib import Path

def main(root, out):
    manifest=json.loads((root/'manifest.json').read_text())
    for f in manifest['files']:
        assert hashlib.sha256((root/f['path']).read_bytes()).hexdigest()==f['sha256']
    lookup={}
    for p in sorted(root.glob('test/*/annotations.coco.json')):
        x=json.loads(p.read_text());cats={c['id']:c['name'] for c in x['categories']};ann=collections.defaultdict(list)
        for a in x['annotations']:ann[a['image_id']].append(a)
        for im in x['images']:
            aa=ann[im['id']];res=[a for a in aa if cats[a['category_id']]=='residual_content'];nui=[a for a in aa if cats[a['category_id']].startswith('nuisance_')]
            key=p.parent.name+'/'+im['file_name'];assert key not in lookup
            area=max((a['area'] for a in res),default=0)/(im['width']*im['height'])
            lookup[key]=dict(scene=p.parent.name,label=im['classification'],residual_annotations=len(res),nuisance_annotations=len(nui),largest_residual_area_fraction=area,size_bin='<=1%' if area<=.01 else '1-5%' if area<=.05 else '5-20%' if area<=.2 else '>20%')
    rows=list(csv.DictReader((root/'scripts/conf_matrix/per_image_three_class_predictions_best_validation.csv').open()));groups=collections.defaultdict(list)
    for r in rows:
        if r['family']=='RGB':groups[r['model'],r['variant']].append(r)
    results=[];case_rows=[];disagreements=[]
    for (model,variant),rr in sorted(groups.items()):
        cells=collections.defaultdict(lambda:dict(n=0,tp=0));controls=collections.Counter();unique=set()
        for r in rr:
            parts=r['image_key'].split('/');key=parts[0][:6]+'/'+ '/'.join(parts[1:]);assert key not in unique;unique.add(key);im=lookup[key]
            expected={'empty_clean':'good','empty_dirty':'nuisance','non_empty':'residual'}[im['label']];assert expected==r['ground_truth_class']
            if expected!='residual':
                controls[expected+'_n']+=1;controls[expected+'_pred_residual']+=r['predicted_class']=='residual';continue
            if not im['residual_annotations']:
                disagreements.append(dict(model=model,variant=variant,image=key,issue='non_empty with no residual annotation'));continue
            group='cooccurring' if im['nuisance_annotations'] else 'residual_only';tp=int(r['predicted_class']=='residual')
            cell=cells[im['scene'],im['size_bin'],group];cell['n']+=1;cell['tp']+=tp
            case_rows.append(dict(model=model,variant=variant,image=key,group=group,tp=tp,**im))
        summaries={}
        for g in ['residual_only','cooccurring']:
            n=sum(v['n'] for k,v in cells.items() if k[2]==g);tp=sum(v['tp'] for k,v in cells.items() if k[2]==g)
            summaries[g]=dict(n=n,tp=tp,recall=tp/n if n else None)
        strata=[];weighted=0;weight=0;covered=collections.Counter()
        for scene in sorted({v['scene'] for v in lookup.values()}):
            for size in ['<=1%','1-5%','5-20%','>20%']:
                a=cells[scene,size,'residual_only'];b=cells[scene,size,'cooccurring'];shared=a['n']>0 and b['n']>0
                diff=b['tp']/b['n']-a['tp']/a['n'] if shared else None
                strata.append(dict(scene=scene,size_bin=size,residual_only=a,cooccurring=b,shared=shared,recall_difference=diff))
                if shared:
                    w=a['n']+b['n'];weighted+=w*diff;weight+=w;covered['residual_only']+=a['n'];covered['cooccurring']+=b['n']
        results.append(dict(model=model,variant=variant,groups=summaries,normal_controls=dict(controls),strata=strata,shared_support=dict(cells=sum(s['shared'] for s in strata),covered=dict(covered),total_weight=weight,standardized_recall_difference=weighted/weight if weight else None)))
    result=dict(status='DESCRIPTIVE_ASSOCIATION_ONLY_NOT_CAUSAL',results=results,annotation_disagreements=disagreements,case_rows=case_rows,source_manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),limits=['Size is largest annotated component, not total anomaly size or visibility.','Conditioning does not remove pose, material, defect identity or scene difficulty confounding.','Repeated physical identity unknown; no IID confidence or significance claim.','Author validation selection and unknown K/normal budget retained.'],new_forwards=0)
    with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    for r in results:print(json.dumps({k:v for k,v in r.items() if k!='strata'}))
    print('annotation_disagreements',len(disagreements))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.root,a.out)
