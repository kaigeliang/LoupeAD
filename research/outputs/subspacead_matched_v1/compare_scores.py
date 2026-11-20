"""Compare matched score files; only complete categories contribute to complete macro."""
import argparse,csv,gzip,json,math,pathlib

def stats(data):
    neg=sorted((v for y,v in data if y==0),reverse=True)
    pos=[v for y,v in data if y==1]
    if len(neg)<6 or not pos or not all(math.isfinite(s) for _,s in data): raise ValueError('invalid scores')
    t=(neg[4]+neg[5])/2
    auc=sum((x>y)+0.5*(x==y) for x in pos for y in neg)/(len(pos)*len(neg))
    return {'auroc':auc,'tp':sum(x>t for x in pos),'fp':sum(x>t for x in neg),'threshold':t,'positive':len(pos),'normal':len(neg),'boundary_tie':neg[4]==neg[5]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',type=pathlib.Path,required=True);p.add_argument('--evidence',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True); a=p.parse_args()
    frozen={}
    for c in ('original','added'):
        with gzip.open(a.evidence/c/'test_scores.json.gz','rt') as f:frozen.update(json.load(f))
    allrows=[]
    for f in sorted(a.results.rglob('*_scores.csv')):
        if not (f.parent / 'benchmark_results.csv').is_file(): continue
        cat=f.name[:-len('_scores.csv')]; seed=int(f.parent.name.split('_seed')[-1]); d=frozen[cat]
        ids=[(pathlib.Path(n).name,int('/Anomaly/' in n)) for n in d['images']]
        if len(set(ids))!=len(ids):raise ValueError('duplicate frozen image ID')
        refs=dict(zip(ids,d['seeds'][str(seed)]['HiFusion']))
        with f.open(newline='') as stream: rows=list(csv.DictReader(stream))
        keys=[(pathlib.Path(row['path']).name,int(row['label'])) for row in rows]
        if len(keys)!=len(set(keys)) or set(keys)!=set(refs): raise ValueError(f'IDs do not match: {f}')
        sv=[(int(row['label']),float(row['score'])) for row in rows]
        hv=[(label,refs[(name,label)]) for name,label in keys]
        sub,hi=stats(sv),stats(hv)
        if sub['boundary_tie'] or hi['boundary_tie']: raise ValueError(f'FP boundary ties: {f}')
        allrows.append({'category':cat,'seed':seed,'subspacead':sub,'hifusion':hi})
    macros={}
    for seed in (17,29,43):
        subset=[r for r in allrows if r['seed']==seed]
        if len(subset)==12 and len({r['category'] for r in subset})==12:
            macros[str(seed)]={name:sum(r[name]['auroc'] for r in subset)/12 for name in ('subspacead','hifusion')}
    a.output.write_text(json.dumps({'scope':'matched reference and test identity; other protocol differs','rows':allrows,'complete_seed_macro_auroc':macros},indent=2)+'\n')
    print(f'{len(allrows)} verified category-seed cells; complete seeds: {list(macros)}')
if __name__=='__main__':main()
