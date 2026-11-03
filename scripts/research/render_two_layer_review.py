"""Render every changed decision with separately recorded AI visual attribution."""
import argparse,csv,hashlib,html,json
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(c,m):
    if not c:raise ValueError(m)
def main(root,output):
    require(not output.exists(),'new output required')
    ev=root/'results/evaluation';receipt=json.loads((ev/'receipt.json').read_text())
    for f,h in receipt['output_sha256'].items():require(sha(ev/f)==h,'evaluation '+f)
    spatial=json.loads((ev/'spatial.json').read_text());review=json.loads((root/'visual_review.json').read_text())
    visual={(r['id'],r['seed']):r for r in review['records']}
    require(set(visual)=={(r['id'],r['seed']) for r in spatial},'full visual coverage')
    output.mkdir();rows=[];cards=[]
    for r in spatial:
        v=visual[r['id'],r['seed']];require(v['card_sha256']==sha(ev/r['file']),'visual card hash')
        category='GT_GRID_SUPPORTED' if r['active_gt_cells'] else {'background_only':'BACKGROUND_ONLY','object_only':'OBJECT_NON_GT','mixed':'MIXED_NON_GT','ambiguous':'AMBIGUOUS_NON_GT'}[v['all_firing_location']]
        row=dict(id=r['id'],seed=r['seed'],label=r['label'],category=category,peak_location=v['peak_location'],
            active_cells=r['active_cells'],active_gt_cells=r['active_gt_cells'],witness_center_in_GT=r['witness_center_in_GT'],
            official_score=r['official_score'],official_threshold=r['official_threshold'],rescue_score=r['rescue_score'],
            rescue_threshold=r['rescue_threshold'],notes=v['notes'],card=r['file'])
        rows.append(row)
        title=f'{r["id"]} / seed{r["seed"]} / {"异常救回" if r["label"] else "新增正常误报"} / {category}'
        cards.append(f'<details class="case" data-kind="{r["label"]}" data-category="{category}"><summary>{html.escape(title)}</summary><p>{html.escape(v["notes"])}</p><p>触发格 {r["active_cells"]}；与GT相交 {r["active_gt_cells"]}；最高峰位置：{html.escape(v["peak_location"])}。这是空间/AI目视证据，非因果证明。</p><img loading="lazy" src="../results/evaluation/{r["file"]}" alt="{html.escape(title)}"></details>')
    counts={str(y):{c:sum(r['label']==y and r['category']==c for r in rows) for c in ['GT_GRID_SUPPORTED','BACKGROUND_ONLY','OBJECT_NON_GT','MIXED_NON_GT','AMBIGUOUS_NON_GT']} for y in [0,1]}
    (output/'attribution_summary.json').write_text(json.dumps(dict(counts=counts,background_peak_with_GT_support=sum(r['label']==1 and r['category']=='GT_GRID_SUPPORTED' and r['peak_location']=='background' for r in rows),scope='AI visual attribution of display locations, not causal source identification'),indent=2)+'\n')
    with (output/'attribution.csv').open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ['id'],lineterminator='\n');w.writeheader();w.writerows(rows)
    body='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>双层补检：全部新增报警</title><style>body{max-width:1320px;margin:30px auto;padding:0 15px;font:16px/1.65 system-ui;color:#182330}details{margin:12px 0;border:1px solid #ccc;padding:10px;border-radius:8px}summary{cursor:pointer;font-weight:600}img{width:100%}select{font:inherit;padding:8px}</style><h1>双层补检：全部新增报警</h1><p>182张与旧128图互斥的历史已曝光样本；固定原阈值，不是从未见过的confirmation。红线=GT，青框=全部触发格，黄十字=最高峰。GT外不自动等于背景。</p><select id="kind"><option value="all">全部变化</option><option value="1">异常救回</option><option value="0">新增正常误报</option></select><select id="cat"><option value="all">全部位置类别</option>'''+''.join(f'<option>{c}</option>' for c in sorted({r['category'] for r in rows}))+'''</select><span id="count"></span>'''+''.join(cards)+'''<script>const kind=document.querySelector('#kind'),cat=document.querySelector('#cat'),cases=[...document.querySelectorAll('.case')];function filter(){let n=0;for(const c of cases){c.hidden=!((kind.value==='all'||c.dataset.kind===kind.value)&&(cat.value==='all'||c.dataset.category===cat.value));if(!c.hidden)n++;}document.querySelector('#count').textContent=n+' 次判断';}kind.onchange=cat.onchange=filter;filter();</script>'''
    (output/'index.html').write_text(body)
    (output/'receipt.json').write_text(json.dumps(dict(status='COMPLETE',script_sha256=sha(__file__),
        inputs={'evaluation_receipt':sha(ev/'receipt.json'),'spatial':sha(ev/'spatial.json'),'visual_review':sha(root/'visual_review.json')},
        outputs={f.name:sha(f) for f in output.iterdir() if f.is_file()},cases=len(rows),new_model_calls=0),indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.root,a.output)
