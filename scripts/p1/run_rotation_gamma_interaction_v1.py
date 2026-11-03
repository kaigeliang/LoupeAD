"""Normal-fit-only fixed interaction screen using sealed development view scores."""
import argparse,collections,hashlib,json,time
from pathlib import Path
from common import ROOT,OUT,sha256,save_json
from rotation_gamma_interaction_v1 import components,fit_scale
P=ROOT/'research/outputs/rotation_gamma_interaction_v1/protocol.json';OLD=ROOT/'research/outputs/rotation_gamma_tta_v1/attempt01'
ARMS=('rotation','rotation_full32','avg12','brightness','interaction_add','interaction_shuffle','rotation_dispersion','brightness_dispersion','simple_max','interaction_only')
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();protocol=json.loads(P.read_text());start=time.monotonic()
 if sha256(__file__)!=protocol['runner_sha256']:raise ValueError('RUNNER_PIN')
 for path,h in protocol['input_sha256'].items():
  if sha256(ROOT/path)!=h:raise ValueError('INPUT_PIN:'+path)
 done=json.loads((OLD/'completion.json').read_text());seal=json.loads((OLD/'scoring_seal.json').read_text());view=json.loads((OLD/'view_scores.json').read_text());old=json.loads((OLD/'scores.json').read_text())
 if done['forward_images']!=3064 or len(view)!=8064 or len(old)!=2688 or seal['view_scores_sha256']!=sha256(OLD/'view_scores.json') or seal['scores_sha256']!=sha256(OLD/'scores.json'):raise ValueError('PRIOR_RUN_UNSEALED')
 out=a.output.resolve()
 if ROOT/'runs' not in out.parents or out.exists():raise ValueError('NEW_OUTPUT_REQUIRED')
 group=collections.defaultdict(dict);meta={}
 for r in view:
  key=(r['class_name'],r['seed'],r['role'],r['image']);v=(r['rotation_k'],r['gamma'])
  if v in group[key]:raise ValueError('DUPLICATE_VIEW')
  group[key][v]=r['score'];meta[key]=r
 if len(group)!=672 or any(len(v)!=12 for v in group.values()):raise ValueError('VIEW_CARDINALITY')
 table={k:components([[v[(r,g)] for g in (.9,1.,1.1)] for r in range(4)]) for k,v in group.items()}
 prior={(r['class_name'],r['seed'],r['role'],r['image'],r['arm']):r['score'] for r in old}
 error=0.
 for k,c in table.items():
  for a1,a2 in (('rotation','rotation'),('brightness','brightness'),('avg12','combined')):error=max(error,abs(c[a1]-prior[k+(a2,)]))
 if error>1e-12:raise ValueError('PRIOR_FUSION_MISMATCH')
 records=[];stats=[];component_rows=[]
 for cls in protocol['classes']:
  names=sorted({k[3] for k in group if k[0]==cls and k[2]=='calibration'},key=lambda x:hashlib.sha256(('interaction-fit-v1|'+x).encode()).digest())
  if len(names)!=32:raise ValueError('CALIBRATION_COUNT')
  fit=set(names[:16]);hold=set(names[16:]);assert not fit&hold
  for seed in protocol['seeds']:
   keys=[k for k in table if k[0]==cls and k[1]==seed]
   if len(keys)!=56:raise ValueError('GROUP_COUNT')
   stats1={name:fit_scale([table[cls,seed,'calibration',im][name] for im in names[:16]]) for name in ('rotation','interaction','shuffled','rotation_dispersion','brightness_dispersion')}
   stats.append({'class':cls,'seed':seed,'fit_images':names[:16],'calibration_images':names[16:],'stats':stats1})
   def z(c,name):return (c[name]-stats1[name]['median'])/stats1[name]['scale']
   for key in keys:
    c=table[key];rot=z(c,'rotation');inter=z(c,'interaction');scr=z(c,'shuffled');rr=z(c,'rotation_dispersion');br=z(c,'brightness_dispersion');values={'rotation':rot,'rotation_full32':c['rotation'],'avg12':c['avg12'],'brightness':c['brightness'],'interaction_add':rot+max(inter,0.),'interaction_shuffle':rot+max(scr,0.),'rotation_dispersion':rot+max(rr,0.),'brightness_dispersion':rot+max(br,0.),'simple_max':max(rot,inter),'interaction_only':inter}
    partition=('fit16' if key[3] in fit else 'cal16') if key[2]=='calibration' else 'development_query';component_rows.append({'class':cls,'seed':seed,'image':key[3],'role':key[2],'partition':partition,'components':c})
    records.extend({'class_name':cls,'seed':seed,'image':key[3],'role':key[2],'partition':partition,'arm':arm,'score':value} for arm,value in values.items())
 if len(records)!=6720 or len(component_rows)!=672 or len(stats)!=12:raise ValueError('RESULT_COUNT')
 out.mkdir(parents=True);save_json(out/'scores.json',records);save_json(out/'components.json',component_rows);save_json(out/'normal_fit.json',stats);save_json(out/'scoring_seal.json',{'scores_sha256':sha256(out/'scores.json'),'components_sha256':sha256(out/'components.json'),'normal_fit_sha256':sha256(out/'normal_fit.json'),'source_views_sha256':sha256(OLD/'view_scores.json'),'protocol_sha256':sha256(P),'elapsed_seconds':time.monotonic()-start,'prior_fusion_max_abs':error,'new_encoder_forwards':0,'training_steps':0,'labels_used_in_fitting_or_scoring':False});print('SCORING_SEALED',len(records),'scores',len(component_rows),'matrices')
if __name__=='__main__':main()
