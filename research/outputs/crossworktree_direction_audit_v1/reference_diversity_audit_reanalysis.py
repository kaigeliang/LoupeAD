import csv,json,hashlib,statistics
from pathlib import Path
root=Path('cache/reference_audit_qualification/source');out=Path('research/outputs/crossworktree_direction_audit_v1');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
result={'status':'AUTHOR_CSV_REANALYSIS_NOT_NEW_INFERENCE','source_commit':'463e891f264948142d576e502c1f5b912837262b','selection':'All Setup B clean c=0 cells, published imgmax_mad k_sigma1.5 versus none; N10/20 common to all backbones. No selection by outcome.','code_observation':{'loo':'Euclidean distance mean of5 nearest patches from all other reference images, then max across query patches','threshold':'median+1.5*1.4826*MAD; zero removals if MAD<1e-12; cap floor(.4*N)','locations':['exp_p3_002_dirty_fewshot_full.py:434-470','exp_p4_image_level.py:194-209','exp_p4_image_level.py:292-298']},'inputs':{},'backbones':{},'limits':['Released author scalar predictions only, not independent feature/inference reproduction.','Clean-set removals do not establish rare semantic variant cause; no image identities in scalar CSV.','Existing PCB4 CLIP coverage score is not the authors LOO mean5 L2 auditor; no claim that it would remove FC75.','N10/20 auditor results do not establish K1/2/4 behavior; course target remains K1/2/4/8.','Legality versus defect cannot be inferred from rarity alone without additional structural or semantic evidence.'],'next_gate':'Qualify identities and a paired intervention showing loss of legitimate variation under actual fixed audit, then test a distinct GT-free signal with true contaminants. No generic reference-score method GO.'}
for name,fn in [('dinov3','results.csv'),('dinov2','results_dinov2.csv'),('clip','results_clip.csv')]:
 p=root/'output/exp_p4_image_level'/fn;result['inputs'][str(p)]=sha(p)
 rows=list(csv.DictReader(p.open(),delimiter=';'))
 selected=[r for r in rows if r['setup']=='B' and float(r['contamination_rate'])==0 and int(r['train_limit']) in [10,20] and (r['method']=='none' or (r['method']=='imgmax_mad' and float(r['param_k'])==1.5))]
 arms={};paired=[]
 for r in selected:
  key=(r['dataset'],int(r['train_limit']),int(r['seed']),r['method']);assert key not in arms;arms[key]=r
 for key,r in arms.items():
  ds,n,seed,m=key
  if m!='imgmax_mad':continue
  b=arms[(ds,n,seed,'none')];assert r['n_test']==b['n_test'] and int(r['n_contaminated'])==0
  paired.append({'dataset':ds,'n':n,'seed':seed,'removed':int(r['n_images_removed']),'before':float(b['img_auroc']),'after':float(r['img_auroc']),'delta':float(r['img_auroc'])-float(b['img_auroc'])})
 assert len(paired)==350
 stats=[]
 for ds in sorted({r['dataset'] for r in paired}):
  for n in [10,20]:
   rr=[r for r in paired if r['dataset']==ds and r['n']==n];assert len(rr)==5
   stats.append({'dataset':ds,'n':n,'mean_delta':statistics.mean(r['delta'] for r in rr),'mean_removed':statistics.mean(r['removed'] for r in rr)})
 result['backbones'][name]={'cells':len(paired),'cells_with_removal':sum(r['removed']>0 for r in paired),'loss_cells':sum(r['delta']<-1e-6 for r in paired),'gain_cells':sum(r['delta']>1e-6 for r in paired),'mean_delta':statistics.mean(r['delta'] for r in paired),'category_n_mean_loss_over_1pp':sum(r['mean_delta']<-.01 for r in stats),'category_n_means':stats,'paired_cells':paired}
 print(name,{k:v for k,v in result['backbones'][name].items() if k not in ['category_n_means','paired_cells']})
for fn in ['pcb4_normal_coverage_rank_result.json','pcb4_full_normal_variant_result.json']:
 result['inputs'][str(out/fn)]=sha(out/fn)
result['local_evidence']='PCB4 donor0863 is verified normal FC75; existing simple max score ranks2; replacement improved mean pixelAP but lowered imageTP at independently calibrated threshold. Supports considering normal diversity; not proof of audit failure.'
result['sources']=[{'url':'https://www.mdpi.com/2079-9292/15/19/4486','read':'Publisher search-indexed methods/results/limitations; direct open429. Full article not fetched.'},{'url':'https://github.com/sergiovillanueva/patch-purification-fewshot','read':'README,selected scorer/threshold code,all relevant released clean CSV cells at fixed commit.'},{'url':'https://www.sciencedirect.com/science/article/pii/S0957417426023171','read':'Publisher search-indexed abstract only; direct403. Imaging-sensitive acquisition prior; public payload not established.'}]
(out/'reference_diversity_audit_qualification.json').write_text(json.dumps(result,indent=2)+'\n')
