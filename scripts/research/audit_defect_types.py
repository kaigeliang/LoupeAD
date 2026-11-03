import json,csv,gzip,hashlib,collections,pathlib,argparse,struct
parser=argparse.ArgumentParser(description="Posthoc VisA defect-type error audit; accepts a ZIP central-directory byte range, no image data")
parser.add_argument("--root",type=pathlib.Path,required=True)
parser.add_argument("--directory",type=pathlib.Path,required=True)
parser.add_argument("--out",type=pathlib.Path,required=True)
a=parser.parse_args()
root=a.root;out=a.out
protocol=json.loads((out/'protocol.json').read_text()); configs=protocol['configs']; b=a.directory.read_bytes();pos=0;names=[]
while b[pos:pos+4]==b'PK\x01\x02':
 v=struct.unpack_from('<4s6H3L5H2L',b,pos);n,e,c=v[10:13];names.append(b[pos+46:pos+46+n].decode());pos+=46+n+e+c
assert pos==len(b) and len(names)==14710
types=collections.defaultdict(set)
for s in names:
 p=s.split('/')
 if len(p)==7 and p[0]=='visa_extended' and p[3]=='Anomaly_grouped' and p[5]=='masks' and p[6].endswith('.png'):
  types[f'{p[1]}/Data/Images/Anomaly/{p[4]}.JPG'].add(p[6][:-4])
with gzip.open(root/'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz','rt') as f: rows=[r for r in csv.DictReader(f) if r['configuration'] in configs]
by=collections.defaultdict(dict)
for r in rows:
 assert r['configuration'] not in by[r['image']]
 by[r['image']][r['configuration']]=r
assert len(by)==960 and all(set(x)==set(configs) for x in by.values())
images=[]
for path, rs in sorted(by.items()):
 r=rs[configs[0]]; anomalous=int(r['label']);assert all(x['label']==r['label'] for x in rs.values())
 if anomalous: assert path in types,path
 images.append({'image':path,'class_name':r['class_name'],'label':anomalous,'types':sorted(types.get(path,[])), 'misses':[c for c in configs if rs[c]['result']=='FN'],'false_positives':[c for c in configs if rs[c]['result']=='FP']})
groups=collections.defaultdict(list)
for r in images:
 if not r['label']:continue
 groups[(r['class_name'],'all','*')].append(r)
 groups[(r['class_name'],'combination',' + '.join(r['types']))].append(r)
 for t in r['types']:groups[(r['class_name'],'overlapping_type',t)].append(r)
summary=[]
for (c,k,t),rr in sorted(groups.items()):
 summary.append({'class_name':c,'group_kind':k,'type':t,'n':len(rr),'common_fn':sum(len(r['misses'])==6 for r in rr),'ad_persistent_fn':sum(all(x in r['misses'] for x in configs[-3:]) for r in rr),**{x:sum(x in r['misses'] for r in rr) for x in configs}})
with (out/'type_groups.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
(out/'image_join.json').write_text(json.dumps(images,indent=2)+'\n')
receipt={'status':'JOIN_PASS_PATH_IDENTITY_ONLY','source_url':'https://huggingface.co/datasets/zhKingg/VisA_Extended/resolve/28b429e670d569c1e13690681fe7b3de6a88d9c7/visa_extended.zip','zip_lfs_sha256':'33adc54bf04b799ac07dc2c1e1d430dd8cb283af17bcd034a3e75a3ba21dd536','zip_size':1909173209,'directory_range':[1907472748,1909173186],'directory_sha256':hashlib.sha256(a.directory.read_bytes()).hexdigest(),'zip_entries':len(names),'type_mask_files':sum(len(v) for v in types.values()),'unique_type_image_paths':len(types),'prediction_sha256':hashlib.sha256((root/'research/outputs/course_p1p2/tables/per_image_predictions.csv.gz').read_bytes()).hexdigest(),'protocol_sha256':hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest(),'joined_anomalies':sum(r['label'] for r in images),'normal_controls':sum(not r['label'] for r in images),'multi_type_anomalies':sum(len(r['types'])>1 for r in images),'common_fn':sum(len(r['misses'])==6 for r in images),'ad_persistent_fn':sum(all(x in r['misses'] for x in configs[-3:]) for r in images),'normal_fp':{c:sum(c in r['false_positives'] for r in images) for c in configs},'limits':['zip central-directory names only; no image-byte identity or mask pixel QA','overlapping type groups are not independent','anomaly labels posthoc diagnosis only; original thresholds unchanged']}
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))

# Localization remains image-level association: do not attribute mixed-type components.
lookup={x['image']:x for x in images}; component_groups=collections.defaultdict(list)
component_path=root/'research/outputs/course_p1p2/tables/original_component_sensitivity.csv.gz'
with gzip.open(component_path,'rt') as f:
 for row in csv.DictReader(f):
  if row['configuration'] not in configs:continue
  im=lookup[row['image']]
  component_groups[(row['configuration'],row['class_name'],' + '.join(im['types']))].append(row)
localization=[]
for (config,cls,typ),rr in sorted(component_groups.items()):
 localization.append({'configuration':config,'class_name':cls,'type_combination':typ,'n_images':len({x['image'] for x in rr}),'components':len(rr),'components_any_hit':sum(x['detected_any']=='True' for x in rr),'images_any_component_hit':len({x['image'] for x in rr if x['detected_any']=='True'}),'mean_component_coverage':sum(float(x['coverage']) for x in rr)/len(rr)})
with (out/'localization_groups.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(localization[0]));w.writeheader();w.writerows(localization)
receipt['component_input_sha256']=hashlib.sha256(component_path.read_bytes()).hexdigest()
receipt['class_normal_controls']={c:{'n':sum(x['class_name']==c and x['label']==0 for x in images),'fp':{config:sum(x['class_name']==c and config in x['false_positives'] for x in images) for config in configs}} for c in sorted({x['class_name'] for x in images})}
receipt['metadata_correction']={'MultiADS_meta_git_blob':'0999305464629ddb69f81b033356de07729f75d9','finding':'All specie_name fields empty; type labels instead derived from VisA_Extended mask basenames'}
receipt['hf_revision']='28b429e670d569c1e13690681fe7b3de6a88d9c7'
receipt['outputs_sha256']={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['image_join.json','type_groups.csv','localization_groups.csv']}
(out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
