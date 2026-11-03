"""Selection policy tests use invented metadata; no dataset images."""
import copy,json
from pathlib import Path
from select_coindefect_development_v1_1 import build
R=Path(__file__).resolve().parents[2];p=json.loads((R/'research/outputs/coindefect_development_selection_v1_1/protocol.json').read_text());entries=[]
def add(role,name):entries.append({'name':'dataset/'+role+'/'+name,'role':role,'bytes':42,'crc32_zip_metadata':'deadbeef','image_suffix':True})
for i in range(1038):add('train/good',f'normal-{i}.png')
for i in range(260):add('test/good',f'normal-{i}.png')
for defect,count in p['bad_defect_type_counts'].items():
 for i in range(count):add('test/bad',f'Manufacturing_defects__{defect}__{i}.png')
inv={'status':'INVENTORY_METADATA_ONLY','unsafe':[],'publisher_md5':p['publisher_md5'],'archive_sha256':'fixture','entries':entries};a=build(inv,p);b=build(inv,p);assert a==b and len(a['development_queries'])==464 and len(a['normal_fit'])==len(a['normal_calibration'])==32 and len(set(sum(a['references'].values(),[])))==12
assert not (set(a['normal_fit']) & set(a['normal_calibration']));assert len(set(sum(a['references'].values(),[])+a['normal_fit']+a['normal_calibration']))==76
for mutate in ('unsafe','missing','bad_label','overlap','wrong_role'):
 v=copy.deepcopy(inv)
 if mutate=='unsafe':v['unsafe']=[{'name':'../escape'}]
 if mutate=='missing':v['entries'].pop()
 if mutate=='bad_label':v['entries'][-1]['name']='dataset/test/bad/M__unknown__z.png'
 if mutate=='overlap':v['entries'][-1]['name']=v['entries'][0]['name']
 if mutate=='wrong_role':v['entries'][0]['name']='dataset/test/bad/not-normal.png'
 try:build(v,p)
 except ValueError:pass
 else:raise AssertionError('MUST_REJECT '+mutate)
print('SELECTION_FIXTURE_PASS: stable roster, disjoint roles, rejected five invalid metadata cases')
