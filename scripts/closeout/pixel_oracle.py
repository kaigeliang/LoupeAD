"""Independent exact tied-score pixel/region oracle on fixed stratified subsets."""
from pathlib import Path
import importlib.util,sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.ndimage import label
from research.course.visa12_baselines.common import RUN,PROTOCOL,read,save,sha,protocol,progress
from research.course.metrics import PixelHistogram
spec=importlib.util.spec_from_file_location('independent_d027_exact_pixel_oracle',ROOT/'scripts/diagnostics/analyze_ad_upsampling.py');oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
spec=importlib.util.spec_from_file_location('course_eval_for_pixel_check',ROOT/'scripts/visa12/evaluate.py');ev=importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
OUT=ROOT/'research/outputs/course_p1p2_visa12_v1/closeout'
IDS=['template_common448','template_noalign_common448','ae_common448','ad_common448_k4_s17','ad_native_ad448_k4_s17','ac_common448','ac_native_ac518']


def progress(stage,**kw):
    print(stage,kw,flush=True)

def main():
    assert not (OUT/'pixel_oracle_validation.json').exists(), 'OUTPUT_EXISTS'
    p,m=protocol();checks=[]
    for cid in IDS:
        for cls in m['classes']:
            tests=[s for s in m['samples'] if s['class_name']==cls and s['role']=='test']
            normals=[s for s in tests if not s['label']][:4]
            anomalies=[s for s in tests if s['label'] and ev.gt(s).any()][:4]
            selected=normals+anomalies;assert len(normals)==4 and len(anomalies)==4
            maps=[ev.load_map(cid,s,True)[0] for s in selected];gts=[ev.gt(s) for s in selected];components=[]
            for g in gts:
                cc,n=label(g,np.ones((3,3)));components.append([cc==i for i in range(1,n+1)])
            exact=oracle.pixel_curve(maps,gts,components)
            hist=PixelHistogram(min(float(a.min()) for a in maps),max(float(a.max()) for a in maps),65536)
            for a,g in zip(maps,gts):hist.add(a,g)
            approx=hist.result();names=['pixel_auroc','pixel_ap','aupro_005','aupro_030'];delta={n:abs(exact[n]-approx[n]) for n in names}
            checks.append(dict(configuration=cid,class_name=cls,images=[s['image'] for s in selected],pixels=sum(a.size for a in maps),exact={n:exact[n] for n in names},histogram={n:approx[n] for n in names},abs_delta=delta))
            progress('pixel_oracle',configuration=cid,class_name=cls,max_abs_error=max(delta.values()))
    maximum=max(max(r['abs_delta'].values()) for r in checks)
    save(OUT/'pixel_oracle_validation.json',dict(status='PASS' if maximum<=.001 else 'FAIL_REVIEW_PRECISION',protocol_sha256=sha(PROTOCOL),oracle_sha256=sha(ROOT/'scripts/diagnostics/analyze_ad_upsampling.py'),metric_module_sha256=sha(ROOT/'research/course/metrics.py'),scope='Exact tied-score ranking/PRO versus streaming histogram on 8 fixed stratified official test images/class/config; 42 subsets. This numerical validation is not a full-dataset exact-metric claim.',tolerance=.001,max_abs_error=maximum,checks=checks))
    assert maximum<=.001,maximum


if __name__=='__main__':main()
