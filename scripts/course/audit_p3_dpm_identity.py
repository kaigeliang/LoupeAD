"""Normal-only diagnosis of raw-distance versus standardized-map roundoff.

Does not train, change a cache, or revise a scientific gate. Retains failures of
the original absolute standardized tolerance as explicit diagnostic evidence.
"""
import sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from scripts.course import train_p3_dpm as base
from scripts.course import dpm_selected_reference_backend as selected
from scripts.course.run_p3_dpm_data import WORK,key,check,old_feature
from research.course.common import read,save,sha

@torch.no_grad()
def main():
    base.freeze_training();base.gpu();start=time.time();rows=[];feature_rows=[]
    for cls,split in check()['splits'].items():
        sources=split['train']+split['holdout'];features=[[],[]];keeps=[[],[]]
        for source in sources:
            p=WORK/'synthetic'/cls/key(source)
            for j,size in enumerate([448,672]):
                fresh=np.load(p/f'features_{size}.npy',mmap_mode='r')[0].copy()
                old,keep,_,_=old_feature(source,size)
                error=float(abs(fresh-old).max())
                assert error<2e-5,('ENCODER_PARITY',source,size,error)
                feature_rows.append(dict(class_name=cls,image=source,size=size,max_abs=error))
                features[j].append(torch.from_numpy(fresh).cuda())
                keeps[j].append(torch.from_numpy(keep).cuda())
        features=[torch.stack(x) for x in features];keeps=[torch.stack(x) for x in keeps]
        for seed in base.SEEDS:
            banks=base.bank(cls,seed);model=base.MultiMetric(count=6).cuda()
            fit=read(base.af.OUT/'normal_fits.json')[cls][str(seed)]
            originalfit=[[fit[n]['median'],fit[n]['scale']] for n in ['AD','A672']]
            # Match the original identity guard's six-arm, 50-view call shape.
            ids=torch.arange(len(sources),device='cuda')
            original=base.score_maps(model,features,banks,keeps,originalfit,ids)[0].cpu().numpy()
            optimized=selected.score_maps(model,features,banks,keeps,originalfit,ids)[0].cpu().numpy()
            schedule_error=float(abs(original-optimized).max())
            assert schedule_error<2e-5,('BACKEND_PARITY',cls,seed,schedule_error)
            raw=[]
            for j,size in enumerate([32,48]):
                active=keeps[j].reshape(-1).bool().nonzero().flatten()
                values=selected.distances(model,features[j].reshape(-1,384)[active],banks[j])[0]
                grid=torch.zeros(len(sources)*size*size,device='cuda').index_copy(0,active,values)
                raw.append(grid.reshape(len(sources),size,size).cpu().numpy())
            for i,source in enumerate(sources):
                with np.load(base.af.raw_path(seed,cls,source,'clean')) as z:
                    expected=base.combine_grids(z['AD'],z['A672'],fit['AD'],fit['A672'],48)
                    errors=[float(abs(raw[j][i]-z[n]).max()) for j,n in enumerate(['AD','A672'])]
                # This is the pre-existing AF raw native-map parity tolerance.
                assert max(errors)<2e-5,('RAW_NATIVE_PARITY',cls,seed,source,errors)
                err_original=float(abs(original[i]-expected).max())
                err_selected=float(abs(optimized[i]-expected).max())
                # Bilinear interpolation is convex; scaling amplifies raw error.
                bound=sum(e/f[1] for e,f in zip(errors,originalfit))/2+2e-5
                assert max(err_original,err_selected)<=bound,('UNEXPLAINED_MAP_ERROR',cls,seed,source,bound)
                rows.append(dict(class_name=cls,seed=seed,image=source,raw_max_abs=errors,
                    original_map_error=err_original,selected_map_error=err_selected,
                    selected_vs_original_max=schedule_error,propagated_raw_error_bound=bound,
                    original_absolute_guard_passed=err_selected<2e-4,
                    scales=[f[1] for f in originalfit]))
            print(cls,seed,'raw',max(max(r['raw_max_abs']) for r in rows if r['class_name']==cls and r['seed']==seed),
                  'standardized',max(r['selected_map_error'] for r in rows if r['class_name']==cls and r['seed']==seed),flush=True)
            del banks,model,original,optimized,raw;torch.cuda.empty_cache()
        del features,keeps;torch.cuda.empty_cache()
    save(base.OUT/'identity_roundoff_audit.json',dict(status='PASS_RAW_AND_BACKEND_PARITY',
        source_sha256=sha(Path(__file__)),training_protocol_sha256=sha(base.OUT/'training_protocol.json'),
        backend_sha256=sha(ROOT/'scripts/course/dpm_selected_reference_backend.py'),
        rows=rows,feature_rows=feature_rows,old_absolute_guard_failures=sum(not r['original_absolute_guard_passed'] for r in rows),
        seconds=time.time()-start,real_GT_access=False,training_updates=0,
        interpretation='Raw distance and encoder guards unchanged; fixed IQR rescales FP32/cache error. Scientific gates untouched.'))

if __name__=='__main__':main()
