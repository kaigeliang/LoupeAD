from common import *
import time
START=time.monotonic()
def budget():assert time.monotonic()-START<3600,'CPU_WALL_CAP'
def main():
 check_binding();assert not (ROOT/'score_seal.json').exists()
 fp=read(ROOT/'migration_finalize_plan.json')
 for f,h in fp['code_hashes'].items():assert sha(ROOT/f)==h,('FINALIZER_CODE_CHANGED',f)
 assert fp['original_protocol_sha256']==sha(ROOT/'protocol.json') and fp['migration_protocol_sha256']==sha(ROOT/'migration_protocol.json')
 gp=read(ROOT/'gpu_seal.json');mp=read(ROOT/'migration_protocol.json');part=read(ROOT/'capsules_partial_seal.json')
 assert gp['status']=='GPU_GRIDS_SEALED' and gp['migration_protocol_sha256']==sha(ROOT/'migration_protocol.json')
 assert gp['forward_images']==6095 and gp['candidate_remaining_forward_images']==5698 and gp['cross_machine_parity_forward_images']==397
 assert part['source_protocol_sha256']==sha(ROOT/'protocol.json') and part['effective_forward_images']==2714
 for f,h in gp['files'].items():assert sha(ROOT/f)==h,f
 for f,h in part['files'].items():assert sha(ROOT/'capsules'/f)==h,f
 assert read(ROOT/'cross_machine_parity.json')['status']=='PASS' and sha(ROOT/'cross_machine_parity.json')==gp['cross_machine_parity_sha256']
 files=[str(Path('capsules')/f) for f in part['files']]+list(gp['files'])
 for cls in ('chewinggum','candle'):
  budget();dst=ROOT/cls;data=read(dst/'index.json');idx=data['rows'];selected=data['source_indices'];grids=np.load(dst/'grids.npy',mmap_mode='r');keeps=np.load(dst/'keep.npy');sizes=np.load(dst/'sizes.npy')
  # Fit/calibrate both arms using normal-only groups. No evaluation package is read here.
  results={}
  for si,seed in enumerate(SEEDS):
   d=SOURCE/'groups'/f'{cls}_s{seed}';base=np.load(d/'rawmaps.npy',mmap_mode='r');op=read(d/'parameters.json');fi=[j for j,r in enumerate(idx) if r['group']=='normal_fit'];ti=[j for j,r in enumerate(idx) if r['group']=='normal_threshold'];assert len(fi)==len(ti)==50
   results[str(seed)]={}
   for arm in ARMS:
    weighted=arm==ARMS[1];hs=core.fit([core.top(stitch(grids[si,j],sizes[j],keeps[j],weighted)) for j in fi]);sc={'W':op['scales']['W'],'H':hs};scalars=[]
    for j,k in enumerate(selected):
     m=fused(base[k,0],stitch(grids[si,j],sizes[j],keeps[j],weighted),sc);scalars.append((core.top(m),float(m.max())))
    tp=core.fit([scalars[j][0] for j in fi]);mp=core.fit([scalars[j][1] for j in fi]);vals=[float(max(core.z(a,tp),core.z(b,mp))) for a,b in scalars];tau=sorted(vals[j] for j in ti)[48]
    # Common normal-only per-map peak threshold for edge/small-region diagnostics.
    pixel_tau=sorted(scalars[j][1] for j in ti)[48]
    results[str(seed)][arm]={'scales':sc,'top':tp,'max':mp,'threshold':tau,'pixel_threshold':pixel_tau,'scores':vals}
  save(dst/'scores.json',results);files.append(str((dst/'scores.json').relative_to(ROOT)))
 save(ROOT/'score_seal.json',{'status':'SEALED','protocol_sha256':sha(ROOT/'protocol.json'),'files':{f:sha(ROOT/f) for f in files},'effective_forward_images':8412,'forward_images':None,'actual_forward_images_exact':None,'actual_forward_images_lower_bound':3692+6095,'actual_compute_note':'TAI interrupted after last logged3692 with unlogged extra views; capsules2714 retained, kg5698 retained+397 migration parity. 8412 is effective retained work, NOT total compute.','training_updates':0,'test_GT_read':False,'migration_protocol_sha256':sha(ROOT/'migration_protocol.json'),'gpu_seal_sha256':sha(ROOT/'gpu_seal.json'),'capsules_partial_seal_sha256':sha(ROOT/'capsules_partial_seal.json'),'calibrator_sha256':sha(Path(__file__)),'elapsed_cpu_seconds':time.monotonic()-START})
 print('MIGRATED_SCORES_SEALED',flush=True)
if __name__=='__main__':main()
