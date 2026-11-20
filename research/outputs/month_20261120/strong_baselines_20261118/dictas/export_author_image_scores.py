"""Persist exact author test-normalized image scores; no labels consumed."""
import argparse,json,os
from pathlib import Path
import numpy as np
p=Path.home()/'projects/related_baselines_setup_20261117/strong_baselines_20261118';ap=argparse.ArgumentParser();ap.add_argument('--k',type=int,choices=[1,2,4,8],required=True);k=ap.parse_args().k;d=p/f'dictas_k{k}_metrics';res=json.loads((d/'results.json').read_text());assert res['k']==k;classes=sorted({x['class'] for x in res['cells']});assert len(classes)==12
for cls in classes:
 f=d/f'{cls}_image_scores.npz';out=d/f'{cls}_author_image_scores.npz';assert not out.exists()
 with np.load(f,allow_pickle=False) as z:
  ids=z['ids'][20:];t=z['text_probability'][20:].astype(np.float64);s=z['smoothed_map_max'][20:];assert t.shape==s.shape and t.shape==(len(ids),3)
  tt=(t-t.min(axis=0))/(t.max(axis=0)-t.min(axis=0)+1e-6);ss=(s-s.min(axis=0))/(s.max(axis=0)-s.min(axis=0)+1e-6);score=.2*tt+.8*ss;assert np.isfinite(score).all();np.savez_compressed(out,ids=ids,seeds=np.array([0,1,2]),author_test_normalized_scores=score)
(d/'author_image_scores_seal.json').write_text(json.dumps({'status':'COMPLETE','k':k,'classes':classes,'note':'0.2 text + 0.8 smoothed map max, each separately normalized on each class full TEST set; transductive, labels not consumed'},indent=2)+'\n');print('AUTHOR_IMAGE_SCORES_COMPLETE',k,flush=True)
