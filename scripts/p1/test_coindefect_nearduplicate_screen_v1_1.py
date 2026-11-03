"""Synthetic helper invariants, not performance or coverage assessment."""
import numpy as np
from PIL import Image
from screen_coindefect_nearduplicates_v1_1 import fingerprint,camera_time,relation
ramp=np.tile(np.arange(64,dtype=np.uint8),(64,1))*4
h,a=fingerprint(Image.fromarray(ramp,'L'));h2,b=fingerprint(Image.fromarray(ramp.copy(),'L'));h3,c=fingerprint(Image.fromarray(255-ramp,'L'))
assert (h^h2).bit_count()==0 and int(np.abs(a.astype(np.int16)-b.astype(np.int16)).sum())==0
assert (h^h3).bit_count()>3 and a.shape==(64,64)
t=camera_time('F__bad__CAM1-20260316_122333650_resized.png');u=camera_time('F__bad__CAM1-20260316_122334120_resized.png');assert t and u and t[0]=='CAM1' and abs((u[1]-t[1])-.47)<1e-5
assert camera_time('F__x__CAM1-20260316 122333650_resized.tif')==t
assert camera_time('no-camera.png') is None and camera_time('CAM1-20261316_122333650_x.png') is None
assert relation('reference_17','query_bad')=='train_vs_query' and relation('query_good','query_bad')=='query_good_vs_bad' and relation('reference_17','normal_fit')=='train_role_vs_train_role' and relation('normal_fit','normal_fit') is None
print('NEARDUP_SYNTHETIC_HELPERS_PASS: deterministic fingerprint, reverse contrast, timestamps, role pairing')
