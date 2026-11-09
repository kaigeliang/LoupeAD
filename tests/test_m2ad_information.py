"""Energy semantics, degeneracy and pair normalization; no real data/model."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/research'))
from analyze_m2ad_information import energy_summary,normal_pairs,ARMS

def test_projection_energy_retention_distinguishes_norm_from_energy():
 d=np.array([[3.,4.],[0.,0.]]);s=energy_summary(np.sum(d*d,axis=1),d[:,0]**2)
 assert abs(s['DL_mean']-.36)<1e-12 and abs(s['DR_mean']-.8)<1e-12
 assert s['nonzero_tokens']==1 and s['tokens']==2
 assert s['raw_energy_sum']==25 and s['remaining_energy_sum']==16

def test_empty_and_zero_have_no_spurious_explanation():
 for raw in (np.array([]),np.zeros(4)):
  s=energy_summary(raw,np.zeros_like(raw));assert s['DL_mean'] is None and s['DR_mean'] is None and s['energy_weighted_explained'] is None

def test_all_45_pairs_recover_known_orthogonal_lighting_direction():
 x=np.zeros((10,3,2));x[:,:,0]=np.arange(10)[:,None];bases={arm:np.array([[1.],[0.]]) for arm in ARMS}
 rows=normal_pairs(x,bases,'logical','cal');assert len(rows)==45*4
 for r in rows:assert abs(r['DL_mean']-1)<2e-12 and r['DR_mean']==0


def test_zero_energy_group_makes_whole_contrast_explicitly_undefined():
 from analyze_m2ad_information import group_summary,contrast
 x=np.zeros((10,3,2));bases={arm:np.array([[1.],[0.]]) for arm in ARMS}
 groups=group_summary(normal_pairs(x,bases,'zero','cal'),('group','arm'),'test')
 lookup={(r['group'],r['arm']):r['energy_weighted_explained'] for r in groups}
 result=contrast(['zero'],lookup,'unpaired_cov',np.zeros((2000,1),int))
 assert result['status']=='UNDEFINED_ZERO_ENERGY_GROUP' and result['supported_logical_groups']==0
 assert result['mean'] is None and result['logical_group_resampling_95'] is None
