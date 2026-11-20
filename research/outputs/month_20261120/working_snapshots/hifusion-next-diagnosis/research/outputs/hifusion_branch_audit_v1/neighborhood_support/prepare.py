"""Materialize the frozen HN-015 pipeline with one regional statistic changed."""
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent / 'foreground_response/protocol.json'
protocol = json.loads(base.read_text())
source = (here.parents[3] / 'scripts/cross_layer_audit/hifusion_foreground_response.py').read_bytes()
assert hashlib.sha256(source).hexdigest() == protocol['source_sha256']
original = ' masked=np.asarray(maximum(np.where(mask,map_,-np.inf),labels,index=np.arange(n)),float)'
replacement = '''
 # Require spatial support at the scale of one cell of the 112-grid mask.
 # Only foreground neighbors from the same region contribute to the mean.
 # The center is included. Unsupported centers receive the image minimum.
 total = map_.astype(np.float64).copy()
 support = np.ones(map_.shape, dtype=np.uint8)
 for dy, dx in ((0,4),(0,-4),(4,0),(-4,0)):
  center = (slice(max(0,-dy),map_.shape[0]-max(0,dy)),slice(max(0,-dx),map_.shape[1]-max(0,dx)))
  neighbor = (slice(max(0,dy),map_.shape[0]-max(0,-dy)),slice(max(0,dx),map_.shape[1]-max(0,-dx)))
  valid = mask[neighbor] & (labels[center] == labels[neighbor])
  total[center] += np.where(valid,map_[neighbor],0.)
  support[center] += valid
 supported = np.where(support > 1,np.minimum(map_,total/support),map_.min())
 masked=np.asarray(maximum(np.where(mask,supported,-np.inf),labels,index=np.arange(n)),float)'''
assert source.decode().count(original) == 1
candidate = source.decode().replace(original, replacement)
(here / 'candidate.py').write_text(candidate)
protocol.update(source_sha256=hashlib.sha256(candidate.encode()).hexdigest(),
                comparison='Primary MaskedReference vs HN-015 MaskedReference. Require all seed AUROC gains, same actual FP and nondecreasing ROC recall, cal TP not lower and FP not higher. No parameter sweep.')
(here / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
