"""Exact cross-position search over all source/angle tokens; no image loader."""
from dataclasses import dataclass

import faiss
import numpy as np
import torch

from .core import Evidence, corrected_grid


def normalize(features):
    x = np.array(features,dtype=np.float32,order='C',copy=True)
    if x.ndim != 2 or x.shape[1] != 384 or not np.isfinite(x).all():
        raise ValueError('Expected finite final384 features')
    if not (np.linalg.norm(x,axis=1)>0).all():
        raise ValueError('Zero feature vector')
    faiss.normalize_L2(x)
    return x


def windows(features,grid,centers):
    """Canvas-valid 3x3 windows. No keep filtering; no wrapping or clipping."""
    h,w = map(int,grid)
    if features.shape != (h*w,384):
        raise ValueError('Feature/grid mismatch')
    centers = np.asarray(centers,dtype=np.int64)
    if centers.ndim!=1 or (centers<0).any() or (centers>=h*w).any():
        raise ValueError('Invalid window centers')
    offsets = np.array([(y,x) for y in (-1,0,1) for x in (-1,0,1)])
    y = centers[:,None]//w+offsets[None,:,0]
    x = centers[:,None]%w+offsets[None,:,1]
    valid = (y>=0)&(y<h)&(x>=0)&(x<w)
    output = np.zeros((len(centers),9,384),np.float32)
    output[valid] = features[(y*w+x)[valid]]
    return output,valid


class SourceBank:
    def __init__(self, source_id, views):
        """views must be canonical (angle, raw_features, (Gh,Gw)) triples."""
        self.source_id = str(source_id)
        if [int(v[0]) for v in views] != list(range(0,360,45)):
            raise ValueError('Exactly eight ordered original reference views required')
        self.grids = [tuple(map(int,g)) for _,_,g in views]
        self.views = [normalize(f) for _,f,_ in views]
        for f,g in zip(self.views,self.grids,strict=True):
            if f.shape[0] != g[0]*g[1]:
                raise ValueError('Reference grid mismatch')
        self.ends = np.cumsum([len(v) for v in self.views])
        self.starts = np.concatenate(([0],self.ends[:-1]))
        self.features = np.concatenate(self.views)
        self.index = faiss.IndexFlatL2(384)
        self.index.add(self.features)

    def search(self, normalized_query):
        # Fifth candidate detects a tie spanning the top4 boundary. Only tied rows
        # need all-candidate search; FAISS's arbitrary tied IDs are not accepted.
        d,i = self.index.search(normalized_query,5)
        for row in range(len(d)):
            if d[row,3] == d[row,4]:
                all_d,all_i = self.index.search(normalized_query[row:row+1],self.index.ntotal)
                order = np.lexsort((all_i[0],all_d[0]))[:4]
                d[row,:4],i[row,:4] = all_d[0,order],all_i[0,order]
            else:
                order = np.lexsort((i[row,:4],d[row,:4]))
                d[row,:4],i[row,:4] = d[row,order],i[row,order]
        return d[:,:4]*.5,i[:,:4]

    def neighborhoods(self, ids):
        flat = np.asarray(ids,dtype=np.int64).reshape(-1)
        if (flat<0).any() or (flat>=len(self.features)).any():
            raise ValueError('Reference ID out of bank')
        view_id = np.searchsorted(self.ends,flat,side='right')
        values = np.empty((len(flat),9,384),np.float32)
        valid = np.empty((len(flat),9),bool)
        for j in np.unique(view_id):
            use = view_id==j
            values[use],valid[use] = windows(self.views[j],self.grids[j],flat[use]-self.starts[j])
        return values.reshape(*ids.shape,9,384),valid.reshape(*ids.shape,9)


@dataclass
class Matches:
    query: np.ndarray
    grid: tuple
    keep: np.ndarray
    sources: tuple
    cells: np.ndarray
    distances: np.ndarray             # [keptN,4,4]
    ids: np.ndarray                   # [keptN,4,4], per-source angle/token ID
    base: np.ndarray                  # [Gh,Gw], original full-bank scores

    def evidence(self, indices, shuffled=False):
        indices = np.asarray(indices,dtype=np.int64)
        if indices.ndim != 1 or (indices<0).any() or (indices>=len(self.cells)).any():
            raise ValueError('Invalid kept-cell index')
        q,qvalid = windows(self.query,self.grid,self.cells[indices])
        r = np.empty((len(indices),4,4,9,384),np.float32)
        rv = np.empty((len(indices),4,4,9),bool)
        ranks = np.arange(4)
        for source,bank in enumerate(self.sources):
            flat = indices[:,None]*4+ranks
            if shuffled:
                flat = (flat+(len(self.cells)*4)//2)%(len(self.cells)*4)
            chosen = self.ids[:,source,:].reshape(-1)[flat]
            r[:,source],rv[:,source] = bank.neighborhoods(chosen)
        return Evidence(torch.from_numpy(q),torch.from_numpy(qvalid),
                        torch.from_numpy(r),torch.from_numpy(rv),
                        torch.from_numpy(self.distances[indices].copy()),
                        torch.from_numpy(self.base.ravel()[self.cells[indices]].copy()),
                        shuffled=bool(shuffled))


def retrieve(features,grid,keep,sources):
    """Full-bank FAISS branch remains identical to the frozen official scorer."""
    q = normalize(features)
    grid = tuple(map(int,grid))
    keep = np.asarray(keep)
    if q.shape[0] != int(np.prod(grid)) or keep.shape!=grid or keep.dtype!=bool:
        raise ValueError('Query geometry or keep mismatch')
    sources = tuple(sources)
    ids = [s.source_id for s in sources]
    if len(sources)!=4 or len(set(ids))!=4 or ids!=sorted(ids):
        raise ValueError('Four distinct canonical original sources required')
    cells = np.flatnonzero(keep.ravel())
    kept = np.ascontiguousarray(q[cells])
    # No ref keep and no source-top4 reduction in this original full index.
    full = faiss.IndexFlatL2(384)
    full.add(np.concatenate([s.features for s in sources]))
    d0,_ = full.search(kept,1)
    base = np.zeros(grid,np.float64)
    base[keep] = d0[:,0]*.5
    all_d,all_i = [],[]
    for source in sources:
        d,i = source.search(kept)
        all_d.append(d);all_i.append(i)
    distances,indices = np.stack(all_d,1),np.stack(all_i,1)
    if not np.allclose(distances.min((1,2)),base[keep],atol=2e-5,rtol=0):
        raise RuntimeError('Auxiliary candidates lost original global nearest neighbor')
    return Matches(q,grid,keep,sources,cells,distances,indices,base)


@torch.inference_mode()
def predict(head,matches,chunk=32,device='cpu',check=lambda:None):
    """No encoder call or calibration. Caller qualifies source/cache identities."""
    head.eval()
    logits = np.zeros(matches.grid,np.float32)
    for start in range(0,len(matches.cells),chunk):
        check()
        use = np.arange(start,min(start+chunk,len(matches.cells)))
        batch = matches.evidence(use,shuffled=head.arm=='shuffled_reference').detached(device)
        z = head(batch)
        logits.ravel()[matches.cells[use]] = z.cpu().numpy()
    out = corrected_grid(torch.from_numpy(matches.base),torch.from_numpy(logits),
                         torch.from_numpy(matches.keep)).numpy()
    return out,logits


def independent_two_layer(deep,mid):
    """Equal independent-NN mean, same original query keep and native grid."""
    if deep.shape != mid.shape:
        raise ValueError('Two-layer grid mismatch')
    return (np.asarray(deep,np.float64)+np.asarray(mid,np.float64))*.5
