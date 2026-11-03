"""Audit InCTRL tensor provenance with synthetic features; no model inference.

Run with NumPy: python audit_inctrl_batch_axes.py --output RESULT.json
Source: mala-lab/InCTRL 2a08559f12f10fa2a0b71882bd9b323c2acddd6c,
open_clip/model.py:495-555; transformer.py:795; config/defaults.py.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def score(query, bank):
    query = query / np.linalg.norm(query, axis=-1, keepdims=True)
    bank = bank / np.linalg.norm(bank, axis=-1, keepdims=True)
    return ((1 - np.einsum('blnd,blmd->blnm', query, bank)) * .5).min(-1).mean(1)


def run():
    rows = []
    for batch in (1, 2, 16):
        for shots in (1, 2, 4):
            layers, tokens, dim = 3, 225, 6
            rng = np.random.default_rng(20261102)
            query = rng.normal(size=(layers, batch, tokens, dim))
            refs = rng.normal(size=(layers, shots, batch, tokens, dim))
            cls = rng.normal(size=(shots, batch, dim))
            # Exactly the public reshape order after CLS-token removal.
            public_q = query.reshape(batch, layers, tokens, dim)
            public_r = refs.reshape(batch, layers, shots * tokens, dim)
            public_cls = cls.reshape(batch, shots, dim).mean(1)
            correct_q = query.transpose(1, 0, 2, 3)
            correct_r = refs.transpose(2, 0, 1, 3, 4).reshape(batch, layers, shots*tokens, dim)
            correct_cls = cls.transpose(1, 0, 2).mean(1)
            # Independent per-image/per-layer list construction, no transpose.
            oracle_q = np.array([[query[l, b] for l in range(layers)] for b in range(batch)])
            oracle_r = np.array([[np.concatenate([refs[l, s, b] for s in range(shots)])
                                  for l in range(layers)] for b in range(batch)])
            oracle_cls = np.array([sum(cls[s, b] for s in range(shots))/shots for b in range(batch)])
            assert np.array_equal(correct_q, oracle_q)
            assert np.array_equal(correct_r, oracle_r)
            assert np.allclose(correct_cls, oracle_cls, rtol=0, atol=1e-15)
            q_ids = np.broadcast_to(np.arange(batch)[None, :, None], (layers, batch, tokens))
            r_ids = np.broadcast_to(np.arange(batch)[None, None, :, None], (layers, shots, batch, tokens))
            q_wrong = np.count_nonzero(q_ids.reshape(batch, layers, tokens) != np.arange(batch)[:, None, None])
            r_wrong = np.count_nonzero(r_ids.reshape(batch, layers, shots*tokens) != np.arange(batch)[:, None, None])
            public_map = score(public_q, public_r)
            correct_map = score(correct_q, correct_r)
            # Public code at batch=1 should agree with each isolated image.
            alone = np.concatenate([score(query[:, b:b+1].reshape(1,layers,tokens,dim),
                                          refs[:,:,b:b+1].reshape(1,layers,shots*tokens,dim))
                                    for b in range(batch)], axis=0)
            assert np.allclose(correct_map, alone, atol=1e-15, rtol=0)
            rows.append({'batch':batch,'shots':shots,'query_wrong_sample_tokens':int(q_wrong),
                         'query_tokens_total':int(q_ids.size),'reference_wrong_sample_tokens':int(r_wrong),
                         'reference_tokens_total':int(r_ids.size),
                         'public_vs_singleton_map_max_abs':float(np.max(np.abs(public_map-alone))),
                         'correct_vs_singleton_map_max_abs':float(np.max(np.abs(correct_map-alone))),
                         'public_vs_correct_cls_mean_max_abs':float(np.max(np.abs(public_cls-correct_cls)))})
    assert all(x['public_vs_singleton_map_max_abs'] == 0 for x in rows if x['batch']==1)
    assert all(x['query_wrong_sample_tokens'] > 0 for x in rows if x['batch']>1)
    return {'status':'SYNTHETIC_AXIS_PROVENANCE_MISMATCH_VERIFIED','source_commit':'2a08559f12f10fa2a0b71882bd9b323c2acddd6c',
            'scope':'NumPy indexing and distance-formula audit, not execution of author PyTorch model or released checkpoint.',
            'defaults':{'train_batch_size':16,'test_batch_size':1},'rows':rows,
            'interpretation':'Mixed-sample grouping for batch>1. Default test batch1 passes this check; effect on trained weights, paper results and real defects unmeasured.',
            'model_forwards':0,'gpu_runs':0,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); args.output.write_text(json.dumps(run(),indent=2)+'\n')
