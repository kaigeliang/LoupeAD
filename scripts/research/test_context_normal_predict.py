"""CPU regressions for prediction adapter numerical and lineage boundaries."""
import copy
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import run_context_normal_predict as p


class PredictTests(unittest.TestCase):
    def test_near_threshold_uses_original_chunk_boundaries(self):
        batch = SimpleNamespace(cells=np.zeros((70,3),int))
        def result():
            return SimpleNamespace(C=np.ones(70), R=np.ones(70), valid=np.ones(70,bool))
        matches = {a:result() for a in p.r.ARMS[1:]}
        thresholds = {a:dict(t_ctr=.5,t_ctx=None if a=='CenterNormal' else .5) for a in matches}
        matches['CenterNormal'].R[31] = .5
        matches['ContextNormal'].C[32] = .5+1e-6
        matches['ShuffledPair'].R[69] = .5
        matches['ShuffledPair'].valid[69] = False
        self.assertEqual(p.near_threshold_chunks(batch,matches,thresholds), [0,1])

    def test_threshold_replay_replaces_all_evidence_and_shares_three_arm_search(self):
        n=34
        batch=p.r.core.TokenBatch(np.zeros((n,3),int),np.zeros((n,1536),np.float32),
            np.zeros((n,384),np.float32),np.ones(n,bool),['valid']*n,np.ones(n,bool))
        def result(value):
            return p.r.core.MatchResult(np.full(n,value),np.full(n,value),np.ones(n,bool),['valid']*n,[[{'source':value}] for _ in range(n)])
        matches={a:result(.8) for a in p.r.ARMS[1:]}
        matches['CenterNormal'].R[32]=.5
        t={a:dict(t_ctr=.5,t_ctx=None if a=='CenterNormal' else .5) for a in matches}
        calls=[]
        def cpu(part, donors, arm):
            calls.append((len(part.cells),arm))
            k=len(part.cells)
            return p.r.core.MatchResult(np.full(k,.4),np.full(k,.4),np.ones(k,bool),['cpu']*k,[[{'source':'cpu'}] for _ in range(k)])
        with mock.patch.object(p.gpu,'CudaBank') as bank:
            bank.return_value.search.return_value=copy.deepcopy(matches)
            matcher=p.Matcher([],t,cpu)
            actual=matcher.search(batch)
            self.assertIs(actual,matcher.search(batch))
            self.assertEqual(bank.return_value.search.call_count,1)
            self.assertEqual(calls,[(2,a) for a in p.r.ARMS[1:]])
            for r in actual.values():
                self.assertEqual(r.R[31],.8);self.assertEqual(r.R[32],.4)
                self.assertEqual(r.reasons[32],'cpu');self.assertEqual(r.donors[33],[{'source':'cpu'}])


class CachedPredictTests(unittest.TestCase):
    def test_cached_prediction_matches_original_full_scope(self):
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            import sys,tempfile,json,gzip,hashlib,time
            from pathlib import Path
            from types import SimpleNamespace
            from unittest.mock import patch
            import numpy as np
            import run_context_normal_predict as p
            r=p.r
            m={'classes':{c:{'test':[f'{c}/test/{i:03d}' for i in range(160)],'normal_threshold':[f'{c}/normal/{i:03d}' for i in range(50)]} for c in r.CLASSES}}
            thresholds={c:{'arms':{a:dict(t_ctx=None if a=='CenterNormal' else .5,t_ctr=.5) for a in r.ARMS[1:]}} for c in r.CLASSES}
            protocol={'normal_bundle_sha256':'normal','pixel_thresholds':{'values':{f'{c}_s{s}':{'HF':1.} for c in r.CLASSES for s in r.SEEDS}}}
            def kind(i):return int(i.rsplit('/',1)[-1])%5
            boxes=[list(x) for x in r.canvas_boxes([448,448])]
            class Features:
             def __init__(self):
              self.tests={(c,i,d):dict(native_wh=[448,448],canvas_boxes=boxes,H={'sha256':'testfeature'},kind=kind(i)) for c in r.CLASSES for i in m['classes'][c]['test'] for d in r.CONDITIONS};self.test_bundle_sha='bundle';self.verified={}
             def load(self,row,test=False):return np.array([row['kind']],np.float32)
            def baseline(root,c,s,m,g,pr):
             vals=[];lookup={}
             for i in m['classes'][c]['normal_threshold']:lookup['normal_threshold','clean',i]=(len(vals),1.);vals.append([[1.]])
             for i in m['classes'][c]['test']:
              for d in r.CONDITIONS:lookup['test',d,i]=(len(vals),float(kind(i)));vals.append([[float(kind(i))]])
             return np.array(vals,np.float32),lookup,{'arms':{'HiFusion':{'threshold':1.5}}}
            def map_score(raw,params):return raw,float(raw.max())
            def witness(hf,t,b):
             k=int(hf.max())
             return dict(eligible=k!=4,reason='valid' if k!=4 else 'incomplete_ring',cells=[[0,2,2]]+([[0,3,3]] if k==3 else []),witness_pixels=2007,positive_pixels=12)
            def describe(grid,cells):
             n=len(cells);return r.core.TokenBatch(cells,np.zeros((n,1536),np.float32),np.zeros((n,384),np.float32),np.ones(n,bool),['valid']*n,np.ones(n,bool))
            def mode(batch,donors,arm,exclude=None):
             n=len(batch.cells);v=np.array([.1 if arm=='CenterNormal' or (arm=='ContextNormal' and c[1]==2) else .9 for c in batch.cells]);return r.core.MatchResult(v,v,np.ones(n,bool),['valid']*n,[[{'test':True}] for _ in range(n)])
            class Matcher:
             def __init__(self,*a):pass
             def search(self,b):return {a:mode(b,[],a) for a in r.ARMS[1:]}
            def guard():return SimpleNamespace(start=time.monotonic(),samples=[],check=lambda:None,torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda:None)))
            obs={}
            for c in r.CLASSES:
             for i in m['classes'][c]['test']:
              for d in r.CONDITIONS:
               for s in r.SEEDS:
                h=np.array([[kind(i)]],np.float32);pred=kind(i)>1.5
                w=witness(h,1,boxes) if pred else dict(eligible=False,reason='baseline_negative',cells=[],witness_pixels=0,positive_pixels=int((h>1).sum()))
                obs[c,i,d,s]=dict(witness=w,G_HF=pred,score=float(kind(i)),image_threshold=1.5,pixel_threshold=1.,HF_map_sha256=hashlib.sha256(h.tobytes()).hexdigest())
            with tempfile.TemporaryDirectory(prefix='context-predict-differential-') as tmp:
             base=Path(tmp);fit=base/'fit';fit.mkdir();(fit/'receipt.json').write_text('{}');old=base/'old';old.mkdir();new=base/'new';new.mkdir()
             with patch.object(r,'load_fit',return_value=(thresholds,{})),patch.object(r,'donors_for',return_value=[]),patch.object(r,'baseline_group',side_effect=baseline),patch.object(r,'hf_map_and_score',side_effect=map_score),patch.object(r.core,'witness_cells',side_effect=witness),patch.object(r.core,'describe_tokens',side_effect=describe),patch.object(r,'mode_result',side_effect=mode),patch.object(p,'Matcher',Matcher):
              r.predict(protocol,m,Features(),old,guard(),'protocol',base,fit)
              p.predict(protocol,m,Features(),new,guard(),'protocol',fit,obs)
             for name in ['decisions.jsonl.gz','matches.jsonl.gz']:
              with gzip.open(old/name,'rt') as f:a=[json.loads(x) for x in f]
              with gzip.open(new/name,'rt') as f:b=[json.loads(x) for x in f]
              assert a==b,name
              assert len(a)>0

    def test_malformed_prepared_cache_rejected(self):
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            import sys, tempfile, gzip, json, hashlib, copy
            from pathlib import Path
            import run_context_normal_predict as p
            import evaluate_context_normal as ev
            r=p.r
            m={'classes':{c:{'test':[f'{c}/test/{i:03d}' for i in range(160)]} for c in r.CLASSES}}
            protocol={'baseline_metadata_sha256':{'protocol.json':'a'*64},'pixel_thresholds':{'values':{f'{c}_s{s}':{'HF':1.} for c in r.CLASSES for s in r.SEEDS}}}
            rows=[dict(class_name=c,image_id=i,condition=d,seed=s,witness=dict(eligible=False,reason='baseline_negative',cells=[],witness_pixels=0,positive_pixels=0),G_HF=False,score=0.,image_threshold=1.5,pixel_threshold=1.,HF_map_sha256='f'*64,raw_index=0,raw_map_file_sha256='b'*64) for c in r.CLASSES for i in m['classes'][c]['test'] for d in r.CONDITIONS for s in r.SEEDS]
            base={(x['class_name'],x['seed'],x['condition'],x['image_id']):dict(HF_score=x['score'],image_threshold=x['image_threshold'],pixel_threshold=x['pixel_threshold'],G_HF=x['G_HF']) for x in rows}
            raw_hashes={f'{c}_s{s}':'b'*64 for c in r.CLASSES for s in r.SEEDS}
            def write(root,rr):
             source=r.sha(p.__file__);exe=dict(authorized=True,stage='prepare',device='cpu',threads=1,source_sha256=source)
             (root/'execution.json').write_text(json.dumps(exe))
             with gzip.open(root/'observations.jsonl.gz','wt') as f:
              for row in rr:f.write(json.dumps(row)+'\n')
             rec=dict(status='HF_WITNESSES_SEALED',protocol_sha256='a'*64,source_sha256=source,test_bundle_sha256='c'*64,GT_read=False,raw_maps_verified=True,normal_pixel_rank49_parity=True,observations=11520,baseline_metadata_sha256=protocol['baseline_metadata_sha256'],artifacts={n:r.sha(root/n) for n in ['execution.json','observations.jsonl.gz']},execution_sha256=r.sha(root/'execution.json'))
             (root/'receipt.json').write_text(json.dumps(rec));return dict(baseline_witness_receipt=dict(path=str(root/'receipt.json'),sha256=r.sha(root/'receipt.json')),protocol_sha256='a'*64,test_bundle_sha256='c'*64,source_sha256={'run_context_normal_predict.py':source})
            results=[]
            with tempfile.TemporaryDirectory(prefix='context-cache-regression-') as tmp:
             root=Path(tmp);exe=write(root,rows)
             assert len(p.cached_observations(exe,protocol,m))==11520
             assert len(ev.prepared_witnesses(exe,protocol,base,raw_hashes))==11520
             for name,fn,mutator in [
              ('missing_row',lambda e:p.cached_observations(e,protocol,m),lambda rr:rr.pop()),
              ('duplicate_row',lambda e:p.cached_observations(e,protocol,m),lambda rr:rr.append(copy.deepcopy(rr[0]))),
              ('changed_pixel_threshold',lambda e:p.cached_observations(e,protocol,m),lambda rr:rr[0].update(pixel_threshold=2.)),
              ('inconsistent_HF_decision',lambda e:p.cached_observations(e,protocol,m),lambda rr:rr[0].update(G_HF=True)),
              ('changed_HF_score',lambda e:ev.prepared_witnesses(e,protocol,base,raw_hashes),lambda rr:rr[0].update(score=.2)),
              ('changed_image_threshold',lambda e:ev.prepared_witnesses(e,protocol,base,raw_hashes),lambda rr:rr[0].update(image_threshold=1.6)),
              ('changed_rawmap_identity',lambda e:ev.prepared_witnesses(e,protocol,base,raw_hashes),lambda rr:rr[0].update(raw_map_file_sha256='d'*64)),
             ]:
              rr=copy.deepcopy(rows);mutator(rr);exe=write(root,rr)
              try:fn(exe)
              except (ValueError,AssertionError,RuntimeError) as ex:results.append(dict(case=name,status='REJECTED',message=str(ex)));continue
              raise AssertionError('accepted '+name)


if __name__=='__main__':unittest.main()
