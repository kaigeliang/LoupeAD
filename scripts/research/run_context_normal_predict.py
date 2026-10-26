"""Qualified CUDA adapter for the frozen four-arm prediction loop.

Uses unchanged CPU primitives for features, geometry, witnesses and thresholds.
A sealed CPU preparation avoids moving raw maps between hosts; near-threshold chunks replay
the original CPU search. Qualification uses normal features and reads no GT.
"""
import os
_visible = os.environ.get('CUDA_VISIBLE_DEVICES')
import run_context_normal_gpu as fit_gpu
if _visible is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = _visible
import argparse
import gc
import gzip
from pathlib import Path
import signal
import time
import numpy as np
import run_context_normal_export as exporter

r, gpu = fit_gpu.r, fit_gpu.gpu
SOURCES = ('run_context_normal_predict.py', 'context_normal_gpu.py', 'run_context_normal_gpu.py',
           'run_context_normal_export.py')


def pinned(pin):
    r.require(isinstance(pin, dict) and set(pin) == {'path', 'sha256'}, 'missing file pin')
    p = Path(pin['path'])
    r.require(p.is_absolute() and r.sha(p) == pin['sha256'], 'pinned file identity')
    return p


def authenticate_controller(e, p, protocol_sha, test_bundle, manifest):
    r.authenticate_export(e, p, protocol_sha, test_bundle, manifest)
    ep = pinned(e['export_execution'])
    ee = r.read(ep)
    exporter.authenticate(ee, p, protocol_sha, True, ee['gpu_resources']['allow_shared_gpu'])
    expected = exporter.lineage(ee, r.sha(ep))
    for name in ('export_receipt', 'parity_receipt'):
        path = pinned(e[name]); rec = r.read(path)
        r.require(rec['execution_lineage'] == expected and rec['execution_sha256'] == r.sha(ep)
                  and rec['execution_controller_sha256'] == r.sha(exporter.__file__), 'controller receipt chain')
        r.require(r.sha(path.parent/'execution.json') == r.sha(ep), 'sealed export execution')
        r.require(r.sha(path.parent/'plan.json') == rec['plan_file_sha256'], 'sealed logical plan')
    rec = r.read(pinned(e['export_receipt']))
    r.require(rec['new_encoder_forwards'] == 15360 and rec['GT_or_alarm_selection_used'] is False,
              'export scope changed')
    r.require(r.read(test_bundle)['lineage']['execution_controller'] == expected, 'bundle controller chain')
    audit = r.read(pinned(e['export_audit']))
    r.require(audit['status'] == 'PASS' and audit['arrays_verified'] == 3840
              and audit['bundle_sha256'] == r.sha(test_bundle), 'full export audit missing')


def near_threshold_chunks(batch, matches, thresholds):
    near = np.zeros(len(batch.cells), bool)
    for arm, result in matches.items():
        t = thresholds[arm]
        near |= result.valid & (np.abs(result.R - t['t_ctr']) <= 2*gpu.ATOL)
        if arm != 'CenterNormal':
            near |= result.valid & (np.abs(result.C - t['t_ctx']) <= 2*gpu.ATOL)
    return sorted({int(i)//32 for i in np.flatnonzero(near)})


class Matcher:
    def __init__(self, donors, thresholds, cpu_mode):
        self.donors, self.thresholds, self.cpu_mode = donors, thresholds, cpu_mode
        self.bank = gpu.CudaBank(donors)
        self.last_batch, self.matches = None, None
        self.cpu_threshold_chunks = 0

    def search(self, batch):
        if batch is self.last_batch:
            return self.matches
        results = self.bank.search(batch)
        # Replay the same 32-query grouping as the original CPU implementation.
        for chunk in near_threshold_chunks(batch, results, self.thresholds):
            ix = np.arange(chunk*32, min((chunk+1)*32, len(batch.cells)))
            part = fit_gpu.subset(batch, ix)
            for arm, target in results.items():
                cpu = self.cpu_mode(part, self.donors, arm)
                target.C[ix], target.R[ix], target.valid[ix] = cpu.C, cpu.R, cpu.valid
                for j, k in enumerate(ix):
                    target.reasons[k], target.donors[k] = cpu.reasons[j], cpu.donors[j]
            self.cpu_threshold_chunks += 1
        self.last_batch, self.matches = batch, results
        return results


def qualify(p, manifest, features, thresholds, perms, out, guard):
    records = []
    for cls in r.CLASSES:
        donors = r.donors_for(cls, manifest, features, perms, guard)
        matcher = Matcher(donors, thresholds[cls]['arms'], r.mode_result)
        # Two predeclared normal images per class, 32 spatially spread tokens.
        for query in donors[:2]:
            batch = fit_gpu.subset(query.tokens, np.linspace(0, len(query.tokens.cells)-1, 32, dtype=int))
            result = matcher.search(batch)
            for arm in r.ARMS[1:]:
                cpu = r.mode_result(batch, donors, arm)
                check = gpu.compare(cpu, result[arm])
                a = r.supported(cpu, thresholds[cls]['arms'][arm], arm == 'CenterNormal')
                b = r.supported(result[arm], thresholds[cls]['arms'][arm], arm == 'CenterNormal')
                r.require(np.array_equal(a, b), 'prediction support parity')
                records.append(dict(class_name=cls, image_id=query.image_id, arm=arm,
                                    support_equal=True, queries=32, **check))
            guard.check()
        del matcher, donors
        gc.collect(); guard.torch.cuda.empty_cache()
    r.write(out/'parity.json', dict(status='PASS', records=records, GT_read=False,
        scope='two first-sorted normals per class, 32 tokens, no group exclusion as in prediction',
        guarantee='sample parity, not universal bitwise equivalence'))


def prepare(p, manifest, root, out, guard, execution_sha):
    """Compute original HF witnesses where the immutable raw maps reside."""
    count = 0
    with gzip.open(out/'observations.jsonl.gz', 'wt') as stream:
        for cls in r.CLASSES:
            for seed in r.SEEDS:
                raw, lookup, params = r.baseline_group(root, cls, seed, manifest, guard, p)
                maxima = [float(r.hf_map_and_score(raw[lookup[('normal_threshold','clean',i)][0]],params)[0].max())
                          for i in manifest['classes'][cls]['normal_threshold']]
                ptau = p['pixel_thresholds']['values'][f'{cls}_s{seed}']['HF']
                r.require(sorted(maxima)[48] == ptau, 'pixel rank49 parity failure')
                group_receipt = r.read(root/'groups'/f'{cls}_s{seed}'/'score_receipt.json')
                for image in sorted(manifest['classes'][cls]['test']):
                    for condition in r.CONDITIONS:
                        guard.check()
                        index, old_score = lookup[('test',condition,image)]
                        hf, score = r.hf_map_and_score(raw[index],params)
                        tau = params['arms']['HiFusion']['threshold']
                        r.require(np.isclose(score,old_score,atol=2e-5,rtol=2e-5) and
                                  (score>tau)==(old_score>tau), 'original HF score/decision parity')
                        pred = bool(old_score > tau)
                        # Geometry comes from authenticated export metadata, no RGB/GT needed.
                        row = prepare.rows[(cls,image,condition)]
                        boxes = r.canvas_boxes(row['native_wh'])
                        r.require([list(x) for x in boxes] == row['canvas_boxes'], 'canonical geometry')
                        w = r.core.witness_cells(hf,ptau,np.asarray(boxes,np.int32)) if pred else dict(
                            eligible=False,reason='baseline_negative',cells=[],witness_pixels=0,
                            positive_pixels=int((hf>ptau).sum()))
                        r.json_line(stream,dict(class_name=cls,image_id=image,condition=condition,seed=seed,
                            witness=w,G_HF=pred,score=old_score,image_threshold=tau,pixel_threshold=ptau,
                            HF_map_sha256=r.hashlib.sha256(hf.tobytes()).hexdigest(),raw_index=index,
                            raw_map_file_sha256=group_receipt['artifacts']['rawmaps.npy']))
                        count += 1
                print(r.json.dumps(dict(stage='prepare',class_name=cls,seed=seed,observations=count)),flush=True)
                del raw
    r.require(count==11520,'complete baseline observations')
    r.write(out/'receipt.json',dict(status='HF_WITNESSES_SEALED',observations=count,
        protocol_sha256=prepare.protocol_sha,source_sha256=r.sha(__file__),execution_sha256=execution_sha,
        baseline_metadata_sha256=p['baseline_metadata_sha256'],test_bundle_sha256=prepare.bundle_sha,
        artifacts={f.name:r.sha(f) for f in out.iterdir() if f.is_file()},GT_read=False,
        raw_maps_verified=True,normal_pixel_rank49_parity=True,new_encoder_forwards=0,
        seconds=time.monotonic()-guard.start,actual_resources=guard.samples))


def cached_observations(e,p,manifest):
    path=pinned(e['baseline_witness_receipt']); rec=r.read(path)
    r.require(rec['status']=='HF_WITNESSES_SEALED' and rec['protocol_sha256']==e['protocol_sha256']
              and rec['source_sha256']==r.sha(__file__) and rec['test_bundle_sha256']==e['test_bundle_sha256']
              and rec['GT_read'] is False and rec['raw_maps_verified'] is True
              and rec['normal_pixel_rank49_parity'] is True and rec['observations']==11520
              and rec['baseline_metadata_sha256']==p['baseline_metadata_sha256'],'baseline witness provenance')
    for name,value in rec['artifacts'].items():
        r.require(r.sha(r.safe_file(path.parent,name))==value,'baseline witness artifact')
    expected={(c,i,d,s) for c in r.CLASSES for i in manifest['classes'][c]['test']
              for d in r.CONDITIONS for s in r.SEEDS}
    fields={'class_name','image_id','condition','seed','witness','G_HF','score','image_threshold',
            'pixel_threshold','HF_map_sha256','raw_index','raw_map_file_sha256'}
    result={}
    with gzip.open(path.parent/'observations.jsonl.gz','rt') as f:
        for line in f:
            row=r.json.loads(line);k=tuple(row[n] for n in ('class_name','image_id','condition','seed'))
            r.require(set(row)==fields and k in expected and k not in result,'cached observation identity')
            r.require(row['G_HF']==(row['score']>row['image_threshold']),'cached HF decision')
            r.require(row['pixel_threshold']==p['pixel_thresholds']['values'][f'{k[0]}_s{k[3]}']['HF'],'pixel threshold')
            result[k]=row
    r.require(set(result)==expected,'cached observation coverage')
    return result


def predict(p,m,features,out,guard,protocol_sha,fit_root,observations):
    thresholds,perms=r.load_fit(fit_root,protocol_sha,m)
    decisions=queries=matches_count=0
    with gzip.open(out/'decisions.jsonl.gz','wt') as df, gzip.open(out/'matches.jsonl.gz','wt') as mf:
        for cls in r.CLASSES:
            donors=r.donors_for(cls,m,features,perms,guard)
            matcher=Matcher(donors,thresholds[cls]['arms'],r.mode_result)
            for image in sorted(m['classes'][cls]['test']):
                for condition in r.CONDITIONS:
                    guard.check();row=features.tests[cls,image,condition]
                    grid=features.load(row,test=True)
                    obs={s:observations[cls,image,condition,s] for s in r.SEEDS}
                    cells=sorted({tuple(c) for o in obs.values() if o['witness']['eligible'] for c in o['witness']['cells']})
                    supports={}
                    if cells:
                        tokens=r.core.describe_tokens(grid,np.asarray(cells,np.int32))
                        r.require(not any(v in ('nonfinite_input','nonfinite_computation','nonunit_center','nonunit_ring_token')
                                          for v in tokens.reasons),'query descriptor computation failure')
                        matches=matcher.search(tokens)
                        for arm in r.ARMS[1:]:
                            match=matches[arm];sup=r.supported(match,thresholds[cls]['arms'][arm],arm=='CenterNormal')
                            supports[arm]={c:bool(sup[i]) for i,c in enumerate(cells)}
                            records=match.to_dict()
                            for i,cell in enumerate(cells):
                                r.json_line(mf,dict(class_name=cls,image_id=image,condition=condition,arm=arm,cell=list(cell),
                                    C=None if arm=='CenterNormal' else records['C'][i],R=records['R'][i],valid=records['valid'][i],
                                    reason=records['reasons'][i],donors=records['donors'][i],supported=bool(sup[i]),
                                    feature_file_sha256=row['H']['sha256']))
                                matches_count+=1
                    for seed,o in obs.items():
                        w=o['witness'];wh=r.hashlib.sha256(r.json.dumps(w,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                        for arm in r.ARMS:
                            outcome=dict(V=False,G_new=o['G_HF'],reason='original_HF') if arm=='HF' else r.core.veto_decision(o['G_HF'],w,supports.get(arm,{}))
                            r.require(not outcome['G_new'] or o['G_HF'],'veto introduced alarm')
                            r.json_line(df,dict(class_name=cls,image_id=image,condition=condition,seed=seed,arm=arm,
                                G_HF=o['G_HF'],**outcome,HF_score=o['score'],image_threshold=o['image_threshold'],
                                pixel_threshold=o['pixel_threshold'],HF_map_sha256=o['HF_map_sha256'],witness=w,witness_sha256=wh,
                                feature_file_sha256=row['H']['sha256'],raw_heatmap_unchanged=True,final_binary_map='G_new * original_HF_pixel_mask'))
                            decisions+=1
                    queries+=1
                    if queries%16==0:print(r.json.dumps(dict(stage='predict',completed=queries,total=3840,elapsed_seconds=time.monotonic()-guard.start)),flush=True)
            del matcher,donors
            gc.collect();guard.torch.cuda.empty_cache()
    r.require(decisions==46080 and queries==3840,'complete four-arm matrix')
    guard.check()
    r.write(out/'receipt.json',dict(status='PREDICTIONS_SEALED_NOT_EVALUATED',protocol_sha256=protocol_sha,
        normal_bundle_sha256=p['normal_bundle_sha256'],test_bundle_sha256=features.test_bundle_sha,
        fit_receipt_sha256=r.sha(fit_root/'receipt.json'),feature_sha256=features.verified,
        artifacts={f.name:r.sha(f) for f in out.iterdir() if f.is_file()},decisions=decisions,
        unique_image_conditions=queries,match_records=matches_count,actual_resources=guard.samples,
        seconds=time.monotonic()-guard.start,GT_read=False,metrics_computed=False,new_encoder_forwards=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol','protocol-sha256','execution','execution-sha256','baseline-root',
                 'normal-bundle','test-bundle','fit-root','output'):
        ap.add_argument('--'+name, required=True)
    ap.add_argument('--stage', choices=['prepare','qualify','predict'], required=True)
    ap.add_argument('--execute', action='store_true')
    args = ap.parse_args()
    r.require(args.execute and r.sha(args.execution) == args.execution_sha256, 'explicit sealed execution required')
    e = r.read(args.execution)
    if args.stage == 'prepare':
        p=r.load_protocol(args.protocol,args.protocol_sha256);m=r.metadata(p,Path(args.baseline_root))
        r.require(e['source_sha256']==r.sha(__file__) and r.sha(args.test_bundle)==e['test_bundle_sha256'],'prepare input/source')
        t=r.read(args.test_bundle);prepare.rows={(x['class_name'],x['image_id'],x['condition']):x for x in t['images']}
        expected={(c,i,d) for c in r.CLASSES for i in m['classes'][c]['test'] for d in r.CONDITIONS}
        r.require(len(t['images'])==3840 and set(prepare.rows)==expected,'prepare geometry coverage')
        prepare.protocol_sha=args.protocol_sha256;prepare.bundle_sha=e['test_bundle_sha256']
        out=Path(args.output);r.require(not out.exists() and not out.resolve().is_relative_to(Path(args.baseline_root).resolve()),'new prepare output')
        out.mkdir(parents=True);(out/'execution.json').write_bytes(Path(args.execution).read_bytes())
        guard=r.Guard(e,args.protocol_sha256,'prepare')
        try:
            prepare(p,m,Path(args.baseline_root),out,guard,args.execution_sha256)
            signal.alarm(0)
        except BaseException as exc:
            r.write(out/'failure.json',dict(status='FAILED_NOT_COMPLETE',error=type(exc).__name__,message=str(exc)))
            raise
        return
    r.require(e['schema'] == 'context-normal-cuda-predict-execution-v1' and e['authorized'] is True
              and e['protocol_sha256'] == args.protocol_sha256 and e['stage'] == args.stage
              and e['device'] == 'cuda:0' and e['threads'] == 1, 'execution scope')
    r.require(set(e['source_sha256']) == set(SOURCES), 'source set')
    for name, sha in e['source_sha256'].items():
        r.require(r.sha(Path(__file__).with_name(name)) == sha, 'source identity')
    p = r.load_protocol(args.protocol, args.protocol_sha256)
    m = r.metadata(p, Path(args.baseline_root))
    r.require(r.sha(args.test_bundle) == e['test_bundle_sha256'] and
              r.sha(Path(args.fit_root)/'receipt.json') == e['fit_receipt_sha256'], 'input seals')
    authenticate_controller(e, p, args.protocol_sha256, args.test_bundle, m)
    thresholds, perms = r.load_fit(Path(args.fit_root), args.protocol_sha256, m)
    if args.stage == 'predict':
        qpath = pinned(e['qualification_receipt']); q = r.read(qpath)
        r.require(q['status'] == 'CUDA_PREDICT_QUALIFICATION_PASS' and q['source_sha256'] == e['source_sha256']
                  and q['runtime'] == e['runtime'] and q['protocol_sha256'] == args.protocol_sha256
                  and q['fit_receipt_sha256'] == e['fit_receipt_sha256'] and q['GT_read'] is False,
                  'prediction qualification chain')
        for name, digest in q['artifacts'].items():
            r.require(r.sha(r.safe_file(qpath.parent, name)) == digest, 'qualification artifacts')
    features = r.Features(args.normal_bundle, p, m, args.test_bundle if args.stage == 'predict' else None,
                          args.protocol_sha256)
    out = Path(args.output).resolve()
    inputs = [Path(x).resolve() for x in (args.baseline_root, args.fit_root,
              str(Path(args.normal_bundle).parent), str(Path(args.test_bundle).parent), str(Path(__file__).parent))]
    r.require(not out.exists() and not any(out.is_relative_to(x) for x in inputs), 'immutable output boundary')
    out.mkdir(parents=True)
    (out/'execution.json').write_bytes(Path(args.execution).read_bytes())
    r.require(r.sha(out/'execution.json') == args.execution_sha256, 'execution copy')
    guard = None
    try:
        guard = fit_gpu.Guard(e)
        if args.stage == 'qualify':
            qualify(p, m, features, thresholds, perms, out, guard)
            r.write(out/'receipt.json', dict(status='CUDA_PREDICT_QUALIFICATION_PASS', protocol_sha256=args.protocol_sha256,
                source_sha256=e['source_sha256'], runtime=guard.runtime, GT_read=False, test_features_read=False,
                fit_receipt_sha256=e['fit_receipt_sha256'], new_encoder_forwards=0,
                artifacts={f.name:r.sha(f) for f in out.iterdir() if f.is_file()},
                seconds=time.monotonic()-guard.start, actual_resources=guard.samples))
        else:
            observations=cached_observations(e,p,m)
            predict(p,m,features,out,guard,args.protocol_sha256,Path(args.fit_root),observations)
        signal.alarm(0)
        print(r.json.dumps(dict(stage=args.stage, status='COMPLETE', receipt=str(out/'receipt.json'))), flush=True)
    except BaseException as exc:
        r.write(out/'failure.json', dict(status='FAILED_NOT_COMPLETE', error=type(exc).__name__, message=str(exc),
            partial_outputs_preserved=True, automatic_retry=False))
        raise


if __name__ == '__main__':
    main()
