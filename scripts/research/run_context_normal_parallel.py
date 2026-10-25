"""Bounded class-parallel CUDA normal fit; original backend and method unchanged.

Fresh subprocesses own separate CUDA contexts. The parent never initializes CUDA.
Completed classes may be imported only through pinned provenance and recomputed
outer quantiles. Each child constructs the full six-class permutation stream.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import run_context_normal_gpu as g

r = g.r


def validate_class(item, cls, manifest, groups):
    rows = item['per_image']
    ids = set(manifest['classes'][cls]['normal_fit'])
    r.require(len(rows) == 50 and {x['image_id'] for x in rows} == ids, 'class fit image coverage')
    r.require(set(item['arms']) == set(r.ARMS[1:]), 'class fit arms')
    for row in rows:
        excluded = groups[row['image_id']]
        eligible = [i for i in ids if groups[i] != excluded]
        r.require(row['exclusion_group'] == excluded and row['donor_images'] == len(eligible)
                  and row['donor_groups'] == len({groups[i] for i in eligible}), 'class donor/exclusion coverage')
        r.require(set(row['arms']) == set(r.ARMS[1:]), 'per-image arms')
        for arm in r.ARMS[1:]:
            v = row['arms'][arm]
            r.require(v['valid_queries'] > 0 and v['invalid_queries'] >= 0 and
                      v['valid_queries'] + v['invalid_queries'] == 3136, 'class query coverage')
            r.require(g.np.isfinite(v['t_ctr']) and v['t_ctr'] >= 0, 'finite center threshold')
            r.require(v['t_ctx'] is None if arm == 'CenterNormal' else
                      g.np.isfinite(v['t_ctx']) and v['t_ctx'] >= 0, 'context threshold')
    for arm in r.ARMS[1:]:
        expected = dict(t_ctr=r.q95([x['arms'][arm]['t_ctr'] for x in rows]),
                        t_ctx=None if arm == 'CenterNormal' else r.q95([x['arms'][arm]['t_ctx'] for x in rows]))
        r.require(item['arms'][arm] == expected, 'class nested q95 mismatch')


def verify_pin(pin):
    p = Path(pin['path'])
    r.require(p.is_absolute() and r.sha(p) == pin['sha256'], 'pinned file identity mismatch')
    return p


def provenance(e, p, m, features):
    """Authenticate completed classes without calling an unfinished run complete."""
    reused, records = {}, {}
    for cls, spec in e.get('reuse_classes', {}).items():
        r.require(cls in r.CLASSES, 'unknown reused class')
        ep = verify_pin(spec['execution'])
        old = r.read(ep)
        r.require(old['protocol_sha256'] == e['protocol_sha256'] and old['authorized'] is True
                  and old['stage'] == 'fit' and old['source_sha256'] == e['source_sha256']
                  and old['runtime'] == e['runtime'] and old['qualification_receipt'] == e['qualification_receipt'],
                  'reuse execution identity')
        class_path=verify_pin(spec['class_file'])
        r.require(ep.resolve()==(class_path.parent/'execution.json').resolve(), 'reuse execution location')
        item = r.read(class_path)
        progress_path=verify_pin(spec['progress'])
        r.require(progress_path.resolve()==(class_path.parent/'progress.jsonl').resolve(), 'reuse progress location')
        completed = [json.loads(x) for x in progress_path.read_text().splitlines()]
        completed = [x for x in completed if x.get('class_name') == cls and 'completed_images' in x]
        r.require(len(completed) == 50 and [x['completed_images'] for x in completed] == list(range(1,51))
                  and {x['image_id'] for x in completed} == set(m['classes'][cls]['normal_fit']), 'reuse progress coverage')
        validate_class(item, cls, m, features.groups)
        # Validate every reused H file again; imports cannot bypass payload checks.
        for image in m['classes'][cls]['normal_fit']:
            features.load(features.fit[image])
        reused[cls], records[cls] = item, dict(kind='reused_completed_class_from_partial_run', **spec)
    return reused, records


def child(args, e, p, m, features):
    cls = args.child_class
    r.require(cls in e['new_classes'] and cls in r.CLASSES, 'unexpected child class')
    out = Path(args.output)/'classes'/cls
    r.require(not out.exists(), 'refuse overwrite child')
    out.mkdir(parents=True)
    (out/'execution.json').write_bytes(Path(args.execution).read_bytes())
    r.require(r.sha(out/'execution.json')==args.execution_sha256,'child execution changed during copy')
    guard = None
    try:
        guard = g.Guard(e)
        # Construct ALL permutations before selecting a class; no reseeding.
        perms = r.permutations_for(m)
        donors = r.donors_for(cls, m, features, perms, guard)
        bank = g.gpu.CudaBank(donors)
        rows, checks = [], []
        queries = donors[:2] if e['operation'] == 'probe' else donors
        for query in queries:
            guard.check(); begin = time.monotonic()
            matches = bank.search(query.tokens, query.group_id)
            eligible = [d for d in donors if d.group_id != query.group_id]
            row = dict(image_id=query.image_id, exclusion_group=query.group_id,
                donor_images=len(eligible), donor_groups=len({d.group_id for d in eligible}),
                arms={a:r.fit_pair_quantiles(matches[a], a=='CenterNormal') for a in r.ARMS[1:]})
            rows.append(row)
            g.progress(out, class_name=cls, image_id=query.image_id, completed_images=len(rows),
                       seconds=time.monotonic()-begin, counters=dict(bank.stats))
            if e['operation'] == 'probe':
                # Parallel FP32 execution must retain original CPU identities.
                batch = g.subset(query.tokens, g.np.linspace(0, 3135, 32, dtype=int))
                sample = bank.search(batch, query.group_id)
                for arm in r.ARMS[1:]:
                    cpu = r.mode_result(batch, donors, arm, query.group_id)
                    checks.append(dict(image_id=query.image_id, arm=arm, **g.gpu.compare(cpu, sample[arm])))
        if e['operation'] == 'fit':
            item = dict(per_image=rows, arms={a:dict(t_ctr=r.q95([x['arms'][a]['t_ctr'] for x in rows]),
                t_ctx=None if a=='CenterNormal' else r.q95([x['arms'][a]['t_ctx'] for x in rows])) for a in r.ARMS[1:]})
            validate_class(item, cls, m, features.groups)
            r.write(out/(cls+'_fit.json'), item)
        else:
            r.write(out/'probe.json', dict(per_image=rows, checks=checks))
        guard.check()
        r.write(out/'receipt.json', dict(status='CLASS_FIT_COMPLETE' if e['operation']=='fit' else 'CLASS_PROBE_PASS',
            class_name=cls, protocol_sha256=e['protocol_sha256'], source_sha256=e['source_sha256'],
            scheduler_source_sha256=e['scheduler_source_sha256'], execution_sha256=args.execution_sha256,
            feature_sha256=features.verified, runtime=guard.runtime, actual_resources=guard.samples,
            nice=os.getpriority(os.PRIO_PROCESS,0),
            artifacts={x.name:r.sha(x) for x in out.iterdir() if x.is_file()},
            seconds=time.monotonic()-guard.start, new_encoder_forwards=0, test_features_read=False, GT_read=False))
        signal.alarm(0)
    except BaseException as exc:
        r.write(out/'failure.json', dict(status='FAILED_PRESERVED', error=type(exc).__name__, message=str(exc)))
        raise


def inspect_child(proc, ticks):
    path = Path('/proc')/str(proc.pid)
    if not path.exists():
        return 0
    r.require(path.stat().st_uid == os.getuid() and (ticks is None or path.joinpath('stat').read_text().split()[21] == ticks),
              'child PID identity changed')
    status = dict(x.split(':',1) for x in path.joinpath('status').read_text().splitlines() if ':' in x)
    return int(status.get('VmRSS','0 kB').split()[0])*1024


def stop_children(children, grace=15):
    """Attempt cleanup of every owned child even if another exits concurrently."""
    errors=[]
    for proc,ticks in children:
        if proc.poll() is None:
            try:
                inspect_child(proc,ticks)
                os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:
                pass
            except Exception as exc:
                errors.append(str(exc))
    for proc,ticks in children:
        try:
            proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            try:
                inspect_child(proc,ticks)
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as exc:
                errors.append(str(exc));continue
            proc.wait()
    return errors


def parent(args, e, p, m, features):
    out = Path(args.output)
    r.require(not out.exists(), 'refuse overwrite parent')
    out.mkdir(parents=True)
    (out/'execution.json').write_bytes(Path(args.execution).read_bytes())
    r.require(r.sha(out/'execution.json')==args.execution_sha256,'parent execution changed during copy')
    start = time.monotonic(); active = {}; all_children = []; peak_rss = 0
    def interrupted(*_):
        raise InterruptedError('parent interrupted')
    signal.signal(signal.SIGTERM, interrupted); signal.signal(signal.SIGINT, interrupted)
    try:
        result, lineage = provenance(e, p, m, features)
        pending = list(e['new_classes'])
        while pending or active:
            while pending and len(active) < e['workers']:
                cls = pending.pop(0)
                command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()),
                    '--protocol', args.protocol, '--protocol-sha256', args.protocol_sha256,
                    '--baseline-root', args.baseline_root, '--normal-bundle', args.normal_bundle,
                    '--execution', args.execution, '--execution-sha256', args.execution_sha256,
                    '--output', args.output, '--child-class', cls]
                with (out/(cls+'.log')).open('x') as log:
                    proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                # Popen-owned, unreaped children cannot have their PID reused.
                all_children.append((proc,None))
                ticks = Path(f'/proc/{proc.pid}/stat').read_text().split()[21]
                active[cls] = (proc, ticks); all_children[-1]=(proc,ticks)
                g.progress(out, event='child_started', class_name=cls, pid=proc.pid, start_ticks=ticks)
            rss = sum(inspect_child(proc,ticks) for proc,ticks in active.values())
            own = dict(x.split(':',1) for x in Path('/proc/self/status').read_text().splitlines() if ':' in x)
            rss += int(own['VmRSS'].split()[0])*1024
            peak_rss = max(peak_rss,rss)
            r.require(rss <= e['max_total_rss_bytes'], 'parallel aggregate RSS cap')
            r.require(time.monotonic()-start <= e['max_wall_seconds'], 'parallel wall cap')
            for cls,(proc,ticks) in list(active.items()):
                if proc.poll() is None:
                    continue
                r.require(proc.wait()==0, 'child failed: '+cls)
                folder=out/'classes'/cls; receipt=r.read(folder/'receipt.json')
                r.require(receipt['execution_sha256']==args.execution_sha256 and receipt['runtime']==e['runtime']
                          and receipt['source_sha256']==e['source_sha256']
                          and receipt['scheduler_source_sha256']==e['scheduler_source_sha256']
                          and receipt['protocol_sha256']==args.protocol_sha256, 'child lineage mismatch')
                r.require(receipt['status']==('CLASS_FIT_COMPLETE' if e['operation']=='fit' else 'CLASS_PROBE_PASS'), 'child status')
                r.require(receipt['class_name']==cls and receipt['nice']==e['nice'], 'child class/priority')
                r.require(receipt['new_encoder_forwards']==0 and receipt['test_features_read'] is False
                          and receipt['GT_read'] is False, 'child normal-only scope')
                for name,digest in receipt['artifacts'].items():
                    r.require(r.sha(r.safe_file(folder,name))==digest, 'child artifact identity')
                expected={str(r.safe_file(features.normal_path.parent,features.fit[i]['H']['path'])):
                          features.fit[i]['H']['sha256'] for i in m['classes'][cls]['normal_fit']}
                r.require(receipt['feature_sha256']==expected and not(set(expected)&set(features.verified)), 'child feature identity/overlap')
                features.verified.update(receipt['feature_sha256'])
                lineage[cls] = dict(kind='parallel_class', receipt=str(folder/'receipt.json'),
                                    receipt_sha256=r.sha(folder/'receipt.json'))
                if e['operation']=='fit':
                    item=r.read(folder/(cls+'_fit.json'));validate_class(item,cls,m,features.groups);result[cls]=item
                del active[cls]
                g.progress(out,event='child_complete',class_name=cls,pid=proc.pid)
            time.sleep(.25)
        if e['operation']=='fit':
            r.require(set(result)==set(r.CLASSES) and len(features.verified)==300, 'full aggregate coverage')
            result={c:result[c] for c in r.CLASSES}
            for cls,item in result.items(): r.write(out/(cls+'_fit.json'),item)
            r.write(out/'thresholds.json', result)
            perms=r.permutations_for(m)
            r.write(out/'permutations.json',{c:{i:v.tolist() for (cl,i),v in perms.items() if cl==c} for c in r.CLASSES})
        r.write(out/'parallel_manifest.json',dict(classes=lineage,workers=e['workers'],peak_total_rss_bytes=peak_rss,
                                               all_children_reaped=all(x.poll() is not None for x,_ in all_children)))
        # Seal child receipts and outputs by relative path, not just summaries.
        artifacts={str(x.relative_to(out)):r.sha(x) for x in out.rglob('*') if x.is_file()}
        r.write(out/'receipt.json',dict(status='FIT_COMPLETE_NOT_EVALUATED' if e['operation']=='fit' else 'PARALLEL_PROBE_PASS',
            protocol_sha256=args.protocol_sha256,source_sha256=e['source_sha256'],
            scheduler_source_sha256=e['scheduler_source_sha256'],feature_sha256=features.verified,
            source_groups=features.groups,runtime=e['runtime'],artifacts=artifacts,
            actual_resources=[dict(peak_total_rss_bytes=peak_rss)],seconds=time.monotonic()-start,
            new_encoder_forwards=0,test_features_read=False,GT_read=False))
    except BaseException as exc:
        r.write(out/'failure.json',dict(status='FAILED_PRESERVED',error=type(exc).__name__,message=str(exc)))
        raise
    finally:
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,signal.SIG_IGN)
        errors=stop_children(all_children)
        if errors:
            print(json.dumps(dict(cleanup_errors=errors)),file=sys.stderr,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ['protocol','protocol-sha256','baseline-root','normal-bundle','execution','execution-sha256','output']:
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--child-class')
    args=ap.parse_args();r.require(r.sha(args.execution)==args.execution_sha256,'execution identity')
    e=r.read(args.execution)
    r.require(e.get('nice')==0 and os.getpriority(os.PRIO_PROCESS,0)==0,'normal scheduling priority required')
    r.require(e.get('scheduler_source_sha256')==r.sha(__file__),'scheduler source identity')
    r.require(e.get('operation') in ('probe','fit') and type(e.get('workers')) is int and 1<=e['workers']<=3,
              'parallel operation/budget')
    r.require(type(e.get('max_total_rss_bytes')) is int and e['max_total_rss_bytes']>0,'aggregate RSS budget')
    g.authenticate(e,'fit',args.protocol_sha256)
    p=r.load_protocol(args.protocol,args.protocol_sha256);m=r.metadata(p,Path(args.baseline_root))
    features=r.Features(args.normal_bundle,p,m)
    r.require(set(e['new_classes']) <= set(r.CLASSES) and len(set(e['new_classes']))==len(e['new_classes']), 'new class set')
    r.require(not (set(e['new_classes']) & set(e.get('reuse_classes',{}))), 'duplicate new/reused class')
    if e['operation']=='fit':
        r.require(set(e['new_classes']) | set(e.get('reuse_classes',{})) == set(r.CLASSES), 'fit class partition')
        pin=verify_pin(e['parallel_probe_receipt']);probe=r.read(pin)
        r.require(probe['status']=='PARALLEL_PROBE_PASS' and probe['scheduler_source_sha256']==e['scheduler_source_sha256']
                  and probe['source_sha256']==e['source_sha256'] and probe['runtime']==e['runtime']
                  and probe['protocol_sha256']==args.protocol_sha256, 'parallel qualification identity')
        for name,digest in probe['artifacts'].items():
            r.require(r.sha(r.safe_file(pin.parent,name))==digest,'parallel qualification artifact')
        pe=r.read(pin.parent/'execution.json');pm=r.read(pin.parent/'parallel_manifest.json')
        r.require(pe['operation']=='probe' and pe['workers']==e['workers'] and pe['new_classes']==e['new_classes']
                  and set(pm['classes'])==set(e['new_classes']) and pm['all_children_reaped'] is True,
                  'parallel qualification coverage')
    out=Path(args.output).resolve()
    r.require(not any(out.is_relative_to(Path(v).resolve()) for v in
                     [args.baseline_root,Path(args.normal_bundle).parent]), 'output inside immutable inputs')
    (child if args.child_class else parent)(args,e,p,m,features)


if __name__=='__main__':main()
