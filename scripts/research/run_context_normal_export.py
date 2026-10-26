"""Explicit execution amendment for the frozen ContextNormal feature exporter.

Scientific protocol, logical input URIs, plan and encoder code stay unchanged.
Physical copies are content authenticated; effective GPU permission/resources
come from a separate sealed execution. Only parity and export are exposed.
"""
import argparse
import copy
import json
from pathlib import Path
import shutil
import signal
import time
import export_context_normal_features as f


def authenticate(e, protocol, protocol_sha, explicit_gpu, shared_gpu):
    f.require(e.get('schema')=='context-normal-export-execution-v1' and e.get('authorized') is True
              and e.get('protocol_sha256')==protocol_sha, 'GPU execution authorization/identity')
    f.require(e.get('controller_sha256')==f.sha(__file__), 'controller source identity')
    f.require(e.get('exporter_sha256')==f.sha(f.__file__)==protocol['feature_export']['exporter_sha256']
              and e.get('helper_sha256')==f.HELPER_SHA, 'frozen exporter/helper identity')
    f.require(e.get('normal_bundle_sha256')==protocol['feature_export']['normal_bundle']['sha256'], 'normal bundle identity')
    f.require(e.get('canonical_normal_bundle')==protocol['feature_export']['normal_bundle']['path'], 'normal canonical URI')
    f.require(e.get('encoder_views')=={'parity':48,'export':15360}, 'encoder scope')
    for key in ('canonical_source_root','physical_source_root','physical_normal_bundle'):
        f.require(isinstance(e.get(key),str) and Path(e[key]).is_absolute(), 'absolute storage mapping required')
    f.require(set(e.get('preflight_receipt',{}))=={'path','sha256'}, 'preflight pin missing')
    f.require(Path(e['preflight_receipt']['path']).is_absolute() and
              f.valid_sha(e['preflight_receipt']['sha256']), 'preflight absolute path/SHA required')
    config=copy.deepcopy(protocol['feature_export'])
    config['authorization']={'gpu_export':True}
    config['gpu_resources']=e['gpu_resources']
    config['required_runtime_versions']=e['required_runtime_versions']
    for stage in ('parity','export'):
        f.validate_authorization(config,stage,explicit_gpu,shared_gpu)
    return config


def context_for(e, protocol_path, protocol_sha, repo_root, config):
    context=f.load_context(protocol_path,protocol_sha,repo_root,Path(e['canonical_source_root']))
    # Assert the original logical plan before routing reads to verified copies.
    f.require(f.digest(context['plan'])==e['plan_sha256'],'logical plan identity changed')
    f.require(str(context['normal_path'])==e['canonical_normal_bundle'],'logical normal path changed')
    f.verify_file(Path(e['physical_normal_bundle']),e['normal_bundle_sha256'])
    context['source_root']=Path(e['physical_source_root']).resolve()
    context['allowed']=[context['source_root']]
    context['normal_path']=Path(e['physical_normal_bundle']).resolve()
    context['config']=config
    return context


def lineage(e, execution_sha):
    return dict(controller_sha256=e['controller_sha256'],execution_sha256=execution_sha,
        canonical_input_uris=dict(source_root=e['canonical_source_root'],normal_bundle=e['canonical_normal_bundle']),
        physical_access_paths=dict(source_root=e['physical_source_root'],normal_bundle=e['physical_normal_bundle']),
        relocation='Content-authenticated copies; logical scientific plan retained; effective GPU resources separately authorized.')


def check_parity_execution(prior, e, execution_sha):
    f.require(prior.get('execution_sha256')==execution_sha and
              prior.get('execution_controller_sha256')==e['controller_sha256'] and
              prior.get('execution_lineage')==lineage(e,execution_sha), 'parity execution/controller changed')
    f.require(prior.get('new_encoder_forwards')==48,'parity forward budget')


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['parity','export'],required=True)
    for name in ['protocol','protocol-sha256','repo-root','execution','execution-sha256','output']:
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--parity-receipt');ap.add_argument('--parity-receipt-sha256')
    ap.add_argument('--authorize-gpu-export',action='store_true')
    ap.add_argument('--allow-shared-gpu',action='store_true')
    args=ap.parse_args(argv)
    f.verify_file(Path(args.protocol),args.protocol_sha256)
    f.verify_file(Path(args.execution),args.execution_sha256)
    p,e=f.read(args.protocol),f.read(args.execution)
    config=authenticate(e,p,args.protocol_sha256,args.authorize_gpu_export,args.allow_shared_gpu)
    helper=f.frozen_helper()
    context=context_for(e,Path(args.protocol),args.protocol_sha256,Path(args.repo_root),config)
    out=Path(args.output).resolve()
    f.require(out.parent.is_dir() and not out.exists(),'new output directory with existing parent required')
    forbidden=context['allowed']+[context['normal_path'].parent,Path(args.repo_root).resolve(),
        Path(args.protocol).resolve().parent,Path(__file__).resolve().parent]+[x.resolve().parent for x in context['paths'].values()]
    f.require(not any(out.is_relative_to(x) for x in forbidden),
              'output inside immutable inputs')
    out.mkdir()
    (out/'execution.json').write_bytes(Path(args.execution).read_bytes())
    f.verify_file(out/'execution.json',args.execution_sha256)
    started=time.monotonic();encoder=None
    receipt=dict(schema=f.SCHEMA,stage=args.stage,status='STARTED',protocol_sha256=args.protocol_sha256,
        exporter_sha256=f.sha(f.__file__),plan_sha256=f.digest(context['plan']),new_encoder_forwards=0,
        execution_sha256=args.execution_sha256,execution_controller_sha256=f.sha(__file__),
        execution_lineage=lineage(e,args.execution_sha256))
    try:
        def interrupted(signum, frame):
            raise InterruptedError('controller interrupted by signal '+str(signum))
        signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
        with helper.task_lock(args.protocol_sha256),helper.time_limit(config['gpu_resources']['stage_timeout_seconds'][args.stage]):
            reserve=config['cpu']['min_free_disk_bytes']
            if args.stage=='export':reserve+=f.budget()['npy_files_bytes']+512*1024**2
            f.require(shutil.disk_usage(out).free>=reserve,'insufficient disk/reserve')
            receipt['plan_file_sha256']=f.write(out/'plan.json',context['plan'])
            geometry=f.geometry_module(context,helper)
            pin=e['preflight_receipt'];pref_path=Path(pin['path'])
            preflight,pref=f.reauthenticate_preflight(pref_path,pin['sha256'],context,helper)
            receipt.update(preflight_receipt_sha256=pin['sha256'],preflight_manifest_sha256=pref['preflight_manifest_sha256'])
            if args.stage=='export':
                f.require(args.parity_receipt and args.parity_receipt_sha256,'successful parity pin required')
                parity_path=Path(args.parity_receipt)
                prior=f.checked_receipt(parity_path,args.parity_receipt_sha256,'PASS_PARITY',context)
                check_parity_execution(prior,e,args.execution_sha256)
                f.verify_file(parity_path.parent/'execution.json',args.execution_sha256)
                f.verify_file(parity_path.parent/'plan.json',prior['plan_file_sha256'])
                f.require(prior['preflight_receipt_sha256']==pin['sha256'] and
                          prior['preflight_manifest_sha256']==pref['preflight_manifest_sha256'],'parity/preflight binding')
                f.verify_file(parity_path.parent/'parity.json',prior['parity_sha256'])
                f.validate_parity_result(f.read(parity_path.parent/'parity.json'),preflight)
                receipt['parity_receipt_sha256']=args.parity_receipt_sha256
            encoder=helper.Encoder({'resources':config['gpu_resources'],
                'required_runtime_versions':config['required_runtime_versions']},context['source_root'],args.allow_shared_gpu)
            if args.stage=='parity':
                receipt['parity_sha256']=f.write(out/'parity.json',f.numerical_parity(context,preflight,helper,geometry,encoder))
                receipt['status']='PASS_PARITY'
            else:
                f.require(encoder.versions==prior['runtime_versions'],'export runtime differs from parity')
                original_sha=f.export_arrays(context,preflight,helper,geometry,encoder,out)
                # Preserve the unextended producer metadata before adding the
                # controller's explicit execution/storage lineage and sealing it.
                (out/'bundle.json').rename(out/'bundle_exporter.json')
                bundle=f.read(out/'bundle_exporter.json')
                bundle['lineage']['execution_controller']=lineage(e,args.execution_sha256)
                receipt['unextended_bundle_sha256']=original_sha
                receipt['bundle_sha256']=f.write(out/'bundle.json',bundle)
                receipt['status']='EXPORT_COMPLETE'
            f.require(encoder.views==e['encoder_views'][args.stage],'encoder view budget changed')
            receipt.update(new_encoder_forwards=encoder.views,runtime_versions=encoder.versions,gpu=encoder.snapshot,
                peak_gpu_allocated_bytes=encoder.torch.cuda.max_memory_allocated(),wall_seconds=time.monotonic()-started,
                GT_or_alarm_selection_used=False)
            f.write(out/'receipt.json',receipt)
        print(json.dumps(dict(status=receipt['status'],receipt=str(out/'receipt.json'))),flush=True)
        return 0
    except BaseException as exc:
        receipt.update(status='FAILED',error_type=type(exc).__name__,error=str(exc),
                       wall_seconds=time.monotonic()-started,partial_output_preserved=True,automatic_retry=False)
        if encoder is not None:receipt['new_encoder_forwards']=encoder.views
        f.write(out/'failure.json',receipt)
        raise


if __name__=='__main__':raise SystemExit(main())
