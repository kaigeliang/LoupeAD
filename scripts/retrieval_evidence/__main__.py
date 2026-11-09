"""Implementation CPU utilities. No automatic training/evaluation dispatch."""
import argparse
from .runtime import ROOT,DESIGN,RESULT,read,sha,permission,write_new,configure_cpu


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    m=sub.add_parser('metadata',help='Select normal candidates using existing metadata only')
    m.add_argument('--output',required=True)
    q=sub.add_parser('qualify-cache',help='CPU-only original-cache identity qualification')
    q.add_argument('--output',required=True)
    args=p.parse_args();limiter=configure_cpu()
    if args.command=='qualify-cache':
        from .qualify import qualify_cached
        result=qualify_cached(args.output)
        print(result['status']);return
    permission('metadata')
    from .data import candidate_manifest
    paths=dict(visa=ROOT/'research/course/visa12_v1/manifest.json',
               mvtec_ad=ROOT/'research/course/mvtec_ad_v1/manifest.json')
    selection=ROOT/'research/course/crop_fusion_v2/selection_manifest.json'
    result=candidate_manifest({k:read(v) for k,v in paths.items()},read(selection),
                             read(DESIGN/'architecture_protocol.json'))
    result['source_metadata_hashes']={str(v.relative_to(ROOT)):sha(v) for v in [*paths.values(),selection]}
    write_new(args.output,result)
    print(result['status'],len(result['sources']))


if __name__=='__main__':main()
