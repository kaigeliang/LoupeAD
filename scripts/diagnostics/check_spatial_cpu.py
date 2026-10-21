"""Array-only self-check CLI. No real-cache/image/inference execution mode."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic-only',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if not args.synthetic_only:
        raise SystemExit('ONLY_SYNTHETIC_CPU_CHECKS_ALLOWED_WAIT_FOR_USER_GPU_COMMAND')
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('OMP_NUM_THREADS','1')
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    # Imports intentionally below the synthetic-only argument gate.
    from research.diagnostics.spatial.synthetic import run_fixture
    from research.diagnostics.spatial.stages import StageBundle
    args.output.mkdir(parents=True,exist_ok=False)
    checks=[]
    for model in ['anomalydino','anomalyclip']:
        records,result=run_fixture(model)
        for i,record in enumerate(records):
            dest=args.output/model/str(i);record.export(dest)
            loaded=StageBundle.load(dest)
            assert loaded.official_image_score==record.official_image_score
        result['data_origin']='SYNTHETIC_ARRAYS_ONLY_NOT_MODEL_RESULTS'
        (args.output/f'{model}_synthetic_evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        checks.append(dict(model=model,stage_roundtrips=len(records),evaluation_queries=len(result['sample_ids'])))
    receipt=dict(status='PASS_SYNTHETIC_CPU_ONLY',checks=checks,encoder_forwards=0,gpu_jobs=0,
                 training_updates=0,real_image_decodes=0,confirmation_decodes=0,
                 adaptive_plugin_implemented=False,note='Only generated numeric arrays; no model quality or scientific reproduction claim')
    (args.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
