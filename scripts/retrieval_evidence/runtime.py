"""Explicit operation permissions and bounded CPU qualification resources."""
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT/'research/outputs/retrieval_evidence_design_v1'
RESULT = ROOT/'research/outputs/retrieval_evidence_implementation_v1'
CONTRACT = RESULT/'implementation_contract.json'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_new(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def permission(operation):
    c=read(CONTRACT)
    if not c['permissions'].get(operation,False):
        raise PermissionError(f'{operation} is outside this implementation/CPU contract')
    for name,h in {**c['frozen_inputs'],**c.get('implementation_sources',{})}.items():
        if sha(ROOT/name)!=h:raise RuntimeError('Frozen input changed: '+name)
    return c


def configure_cpu():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='6'
    import torch
    import faiss
    import cv2
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(6);faiss.omp_set_num_threads(6);cv2.setNumThreads(1)
    # Also caps libraries loaded before the function. Keep the limiter alive.
    return threadpool_limits(limits=6)


class CpuBudget:
    def __init__(self,seconds=1800,ram_gib=16):
        self.start=time.monotonic();self.seconds=seconds;self.ram=ram_gib*2**30

    def check(self):
        if time.monotonic()-self.start>self.seconds:raise RuntimeError('CPU wall cap exceeded')
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if (rss if sys.platform=='darwin' else rss*1024)>self.ram:
            raise RuntimeError('CPU RAM cap exceeded')


class WorkflowBudget:
    """One shared clock/counter for a future explicitly activated workflow.

    Current contract has no execution_budget and cannot construct this object.
    The same object must cover extraction and all eight training heads.
    """
    def __init__(self,output_root,operation):
        c=permission(operation)
        self.caps=c.get('execution_budget')
        required={'views','updates','seconds','gpu_gib','ram_gib','disk_gib'}
        if not isinstance(self.caps,dict) or set(self.caps)!=required:
            raise PermissionError('A separate bounded execution contract is required')
        ceilings=dict(views=3600,updates=16000,seconds=7200,gpu_gib=24,ram_gib=64,disk_gib=60)
        if any(not 0<self.caps[k]<=v for k,v in ceilings.items()):
            raise ValueError('Execution exceeds frozen design caps')
        self.root=Path(output_root);self.started=time.monotonic()
        self.views=self.updates=0;self.last_disk=-float('inf')

    def check(self):
        import torch
        if time.monotonic()-self.started>self.caps['seconds']:raise RuntimeError('Workflow time cap')
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if (rss if sys.platform=='darwin' else rss*1024)>self.caps['ram_gib']*2**30:
            raise RuntimeError('Workflow RAM cap')
        if torch.cuda.is_initialized() and max(torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())>self.caps['gpu_gib']*2**30:
            raise RuntimeError('Workflow GPU memory cap')
        if time.monotonic()-self.last_disk>10:
            size=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
            if size>self.caps['disk_gib']*2**30:raise RuntimeError('Workflow disk cap')
            self.last_disk=time.monotonic()

    def before_view(self):
        self.check()
        if self.views>=self.caps['views']:raise RuntimeError('Encoder view cap before call')
        self.views+=1

    def before_update(self):
        self.check()
        if self.updates>=self.caps['updates']:raise RuntimeError('Optimizer update cap before step')
        self.updates+=1


def fresh_output(path):
    path=Path(path).resolve()
    protected=[ROOT/'report',ROOT/'research/outputs/writing_20261020',DESIGN,
               Path('/data/disk1/home/kgliang033/runs/crop_fusion_pilot_v1_20261104'),
               Path('/data/disk1/home/kgliang033/runs/context_mixture_stageA_v1_20261107'),
               Path('/data/disk1/home/kgliang033/runs/deep_position_control_stageA_v1_20261108')]
    for p in protected:
        if path==p or p in path.parents:raise ValueError('Protected destination')
    if path.exists():raise FileExistsError(path)
    path.mkdir(parents=True)
    return path
