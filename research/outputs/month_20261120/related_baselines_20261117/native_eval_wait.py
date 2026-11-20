"""Run one baseline evaluator only after its producer successfully seals all cells."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap=argparse.ArgumentParser()
ap.add_argument('method',choices=['winclip','subspace'])
ap.add_argument('--winclip-fast',action='store_true')
ap.add_argument('--subspace-cached',action='store_true')
args=ap.parse_args()
assert not args.winclip_fast or args.method=='winclip'
assert not args.subspace_cached or args.method=='subspace'
root=Path.home()/'projects/related_baselines_setup_20261117/course_runtime'
folder='winclip_openclip_fast_course' if args.winclip_fast else 'winclip_openclip_course' if args.method=='winclip' else 'subspace_course_cached' if args.subspace_cached else 'subspace_course'
session='cv_winclip_fast_course_20261117' if args.winclip_fast else 'cv_winclip_openclip_20261117' if args.method=='winclip' else 'cv_subspace_cached_course_20261117' if args.subspace_cached else 'cv_subspace_course_20261117'
seal=root/folder/'complete.json'
start=time.monotonic()
while not seal.exists():
    check=subprocess.run(['tmux','has-session','-t',session],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if check.returncode!=0:raise SystemExit('Producer session ended without completed seal; evaluation stopped.')
    if time.monotonic()-start>14*86400:raise SystemExit('Wait timeout; evaluation stopped.')
    time.sleep(30)
d=json.loads(seal.read_text())
if d.get('status')!='SCORES_COMPLETE' or len(d.get('cells',[]))!=144:
    raise SystemExit('Invalid producer seal; evaluation stopped.')
evaluator=root/'native_baseline_evaluate.py'
argv=[sys.executable,'-u',str(evaluator),'--method',args.method]
if args.winclip_fast:argv.append('--winclip-fast')
if args.subspace_cached:argv.append('--subspace-cached')
os.execv(sys.executable,argv)
