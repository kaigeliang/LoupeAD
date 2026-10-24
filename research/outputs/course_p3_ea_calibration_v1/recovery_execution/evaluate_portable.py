"""Serialize NumPy scalar gate flags without changing frozen evaluation logic."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scripts.ea_calibration import evaluate

def portable(v):
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:portable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [portable(x) for x in v]
    return v

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sealed',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    original_save=evaluate.save
    evaluate.save=lambda p,v:original_save(p,portable(v))
    evaluate.main(**vars(parser.parse_args()))
