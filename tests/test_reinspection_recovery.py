import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('recovery',Path(__file__).resolve().parents[1]/'scripts/research/recover_reinspection_summary.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_numpy_gate_scalar_serialization_preserves_decision():
    result={'pass':np.bool_(False),'delta':np.float64(.02),'count':np.int64(3)}
    assert json.loads(json.dumps(result,default=m.native,allow_nan=False))=={'pass':False,'delta':.02,'count':3}


def test_recovery_does_not_silently_accept_nonfinite_or_unknown():
    with pytest.raises(ValueError):json.dumps({'x':np.float64(np.nan)},default=m.native,allow_nan=False)
    with pytest.raises(TypeError):json.dumps({'x':object()},default=m.native)
