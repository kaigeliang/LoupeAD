"""Extract archived K4 grids for all test identities from the original machine."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

runtime = Path.home() / "projects/related_baselines_setup_20261117/course_runtime"
mf = runtime / "course_manifest.json"
assert hashlib.sha256(mf.read_bytes()).hexdigest() == "b214fb958c41fab37b01c658c7726aa1821e1d425c001011135040753ac32f9c"
manifest = json.loads(mf.read_text())
ids = manifest["classes"]["macaroni2"]["test"]
cells = []
for name in ids:
    key = hashlib.sha256(name.encode()).hexdigest()[:20]
    with np.load(runtime/"hifusion_native_grids/macaroni2"/(key+".npz")) as z:
        assert z["image"].item() == name
        ki = manifest["shots"].index(4)
        cells.append((z["W"][:,ki], z["H"][:,ki], z["keep"], z["wh"]))
np.savez_compressed(sys.argv[1], ids=ids, **dict(zip(("whole","crop","keep","wh"), map(np.stack,zip(*cells)))))
