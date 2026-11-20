Run on kliang-server in `~/projects/related_baselines_setup_20261117/hicrop_query_router_20261119`, with the original cache paths and the existing sibling `hifusion_union_area_20261119/common.py`. The inputs are read-only. The script does not import an encoder or initialize a GPU.

```sh
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
../hiad-env/bin/python -u replay.py smoke_reproduction --smoke
../hiad-env/bin/python -u replay.py cells_reproduction --workers 6
```

Each category/shot JSON stores 3 class/seed/shot rows. Each metric vector orders HiCrop, HiFusion, Router, then 128 independent frequency-matched randomized allocations. Query indices are zero-based within the frozen per-class test list. NPZ inputs are referenced by SHA-256, with calibration queries preceding the frozen test list. To recompute all aggregate statistics locally next to the other course outputs:

```sh
python3 summarize.py cells
python3 make_report.py
```

`summarize.py` verifies the hashes from the producer receipts, frozen manifests and fixed-arm anchor files; it also independently rederives thresholds and random allocations from the saved data. `smoke_v3/`, `projection_audit.json` and `exact_ap_audit.json` hold the original validations. The exact AP audit uses counts at distinct native float32 positive-score levels, and rank queries on exact sorted negative scores. This reproduces pooled AP without quantization for that audit cell.
