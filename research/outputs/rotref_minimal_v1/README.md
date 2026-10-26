# RotRef minimal v1 — stage 1

**Status: `RUNNING / DEVELOPMENT_DIAGNOSTIC_NOT_INTERPRETED` (accelerated attempt 02).** This is the first candidate screen within the continuing Luna research Goal. A stop or negative result here closes this candidate only.

## Frozen question and arms

The `OUR_HYPOTHESIS` is that full eight-angle normal-reference augmentation may lower some development-anomaly patch distances by making orientation-transformed normal content available as a nearest neighbour. This diagnostic asks whether such changes require full rotation diversity or follow from a larger bank. It does not claim novelty: AnomalyDINO already reports rotation-informed and rotation-agnostic variants.

All arms use the same four preselected classes (`capsules`, `cashew`, `macaroni1`, `pcb1`), 3 reference seeds (17, 29, 43), K={1,4}, queries, PCA masks, score/readout, and GT-independent scoring. Every sample is marked development. The fixed arms are:

- `A0_rotation`: eight reference views at 0° through 315°; 8x bank rows.
- `A1_no_rotation`: 0° identity view only; 1x rows.
- `A2_duplicate_identity`: repeat the 0° view eight times; 8x rows. Its 1NN scores should equal A1 within numeric tolerance.
- `A3_random_single_rotation`: one deterministic SHA-selected angle per reference; same row count as A1.

The screen reports paired patch-distance/source-angle traces on the frozen development set and per-arm image AUROC/AP plus normal-calibration FPR/FNR. It is not a full localization evaluation or confirmation run.

## Frozen inputs and budget

The source selection contains 47 unique reference images, 128 disjoint calibration normals, and 96 development queries (12 normal + 12 anomaly per class), plus 48 development anomaly masks. The held-out confirmation reservation contains 2,066 images and was not copied to the runner. Expected encoder work is 376 reference-angle forwards + 224 unique query/calibration forwards = 600 images; hard limits are 608 images and 900 seconds, with no training, retry, sample replacement, seed expansion, or threshold change.

`protocol.json` is the machine-readable freeze (`rotref-minimal-v1.1`). It pins the task-branch source commit, runner hash, existing P1 manifest/config, selected input receipt, official AnomalyDINO/DINOv2 commits, and DINOv2 checkpoint SHA256. The remote preflight passed all pinned file and selected-data hash checks; the checkpoint SHA is `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`. The scientific arms, images, seeds, thresholds and forward budget are unchanged from v1.1; the runtime now caches banks and computes normalized-L2/2 distances by CUDA matrix multiply. A first-query/class parity gate compares all nonduplicate arms against pinned CPU FAISS with absolute distance tolerance `2e-5` before scoring the rest of that class.

## Preserved attempt 01

Attempt 01 used repeated CPU FAISS index builds/searches. It was stopped at 178 seconds after observed progress (2 query rows in 30 seconds) projected a run beyond the frozen 900-second cap. It produced 5 query metadata files and 168 trace NPZs, but no sealed score table, completion receipt, or interpreted result. This is an operational runtime failure, not scientific evidence. Its files and interruption receipt remain at the original remote `source/runs/stage1/` and [local interruption receipt](attempt01_interruption.json); attempt 02 has a fresh output folder and does not overwrite or resume it.

## Live execution

- Host: `kliang-server` / account `kgliang033`, GPU-0 `GPU-33996de9-eec4-e94b-5ce9-97e14150f401` (RTX A6000).
- Start snapshot: 48,191 MiB free, 0% GPU utilization, one unrelated 352 MiB process; run is shared and does not interfere with that process.
- Remote isolated root: `/data/disk1/home/kgliang033/runs/luna_rotref_minimal_v1_20261027/`.
- Current run PID: `1130945`; PID file: `launch_accel01.pid`; log: `logs/stage1_accel01.log`.
- Current output directory: `source/runs/stage1_accel01/`.
- Command:

```bash
CUDA_VISIBLE_DEVICES=0 /data/disk1/home/kgliang033/venvs/aiaa3201-p1p2/bin/python \
  scripts/p1/run_rotref_minimal.py --execute-gpu \
  --user-authorization-message "User authorized stage-1 rotation-reference diagnostic on kliang-server; frozen protocol rotref-minimal-v1; no confirmation data." \
  --output /data/disk1/home/kgliang033/runs/luna_rotref_minimal_v1_20261027/source/runs/stage1_accel01
```

No conclusion is recorded until the remote log, completion/failure receipt, score counts, and frozen budget are checked. All results remain development-only. A supported mechanism would lead to a separately frozen full control/ablation plan; a negative result will be retained and followed by another evidence-based direction under the same ongoing Goal.
